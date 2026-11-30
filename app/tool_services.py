"""Фиксированные источники данных и ограниченные HTTP-запросы."""

import asyncio
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import aiohttp
from pydantic import ValidationError

from app.lab2_models import (
    AgentError,
    Candidate,
    CurrentWeather,
    Place,
    ScheduleArgs,
    ScheduleResult,
    WeatherArgs,
    WeatherResult,
    WeekResult,
)


class ScheduleService:
    def __init__(self, path: str, zone: str, clock=None):
        self.path = Path(path)
        self.zone = zone
        self.clock = clock or (lambda: datetime.now(UTC))

    def day(self, value: str) -> ScheduleResult:
        args = ScheduleArgs(date=value)
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return ScheduleResult(date=args.date, lessons=data["days"].get(args.date, []))
        except (OSError, ValueError, KeyError, TypeError, ValidationError):
            raise AgentError("schedule_unavailable") from None

    def week(self) -> WeekResult:
        today = self.clock().astimezone(ZoneInfo(self.zone)).date()
        monday = today - timedelta(days=today.weekday())
        return WeekResult(
            timezone=self.zone,
            monday=monday.isoformat(),
            sunday=(monday + timedelta(days=6)).isoformat(),
            days=[self.day((monday + timedelta(days=n)).isoformat()) for n in range(7)],
        )


class WeatherService:
    def __init__(self, timeout: int = 10):
        self.timeout = timeout

    async def fetch(self, url: str, params: dict) -> dict:
        # Только два фиксированных HTTPS endpoint; не более одного повтора чтения.
        for attempt in range(2):
            try:
                async with (
                    aiohttp.ClientSession(
                        timeout=aiohttp.ClientTimeout(total=self.timeout)
                    ) as session,
                    session.get(url, params=params, allow_redirects=False) as response,
                ):
                    if response.status != 200:
                        raise AgentError("weather_http_error")
                    raw = bytearray()
                    async for chunk in response.content.iter_chunked(16384):
                        raw.extend(chunk)
                        if len(raw) > 200_000:
                            raise AgentError("weather_bad_response")
                    data = json.loads(raw)
                    if not isinstance(data, dict):
                        raise AgentError("weather_bad_response")
                    return data
            except (TimeoutError, aiohttp.ClientError):
                if attempt:
                    raise AgentError("weather_unavailable") from None
                await asyncio.sleep(0.1)
            except (ValueError, TypeError):
                raise AgentError("weather_bad_response") from None
        raise AgentError("weather_unavailable")

    async def _places(self, city: str) -> list[dict]:
        city = WeatherArgs(city=city).city
        qualifiers = [part.strip() for part in city.split(",")]
        try:
            data = await self.fetch(
                "https://geocoding-api.open-meteo.com/v1/search",
                {"name": qualifiers[0], "count": 10, "language": "ru"},
            )
            places = data.get("results", [])
            if not isinstance(places, list):
                raise TypeError
            exact = [p for p in places if p["name"].casefold() == qualifiers[0].casefold()]
            places = exact or places
            if len(qualifiers) >= 2:
                country = qualifiers[1].casefold()
                places = [
                    p
                    for p in places
                    if country
                    in {p.get("country", "").casefold(), p.get("country_code", "").casefold()}
                ]
            if len(qualifiers) >= 3:
                places = [
                    p for p in places if p.get("admin1", "").casefold() == qualifiers[2].casefold()
                ]
            return places
        except AgentError:
            raise
        except (ValueError, KeyError, TypeError):
            raise AgentError("weather_bad_response") from None

    @staticmethod
    def _location(record):
        try:
            return Place(
                name=record["name"],
                country=record.get("country", ""),
                admin1=record.get("admin1", ""),
                latitude=float(record["latitude"]),
                longitude=float(record["longitude"]),
            )
        except (ValueError, KeyError, TypeError):
            raise AgentError("weather_bad_response") from None

    async def geocode(self, city: str) -> list[Place]:
        return [self._location(record) for record in await self._places(city)]

    async def weather(self, city: str, location: Place | None = None) -> WeatherResult:
        if location is None:
            places = await self._places(city)
            if not places:
                return WeatherResult(status="not_found")
            if len(places) > 1:
                return WeatherResult(
                    status="ambiguous",
                    candidates=[
                        Candidate(
                            name=p["name"], country=p.get("country", ""), admin1=p.get("admin1", "")
                        )
                        for p in places
                    ],
                )
            location = self._location(places[0])
        try:
            data = await self.fetch(
                "https://api.open-meteo.com/v1/forecast",
                {
                    "latitude": location.latitude,
                    "longitude": location.longitude,
                    "current": "temperature_2m,weather_code,wind_speed_10m",
                    "timezone": "auto",
                    "wind_speed_unit": "kmh",
                },
            )
            current = data["current"]
            zone = data["timezone"]
            observed = datetime.fromisoformat(current["time"]).replace(tzinfo=ZoneInfo(zone))
            return WeatherResult(
                status="ok",
                current=CurrentWeather(
                    city=location.name,
                    country=location.country,
                    admin1=location.admin1,
                    temperature_c=current["temperature_2m"],
                    weather_code=current["weather_code"],
                    wind_speed=current["wind_speed_10m"],
                    observed_at=observed.isoformat(),
                    timezone=zone,
                ),
            )
        except AgentError:
            raise
        except (ValueError, KeyError, TypeError, IndexError):
            raise AgentError("weather_bad_response") from None
