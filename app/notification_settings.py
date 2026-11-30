"""Проверка пользовательских настроек и форматирование трасс."""

from datetime import UTC, datetime
from uuid import UUID

from pydantic import ValidationError

from app.agent import AgentReply
from app.lab2_models import AgentError


def describe_city(place):
    return ", ".join(part for part in (place.name, place.country, place.admin1) if part)


class NotificationSettings:
    COMMANDS = {"/city", "/briefing_on", "/briefing_off", "/notifications", "/trace"}

    def __init__(self, storage, weather, clock=None):
        self.storage = storage
        self.weather = weather
        self.clock = clock or (lambda: datetime.now(UTC))

    async def run(self, command, actor_id, argument):
        if command == "/city":
            return await self.propose_city(actor_id, argument)
        if command == "/notifications":
            prefs = await self.storage.preferences(actor_id)
            city = describe_city(prefs["city"]) if prefs["city"] else "не выбран"
            state = "включена · 08:00" if prefs["briefing_enabled"] else "выключена"
            return AgentReply(
                f"Город · {city}\nЧасовой пояс · {prefs['timezone'] or 'не задан'}\n"
                f"Сводка · {state}"
            )
        if command == "/trace":
            return AgentReply(await self.trace(actor_id, argument))
        enabled = command == "/briefing_on"
        if not await self.storage.set_briefing(actor_id, enabled):
            return AgentReply("Сначала настройте /timezone и подтвердите город через /city.")
        return AgentReply(
            "Ежедневная сводка включена на 08:00." if enabled else "Ежедневная сводка выключена."
        )

    async def propose_city(self, actor_id, text):
        parts = [part.strip() for part in text.split(",")]
        if len(parts) not in {2, 3} or not all(parts) or len(text) > 100:
            return AgentReply("Укажите город и страну. Пример · /city Воронеж, Россия")
        try:
            places = await self.weather.geocode(text)
        except (AgentError, ValidationError):
            return AgentReply("Геокодирование сейчас недоступно. Попробуйте позже.")
        if not places:
            return AgentReply("Город не найден. Проверьте название и страну.")
        if len(places) > 1:
            variants = "\n".join(f"• {describe_city(place)}" for place in places)
            return AgentReply("Добавьте область к команде /city.\n" + variants)
        place = places[0]
        nonce = await self.storage.propose_city(actor_id, place, self.clock())
        return AgentReply(
            f"Выбрать город {describe_city(place)}? Подтверждение действует 5 минут.", nonce.hex
        )

    async def confirm_city(self, actor_id, identity, accept):
        try:
            nonce = UUID(identity)
        except ValueError:
            return "Подтверждение города не найдено."
        city = None
        if accept:
            pending = await self.storage.pending_city(actor_id, nonce, self.clock())
            if pending is None:
                return "Подтверждение города не найдено или истекло."
            lookup = ", ".join(
                pending[key] for key in ("name", "country", "admin1") if pending[key]
            )
            try:
                places = await self.weather.geocode(lookup)
            except (AgentError, ValidationError):
                return "Геокодирование сейчас недоступно. Повторите подтверждение позже."
            matches = [
                place for place in places if place.model_dump(include=set(pending)) == pending
            ]
            if len(matches) != 1:
                return "Не удалось повторно определить город. Выберите его через /city."
            city = matches[0]
        if not await self.storage.confirm_city(actor_id, nonce, self.clock(), city):
            return "Подтверждение города не найдено или истекло."
        return "Город сохранён." if accept else "Выбор города отменён."

    async def trace(self, actor_id, argument):
        try:
            identity = None if argument == "last" else UUID(argument)
        except ValueError:
            return "Укажите /trace last или /trace <id>."
        rows = await self.storage.trace(actor_id, identity)
        if not rows:
            return "Трасса не найдена."
        lines = [f"Трасса {rows[0]['trace_id']}"]
        for index, row in enumerate(rows, 1):
            elapsed = (row["finished_at"] - row["started_at"]).total_seconds() * 1000
            tool = f" · {row['tool_name']}" if row["tool_name"] else ""
            lines.append(
                f"{index}. {row['component']}/{row['operation']}{tool} · {elapsed:.0f} мс · "
                f"{row['status']}"
            )
        return "\n".join(lines)
