"""Подготовка и доставка уведомлений с восстановлением по данным PostgreSQL."""

import asyncio
import logging
from datetime import UTC, datetime, time, timedelta
from zoneinfo import ZoneInfo

from aiogram.exceptions import TelegramNetworkError, TelegramRetryAfter, TelegramServerError

from app.lab3_models import AgentRequest, AgentResult
from app.supervisor import display_source
from app.tracing import Trace, span

logger = logging.getLogger(__name__)


class NotificationWorker:
    def __init__(self, storage, specialists, send, clock=None):
        self.storage, self.specialists, self.send = storage, specialists, send
        self.clock = clock or (lambda: datetime.now(UTC))

    async def run(self):
        while True:
            try:
                await self.tick()
            except Exception:
                logger.warning("Notification tick failed; code=worker_error")
            await asyncio.sleep(10)

    async def tick(self):
        now = self.clock()
        await self.storage.queue_reminders(now)
        for profile in await self.storage.briefing_profiles():
            local = now.astimezone(ZoneInfo(profile["timezone"]))
            due = datetime.combine(local.date(), time(8), local.tzinfo).astimezone(UTC)
            if due <= now <= due + timedelta(hours=1):
                await self.storage.queue_briefing(profile["actor_id"], local.date(), due)
        jobs = await self.storage.claim(now)
        await asyncio.gather(*(self.deliver(job) for job in jobs))

    async def deliver(self, job):
        owner = job["actor_id"]
        trace = Trace()
        try:
            with trace.activate(), span(job["kind"], "delivery") as stage:
                status, error, retry = await self._deliver(job, trace)
                await self.storage.finish(job, status, error, retry)
                stage.update(status=status, error_code=error)
        finally:
            await self.storage.save_trace(owner, trace)

    async def _deliver(self, job, trace):
        owner = job["actor_id"]
        now = self.clock()
        profile = await self.storage.preferences(owner)
        if not profile.get("destination_chat_id"):
            return "skipped", "missing_destination", None
        if now > job["deadline"]:
            return "missed", "expired", None
        if job["kind"] == "daily_briefing":
            if not self._consented(job, profile, now):
                return "skipped", "no_consent_or_settings_changed", None
            text = await self._briefing(owner, profile, now, trace)
            # Проверяем согласие повторно после ожидания сервисов.
            latest = await self.storage.preferences(owner)
            if any(latest[key] != profile[key] for key in ("city", "timezone", "briefing_enabled")):
                return "skipped", "settings_changed", None
            profile = latest
        else:
            row = await self.storage.reminder(job["id"], owner)
            if row is None:
                return "skipped", "missing_reminder", None
            text = f"🔔 Напоминание\n{row['text']}"
            if now > job["due_at"]:
                minutes = int((now - job["due_at"]).total_seconds() // 60)
                delay = f"{minutes} мин" if minutes else "менее минуты"
                text += f"\nДоставлено с задержкой · {delay}."
        if not await self.storage.owns_lease(job, self.clock()):
            return "skipped", "lease_lost", None
        if self.clock() > job["deadline"]:
            return "missed", "expired", None
        try:
            with span(job["kind"], "telegram_send") as stage:
                async with asyncio.timeout(20):
                    await self.send(profile["destination_chat_id"], text, parse_mode=None)
                stage["status"] = "sent"
            return "sent", None, None
        except TelegramRetryAfter as exc:
            return self._retry(job, max(exc.retry_after, 5))
        except (TelegramNetworkError, TelegramServerError, TimeoutError, OSError):
            return self._retry(job, 5 if job["attempts"] == 1 else 15)
        except Exception:
            return "failed", "telegram_permanent", None

    def _retry(self, job, seconds):
        retry = self.clock() + timedelta(seconds=seconds)
        if job["attempts"] >= 3:
            return "failed", "attempts_exhausted", None
        if retry > job["deadline"]:
            return "missed", "expired", None
        return "pending", "telegram_temporary", retry

    @staticmethod
    def _consented(job, profile, now):
        if not (profile["briefing_enabled"] and profile["city"] and profile["timezone"]):
            return False
        local = now.astimezone(ZoneInfo(profile["timezone"]))
        due = datetime.combine(local.date(), time(8), local.tzinfo)
        return due == job["due_at"] and now <= due + timedelta(hours=1)

    async def _section(self, component, request):
        try:
            async with asyncio.timeout(12):
                result = AgentResult.model_validate(
                    await self.specialists.execute(component, request), strict=True
                )
            if result.status == "failed":
                return "Данные недоступны из-за сбоя сервиса."
            if component == "knowledge" and result.status == "success":
                material = result.facts.materials.matches[0]
                return f"Повторите тему «{material.title}».\n{display_source(material)}"
            return result.message
        except TimeoutError:
            return "Превышено время ожидания."
        except (ValueError, AttributeError, IndexError):
            return "Получены некорректные данные."

    async def _day_reminders(self, owner, local):
        start = datetime.combine(local.date(), time.min, local.tzinfo)
        end = datetime.combine(local.date() + timedelta(days=1), time.min, local.tzinfo)
        try:
            async with asyncio.timeout(12):
                rows = await self.storage.day_reminders(owner, start, end)
        except Exception:
            return "Данные напоминаний недоступны."
        items = [
            f"• {row['remind_at'].astimezone(local.tzinfo):%H:%M} {row['text'][:80]}"
            for row in rows[:10]
        ]
        if len(rows) > 10:
            items.append("Есть ещё напоминания.")
        return "\n".join(items) or "Напоминаний нет."

    async def _briefing(self, owner, profile, now, trace):
        zone = profile["timezone"]
        local = now.astimezone(ZoneInfo(zone))
        request = AgentRequest(
            request_id=trace.request_id,
            trace_id=trace.trace_id,
            actor_id=owner,
            text="Подготовить ежедневную сводку",
            intent="daily_briefing",
            occurred_at=now,
            timezone=zone,
            city=profile["city"],
        )
        schedule, reminders, weather, focus = await asyncio.gather(
            self._section("schedule", request),
            self._day_reminders(owner, local),
            self._section("lifestyle", request),
            self._section("knowledge", request),
        )
        prepared = self.clock().astimezone(local.tzinfo)
        sections = (
            ("📚 Занятия", schedule),
            ("🔔 Напоминания", reminders),
            ("🌦️ Погода", weather),
            ("🎯 Учебный фокус", focus),
        )
        body = "\n\n".join(f"{title}\n{value[:460]}" for title, value in sections)
        return (
            f"Доброе утро! Сводка на {local:%d.%m.%Y}\n\n{body}\n\n"
            f"Подготовлено {prepared:%H:%M} · {zone}"
        )
