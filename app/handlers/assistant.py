"""Тонкий Telegram-слой: команды, индикация и доставка текста."""

import logging

import asyncpg
from aiogram import F, Router
from aiogram.types import CallbackQuery, InlineKeyboardButton, InlineKeyboardMarkup, Message, Update
from aiogram.utils.chat_action import ChatActionSender

from app.agent import ERRORS, Agent
from app.dialogue import TEMPERATURES, ContextTooLarge, Dialogue
from app.lab2_models import AgentError, timezone_name
from app.llm import LLMError
from app.notification_settings import NotificationSettings
from app.prompts import MODE_NAMES

logger = logging.getLogger(__name__)
HELP = (
    "👋 Привет! Я — твой учебный ассистент.\n"
    "Помогу с программированием, переводом, погодой и расписанием.\n\n"
    "📚 Режимы общения\n"
    "/study — разобраться в программировании\n"
    "/translate — перевести текст\n"
    "/quiz — проверить знания\n"
    "При первом обращении включён /study.\n\n"
    "🧰 Возможности\n"
    "/tools — погода, расписание и напоминания с примерами запросов\n"
    "/why — объяснить последнее действие бота\n\n"
    "⚙️ Настройки диалога\n"
    "/settings — посмотреть режим, модель и температуру\n"
    "/settings 0.7 — изменить температуру\n"
    "Доступные значения  0.0 · 0.3 · 0.7 · 1.0\n"
    "/reset — очистить историю диалога\n\n"
    "🕒 Часовой пояс для напоминаний\n"
    "/timezone — посмотреть текущий часовой пояс\n"
    "/timezone Europe/Moscow — выбрать московское время\n\n"
    "🔔 Сводка, напоминания и трассы\n"
    "/city Воронеж, Россия — выбрать город\n"
    "/briefing_on · /briefing_off — сводка в 08:00\n"
    "/notifications — настройки\n"
    "/trace last — этапы последнего запроса\n\n"
    "💬 Начни с обычного сообщения\n"
    "«Объясни, как работают списки в Python»."
)
LLM_FAILURE = "Не удалось получить ответ модели. Попробуйте ещё раз немного позже."
DB_FAILURE = "Не удалось сохранить или прочитать диалог. Попробуйте ещё раз немного позже."
BAD_TEMPERATURE = "Укажите /settings 0.0, /settings 0.3, /settings 0.7 или /settings 1.0."


def split_text(text: str, limit: int = 4096) -> list[str]:
    # Telegram использует UTF-16 для смещений: считаем emoji за две единицы.
    if limit < 2:
        raise ValueError("limit must be at least 2")
    chunks, buffer, size = [], [], 0
    for char in text:
        width = 2 if ord(char) > 0xFFFF else 1
        if size + width > limit:
            chunks.append("".join(buffer))
            buffer, size = [], 0
        buffer.append(char)
        size += width
    if buffer:
        chunks.append("".join(buffer))
    return chunks


def confirmation_markup(prefix, action_id):
    identity = action_id.replace("-", "")
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(text="Подтвердить", callback_data=f"{prefix}:y:{identity}"),
                InlineKeyboardButton(text="Отменить", callback_data=f"{prefix}:n:{identity}"),
            ]
        ]
    )


async def handle_text(
    message: Message,
    dialogue: Dialogue,
    agent: Agent | None = None,
    event_update: Update | None = None,
    notification_settings: NotificationSettings | None = None,
) -> None:
    text = message.text or ""
    chat_id = message.chat.id
    markup = None
    async with dialogue.user(chat_id):
        try:
            if notification_settings:
                if (
                    message.chat.type != "private"
                    or message.from_user is None
                    or message.from_user.id != chat_id
                ):
                    return
                await notification_settings.storage.remember_private_chat(
                    message.from_user.id, chat_id
                )
            await dialogue.repository.profile(chat_id)
            if text.startswith("/"):
                command, _, argument = text.partition(" ")
                command = command.split("@")[0].lower()
                argument = argument.strip()
                if command == "/start":
                    response = HELP
                elif command[1:] in MODE_NAMES:
                    mode = command[1:]
                    await dialogue.repository.change_mode(chat_id, mode)
                    response = f"Режим: {MODE_NAMES[mode]}. История очищена."
                elif command == "/reset":
                    await dialogue.repository.reset(chat_id)
                    response = "История очищена. Режим и температура сохранены."
                elif command == "/settings":
                    if argument:
                        if argument not in TEMPERATURES:
                            await message.answer(BAD_TEMPERATURE, parse_mode=None)
                            return
                        await dialogue.repository.set_temperature(chat_id, TEMPERATURES[argument])
                    profile = await dialogue.repository.profile(chat_id)
                    response = (
                        f"Режим: {MODE_NAMES[profile.mode]}\n"
                        f"Модель: {dialogue.settings.llm_model}\n"
                        f"Температура: {profile.temperature:.1f}"
                    )
                elif notification_settings and command in notification_settings.COMMANDS:
                    reply = await notification_settings.run(command, message.from_user.id, argument)
                    response = reply.text
                    if reply.action_id:
                        markup = confirmation_markup("city", reply.action_id)
                elif agent and command == "/tools":
                    response = await agent.tools()
                elif agent and command == "/why":
                    response = await agent.why(chat_id)
                elif agent and command == "/timezone":
                    from datetime import datetime

                    if argument:
                        zone = timezone_name(argument)
                        await agent.repository.set_timezone(chat_id, argument)
                        response = (
                            f"Часовой пояс: {argument}. "
                            f"Сейчас: {datetime.now(zone):%d.%m.%Y %H:%M}."
                        )
                    else:
                        zone = await agent.repository.timezone(chat_id)
                        response = (
                            f"Часовой пояс: {zone}."
                            if zone
                            else "Часовой пояс не задан. Пример: /timezone Europe/Moscow."
                        )
                else:
                    response = "Неизвестная команда. Список команд: /start."
            else:
                async with ChatActionSender.typing(chat_id=chat_id, bot=message.bot):
                    if agent:
                        reply = await agent.answer(
                            chat_id,
                            text,
                            event_update.update_id if event_update else message.message_id,
                        )
                        response = reply.text
                        if reply.action_id:
                            markup = confirmation_markup("l2", reply.action_id)
                    else:
                        completion = await dialogue.answer(chat_id, text)
                        response = completion.text
        except AgentError as exc:
            response = ERRORS.get(str(exc), "Некорректные параметры действия.")
        except ContextTooLarge:
            response = "Сообщение слишком большое для контекста модели. Сократите его."
        except LLMError as exc:
            response = (
                "Модель отклонила запрос. Попробуйте переформулировать его."
                if str(exc) == "content_filtered"
                else LLM_FAILURE
            )
        except (asyncpg.PostgresError, asyncpg.InterfaceError, OSError, TimeoutError):
            logger.warning("Dialogue storage failure; details omitted")
            response = DB_FAILURE
        parts = split_text(response)
        for index, part in enumerate(parts):
            if markup and index == len(parts) - 1:
                await message.answer(part, parse_mode=None, reply_markup=markup)
            else:
                await message.answer(part, parse_mode=None)


async def handle_confirmation(
    query: CallbackQuery,
    dialogue: Dialogue,
    agent: Agent,
    notification_settings: NotificationSettings | None = None,
) -> None:
    if (
        not isinstance(query.message, Message)
        or query.message.chat.type != "private"
        or query.from_user.id != query.message.chat.id
    ):
        await query.answer("Подтверждение недоступно.")
        return
    await query.answer()
    data = (query.data or "").split(":")
    if len(data) != 3 or data[1] not in {"y", "n"}:
        return
    async with dialogue.user(query.from_user.id):
        try:
            if data[0] == "city" and notification_settings:
                response = await notification_settings.confirm_city(
                    query.from_user.id, data[2], data[1] == "y"
                )
            else:
                response = await agent.confirm(query.from_user.id, data[2], cancel=data[1] == "n")
        except (asyncpg.PostgresError, asyncpg.InterfaceError, OSError, TimeoutError):
            response = DB_FAILURE
        for part in split_text(response):
            await query.message.answer(part, parse_mode=None)


def create_router() -> Router:
    router = Router(name="assistant")
    router.message.register(handle_text, F.chat.type == "private", F.text)
    router.callback_query.register(handle_confirmation, F.data.startswith(("l2:", "city:")))
    return router
