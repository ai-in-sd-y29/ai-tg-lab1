import argparse
import asyncio
import logging
from contextlib import AsyncExitStack

from aiogram import Dispatcher

from app.config import ConfigError, Settings
from app.db import create_pool
from app.dialogue import Dialogue
from app.handlers.assistant import create_router
from app.health import HealthState, start_health_server
from app.lab2_repository import AgentRepository
from app.lab3_repository import Lab3Repository
from app.llm import LLMClient
from app.logging_setup import configure_logging
from app.mcp_client import connect_gateway
from app.notification_settings import NotificationSettings
from app.notifications import NotificationWorker
from app.repository import Repository
from app.supervisor import Supervisor
from app.telegram import create_bot
from app.tool_services import WeatherService

logger = logging.getLogger("app")


async def run(settings: Settings) -> None:
    state = HealthState()
    bot = create_bot(settings)
    runner = None
    notification_task = None
    llm = LLMClient(settings)
    mcp_stack = AsyncExitStack()
    try:
        state.pool = await create_pool(settings)
        logger.info("PostgreSQL подключён: SELECT 1 выполнен.")
        # Начальная проверка токена и маршрута через прокси ограничена по времени.
        async with asyncio.timeout(30):
            me = await bot.get_me()
            webhook = await bot.get_webhook_info()
        if webhook.url:
            raise ConfigError(
                "У бота установлен webhook. Удалите его перед запуском polling "
                "или используйте отдельного учебного бота."
            )
        logger.info("Telegram доступен. Бот @%s запускает polling.", me.username)
        repository = Repository(state.pool)
        await repository.initialize()
        dialogue = Dialogue(repository, llm, settings)
        agent_repository = AgentRepository(state.pool)
        await agent_repository.initialize()
        gateway = await mcp_stack.enter_async_context(connect_gateway(settings))
        storage = Lab3Repository(state.pool)
        await storage.initialize()
        agent = Supervisor(dialogue, agent_repository, gateway, storage)
        notification_settings = NotificationSettings(
            storage, WeatherService(settings.weather_timeout)
        )
        worker = NotificationWorker(storage, agent.specialists, bot.send_message)
        dispatcher = Dispatcher()
        dispatcher.include_router(create_router())
        runner = await start_health_server(state, settings.health_port)
        state.polling_task = asyncio.create_task(
            dispatcher.start_polling(
                bot,
                db=state.pool,
                dialogue=dialogue,
                agent=agent,
                notification_settings=notification_settings,
                allowed_updates=dispatcher.resolve_used_update_types(),
                close_bot_session=False,
            )
        )
        notification_task = asyncio.create_task(worker.run())
        state.initialized = True
        await state.polling_task
    finally:
        state.initialized = False
        if state.polling_task and not state.polling_task.done():
            state.polling_task.cancel()
            await asyncio.gather(state.polling_task, return_exceptions=True)
        if notification_task:
            notification_task.cancel()
            await asyncio.gather(notification_task, return_exceptions=True)
        if runner:
            await runner.cleanup()
        await bot.session.close()
        await llm.close()
        await mcp_stack.aclose()
        if state.pool:
            try:
                async with asyncio.timeout(10):
                    await state.pool.close()
            except TimeoutError:
                state.pool.terminate()


def main() -> int:
    parser = argparse.ArgumentParser(description="AI-ассистент студента")
    parser.add_argument("--env-file", default=".env")
    args = parser.parse_args()
    try:
        settings = Settings.load(args.env_file, require_llm=True)
    except ConfigError as exc:
        print(str(exc))
        return 1
    configure_logging(settings)
    try:
        asyncio.run(run(settings))
    except KeyboardInterrupt:
        logger.info("Бот остановлен.")
    except Exception:
        logger.exception("Не удалось запустить бот. Проверьте БД, токен и прокси.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
