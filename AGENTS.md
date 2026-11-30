# Правила разработки

Проект — асинхронный Telegram-ассистент, Python 3.12. Лабораторная 3 расширяет лабораторные 1 и 2.

- `app/handlers` принимает Telegram updates и отправляет ответы; HTTP и SQL здесь запрещены.
- `app/supervisor.py` маршрутизирует запросы и проверяет контракты специалистов.
- `app/tool_policy.py` проверяет доступ к MCP, `app/agent.py` выполняет цикл и подтверждение.
- `app/notifications.py` доставляет сохранённые задания. Правила безопасности — в constitution.md.
- `app/mcp_server.py` предоставляет инструменты и ресурс через stdio; stdout только MCP.
- `app/mcp_client.py` обнаруживает схемы сервера; обработчики не дублируют их.
- `app/lab2_repository.py` хранит настройки, действия, напоминания и аудит PostgreSQL.
- `data` содержит вымышленное расписание и публичные конспекты. `docs/evaluation` хранит исходные наборы.
- Миграции идемпотентны, не удаляют данные lab1; SQL параметризован.
- Настройки читаются централизованно; новые имена документируются в `.env.example`.
- Не публиковать `.env`, `.env.cloud`, `.deploy`, токены, закрытые ключи, персональные данные.
- Не выводить HTTP-тела, Telegram ID, историю и системные инструкции в текстовые логи.
- Модель не назначает владельца, ключ повторов или подтверждение действия.
- До изменения прочитать `spec.md` и `plan.md`, обновлять их вместе с реализацией.

Команды из корня, с интерпретатором `.venv/Scripts/python.exe` (Windows) или `.venv/bin/python`:

```
python -m app
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
python -m pip check
```

Интеграционные тесты: `RUN_INTEGRATION=1 python -m pytest -m integration -v`.
Подготовка локальной среды: `scripts/start.ps1 --setup-only` или `bash scripts/start.sh --setup-only`.
