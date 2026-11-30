# Лабораторная работа № 3

В режиме `/study` запрос проходит через Router. Расписание и напоминания обрабатывает Schedule Agent, материалы — Knowledge Agent, погоду — Lifestyle Agent. Обычные вопросы по программированию остаются в учебном диалоге. `/translate` и `/quiz` используют собственные инструкции и историю.

## Локальный запуск

Подготовьте `.env` по [README](../README.md) и запустите бот из корня проекта.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\start.ps1
```

## Демонстрация

1. Запросите расписание на текущую неделю, затем отправьте «По учебным материалам объясни назначение MCP». Проверьте ссылку на конспект и вызов `search_materials` в `/trace last`.
2. Спросите текущую погоду. При неоднозначном названии отправьте город, страну и область из предложенных вариантов.
3. Выполните `/timezone Europe/Moscow`. Попросите «Через 2 минуты напомни сделать перерыв». Нажмите «Подтвердить». Фоновый исполнитель проверяет очередь каждые 10 секунд. Напоминание должно прийти отдельным сообщением.
4. Выполните `/city Воронеж, Россия`. При необходимости добавьте область, затем подтвердите выбор. Включите `/briefing_on`. Проверьте `/notifications`. Сводка доступна с 08:00 до 09:00 по заданному поясу. Для проверки окна без ожидания используйте автоматические тесты.
5. Отправьте неоднозначный запрос «Подготовь меня к завтрашнему дню». Проверьте уточнение без вызова MCP. Доступ к трассе проверяется по владельцу даже при известном UUID.

## Автоматические проверки

```powershell
$env:RUN_INTEGRATION='1'
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m ruff check .
.venv\Scripts\python.exe -m ruff format --check .
.venv\Scripts\python.exe -m pip check
```

Интеграционные тесты создают отдельную PostgreSQL. Сценарии доставки используют управляемые часы и фиктивный Telegram. Реальный MCP проверяется через stdio.

## Эксперимент

```powershell
.venv\Scripts\python.exe -m scripts.lab3_evaluate --output docs/lab3-routing.json
```

Скрипт сохраняет SHA-256 базового набора, маршруты, уверенность, ошибки, вызовы, задержки и метаданные токенов. Для альтернативного совместимого сервера передайте `--env-file` с его локальной конфигурацией. Для повтора ошибочных случаев добавьте `--retry-errors` и путь к исходному результату. Для оценки маршрутизации используются 15 одинаковых запросов, а проверка доставки выполняется отдельно.

[План](../plan.md) · [Контракты](../spec.md#лабораторная-3) · [Политика](../constitution.md)

### Полученные результаты

Первичный запрос к настроенному YandexGPT завершился HTTP 403. Диагностика сохранена в [отдельном JSON](lab3-routing-yandex-denied.json). Эксперимент использует Qwen3 1.7B Q8_0, llama.cpp b12858, температуру 0 и лимит 384 токена. [Первый прогон](lab3-routing-qwen-initial.json) — 12/15. [Повтор ошибочных случаев](lab3-routing-retry.json) — 3/3 после проверки предмета общих запросов. [Итоговый прогон](lab3-routing-final.json) — 15/15. Все четыре запроса о погоде вызвали Open-Meteo через MCP.

Для повторения на Windows запустите скачанные [llama-server](https://github.com/ggml-org/llama.cpp/releases/tag/b12858) и [веса Qwen](https://huggingface.co/Qwen/Qwen3-1.7B-GGUF).

```powershell
.\llama-server.exe -m .\Qwen3-1.7B-Q8_0.gguf --alias Qwen3-1.7B-Q8_0 --host 127.0.0.1 --port 18283 -c 4096 -t 8 --reasoning off -np 1 --jinja
```

Для прогона сохраните в закрытом `.deploy/lab3-evaluation.env` локальный адрес `LLM_BASE_URL=http://127.0.0.1:18283/v1`, модель `LLM_MODEL=Qwen3-1.7B-Q8_0`, `LLM_API_KEY=local-only` и `LLM_MAX_TOKENS=384`. Скрипт также читает значения `BOT_TOKEN` и `POSTGRES_PASSWORD`. Для эксперимента подойдут фиктивные значения, например из тестового окружения, поскольку Telegram не вызывается, а база создаётся отдельно.

```powershell
.venv\Scripts\python.exe -m scripts.lab3_evaluate --env-file .deploy/lab3-evaluation.env --output docs/lab3-routing-local.json
```
