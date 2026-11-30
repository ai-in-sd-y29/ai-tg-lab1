"""Подменяемый клиент OpenAI-совместимого Chat Completions API."""

import json
import logging
import time
import uuid
from dataclasses import dataclass
from typing import Protocol

import aiohttp

from app.config import Settings
from app.tracing import span, usage

logger = logging.getLogger(__name__)


class LLMError(Exception):
    """Содержит только безопасный код, без HTTP-тела и секретов."""


@dataclass(frozen=True)
class Completion:
    text: str
    usage: dict
    model: str


class LanguageModel(Protocol):
    async def complete(self, messages: list[dict[str, str]], temperature: float) -> Completion: ...


class LLMClient:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.session: aiohttp.ClientSession | None = None

    async def close(self) -> None:
        if self.session:
            await self.session.close()

    async def complete(self, messages: list[dict[str, str]], temperature: float) -> Completion:
        data = await self.generate(messages, temperature)
        try:
            choice = data["choices"][0]
            if choice.get("finish_reason") == "content_filter":
                raise LLMError("content_filtered")
            text = choice["message"]["content"]
            if (
                not isinstance(text, str)
                or not text.strip()
                or choice.get("finish_reason") != "stop"
            ):
                raise LLMError("empty_or_incomplete")
            return Completion(text, data.get("usage") or {}, data.get("model", ""))
        except (KeyError, IndexError, TypeError):
            raise LLMError("transport_or_format") from None

    async def agent_turn(self, messages: list[dict], temperature: float, tools: list[dict]) -> dict:
        data = await self.generate(messages, temperature, tools)
        try:
            choice = data["choices"][0]
            if choice.get("finish_reason") == "content_filter":
                raise LLMError("content_filtered")
            if choice.get("finish_reason") not in {"stop", "tool_calls"}:
                raise LLMError("incomplete_response")
            message = choice["message"]
            if not isinstance(message, dict):
                raise TypeError
            if not message.get("tool_calls"):
                # Yandex запрещает tools и response_format в одном запросе.
                # Нативное решение уже получено; только обычный ответ/уточнение
                # формируем вторым запросом по строгой JSON-схеме.
                capabilities = [tool["function"] for tool in tools]
                formatting_context = (
                    "Доступные инструменты приложения и их параметры: "
                    + json.dumps(capabilities, ensure_ascii=False)
                    + "\nСейчас сформируй текстовый ответ или уточнение по JSON-схеме. "
                    "При непустом списке инструменты доступны приложению. "
                    "Если пользователь указал только имя инструмента, попроси недостающие "
                    "обязательные параметры. Данные выполненных вызовов бери из сообщений tool."
                )
                reply_messages = [dict(item) for item in messages]
                if reply_messages and reply_messages[0].get("role") == "system":
                    reply_messages[0]["content"] += "\n" + formatting_context
                else:
                    reply_messages.insert(0, {"role": "system", "content": formatting_context})
                data = await self.generate(reply_messages, temperature, reply_schema=True)
                if data["choices"][0].get("finish_reason") == "content_filter":
                    raise LLMError("content_filtered")
                if data["choices"][0].get("finish_reason") != "stop":
                    raise LLMError("incomplete_response")
                message = data["choices"][0]["message"]
            return message
        except (KeyError, IndexError, TypeError):
            raise LLMError("transport_or_format") from None

    async def structured(self, messages, temperature, contract):
        data = await self.generate(messages, temperature, contract=contract)
        try:
            choice = data["choices"][0]
            if choice["finish_reason"] != "stop":
                raise LLMError("incomplete_response")
            return contract.model_validate_json(choice["message"]["content"], strict=True)
        except (ValueError, KeyError, IndexError, TypeError):
            raise LLMError("invalid_decision") from None

    async def generate(
        self,
        messages: list[dict],
        temperature: float,
        tools=None,
        reply_schema: bool = False,
        contract=None,
    ) -> dict:
        model = "/".join(self.settings.llm_model.rsplit("/", 2)[-2:])
        with span("llm", "completion", model_name=model) as stage:
            data = await self._generate(messages, temperature, tools, reply_schema, contract)
            usage(stage, data)
            return data

    async def _generate(
        self,
        messages: list[dict],
        temperature: float,
        tools=None,
        reply_schema: bool = False,
        contract=None,
    ) -> dict:
        if self.session is None:
            self.session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=self.settings.llm_timeout),
            )
        request_id = uuid.uuid4().hex
        started = time.monotonic()
        # Yandex URI содержит folder_id; в логах оставляем только имя модели.
        model_label = self.settings.llm_model.rsplit("/", 2)[-2:]
        logger.info("LLM start request=%s model=%s", request_id, "/".join(model_label))
        headers = {"Authorization": f"Bearer {self.settings.llm_api_key}"}
        if self.settings.llm_model.startswith("gpt://"):
            headers["OpenAI-Project"] = self.settings.llm_model.split("/")[2]
        payload = {
            "model": self.settings.llm_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": self.settings.llm_max_tokens,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if reply_schema:
            from app.agent import TextDecision

            contract = TextDecision
        if contract is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": contract.__name__,
                    "strict": True,
                    "schema": contract.model_json_schema(),
                },
            }
        try:
            async with self.session.post(
                self.settings.llm_base_url + "/chat/completions",
                headers=headers,
                json=payload,
                allow_redirects=False,
            ) as response:
                if response.status != 200:
                    raise LLMError(f"http_{response.status}")
                # Ограничение памяти при ошибочном/аномально большом ответе провайдера.
                raw = bytearray()
                async for chunk in response.content.iter_chunked(16384):
                    raw.extend(chunk)
                    if len(raw) > 1_000_000:
                        raise LLMError("response_too_large")
                data = json.loads(raw)
                if not isinstance(data, dict):
                    raise TypeError
        except LLMError as exc:
            logger.warning(
                "LLM failure request=%s code=%s elapsed=%.2f",
                request_id,
                exc,
                time.monotonic() - started,
            )
            raise
        except (TimeoutError, aiohttp.ClientError, ValueError, KeyError, IndexError, TypeError):
            logger.warning(
                "LLM failure request=%s code=transport_or_format elapsed=%.2f",
                request_id,
                time.monotonic() - started,
            )
            raise LLMError("transport_or_format") from None
        logger.info("LLM success request=%s elapsed=%.2f", request_id, time.monotonic() - started)
        return data
