"""Поиск по фиксированным учебным документам."""

import re
from pathlib import Path
from typing import Literal

from pydantic import Field

from app.lab2_models import AgentError, StrictModel

DocumentId = Literal["mcp", "context", "structured-output", "idempotency"]
TOPICS = {
    "mcp": ("Протокол MCP", ("mcp", "инструмент", "ресурс")),
    "context": ("Контекстное окно", ("контекстн", "токен", "окн")),
    "structured-output": ("Структурированный вывод", ("структурирован", "json", "схем")),
    "idempotency": ("Идемпотентность", ("идемпотент", "повтор", "дубликат")),
}


class SearchArgs(StrictModel):
    query: str = Field(min_length=1, max_length=4096)
    limit: int = Field(default=5, ge=1, le=5)


class Document(StrictModel):
    id: DocumentId
    title: str = Field(min_length=1, max_length=100)


class Excerpt(Document):
    excerpt: str = Field(min_length=1, max_length=900)


class MaterialsResult(StrictModel):
    matches: list[Excerpt] = Field(max_length=5)


class MaterialsCatalog(StrictModel):
    documents: list[Document] = Field(max_length=10)


class MaterialService:
    def __init__(self, root=None):
        self.root = (
            Path(root)
            if root is not None
            else Path(__file__).resolve().parents[1] / "data/materials"
        )

    def catalog(self):
        return MaterialsCatalog(
            documents=[Document(id=key, title=title) for key, (title, _) in TOPICS.items()]
        )

    def search(self, args: SearchArgs):
        words = set(re.findall(r"\w+", args.query.casefold()))
        ranked = []
        for key, (title, keywords) in TOPICS.items():
            score = sum(any(word.startswith(keyword) for word in words) for keyword in keywords)
            if score:
                ranked.append((score, key, title))
        try:
            matches = []
            for _, key, title in sorted(ranked, key=lambda row: -row[0])[: args.limit]:
                with (self.root / f"{key}.md").open(encoding="utf-8") as document:
                    document.readline(150)
                    body = document.read(915).strip()
                if body:
                    matches.append(Excerpt(id=key, title=title, excerpt=body[:900]))
            return MaterialsResult(matches=matches)
        except (OSError, ValueError):
            raise AgentError("materials_unavailable") from None
