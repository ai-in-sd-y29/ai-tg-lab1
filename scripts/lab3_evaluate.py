"""Оценка Router на исходном наборе с реальной моделью и stdio MCP."""

import argparse
import asyncio
import hashlib
import json
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from app.config import Settings
from app.db import create_pool
from app.dialogue import Dialogue
from app.lab2_models import Place
from app.lab2_repository import AgentRepository
from app.lab3_models import AgentRequest
from app.llm import LLMClient
from app.mcp_client import connect_gateway
from app.repository import Repository
from app.supervisor import Supervisor
from app.tracing import Trace, span
from scripts.lab2_environment import temporary_database

DATASET = Path("docs/evaluation/lab3-routing.json")


async def evaluate(settings, raw, filter_ids=None):
    dataset = json.loads(raw)
    context = dataset["evaluation_context"]
    now = datetime.fromisoformat(context["now"])
    city, country = context["city"].split(", ")
    places = Place(name=city, country=country, admin1=city, latitude=59.94, longitude=30.31)
    llm = LLMClient(settings)
    pool = await create_pool(settings)
    results = []
    try:
        repository = Repository(pool)
        actions = AgentRepository(pool, lambda: now)
        await repository.initialize()
        await actions.initialize()
        async with connect_gateway(settings) as gateway:
            if not gateway.available:
                raise RuntimeError("mcp_discovery_failed")
            supervisor = Supervisor(Dialogue(repository, llm, settings), actions, gateway, None)
            for n, case in enumerate(dataset["cases"], 1):
                if filter_ids is not None and case["id"] not in filter_ids:
                    continue
                await repository.profile(n)
                await repository.set_temperature(n, 0.0)
                await actions.set_timezone(n, context["timezone"])
                trace = Trace()
                request = AgentRequest(
                    trace_id=trace.trace_id,
                    request_id=trace.request_id,
                    actor_id=n,
                    text=case["query"],
                    intent="user_query",
                    occurred_at=now,
                    timezone=context["timezone"],
                    city=places,
                )
                start = time.monotonic()
                with trace.activate(), span("supervisor", "experiment"):
                    decision = await supervisor.router.route(case["query"])
                    reply = await supervisor.execute(request, decision, n)
                measured = [r for r in trace.spans if r["component"] == "llm"]
                row = {
                    **case,
                    "actual_target": decision.target,
                    "confidence": decision.confidence,
                    "route_reason": decision.reason
                    if decision.reason in {"invalid_route", "low_confidence", "missing_domain"}
                    else None,
                    "correct": decision.target == case["expected_target"],
                    "result_status": reply.status,
                    "tools": [r["tool_name"] for r in trace.spans if r["tool_name"]],
                    "duration_ms": round((time.monotonic() - start) * 1000),
                    "llm_calls": len(measured),
                }
                for key in ("input_tokens", "output_tokens"):
                    counts = [r[key] for r in measured if r[key] is not None]
                    row[key] = sum(counts) if counts else None
                print(
                    row["id"], row["actual_target"], "OK" if row["correct"] else "FAIL", flush=True
                )
                results.append(row)
    finally:
        await llm.close()
        await pool.close()
    return {
        "dataset_sha256": hashlib.sha256(raw).hexdigest(),
        "model": "/".join(settings.llm_model.rsplit("/", 2)[-2:]),
        "temperature": 0.0,
        "max_tokens": settings.llm_max_tokens,
        "run_at": datetime.now(UTC).isoformat(),
        "correct": sum(row["correct"] for row in results),
        "total": len(results),
        "results": results,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("docs/lab3-routing.json"))
    parser.add_argument("--retry-errors", type=Path)
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    args = parser.parse_args()
    settings = replace(Settings.load(args.env_file, require_llm=True), llm_timeout=25)
    filter_ids = None
    if args.retry_errors:
        previous = json.loads(args.retry_errors.read_text(encoding="utf-8"))
        filter_ids = {row["id"] for row in previous["results"] if not row["correct"]}
    with temporary_database(settings) as isolated:
        report = asyncio.run(evaluate(isolated, DATASET.read_bytes(), filter_ids))
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"{report['correct']}/{report['total']}")


if __name__ == "__main__":
    main()
