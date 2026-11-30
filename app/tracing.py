"""Связанные этапы операции без содержимого сообщений."""

from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime
from uuid import uuid4

_active = ContextVar("lab3_trace", default=None)
_parent = ContextVar("lab3_parent_span", default=None)


class Trace:
    def __init__(self):
        self.trace_id = uuid4()
        self.request_id = uuid4()
        self.spans = []

    @contextmanager
    def activate(self):
        token = _active.set(self)
        try:
            yield self
        finally:
            _active.reset(token)


@contextmanager
def span(component, operation, *, tool_name=None, model_name=None):
    active = _active.get()
    record = {
        "span_id": uuid4(),
        "parent_span_id": _parent.get(),
        "started_at": datetime.now(UTC),
        "finished_at": None,
        "component": component,
        "operation": operation,
        "status": "success",
        "tool_name": tool_name,
        "model_name": model_name,
        "input_tokens": None,
        "output_tokens": None,
        "error_code": None,
    }
    if active is not None:
        active.spans.append(record)
    token = _parent.set(record["span_id"])
    try:
        yield record
    except BaseException:
        record.update(status="failed", error_code="operation_failed")
        raise
    finally:
        record["finished_at"] = datetime.now(UTC)
        _parent.reset(token)


def usage(record, data):
    counts = data.get("usage")
    if isinstance(counts, dict):
        for target, source in (
            ("input_tokens", "prompt_tokens"),
            ("output_tokens", "completion_tokens"),
        ):
            value = counts.get(source)
            if type(value) is int and 0 <= value < 2**31:
                record[target] = value
