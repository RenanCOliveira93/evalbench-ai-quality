"""OpenTelemetry instrumentation.

Vocabulary:

* **trace** -- one case executed by one application version (``trace_id`` links everything).
* **span** -- one step inside it: ``retrieval``, ``rerank``, ``llm``, ``tool``, ``parser``,
  ``judge``. Spans nest: ``case`` is the root, an ``llm`` span may sit under ``agent.step``.

Attribute names follow the OpenTelemetry GenAI semantic conventions where they exist
(``gen_ai.request.model``, ``gen_ai.usage.input_tokens``...) and use the ``evalbench.``
namespace for the rest (case id, release id, cost).

Two consumers read the same spans:

1. an OTLP exporter (when ``EVALBENCH_OTLP_ENDPOINT`` is set) ships them to the collector ->
   Jaeger, for humans exploring a trace;
2. :class:`CaseSpanCollector` keeps a structured copy per trace so the runner can store
   per-span cost, tokens and latency next to the case result (and aggregate them).
"""

from __future__ import annotations

import threading
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace
from opentelemetry.context import Context
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter
from opentelemetry.trace import Status, StatusCode
from pydantic import BaseModel, Field

# Attribute keys -----------------------------------------------------------------------------
CASE_ID = "evalbench.case_id"
RUN_KEY = "evalbench.run_key"
RELEASE_ID = "evalbench.release_id"
APPLICATION = "evalbench.application"
PROMPT_VERSION = "evalbench.prompt_version"
SPAN_KIND = "evalbench.span_kind"
COST_USD = "evalbench.cost_usd"
LIST_COST_USD = "evalbench.list_cost_usd"
LATENCY_MS = "evalbench.latency_ms"
STATUS = "evalbench.status"
ERROR_TYPE = "error.type"
CACHE_HIT = "evalbench.cache_hit"
ATTEMPTS = "evalbench.attempts"
MODEL = "gen_ai.request.model"
PROVIDER = "gen_ai.provider.name"
OPERATION = "gen_ai.operation.name"
INPUT_TOKENS = "gen_ai.usage.input_tokens"
OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
USER_FEEDBACK = "evalbench.user_feedback"
COMPONENT = "evalbench.component"  # "application" or "judge": keeps evaluation cost apart


class SpanRecord(BaseModel):
    """The storable view of a finished span."""

    trace_id: str
    span_id: str
    parent_span_id: str | None = None
    name: str
    kind: str
    latency_ms: float
    status: str
    error_type: str | None = None
    model: str | None = None
    provider: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    cached: bool = False
    attributes: dict[str, Any] = Field(default_factory=dict)


def _to_record(span: ReadableSpan) -> SpanRecord:
    attrs = dict(span.attributes or {})
    ctx = span.get_span_context()
    start, end = span.start_time or 0, span.end_time or 0
    cost = attrs.get(COST_USD)
    return SpanRecord(
        trace_id=format(ctx.trace_id, "032x") if ctx else "",
        span_id=format(ctx.span_id, "016x") if ctx else "",
        parent_span_id=format(span.parent.span_id, "016x") if span.parent else None,
        name=span.name,
        kind=str(attrs.get(SPAN_KIND, "internal")),
        latency_ms=round((end - start) / 1e6, 3),
        status="error" if span.status.status_code == StatusCode.ERROR else "ok",
        error_type=str(attrs[ERROR_TYPE]) if ERROR_TYPE in attrs else None,
        model=str(attrs[MODEL]) if MODEL in attrs else None,
        provider=str(attrs[PROVIDER]) if PROVIDER in attrs else None,
        input_tokens=int(attrs.get(INPUT_TOKENS, 0) or 0),  # type: ignore[arg-type]
        output_tokens=int(attrs.get(OUTPUT_TOKENS, 0) or 0),  # type: ignore[arg-type]
        cost_usd=float(cost) if isinstance(cost, int | float) else None,
        cached=bool(attrs.get(CACHE_HIT, False)),
        attributes={k: v if isinstance(v, str | int | float | bool) else list(v) for k, v in attrs.items()},  # type: ignore[arg-type]
    )


class CaseSpanCollector(SpanProcessor):
    """Buffers finished spans per trace until the runner claims them."""

    def __init__(self, max_traces: int = 10_000) -> None:
        self._spans: dict[str, list[SpanRecord]] = defaultdict(list)
        self._lock = threading.Lock()
        self._max_traces = max_traces

    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        return None

    def on_end(self, span: ReadableSpan) -> None:
        record = _to_record(span)
        with self._lock:
            if len(self._spans) >= self._max_traces and record.trace_id not in self._spans:
                self._spans.pop(next(iter(self._spans)))
            self._spans[record.trace_id].append(record)

    def pop(self, trace_id: str) -> list[SpanRecord]:
        with self._lock:
            return self._spans.pop(trace_id, [])

    def shutdown(self) -> None:
        with self._lock:
            self._spans.clear()

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return True


class Tracing:
    def __init__(
        self,
        *,
        service_name: str = "evalbench",
        otlp_endpoint: str | None = None,
        extra_exporter: SpanExporter | None = None,
    ) -> None:
        self.provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
        self.collector = CaseSpanCollector()
        self.provider.add_span_processor(self.collector)
        if otlp_endpoint:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (  # noqa: PLC0415
                OTLPSpanExporter,
            )

            endpoint = otlp_endpoint.rstrip("/")
            if not endpoint.endswith("/v1/traces"):
                endpoint += "/v1/traces"
            self.provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
        if extra_exporter is not None:
            from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: PLC0415

            self.provider.add_span_processor(SimpleSpanProcessor(extra_exporter))
        self.tracer = self.provider.get_tracer("evalbench")

    def shutdown(self) -> None:
        self.provider.force_flush()
        self.provider.shutdown()


_lock = threading.Lock()
_tracing: Tracing | None = None


def configure_tracing(**kwargs: Any) -> Tracing:
    global _tracing  # noqa: PLW0603 - process-wide singleton, like the OTel global provider
    with _lock:
        if _tracing is not None:
            _tracing.shutdown()
        _tracing = Tracing(**kwargs)
        return _tracing


def get_tracing() -> Tracing:
    global _tracing  # noqa: PLW0603
    with _lock:
        if _tracing is None:
            _tracing = Tracing()
        return _tracing


def _clean(attributes: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in attributes.items():
        if value is None:
            continue
        if isinstance(value, str | bool | int | float):
            out[key] = value
        elif isinstance(value, list | tuple):
            out[key] = [str(v) for v in value]
        else:
            out[key] = str(value)
    return out


@contextmanager
def span(name: str, kind: str, **attributes: Any) -> Iterator[trace.Span]:
    """Start a child span; on exception mark it as error with ``error.type`` and re-raise."""
    tracer = get_tracing().tracer
    with tracer.start_as_current_span(name, record_exception=False, set_status_on_exception=False) as s:
        s.set_attributes(_clean({SPAN_KIND: kind, **attributes}))
        try:
            yield s
        except BaseException as exc:
            s.set_attribute(ERROR_TYPE, getattr(exc, "error_type", type(exc).__name__))
            s.set_attribute(STATUS, "error")
            s.set_status(Status(StatusCode.ERROR, str(exc)[:200]))
            raise
        else:
            s.set_attribute(STATUS, "ok")


def set_attributes(s: trace.Span, **attributes: Any) -> None:
    s.set_attributes(_clean(attributes))


def current_trace_id() -> str | None:
    ctx = trace.get_current_span().get_span_context()
    return format(ctx.trace_id, "032x") if ctx and ctx.is_valid else None
