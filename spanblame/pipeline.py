"""Builds OpenTelemetry traces for a simulated retrieval-agent request.

The shape of the request is fixed. What varies is the timing, and which span
(if any) is given a fault. Every trace is emitted through the real
OpenTelemetry Python SDK, so the output is ordinary OTLP-shaped span data.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)
from opentelemetry.trace import Status, StatusCode

MS = 1_000_000  # nanoseconds in a millisecond

# name -> (service, mean ms, lognormal sigma)
SPAN_TIMING = {
    "handle_request": ("api", 4.0, 0.25),
    "parse_input": ("api", 3.0, 0.30),
    "plan.llm": ("agent", 420.0, 0.35),
    "retrieve": ("retrieval", 6.0, 0.30),
    "embed_query": ("retrieval", 38.0, 0.30),
    "vector_search": ("retrieval", 65.0, 0.45),
    "rerank": ("retrieval", 90.0, 0.35),
    "tools": ("agent", 5.0, 0.30),
    "http_fetch": ("tools", 140.0, 0.55),
    "json_parse": ("tools", 7.0, 0.40),
    "db_query": ("tools", 55.0, 0.50),
    "generate.llm": ("agent", 980.0, 0.30),
    "validate_output": ("api", 9.0, 0.30),
}

# parent -> ordered children
TOPOLOGY = {
    "handle_request": ["parse_input", "plan.llm", "retrieve", "tools",
                       "generate.llm", "validate_output"],
    "retrieve": ["embed_query", "vector_search", "rerank"],
    "tools": ["http_fetch", "json_parse", "db_query"],
}

ROOT = "handle_request"

# For a bad-data fault: the span that consumes the culprit's output and is the
# one that actually throws. The culprit itself looks fine.
CONSUMER = {
    "parse_input": "plan.llm",
    "plan.llm": "http_fetch",
    "embed_query": "vector_search",
    "vector_search": "rerank",
    "rerank": "generate.llm",
    "http_fetch": "json_parse",
    "json_parse": "db_query",
    "db_query": "generate.llm",
}

FAULT_TYPES = ["exception", "bad_data", "latency", "retry_storm",
               "silent_degradation"]

# Spans eligible to be the culprit, per fault type.
ELIGIBLE = {
    "exception": ["parse_input", "embed_query", "vector_search", "rerank",
                  "http_fetch", "json_parse", "db_query", "plan.llm",
                  "generate.llm"],
    "bad_data": list(CONSUMER.keys()),
    "latency": ["plan.llm", "embed_query", "vector_search", "rerank",
                "http_fetch", "db_query", "generate.llm"],
    "retry_storm": ["http_fetch", "db_query", "vector_search", "plan.llm"],
    "silent_degradation": ["vector_search", "rerank", "db_query",
                           "http_fetch"],
}

# Request-level budget. A root slower than this is reported as a timeout.
SLA_MS = 2600.0

ERROR_MESSAGE = {
    "parse_input": "ValidationError: field 'query' was null",
    "plan.llm": "RateLimitError: 429 from model provider",
    "embed_query": "ConnectionResetError: embedding endpoint closed socket",
    "vector_search": "GrpcError: index shard 3 unavailable",
    "rerank": "RuntimeError: cross-encoder returned NaN scores",
    "http_fetch": "HTTPError: 503 from upstream docs service",
    "json_parse": "JSONDecodeError: unexpected token at line 1",
    "db_query": "OperationalError: deadlock detected",
    "generate.llm": "ContextLengthExceeded: 131072 tokens requested",
}

BAD_DATA_MESSAGE = {
    "plan.llm": "KeyError: plan step 'tool' missing",
    "http_fetch": "InvalidURL: tool argument was not a url",
    "vector_search": "DimensionMismatch: query vector had 0 dims",
    "rerank": "IndexError: candidate list was empty",
    "generate.llm": "TemplateError: context block rendered empty",
    "json_parse": "JSONDecodeError: body was html, not json",
    "db_query": "ProgrammingError: parameter list was empty",
}


@dataclass
class SpanPlan:
    """One span, before it is handed to the OpenTelemetry SDK."""

    name: str
    parent: "SpanPlan | None"
    start_ms: float = 0.0
    duration_ms: float = 0.0
    error: bool = False
    error_message: str = ""
    events: list = field(default_factory=list)  # (severity, message)
    attempt: int = 0
    is_culprit: bool = False
    children: list = field(default_factory=list)


def _draw(rng: random.Random, name: str) -> float:
    _, mean, sigma = SPAN_TIMING[name]
    return mean * rng.lognormvariate(0.0, sigma) / 1.0


ROUTINE_INFO = {
    "parse_input": ["parsed {n} fields"],
    "plan.llm": ["plan has {n} steps", "model=gpt-4o-mini tokens={n}"],
    "retrieve": ["retrieval budget {n}ms"],
    "embed_query": ["embedded 1 query, dim=1536"],
    "vector_search": ["{n} rows returned", "probed {n} shards"],
    "rerank": ["{n} candidates scored"],
    "tools": ["{n} tool calls queued"],
    "http_fetch": ["GET /docs {n}", "{n} bytes received"],
    "json_parse": ["parsed {n} keys"],
    "db_query": ["{n} rows returned"],
    "generate.llm": ["{n} output tokens", "stop_reason=stop"],
    "validate_output": ["answer confidence 0.{n}"],
    "handle_request": ["request id r-{n}"],
}

# Warnings that happen in normal operation, so a WARN on its own is not proof.
ROUTINE_WARN = [
    "connection pool at 80% capacity",
    "cache miss, falling back to origin",
    "retrying once after transient 500",
    "config key 'top_k' missing, using default",
    "response close to token limit",
]


def _add_routine_logs(rng: random.Random, node: SpanPlan) -> None:
    """Ordinary log lines. Real spans are not silent, and a warning is not
    rare enough to point at a culprit by itself."""
    templates = ROUTINE_INFO.get(node.name, ["ok"])
    for _ in range(rng.randint(0, 2)):
        body = rng.choice(templates).format(n=rng.randint(1, 900))
        node.events.append(("INFO", body))
    if rng.random() < 0.11:
        node.events.append(("WARN", rng.choice(ROUTINE_WARN)))


def _build_tree(rng: random.Random, retries: dict) -> SpanPlan:
    """Lay out the fixed topology with sampled durations.

    `retries` maps a span name to how many attempts it makes. Children run one
    after another with a small gap, the way a single-threaded handler would.
    """

    def build(name: str, parent: SpanPlan | None, start: float) -> SpanPlan:
        node = SpanPlan(name=name, parent=parent, start_ms=start)
        own = _draw(rng, name)
        cursor = start + own * 0.4
        for child_name in TOPOLOGY.get(name, []):
            for attempt in range(retries.get(child_name, 1)):
                child = build(child_name, node, cursor)
                child.attempt = attempt
                node.children.append(child)
                cursor = child.start_ms + child.duration_ms + rng.uniform(0.2, 1.2)
        if node.children:
            end = max(c.start_ms + c.duration_ms for c in node.children)
            node.duration_ms = (end - start) + own * 0.6
        else:
            node.duration_ms = own
        _add_routine_logs(rng, node)
        return node

    return build(ROOT, None, 0.0)


def _walk(node: SpanPlan):
    yield node
    for child in node.children:
        yield from _walk(child)


def _find(root: SpanPlan, name: str, attempt: int | None = None):
    return [n for n in _walk(root)
            if n.name == name and (attempt is None or n.attempt == attempt)]


def _mark_error(node: SpanPlan, message: str) -> None:
    """Set an error on a span and propagate it up, the way an uncaught
    exception shows up on every ancestor of the frame that raised it."""
    node.error = True
    node.error_message = message
    node.events.append(("ERROR", message))
    parent = node.parent
    while parent is not None:
        parent.error = True
        if not parent.error_message:
            parent.error_message = f"propagated: {message}"
        parent = parent.parent


def _drop_after(node: SpanPlan) -> None:
    """Remove the siblings that would have run after a span that raised."""
    cur = node
    while cur.parent is not None:
        siblings = cur.parent.children
        idx = siblings.index(cur)
        del siblings[idx + 1:]
        cur = cur.parent


def plan_trace(rng: random.Random, fault_type: str | None):
    """Return (root SpanPlan, metadata dict) for one request."""
    retries = {}
    culprit_name = None
    if fault_type is not None:
        culprit_name = rng.choice(ELIGIBLE[fault_type])
    if fault_type == "retry_storm":
        retries[culprit_name] = rng.randint(4, 7)

    root = _build_tree(rng, retries)
    meta = {"fault_type": fault_type or "none", "culprit_name": culprit_name,
            "failed": fault_type is not None}

    if fault_type == "exception":
        node = _find(root, culprit_name)[0]
        node.is_culprit = True
        _mark_error(node, ERROR_MESSAGE[culprit_name])
        _drop_after(node)

    elif fault_type == "bad_data":
        node = _find(root, culprit_name)[0]
        node.is_culprit = True
        node.events.append(("WARN", "returned 0 usable items"))
        victim_name = CONSUMER[culprit_name]
        victims = _find(root, victim_name)
        if not victims:  # consumer was never reached; fall back to a raise
            _mark_error(node, ERROR_MESSAGE[culprit_name])
            meta["fault_type"] = "exception"
        else:
            victim = victims[-1]
            _mark_error(victim, BAD_DATA_MESSAGE.get(
                victim_name, ERROR_MESSAGE[victim_name]))
            _drop_after(victim)
            meta["victim_name"] = victim_name

    elif fault_type == "latency":
        node = _find(root, culprit_name)[0]
        node.is_culprit = True
        extra = SLA_MS * rng.uniform(0.45, 1.6)
        node.duration_ms += extra
        node.events.append(("WARN", "call took longer than expected"))
        _reflow(root)
        root.error = True
        root.error_message = "DeadlineExceeded: request budget of 2600ms"
        root.events.append(("ERROR", root.error_message))

    elif fault_type == "retry_storm":
        attempts = _find(root, culprit_name)
        for node in attempts:
            node.is_culprit = True
        for node in attempts[:-1]:
            node.error = True
            node.error_message = ERROR_MESSAGE[culprit_name]
            node.events.append(("ERROR", node.error_message))
        attempts[-1].events.append(("WARN", "succeeded after retry"))
        _reflow(root)
        root.error = True
        root.error_message = "DeadlineExceeded: request budget of 2600ms"
        root.events.append(("ERROR", root.error_message))

    elif fault_type == "silent_degradation":
        node = _find(root, culprit_name)[0]
        node.is_culprit = True
        node.duration_ms *= rng.uniform(0.25, 0.6)  # empty result, returns fast
        node.events.append(("INFO", "0 rows returned"))
        _reflow(root)
        validate = _find(root, "validate_output")
        if validate:
            validate[-1].events.append(("WARN", "answer confidence 0.11"))
        root.error = True
        root.error_message = "AnswerQualityBelowThreshold"
        root.events.append(("ERROR", root.error_message))

    meta["root_duration_ms"] = root.duration_ms
    meta["culprit_ids"] = [id(n) for n in _walk(root) if n.is_culprit]
    return root, meta


def _reflow(root: SpanPlan) -> None:
    """Re-run the sequential layout after a duration changed, so later
    siblings and ancestors stretch the way they would in a real handler."""

    def fix(node: SpanPlan) -> None:
        if not node.children:
            return
        cursor = node.children[0].start_ms
        for child in node.children:
            shift = cursor - child.start_ms
            if shift:
                _shift(child, shift)
            fix(child)
            cursor = child.start_ms + child.duration_ms + 0.5
        end = max(c.start_ms + c.duration_ms for c in node.children)
        node.duration_ms = max(node.duration_ms, end - node.start_ms + 1.0)

    def fix_up(node: SpanPlan) -> None:
        for child in node.children:
            fix_up(child)
        if node.children:
            end = max(c.start_ms + c.duration_ms for c in node.children)
            node.duration_ms = max(node.duration_ms, end - node.start_ms + 1.0)

    fix(root)
    fix_up(root)


def _shift(node: SpanPlan, by: float) -> None:
    node.start_ms += by
    for child in node.children:
        _shift(child, by)


def emit(root: SpanPlan, trace_base_ns: int, exporter_tracer) -> None:
    """Create the real OpenTelemetry spans for a planned trace."""
    tracer = exporter_tracer

    def go(node: SpanPlan, parent_ctx):
        start_ns = trace_base_ns + int(node.start_ms * MS)
        span = tracer.start_span(
            node.name,
            context=parent_ctx,
            start_time=start_ns,
            attributes={
                "service.name": SPAN_TIMING[node.name][0],
                "sb.attempt": node.attempt,
                "sb.plan_id": str(id(node)),
            },
        )
        ctx = trace.set_span_in_context(span, parent_ctx)
        for severity, message in node.events:
            span.add_event("log", {"severity": severity, "body": message},
                           timestamp=start_ns + int(node.duration_ms * MS * 0.5))
        if node.error:
            span.set_status(Status(StatusCode.ERROR, node.error_message))
        else:
            span.set_status(Status(StatusCode.OK))
        for child in node.children:
            go(child, ctx)
        span.end(end_time=start_ns + int(node.duration_ms * MS))

    go(root, None)


def make_tracer():
    """A tracer wired to an in-memory exporter, returned with the exporter."""
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider.get_tracer("spanblame"), exporter
