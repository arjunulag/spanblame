"""Turns exported OpenTelemetry spans into plain trace records."""

from __future__ import annotations

import random

from opentelemetry.trace import StatusCode

from .pipeline import FAULT_TYPES, emit, make_tracer, plan_trace

SEVERITY_RANK = {"INFO": 1, "WARN": 2, "ERROR": 3}


def _span_to_dict(span) -> dict:
    events = [
        {"severity": e.attributes.get("severity", "INFO"),
         "body": e.attributes.get("body", "")}
        for e in span.events
    ]
    return {
        "span_id": format(span.context.span_id, "016x"),
        "parent_id": (format(span.parent.span_id, "016x")
                      if span.parent is not None else None),
        "name": span.name,
        "service": span.attributes.get("service.name", ""),
        "attempt": int(span.attributes.get("sb.attempt", 0)),
        "plan_id": str(span.attributes.get("sb.plan_id", "")),
        "start_ns": span.start_time,
        "end_ns": span.end_time,
        "duration_ms": (span.end_time - span.start_time) / 1e6,
        "error": span.status.status_code is StatusCode.ERROR,
        "status_message": span.status.description or "",
        "events": events,
        "max_severity": max([SEVERITY_RANK[e["severity"]] for e in events],
                            default=0),
    }


def generate(n_failed: int, n_healthy: int, seed: int = 7) -> list[dict]:
    """Generate traces. Healthy ones carry no fault and are used as the
    baseline for 'is this span unusually slow'."""
    rng = random.Random(seed)
    tracer, exporter = make_tracer()
    records = []
    base_ns = 1_765_000_000_000_000_000

    jobs = ([(i, FAULT_TYPES[i % len(FAULT_TYPES)]) for i in range(n_failed)]
            + [(n_failed + i, None) for i in range(n_healthy)])

    for idx, fault_type in jobs:
        exporter.clear()
        root, meta = plan_trace(rng, fault_type)
        emit(root, base_ns + idx * 10_000_000_000, tracer)
        spans = [_span_to_dict(s) for s in exporter.get_finished_spans()]
        culprit_plan_ids = {str(c) for c in meta["culprit_ids"]}
        for span in spans:
            span["is_culprit"] = span["plan_id"] in culprit_plan_ids
        records.append({
            "trace_id": f"t{idx:05d}",
            "fault_type": meta["fault_type"],
            "culprit_name": meta["culprit_name"],
            "victim_name": meta.get("victim_name"),
            "failed": meta["failed"],
            "root_duration_ms": meta["root_duration_ms"],
            "spans": spans,
        })
    return records
