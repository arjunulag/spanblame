"""Per-span features, built only from what a trace actually carries."""

from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict

FEATURE_NAMES = [
    "is_error",
    "no_error_descendant",
    "n_error_descendants",
    "has_error_ancestor",
    "depth",
    "n_children",
    "is_leaf",
    "self_share",
    "log_dur_ratio",
    "log_self_ratio",
    "max_severity",
    "n_events",
    "attempt_count",
    "rel_start",
    "is_predecessor_of_thrower",
]


def baseline_durations(healthy_traces: list[dict]) -> dict:
    """Median duration and median self time per span name, from traces with
    no injected fault."""
    totals = defaultdict(list)
    selfs = defaultdict(list)
    for trace in healthy_traces:
        for span in annotate(trace):
            totals[span["name"]].append(span["duration_ms"])
            selfs[span["name"]].append(max(span["self_time_ms"], 0.01))
    return {
        name: (statistics.median(totals[name]), statistics.median(selfs[name]))
        for name in totals
    }


def annotate(trace: dict) -> list[dict]:
    """Add tree-derived fields to each span of a trace. Idempotent."""
    spans = trace["spans"]
    by_id = {s["span_id"]: s for s in spans}
    children = defaultdict(list)
    for span in spans:
        if span["parent_id"]:
            children[span["parent_id"]].append(span["span_id"])

    root = next(s for s in spans if s["parent_id"] is None)

    def depth_of(span):
        d, cur = 0, span
        while cur["parent_id"]:
            cur = by_id[cur["parent_id"]]
            d += 1
        return d

    name_counts = Counter(s["name"] for s in spans)

    for span in spans:
        kids = [by_id[c] for c in children[span["span_id"]]]
        span["depth"] = depth_of(span)
        span["n_children"] = len(kids)
        span["is_leaf"] = 1 if not kids else 0
        span["self_time_ms"] = span["duration_ms"] - sum(
            k["duration_ms"] for k in kids)
        span["attempt_count"] = name_counts[span["name"]]
        span["is_root"] = 1 if span["parent_id"] is None else 0
        span["rel_start"] = ((span["start_ns"] - root["start_ns"]) / 1e6
                             / max(root["duration_ms"], 0.01))

    # error descendants / ancestors need a second pass
    for span in spans:
        stack = list(children[span["span_id"]])
        count = 0
        while stack:
            cur = by_id[stack.pop()]
            if cur["error"]:
                count += 1
            stack.extend(children[cur["span_id"]])
        span["n_error_descendants"] = count
        span["no_error_descendant"] = 1 if (span["error"] and count == 0) else 0

    for span in spans:
        cur, has = span, 0
        while cur["parent_id"]:
            cur = by_id[cur["parent_id"]]
            if cur["error"]:
                has = 1
                break
        span["has_error_ancestor"] = has

    # The call that ran immediately before the span that threw. On a bad-input
    # failure this is usually where the bad input came from.
    throwers = [s for s in spans if s["error"] and s["no_error_descendant"]]
    pred_id = None
    if throwers:
        thrower = sorted(throwers, key=lambda s: (-s["depth"], s["start_ns"]))[0]
        sibs = sorted((s for s in spans if s["parent_id"] == thrower["parent_id"]),
                      key=lambda s: s["start_ns"])
        i = [s["span_id"] for s in sibs].index(thrower["span_id"])
        pred_id = sibs[i - 1]["span_id"] if i > 0 else thrower["parent_id"]
    for span in spans:
        span["is_predecessor_of_thrower"] = 1 if span["span_id"] == pred_id else 0

    return spans


def feature_vector(span: dict, trace: dict, baselines: dict) -> list[float]:
    root_duration = max(trace["root_duration_ms"], 0.01)
    base_total, base_self = baselines.get(
        span["name"], (span["duration_ms"], max(span["self_time_ms"], 0.01)))
    return [
        1.0 if span["error"] else 0.0,
        float(span["no_error_descendant"]),
        float(span["n_error_descendants"]),
        float(span["has_error_ancestor"]),
        float(span["depth"]),
        float(span["n_children"]),
        float(span["is_leaf"]),
        max(span["self_time_ms"], 0.0) / root_duration,
        math.log(max(span["duration_ms"], 0.01) / max(base_total, 0.01)),
        math.log(max(span["self_time_ms"], 0.01) / max(base_self, 0.01)),
        float(span["max_severity"]),
        float(len(span["events"])),
        float(span["attempt_count"]),
        float(span["rel_start"]),
        float(span["is_predecessor_of_thrower"]),
    ]


def candidates(trace: dict) -> list[dict]:
    """Spans that could be blamed. The root span is the request handler
    itself, so it is never the answer and is left out for every method."""
    return [s for s in trace["spans"] if not s["is_root"]]
