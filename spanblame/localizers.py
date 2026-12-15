"""Ways of ranking which span is to blame for a failed request.

Each localizer scores every candidate span. Higher means more blame. The
ranking is what gets scored, so only the order matters.
"""

from __future__ import annotations

import math

from .features import candidates

TINY = 1e-9


def _ratio(span, baselines, key="duration_ms", idx=0):
    base = baselines.get(span["name"], (span["duration_ms"],
                                        max(span["self_time_ms"], 0.01)))[idx]
    return math.log(max(span[key], 0.01) / max(base, 0.01))


def deepest_error(trace, baselines):
    return {s["span_id"]: (
        (100.0 if s["error"] else 0.0) + s["depth"] + TINY * s["rel_start"])
        for s in candidates(trace)}


def innermost_error(trace, baselines):
    """The error span that has no erroring child: the frame that raised."""
    return {s["span_id"]: (
        (100.0 if s["error"] else 0.0)
        + (50.0 if s["no_error_descendant"] else 0.0)
        + s["depth"])
        for s in candidates(trace)}


def first_error(trace, baselines):
    return {s["span_id"]: ((100.0 if s["error"] else 0.0) - s["rel_start"])
            for s in candidates(trace)}


def last_error(trace, baselines):
    return {s["span_id"]: ((100.0 if s["error"] else 0.0) + s["rel_start"])
            for s in candidates(trace)}


def slowest_self(trace, baselines):
    return {s["span_id"]: max(s["self_time_ms"], 0.0)
            for s in candidates(trace)}


def slowest_vs_baseline(trace, baselines):
    return {s["span_id"]: _ratio(s, baselines, "self_time_ms", 1)
            for s in candidates(trace)}


def error_then_slow(trace, baselines):
    """What an on-call engineer does: look at the innermost error span; if
    nothing errored, look at whatever is slowest for its kind."""
    out = {}
    for s in candidates(trace):
        score = 0.0
        if s["error"]:
            score += 100.0 + (50.0 if s["no_error_descendant"] else 0.0)
        score += _ratio(s, baselines, "self_time_ms", 1)
        out[s["span_id"]] = score
    return out


def predecessor_of_error(trace, baselines):
    """Blame whatever ran immediately before the span that threw.

    A span that throws on bad input is the victim, not the cause. The cause is
    usually the call just before it: the previous sibling, or, if it is the
    first child, its parent.
    """
    spans = trace["spans"]
    by_id = {s["span_id"]: s for s in spans}
    errs = [s for s in spans if s["error"] and s["no_error_descendant"]]
    target = None
    if errs:
        thrower = sorted(errs, key=lambda s: (-s["depth"], s["start_ns"]))[0]
        siblings = sorted(
            (s for s in spans if s["parent_id"] == thrower["parent_id"]),
            key=lambda s: s["start_ns"])
        i = [s["span_id"] for s in siblings].index(thrower["span_id"])
        if i > 0:
            target = siblings[i - 1]
        elif thrower["parent_id"] in by_id:
            target = by_id[thrower["parent_id"]]
    out = {}
    for s in candidates(trace):
        score = _ratio(s, baselines, "self_time_ms", 1)
        if target is not None and s["span_id"] == target["span_id"]:
            score += 100.0
        out[s["span_id"]] = score
    return out


HEURISTICS = {
    "predecessor_of_error": predecessor_of_error,
    "innermost_error": innermost_error,
    "deepest_error": deepest_error,
    "first_error": first_error,
    "last_error": last_error,
    "slowest_self_time": slowest_self,
    "slowest_vs_baseline": slowest_vs_baseline,
    "error_then_slow": error_then_slow,
}


def rank(scores: dict) -> list[str]:
    """Span ids, most blamed first. Ties broken by span id so runs repeat."""
    return [sid for sid, _ in sorted(scores.items(),
                                     key=lambda kv: (-kv[1], kv[0]))]
