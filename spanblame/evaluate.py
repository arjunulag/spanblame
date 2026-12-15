"""Scores each localizer against the injected ground truth."""

from __future__ import annotations

import random
from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURE_NAMES, candidates, feature_vector
from .localizers import HEURISTICS, rank

TIMING_ONLY = ["depth", "n_children", "is_leaf", "self_share",
               "log_dur_ratio", "log_self_ratio", "attempt_count",
               "rel_start"]


def _truth(trace) -> set:
    return {s["span_id"] for s in trace["spans"] if s["is_culprit"]}


def _score_ranking(order, truth):
    """Top-1 hit, top-3 hit and reciprocal rank for one trace."""
    for i, sid in enumerate(order):
        if sid in truth:
            return (1 if i == 0 else 0, 1 if i < 3 else 0, 1.0 / (i + 1))
    return (0, 0, 0.0)


def _summarise(per_trace, faults):
    """per_trace: list of (top1, top3, rr). Returns overall and per fault."""
    out = {
        "n": len(per_trace),
        "top1": float(np.mean([p[0] for p in per_trace])),
        "top3": float(np.mean([p[1] for p in per_trace])),
        "mrr": float(np.mean([p[2] for p in per_trace])),
        "by_fault": {},
    }
    groups = defaultdict(list)
    for fault, p in zip(faults, per_trace):
        groups[fault].append(p)
    for fault, rows in sorted(groups.items()):
        out["by_fault"][fault] = {
            "n": len(rows),
            "top1": float(np.mean([r[0] for r in rows])),
            "top3": float(np.mean([r[1] for r in rows])),
            "mrr": float(np.mean([r[2] for r in rows])),
        }
    return out


def _bootstrap_ci(per_trace, n_boot=2000, seed=11):
    rng = random.Random(seed)
    values = [p[0] for p in per_trace]
    n = len(values)
    draws = []
    for _ in range(n_boot):
        draws.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    draws.sort()
    return (float(draws[int(0.025 * n_boot)]),
            float(draws[int(0.975 * n_boot) - 1]))


def evaluate_heuristics(failed, baselines):
    faults = [t["fault_type"] for t in failed]
    results = {}
    for name, fn in HEURISTICS.items():
        per_trace = []
        for trace in failed:
            order = rank(fn(trace, baselines))
            per_trace.append(_score_ranking(order, _truth(trace)))
        summary = _summarise(per_trace, faults)
        lo, hi = _bootstrap_ci(per_trace)
        summary["top1_ci"] = [lo, hi]
        results[name] = summary
    return results


def _design(failed, baselines, keep=None):
    idx = (list(range(len(FEATURE_NAMES))) if keep is None
           else [FEATURE_NAMES.index(k) for k in keep])
    rows, labels, groups, span_ids, trace_idx = [], [], [], [], []
    for i, trace in enumerate(failed):
        truth = _truth(trace)
        for span in candidates(trace):
            full = feature_vector(span, trace, baselines)
            rows.append([full[j] for j in idx])
            labels.append(1 if span["span_id"] in truth else 0)
            groups.append(i)
            span_ids.append(span["span_id"])
            trace_idx.append(i)
    return (np.array(rows), np.array(labels), np.array(groups),
            span_ids, trace_idx, idx)


def evaluate_learned(failed, baselines, keep=None, n_splits=5, seed=3):
    """Cross-validated ranker. Folds are split by trace, so no trace is in
    both train and test."""
    X, y, groups, span_ids, trace_idx, idx = _design(failed, baselines, keep)
    scores = np.zeros(len(y))
    coefs = []
    splitter = GroupKFold(n_splits=n_splits)
    for train, test in splitter.split(X, y, groups):
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced",
                               random_state=seed),
        )
        model.fit(X[train], y[train])
        scores[test] = model.predict_proba(X[test])[:, 1]
        coefs.append(model[-1].coef_[0])

    per_span = defaultdict(dict)
    for s, sid, ti in zip(scores, span_ids, trace_idx):
        per_span[ti][sid] = float(s)

    per_trace, faults = [], []
    for i, trace in enumerate(failed):
        order = rank(per_span[i])
        per_trace.append(_score_ranking(order, _truth(trace)))
        faults.append(trace["fault_type"])

    summary = _summarise(per_trace, faults)
    lo, hi = _bootstrap_ci(per_trace)
    summary["top1_ci"] = [lo, hi]
    names = [FEATURE_NAMES[j] for j in idx]
    mean_coef = np.mean(coefs, axis=0)
    summary["coefficients"] = {
        n: float(c) for n, c in sorted(zip(names, mean_coef),
                                       key=lambda kv: -abs(kv[1]))
    }
    return summary


def error_span_stats(failed):
    """How many spans carry an error status, and how often the span that
    raised is the span that caused the problem."""
    rows = []
    for trace in failed:
        errs = [s for s in trace["spans"] if s["error"]]
        innermost = [s for s in errs if s["no_error_descendant"]]
        truth = _truth(trace)
        rows.append({
            "fault_type": trace["fault_type"],
            "n_spans": len(trace["spans"]),
            "n_error_spans": len(errs),
            "any_error": len(errs) > 0,
            "innermost_is_culprit": bool(
                innermost and innermost[0]["span_id"] in truth),
            "culprit_has_error": any(s["error"] for s in trace["spans"]
                                     if s["span_id"] in truth),
        })
    return rows
