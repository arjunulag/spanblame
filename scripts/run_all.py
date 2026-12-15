"""Runs the whole thing: generate traces, score every localizer, write results."""

from __future__ import annotations

import json
import pathlib
import sys
from collections import Counter

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from spanblame.collect import generate
from spanblame.evaluate import (
    TIMING_ONLY,
    error_span_stats,
    evaluate_heuristics,
    evaluate_learned,
)
from spanblame.features import FEATURE_NAMES, annotate, baseline_durations

ROOT = pathlib.Path(__file__).resolve().parents[1]
N_FAILED = 2500
N_HEALTHY = 600
SEED = 7


def main() -> None:
    print(f"generating {N_FAILED} failed and {N_HEALTHY} healthy traces")
    traces = generate(N_FAILED, N_HEALTHY, seed=SEED)
    for trace in traces:
        annotate(trace)

    failed = [t for t in traces if t["failed"]]
    healthy = [t for t in traces if not t["failed"]]
    baselines = baseline_durations(healthy)

    print("scoring heuristics")
    heuristics = evaluate_heuristics(failed, baselines)
    print("fitting cross-validated ranker")
    learned = evaluate_learned(failed, baselines)
    learned_timing = evaluate_learned(failed, baselines, keep=TIMING_ONLY)
    no_pred = [f for f in FEATURE_NAMES if f != "is_predecessor_of_thrower"]
    learned_no_pred = evaluate_learned(failed, baselines, keep=no_pred)

    stats = error_span_stats(failed)
    n = len(stats)
    span_counts = [s["n_spans"] for s in stats]
    err_counts = [s["n_error_spans"] for s in stats]

    by_fault_truth = Counter(t["fault_type"] for t in failed)
    culprit_names = Counter(t["culprit_name"] for t in failed)

    results = {
        "config": {"n_failed": len(failed), "n_healthy": len(healthy),
                   "seed": SEED, "sla_ms": 2600.0},
        "corpus": {
            "n_spans_total": sum(span_counts) + sum(
                len(t["spans"]) for t in healthy),
            "mean_spans_per_failed_trace": sum(span_counts) / n,
            "mean_error_spans_per_failed_trace": sum(err_counts) / n,
            "pct_traces_with_no_error_span": 100.0 * sum(
                1 for s in stats if not s["any_error"]) / n,
            "pct_culprit_span_has_error_status": 100.0 * sum(
                1 for s in stats if s["culprit_has_error"]) / n,
            "fault_mix": dict(by_fault_truth),
            "culprit_name_mix": dict(culprit_names.most_common()),
            "median_root_duration_ms": sorted(
                t["root_duration_ms"] for t in healthy)[len(healthy) // 2],
        },
        "heuristics": heuristics,
        "learned": learned,
        "learned_timing_only": learned_timing,
        "learned_no_predecessor_feature": learned_no_pred,
        "per_fault_culprit_has_error": {},
    }

    for fault in sorted(by_fault_truth):
        rows = [s for s in stats if s["fault_type"] == fault]
        results["per_fault_culprit_has_error"][fault] = {
            "n": len(rows),
            "pct_culprit_has_error": 100.0 * sum(
                1 for r in rows if r["culprit_has_error"]) / len(rows),
            "pct_no_error_span_anywhere": 100.0 * sum(
                1 for r in rows if not r["any_error"]) / len(rows),
        }

    out = ROOT / "results" / "results.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"wrote {out}")

    best = max(heuristics.items(), key=lambda kv: kv[1]["top1"])
    print(f"best heuristic: {best[0]} top-1 {best[1]['top1']:.3f}")
    print(f"learned ranker: top-1 {learned['top1']:.3f} "
          f"CI {learned['top1_ci'][0]:.3f}-{learned['top1_ci'][1]:.3f}")


if __name__ == "__main__":
    main()
