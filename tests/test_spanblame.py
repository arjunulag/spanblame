import random
import sys
import pathlib

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from spanblame.collect import generate
from spanblame.evaluate import _score_ranking, evaluate_heuristics
from spanblame.features import (
    FEATURE_NAMES,
    annotate,
    baseline_durations,
    candidates,
    feature_vector,
)
from spanblame.localizers import HEURISTICS, rank
from spanblame.pipeline import FAULT_TYPES, SPAN_TIMING, plan_trace


@pytest.fixture(scope="module")
def corpus():
    traces = generate(n_failed=120, n_healthy=60, seed=5)
    for trace in traces:
        annotate(trace)
    return traces


def test_every_failed_trace_has_exactly_one_culprit_name(corpus):
    for trace in corpus:
        if trace["failed"]:
            assert trace["culprit_name"] in SPAN_TIMING
            names = {s["name"] for s in trace["spans"] if s["is_culprit"]}
            assert names == {trace["culprit_name"]}


def test_healthy_traces_have_no_culprit_and_no_errors(corpus):
    healthy = [t for t in corpus if not t["failed"]]
    assert healthy
    for trace in healthy:
        assert not any(s["is_culprit"] for s in trace["spans"])
        assert not any(s["error"] for s in trace["spans"])


def test_spans_form_one_tree(corpus):
    for trace in corpus:
        ids = {s["span_id"] for s in trace["spans"]}
        roots = [s for s in trace["spans"] if s["parent_id"] is None]
        assert len(roots) == 1
        for span in trace["spans"]:
            if span["parent_id"] is not None:
                assert span["parent_id"] in ids


def test_child_spans_sit_inside_their_parent(corpus):
    for trace in corpus:
        by_id = {s["span_id"]: s for s in trace["spans"]}
        for span in trace["spans"]:
            if span["parent_id"]:
                parent = by_id[span["parent_id"]]
                assert span["start_ns"] >= parent["start_ns"]
                assert span["end_ns"] <= parent["end_ns"] + 1


def test_self_time_is_not_negative(corpus):
    for trace in corpus:
        for span in trace["spans"]:
            assert span["self_time_ms"] >= -0.01


def test_exceptions_propagate_to_the_root(corpus):
    for trace in corpus:
        if trace["fault_type"] == "exception":
            root = next(s for s in trace["spans"] if s["parent_id"] is None)
            assert root["error"]
            culprits = [s for s in trace["spans"] if s["is_culprit"]]
            assert all(s["error"] for s in culprits)


def test_bad_data_blames_a_span_that_did_not_error(corpus):
    checked = 0
    for trace in corpus:
        if trace["fault_type"] == "bad_data":
            checked += 1
            culprits = [s for s in trace["spans"] if s["is_culprit"]]
            assert culprits
            assert not any(s["error"] for s in culprits)
            assert any(s["error"] for s in trace["spans"])
    assert checked > 0


def test_retry_storm_leaves_several_attempts(corpus):
    checked = 0
    for trace in corpus:
        if trace["fault_type"] == "retry_storm":
            checked += 1
            culprits = [s for s in trace["spans"] if s["is_culprit"]]
            assert len(culprits) >= 4
    assert checked > 0


def test_warnings_are_not_a_giveaway(corpus):
    """A WARN log has to appear on innocent spans too, or the ranker would
    just be reading the fault injector's handwriting."""
    innocent_warns = 0
    for trace in corpus:
        for span in trace["spans"]:
            if span["max_severity"] >= 2 and not span["is_culprit"]:
                innocent_warns += 1
    assert innocent_warns > 50


def test_feature_vector_matches_the_name_list(corpus):
    healthy = [t for t in corpus if not t["failed"]]
    baselines = baseline_durations(healthy)
    trace = next(t for t in corpus if t["failed"])
    vector = feature_vector(trace["spans"][1], trace, baselines)
    assert len(vector) == len(FEATURE_NAMES)
    assert all(isinstance(v, float) for v in vector)


def test_root_span_is_never_a_candidate(corpus):
    for trace in corpus:
        assert all(s["parent_id"] is not None for s in candidates(trace))


def test_localizers_are_deterministic(corpus):
    healthy = [t for t in corpus if not t["failed"]]
    baselines = baseline_durations(healthy)
    trace = next(t for t in corpus if t["failed"])
    for fn in HEURISTICS.values():
        assert rank(fn(trace, baselines)) == rank(fn(trace, baselines))


def test_localizers_rank_every_candidate_once(corpus):
    healthy = [t for t in corpus if not t["failed"]]
    baselines = baseline_durations(healthy)
    for trace in corpus:
        if not trace["failed"]:
            continue
        expected = {s["span_id"] for s in candidates(trace)}
        for fn in HEURISTICS.values():
            order = rank(fn(trace, baselines))
            assert set(order) == expected
            assert len(order) == len(expected)


def test_score_ranking_counts_position_correctly():
    assert _score_ranking(["a", "b", "c"], {"a"}) == (1, 1, 1.0)
    assert _score_ranking(["a", "b", "c"], {"b"}) == (0, 1, 0.5)
    assert _score_ranking(["a", "b", "c", "d"], {"d"}) == (0, 0, 0.25)
    assert _score_ranking(["a", "b"], {"z"}) == (0, 0, 0.0)


def test_innermost_error_solves_exceptions(corpus):
    """Sanity check on the ground truth itself: if a span raises and nothing
    else does, the rule that blames it has to be right."""
    healthy = [t for t in corpus if not t["failed"]]
    baselines = baseline_durations(healthy)
    exc = [t for t in corpus if t["fault_type"] == "exception"]
    results = evaluate_heuristics(exc, baselines)
    assert results["innermost_error"]["top1"] == 1.0


def test_generation_is_reproducible():
    a = generate(n_failed=10, n_healthy=5, seed=42)
    b = generate(n_failed=10, n_healthy=5, seed=42)
    assert [t["culprit_name"] for t in a] == [t["culprit_name"] for t in b]
    assert [round(t["root_duration_ms"], 6) for t in a] == [
        round(t["root_duration_ms"], 6) for t in b]


@pytest.mark.parametrize("fault_type", FAULT_TYPES)
def test_each_fault_type_plans(fault_type):
    rng = random.Random(1)
    for _ in range(25):
        root, meta = plan_trace(rng, fault_type)
        assert meta["culprit_ids"]
        assert meta["root_duration_ms"] > 0
