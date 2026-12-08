"""Unit tests for the evaluation metric arithmetic.

These tests use synthetic scores only to verify counting and formulas. They are
not an accuracy evaluation and are not reported as one.
"""

from __future__ import annotations

import pytest

from src.recognition.evaluation import (
    ProbeScore,
    best_by_f1,
    classify_probe,
    closest_to_eer,
    evaluate_probes,
    latency_stats,
    threshold_sweep,
)


def _probe(
    true_id: int | None,
    top_id: int,
    top_score: float,
    second_id: int | None = None,
    second_score: float | None = None,
) -> ProbeScore:
    return ProbeScore(
        true_student_id=true_id,
        top_student_id=top_id,
        top_score=top_score,
        second_student_id=second_id,
        second_score=second_score,
    )


def test_far_frr_precision_recall_and_f1() -> None:
    probes = [
        _probe(1, 1, 0.9, 2, 0.5),   # TP
        _probe(1, 1, 0.2, 2, 0.1),   # FN (below threshold)
        _probe(None, 1, 0.8, 2, 0.3),  # impostor accepted -> FP
        _probe(None, 1, 0.1, 2, 0.05),  # impostor rejected -> TN
    ]
    metrics = evaluate_probes(probes, threshold=0.5, ambiguity_margin=0.05)
    assert metrics.true_positives == 1
    assert metrics.false_positives == 1
    assert metrics.true_negatives == 1
    assert metrics.false_negatives == 1
    assert metrics.accepted_impostors == 1
    assert metrics.far == pytest.approx(0.5)
    assert metrics.frr == pytest.approx(0.5)
    assert metrics.precision == pytest.approx(0.5)
    assert metrics.recall == pytest.approx(0.5)
    assert metrics.f1 == pytest.approx(0.5)
    assert metrics.accuracy == pytest.approx(0.5)


def test_ambiguity_causes_false_negative_and_blocks_assignment() -> None:
    probe = _probe(1, 1, 0.90, 2, 0.88)
    classification = classify_probe(
        probe, threshold=0.5, ambiguity_margin=0.05
    )
    assert classification.accepted is False
    assert classification.ambiguous is True
    assert classification.predicted_student_id is None

    metrics = evaluate_probes(
        [probe, _probe(None, 1, 0.2, 2, 0.1)],
        threshold=0.5,
        ambiguity_margin=0.05,
    )
    assert metrics.false_negatives == 1
    assert metrics.false_positives == 0
    assert metrics.frr == pytest.approx(1.0)


def test_misidentification_counts_as_false_positive_and_negative() -> None:
    metrics = evaluate_probes(
        [_probe(1, 2, 0.9, 1, 0.4)],
        threshold=0.5,
        ambiguity_margin=0.05,
    )
    assert metrics.misidentified == 1
    assert metrics.false_positives == 1
    assert metrics.false_negatives == 1
    assert metrics.precision == pytest.approx(0.0)
    assert metrics.recall == pytest.approx(0.0)
    assert metrics.f1 == pytest.approx(0.0)


def test_missing_impostors_makes_far_unavailable() -> None:
    metrics = evaluate_probes(
        [_probe(1, 1, 0.9)],
        threshold=0.5,
        ambiguity_margin=0.05,
    )
    assert metrics.impostor_count == 0
    assert metrics.far is None
    assert metrics.far_text() == "n/a"


def test_threshold_sweep_best_f1_and_eer_helpers() -> None:
    probes = [
        _probe(1, 1, 0.9),
        _probe(1, 1, 0.6),
        _probe(None, 1, 0.7),
        _probe(None, 1, 0.4),
    ]
    sweep = threshold_sweep(probes, thresholds=[0.0, 0.5, 0.8, 1.0], ambiguity_margin=0.05)
    assert [item.threshold for item in sweep] == [0.0, 0.5, 0.8, 1.0]
    best = best_by_f1(sweep)
    assert best is not None
    closest = closest_to_eer(sweep)
    assert closest is not None


def test_latency_stats() -> None:
    stats = latency_stats([10.0, 20.0, 30.0])
    assert stats is not None
    assert stats.samples == 3
    assert stats.mean_ms == pytest.approx(20.0)
    assert stats.median_ms == pytest.approx(20.0)
    assert latency_stats([]) is None
