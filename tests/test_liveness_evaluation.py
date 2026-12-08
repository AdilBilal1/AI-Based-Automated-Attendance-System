"""Arithmetic tests for APCER/BPCER helpers (not an accuracy evaluation)."""

from __future__ import annotations

import math

import pytest

from src.liveness.evaluation import (
    PresentationScore,
    evaluate_scores,
    group_scores,
    summarise_text,
    threshold_sweep,
)


def test_rates_are_reported_per_attack_type() -> None:
    samples = [
        PresentationScore("bona_fide", 0.90),
        PresentationScore("bona_fide", 0.40),
        PresentationScore("printed_photo", 0.80),
        PresentationScore("printed_photo", 0.60),
        PresentationScore("phone_screen", 0.10),
    ]
    result = evaluate_scores(samples, 0.5)

    assert result.bona_fide_presentations == 2
    assert result.bona_fide_accepted == 1
    assert result.bpcer == pytest.approx(0.5)

    rates = {rate.attack_type: rate for rate in result.attacks}
    assert rates["printed_photo"].accepted == 2
    assert rates["printed_photo"].apcer == pytest.approx(1.0)
    assert rates["phone_screen"].accepted == 0
    assert rates["phone_screen"].apcer == pytest.approx(0.0)
    assert result.overall_apcer == pytest.approx(2 / 3)


def test_threshold_changes_rates() -> None:
    samples = [
        PresentationScore("bona_fide", 0.70),
        PresentationScore("replay_video", 0.75),
    ]
    low = evaluate_scores(samples, 0.5)
    high = evaluate_scores(samples, 0.8)
    assert low.bpcer == pytest.approx(0.0)
    assert low.attacks[0].apcer == pytest.approx(1.0)
    assert high.bpcer == pytest.approx(1.0)
    assert high.attacks[0].apcer == pytest.approx(0.0)


def test_sweep_and_text_summary() -> None:
    samples = (
        PresentationScore("bona_fide", 0.9),
        PresentationScore("printed_photo", 0.2),
    )
    evaluations = threshold_sweep(samples, (0.3, 0.6))
    assert len(evaluations) == 2
    assert evaluations[0].attacks[0].apcer == pytest.approx(0.0)
    text = summarise_text(evaluations[0])
    assert "BPCER" in text
    assert "printed_photo" in text


def test_missing_group_is_nan_not_zero() -> None:
    result = evaluate_scores(
        [PresentationScore("printed_photo", 0.9)],
        0.5,
    )
    assert math.isnan(result.bpcer)
    assert result.overall_apcer == pytest.approx(1.0)


def test_group_scores_and_validation() -> None:
    samples = group_scores(
        [
            {"attack_type": "bona_fide", "live_score": "0.8"},
            {"attack_type": "phone_screen", "live_score": 0.1},
        ]
    )
    assert samples[0].live_score == pytest.approx(0.8)
    with pytest.raises(ValueError):
        PresentationScore("bona_fide", 1.2)
    with pytest.raises(ValueError):
        evaluate_scores((), 1.5)
