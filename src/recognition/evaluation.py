"""Offline metric computation for recognition validation.

These functions are pure and operate on per-probe scores. They are used by
``scripts/evaluate_recognition.py`` and by unit tests of the metric arithmetic.

They do **not** establish real-world accuracy. Accuracy depends on the
validation people, cameras, lighting and threshold used.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class ProbeScore:
    """One probe scored against an enrolled gallery.

    ``true_student_id`` is ``None`` for an impostor probe (a person who is not
    enrolled in the gallery). ``second_*`` is used for ambiguity handling.
    """

    true_student_id: int | None
    top_student_id: int
    top_score: float
    second_student_id: int | None = None
    second_score: float | None = None

    @property
    def is_genuine(self) -> bool:
        return self.true_student_id is not None


@dataclass(frozen=True)
class Classification:
    predicted_student_id: int | None
    accepted: bool
    ambiguous: bool


def classify_probe(
    probe: ProbeScore,
    *,
    threshold: float,
    ambiguity_margin: float,
) -> Classification:
    """Apply the same accept/reject rules as the live recognition service."""
    if probe.top_score < threshold:
        return Classification(predicted_student_id=None, accepted=False, ambiguous=False)
    if (
        probe.second_score is not None
        and probe.second_student_id is not None
        and (probe.top_score - probe.second_score) <= ambiguity_margin
    ):
        return Classification(predicted_student_id=None, accepted=False, ambiguous=True)
    return Classification(
        predicted_student_id=probe.top_student_id,
        accepted=True,
        ambiguous=False,
    )


@dataclass(frozen=True)
class Metrics:
    threshold: float
    ambiguity_margin: float
    genuine_count: int
    impostor_count: int
    true_positives: int
    false_positives: int
    true_negatives: int
    false_negatives: int
    accepted_impostors: int
    misidentified: int
    far: float | None
    frr: float | None
    precision: float | None
    recall: float | None
    f1: float | None
    accuracy: float | None

    def far_text(self) -> str:
        return "n/a" if self.far is None else f"{self.far:.4f}"

    def frr_text(self) -> str:
        return "n/a" if self.frr is None else f"{self.frr:.4f}"

    def precision_text(self) -> str:
        return "n/a" if self.precision is None else f"{self.precision:.4f}"

    def recall_text(self) -> str:
        return "n/a" if self.recall is None else f"{self.recall:.4f}"

    def f1_text(self) -> str:
        return "n/a" if self.f1 is None else f"{self.f1:.4f}"


def _safe_divide(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return float(numerator) / float(denominator)


def evaluate_probes(
    probes: Iterable[ProbeScore],
    *,
    threshold: float,
    ambiguity_margin: float,
) -> Metrics:
    """Compute FAR, FRR, precision, recall and F1 at one operating point.

    - True positive: a genuine probe accepted as the correct student.
    - False positive: any other accepted probe (impostor accepted, or a
      genuine probe accepted as a different student).
    - False negative: a genuine probe not accepted as the correct student
      (rejected, ambiguous, or matched to the wrong student).
    - True negative: an impostor probe rejected.
    """
    genuine_count = 0
    impostor_count = 0
    true_positives = 0
    false_positives = 0
    true_negatives = 0
    false_negatives = 0
    accepted_impostors = 0
    misidentified = 0

    for probe in probes:
        result = classify_probe(
            probe,
            threshold=threshold,
            ambiguity_margin=ambiguity_margin,
        )
        if probe.is_genuine:
            genuine_count += 1
            if (
                result.accepted
                and result.predicted_student_id == probe.true_student_id
            ):
                true_positives += 1
            else:
                false_negatives += 1
                if result.accepted:
                    false_positives += 1
                    misidentified += 1
        else:
            impostor_count += 1
            if result.accepted:
                false_positives += 1
                accepted_impostors += 1
            else:
                true_negatives += 1

    total = genuine_count + impostor_count
    far = _safe_divide(accepted_impostors, impostor_count)
    frr = _safe_divide(false_negatives, genuine_count)
    precision = _safe_divide(true_positives, true_positives + false_positives)
    recall = _safe_divide(true_positives, genuine_count)
    if precision is None or recall is None:
        f1 = None
    elif precision + recall == 0.0:
        f1 = 0.0
    else:
        f1 = 2.0 * precision * recall / (precision + recall)
    accuracy = _safe_divide(true_positives + true_negatives, total)

    return Metrics(
        threshold=float(threshold),
        ambiguity_margin=float(ambiguity_margin),
        genuine_count=genuine_count,
        impostor_count=impostor_count,
        true_positives=true_positives,
        false_positives=false_positives,
        true_negatives=true_negatives,
        false_negatives=false_negatives,
        accepted_impostors=accepted_impostors,
        misidentified=misidentified,
        far=far,
        frr=frr,
        precision=precision,
        recall=recall,
        f1=f1,
        accuracy=accuracy,
    )


def threshold_sweep(
    probes: Sequence[ProbeScore],
    *,
    thresholds: Iterable[float],
    ambiguity_margin: float,
) -> list[Metrics]:
    return [
        evaluate_probes(
            probes,
            threshold=float(threshold),
            ambiguity_margin=ambiguity_margin,
        )
        for threshold in thresholds
    ]


def best_by_f1(results: Sequence[Metrics]) -> Metrics | None:
    """Return the operating point with the highest F1 (higher threshold wins ties)."""
    usable = [item for item in results if item.f1 is not None]
    if not usable:
        return None
    return max(usable, key=lambda item: (item.f1 or 0.0, item.threshold))


def closest_to_eer(results: Sequence[Metrics]) -> Metrics | None:
    """Approximate the equal-error-rate point on a threshold sweep."""
    usable = [
        item for item in results if item.far is not None and item.frr is not None
    ]
    if not usable:
        return None
    return min(usable, key=lambda item: abs((item.far or 0.0) - (item.frr or 0.0)))


@dataclass(frozen=True)
class LatencyStats:
    mean_ms: float
    median_ms: float
    p95_ms: float
    samples: int


def latency_stats(values: Iterable[float]) -> LatencyStats | None:
    samples = np.asarray(list(values), dtype=np.float64)
    if samples.size == 0:
        return None
    return LatencyStats(
        mean_ms=float(np.mean(samples)),
        median_ms=float(np.median(samples)),
        p95_ms=float(np.percentile(samples, 95)),
        samples=int(samples.size),
    )
