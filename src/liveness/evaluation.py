"""Pure APCER/BPCER arithmetic for passive liveness evaluation.

These helpers do not run a model and do not read images. They take recorded
live probabilities from a consent-based presentation-attack test and compute
rates for a chosen threshold:

* BPCER: bona fide presentations rejected (live score < threshold).
* APCER: attack presentations accepted (live score >= threshold), reported
  separately for each attack type.

They are deliberately separate from the UI so evaluation can be reproduced
from recorded, de-identified scores without touching the application database.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping

BONA_FIDE = "bona_fide"


@dataclass(frozen=True)
class PresentationScore:
    attack_type: str
    live_score: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.live_score <= 1.0:
            raise ValueError("live_score must be in [0, 1]")
        if not self.attack_type:
            raise ValueError("attack_type must not be empty")


@dataclass(frozen=True)
class AttackRate:
    attack_type: str
    presentations: int
    accepted: int
    apcer: float


@dataclass(frozen=True)
class LivenessEvaluation:
    threshold: float
    bona_fide_presentations: int
    bona_fide_accepted: int
    bpcer: float
    attacks: tuple[AttackRate, ...]

    @property
    def overall_apcer(self) -> float:
        total = sum(rate.presentations for rate in self.attacks)
        accepted = sum(rate.accepted for rate in self.attacks)
        if total == 0:
            return float("nan")
        return accepted / total


def evaluate_scores(
    samples: Iterable[PresentationScore],
    threshold: float,
) -> LivenessEvaluation:
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1]")

    bona_fide_total = 0
    bona_fide_accepted = 0
    attack_totals: dict[str, int] = {}
    attack_accepted: dict[str, int] = {}

    for sample in samples:
        accepted = sample.live_score >= threshold
        if sample.attack_type == BONA_FIDE:
            bona_fide_total += 1
            bona_fide_accepted += int(accepted)
            continue
        attack_totals[sample.attack_type] = (
            attack_totals.get(sample.attack_type, 0) + 1
        )
        attack_accepted[sample.attack_type] = (
            attack_accepted.get(sample.attack_type, 0) + int(accepted)
        )

    if bona_fide_total == 0:
        bpcer = float("nan")
    else:
        bpcer = (bona_fide_total - bona_fide_accepted) / bona_fide_total

    attacks = tuple(
        AttackRate(
            attack_type=name,
            presentations=total,
            accepted=attack_accepted[name],
            apcer=attack_accepted[name] / total,
        )
        for name, total in sorted(attack_totals.items())
    )
    return LivenessEvaluation(
        threshold=float(threshold),
        bona_fide_presentations=bona_fide_total,
        bona_fide_accepted=bona_fide_accepted,
        bpcer=bpcer,
        attacks=attacks,
    )


def threshold_sweep(
    samples: Iterable[PresentationScore],
    thresholds: Iterable[float],
) -> tuple[LivenessEvaluation, ...]:
    materialised = tuple(samples)
    return tuple(evaluate_scores(materialised, value) for value in thresholds)


def summarise_text(evaluation: LivenessEvaluation) -> str:
    lines = [
        f"Threshold: {evaluation.threshold:.3f}",
        (
            "BPCER: "
            f"{evaluation.bpcer:.4f} "
            f"({evaluation.bona_fide_presentations - evaluation.bona_fide_accepted}"
            f"/{evaluation.bona_fide_presentations} bona fide rejected)"
        ),
    ]
    for rate in evaluation.attacks:
        lines.append(
            f"APCER [{rate.attack_type}]: {rate.apcer:.4f} "
            f"({rate.accepted}/{rate.presentations} accepted)"
        )
    lines.append(f"Overall APCER: {evaluation.overall_apcer:.4f}")
    return "\n".join(lines)


def group_scores(
    rows: Iterable[Mapping[str, object]],
) -> tuple[PresentationScore, ...]:
    """Convert ``{"attack_type": str, "live_score": float}`` rows."""
    return tuple(
        PresentationScore(
            attack_type=str(row["attack_type"]),
            live_score=float(row["live_score"]),
        )
        for row in rows
    )
