"""Conservative combination of passive and active liveness evidence.

A presentation is reported as verified only when:

1. exactly one face is present;
2. MiniFASNetV2's live probability is at or above the configured threshold;
3. every randomized active challenge has passed;
4. no challenge failed or timed out.

Passive model output and the active heuristics are evidence, not proof. A
verified result means "the configured checks passed for this frame", not that
the system reliably detects every presentation attack.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from src.liveness.active import ActiveLivenessSnapshot, ActiveStatus
from src.liveness.passive import PassiveLivenessResult


class LivenessStatus(str, Enum):
    PENDING = "pending"
    VERIFIED = "verified"
    REJECTED_SPOOF = "rejected_spoof"
    REJECTED_CHALLENGE = "rejected_challenge"
    REJECTED_MULTIPLE_FACES = "rejected_multiple_faces"
    ERROR = "error"


@dataclass(frozen=True)
class LivenessDecision:
    status: LivenessStatus
    verified: bool
    message: str
    passive_message: str
    active_message: str
    face_count: int
    passive_live_score: float | None
    passive_threshold: float | None

    @property
    def rejected(self) -> bool:
        return self.status not in (LivenessStatus.PENDING, LivenessStatus.VERIFIED)


def combine_liveness(
    passive: PassiveLivenessResult | None,
    active: ActiveLivenessSnapshot,
    *,
    passive_error: str | None = None,
) -> LivenessDecision:
    """Return the conservative combined decision for the current frame."""
    face_count = int(active.face_count)

    if passive_error:
        return LivenessDecision(
            status=LivenessStatus.ERROR,
            verified=False,
            message=f"Passive liveness could not be evaluated: {passive_error}",
            passive_message="Passive check failed to run.",
            active_message=active.message,
            face_count=face_count,
            passive_live_score=None,
            passive_threshold=None,
        )

    if face_count > 1:
        return LivenessDecision(
            status=LivenessStatus.REJECTED_MULTIPLE_FACES,
            verified=False,
            message=(
                f"{face_count} faces are in view. Liveness requires exactly "
                "one person; ask others to leave the frame."
            ),
            passive_message="Not evaluated for multiple faces.",
            active_message=active.message,
            face_count=face_count,
            passive_live_score=None if passive is None else passive.live_score,
            passive_threshold=None if passive is None else passive.threshold,
        )

    if active.status in (ActiveStatus.TIMED_OUT, ActiveStatus.FAILED):
        return LivenessDecision(
            status=LivenessStatus.REJECTED_CHALLENGE,
            verified=False,
            message=(
                "Active challenge did not complete in time. Liveness is not "
                "verified; start a new check."
            ),
            passive_message=_passive_message(passive),
            active_message=active.message,
            face_count=face_count,
            passive_live_score=None if passive is None else passive.live_score,
            passive_threshold=None if passive is None else passive.threshold,
        )

    if face_count == 0:
        return LivenessDecision(
            status=LivenessStatus.PENDING,
            verified=False,
            message="No face detected. Keep exactly one face in view.",
            passive_message="No face to check.",
            active_message=active.message,
            face_count=0,
            passive_live_score=None,
            passive_threshold=None,
        )

    if passive is None:
        return LivenessDecision(
            status=LivenessStatus.PENDING,
            verified=False,
            message="Waiting for a passive liveness score.",
            passive_message="Not evaluated yet.",
            active_message=active.message,
            face_count=face_count,
            passive_live_score=None,
            passive_threshold=None,
        )

    if not passive.is_live:
        return LivenessDecision(
            status=LivenessStatus.REJECTED_SPOOF,
            verified=False,
            message=(
                f"Passive check rejected this presentation: live probability "
                f"{passive.live_score:.3f} is below the threshold "
                f"{passive.threshold:.3f}."
            ),
            passive_message=_passive_message(passive),
            active_message=active.message,
            face_count=face_count,
            passive_live_score=passive.live_score,
            passive_threshold=passive.threshold,
        )

    if not active.passed:
        return LivenessDecision(
            status=LivenessStatus.PENDING,
            verified=False,
            message=(
                "Passive check passed. Complete the active challenge before "
                "liveness is verified."
            ),
            passive_message=_passive_message(passive),
            active_message=active.message,
            face_count=face_count,
            passive_live_score=passive.live_score,
            passive_threshold=passive.threshold,
        )

    return LivenessDecision(
        status=LivenessStatus.VERIFIED,
        verified=True,
        message=(
            "Liveness checks passed for this frame: passive model above "
            "threshold and all active challenges completed. This is not "
            "proof against every presentation attack."
        ),
        passive_message=_passive_message(passive),
        active_message=active.message,
        face_count=face_count,
        passive_live_score=passive.live_score,
        passive_threshold=passive.threshold,
    )


def _passive_message(passive: PassiveLivenessResult | None) -> str:
    if passive is None:
        return "Not evaluated yet."
    state = "live" if passive.is_live else "spoof-suspected"
    return (
        f"{state}: live score {passive.live_score:.3f} "
        f"(threshold {passive.threshold:.3f}, "
        f"top class {passive.label})."
    )
