"""Randomized active-liveness challenges.

The session asks the user to perform head turns and/or a blink. Head turns are
measured with the YuNet nose/eye landmark offset. Blinks use an eye-region
texture heuristic because YuNet does not provide eyelid contours. Both are
heuristics and must not be described as validated liveness detectors.

The session is a state machine with per-challenge and total time limits. A
single detected face is never treated as proof of liveness: the face must
complete the requested action. Multiple faces reset progress and eventually
time out.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass, field
from enum import Enum

from src.config import LivenessSettings
from src.liveness.signals import FaceObservation


class ChallengeKind(str, Enum):
    BLINK = "blink"
    TURN_LEFT = "turn_left"
    TURN_RIGHT = "turn_right"


INSTRUCTIONS: dict[ChallengeKind, str] = {
    ChallengeKind.BLINK: (
        "Blink once: close your eyes briefly, then open them and look at the camera."
    ),
    ChallengeKind.TURN_LEFT: (
        "Slowly turn your head toward the LEFT side of the screen, then face "
        "the camera again."
    ),
    ChallengeKind.TURN_RIGHT: (
        "Slowly turn your head toward the RIGHT side of the screen, then face "
        "the camera again."
    ),
}


@dataclass(frozen=True)
class ChallengeSpec:
    kind: ChallengeKind
    instruction: str
    timeout_seconds: float


def select_challenges(
    settings: LivenessSettings,
    rng: random.Random | None = None,
) -> tuple[ChallengeSpec, ...]:
    """Pick a random unique subset of challenge kinds in random order."""
    chooser = rng if rng is not None else random.SystemRandom()
    kinds = list(ChallengeKind)
    count = min(settings.challenge_count, len(kinds))
    chosen = chooser.sample(kinds, count)
    chooser.shuffle(chosen)
    return tuple(
        ChallengeSpec(
            kind=kind,
            instruction=INSTRUCTIONS[kind],
            timeout_seconds=settings.challenge_timeout_seconds,
        )
        for kind in chosen
    )


class ActiveStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    PASSED = "passed"
    TIMED_OUT = "timed_out"
    FAILED = "failed"


@dataclass(frozen=True)
class ActiveLivenessSnapshot:
    status: ActiveStatus
    challenge_kind: ChallengeKind | None
    instruction: str
    message: str
    challenge_index: int
    challenge_count: int
    challenges: tuple[ChallengeKind, ...]
    time_remaining_seconds: float
    face_count: int

    @property
    def passed(self) -> bool:
        return self.status is ActiveStatus.PASSED


class BlinkDetector:
    """Detect a closed-then-open texture sequence relative to a baseline."""

    def __init__(self, drop_ratio: float, recover_ratio: float):
        if not 0.0 < drop_ratio < recover_ratio <= 1.0:
            raise ValueError("Blink ratios must satisfy 0 < drop < recover <= 1")
        self.drop_ratio = float(drop_ratio)
        self.recover_ratio = float(recover_ratio)
        self._closed = False
        self._blinks = 0

    @property
    def blink_count(self) -> int:
        return self._blinks

    def update(self, openness: float | None, baseline: float) -> bool:
        if openness is None or baseline <= 0.0:
            return False
        if openness <= baseline * self.drop_ratio:
            self._closed = True
            return False
        if self._closed and openness >= baseline * self.recover_ratio:
            self._closed = False
            self._blinks += 1
            return True
        return False


@dataclass
class _ChallengeRuntime:
    spec: ChallengeSpec
    phase: str = "out"
    progress_frames: int = 0
    baseline_samples: list[float] = field(default_factory=list)
    baseline: float | None = None
    blink_detector: BlinkDetector | None = None


class ActiveLivenessSession:
    """Run randomized challenges with per-challenge and total deadlines."""

    def __init__(
        self,
        settings: LivenessSettings,
        *,
        rng: random.Random | None = None,
        clock=time.monotonic,
        challenges: tuple[ChallengeSpec, ...] | None = None,
    ):
        self.settings = settings
        self._clock = clock
        self.challenges = challenges or select_challenges(settings, rng)
        if not self.challenges:
            raise ValueError("At least one challenge is required")
        if len(self.challenges) > len(ChallengeKind):
            raise ValueError("Too many challenges")
        self._index = 0
        self._status = ActiveStatus.PENDING
        self._started_at: float | None = None
        self._challenge_started_at: float | None = None
        self._runtime: _ChallengeRuntime | None = None
        self._message = "Press Start to begin the active liveness challenge."
        self._face_count = 0

    def start(self, now: float | None = None) -> ActiveLivenessSnapshot:
        timestamp = self._clock() if now is None else now
        if self._started_at is None:
            self._started_at = timestamp
            self._status = ActiveStatus.IN_PROGRESS
            self._begin_current_challenge(timestamp)
        return self.snapshot(timestamp)

    def update(
        self,
        observation: FaceObservation,
        now: float | None = None,
    ) -> ActiveLivenessSnapshot:
        timestamp = self._clock() if now is None else now
        if self._started_at is None:
            self.start(timestamp)
        if self._status in (
            ActiveStatus.PASSED,
            ActiveStatus.TIMED_OUT,
            ActiveStatus.FAILED,
        ):
            return self.snapshot(timestamp)

        total_elapsed = timestamp - (
            self._started_at if self._started_at is not None else timestamp
        )
        if total_elapsed >= self.settings.total_timeout_seconds:
            self._status = ActiveStatus.TIMED_OUT
            self._message = "The total liveness time limit was reached."
            return self.snapshot(timestamp)

        if observation.face_count != 1:
            self._face_count = observation.face_count
            self._runtime = self._fresh_runtime(self.challenges[self._index])
            if observation.face_count == 0:
                self._message = "No face detected; keep exactly one face in view."
            else:
                self._message = (
                    f"{observation.face_count} faces detected; exactly one person "
                    "may perform the liveness challenge."
                )
            return self.snapshot(timestamp)

        self._face_count = 1
        if self._runtime is None:
            self._begin_current_challenge(timestamp)

        runtime = self._runtime
        if runtime is None:  # defensive; start() should have created it
            return self.snapshot(timestamp)
        if self._challenge_started_at is None:
            self._challenge_started_at = timestamp

        challenge_elapsed = timestamp - self._challenge_started_at
        if challenge_elapsed >= runtime.spec.timeout_seconds:
            self._status = ActiveStatus.TIMED_OUT
            self._message = (
                f"The {runtime.spec.kind.value.replace('_', ' ')} challenge "
                "timed out before it was completed."
            )
            return self.snapshot(timestamp)

        if runtime.spec.kind is ChallengeKind.BLINK:
            self._update_blink(runtime, observation)
        else:
            self._update_turn(runtime, observation)

        if self._challenge_complete(runtime):
            self._advance(timestamp)
        return self.snapshot(timestamp)

    # ------------------------------------------------------------------
    # Internal challenge logic
    # ------------------------------------------------------------------
    def _begin_current_challenge(self, now: float) -> None:
        spec = self.challenges[self._index]
        self._runtime = self._fresh_runtime(spec)
        self._challenge_started_at = now
        self._message = spec.instruction

    @staticmethod
    def _fresh_runtime(spec: ChallengeSpec) -> _ChallengeRuntime:
        return _ChallengeRuntime(spec=spec)

    def _update_blink(
        self,
        runtime: _ChallengeRuntime,
        observation: FaceObservation,
    ) -> None:
        openness = observation.eye_openness
        if openness is None:
            self._message = "Keep your eyes visible to the camera."
            return
        if runtime.baseline is None:
            runtime.baseline_samples.append(float(openness))
            if len(runtime.baseline_samples) < self.settings.blink_baseline_frames:
                self._message = (
                    "Hold your eyes open while the blink baseline is measured "
                    f"({len(runtime.baseline_samples)}/"
                    f"{self.settings.blink_baseline_frames})."
                )
                return
            baseline = float(sorted(runtime.baseline_samples)[
                len(runtime.baseline_samples) // 2
            ])
            if baseline <= 1e-6:
                runtime.baseline_samples.clear()
                self._message = (
                    "Eye region is too flat to measure; improve lighting and "
                    "move closer."
                )
                return
            runtime.baseline = baseline
            runtime.blink_detector = BlinkDetector(
                self.settings.blink_drop_ratio,
                self.settings.blink_recover_ratio,
            )

        assert runtime.baseline is not None
        assert runtime.blink_detector is not None
        if runtime.blink_detector.update(openness, runtime.baseline):
            runtime.phase = "done"
            self._message = "Blink detected."
        else:
            self._message = (
                "Close your eyes briefly, then open them and look at the camera."
            )

    def _update_turn(
        self,
        runtime: _ChallengeRuntime,
        observation: FaceObservation,
    ) -> None:
        sign = 1.0 if runtime.spec.kind is ChallengeKind.TURN_RIGHT else -1.0

        if runtime.phase == "out":
            if observation.yaw * sign >= self.settings.head_turn_threshold:
                runtime.progress_frames += 1
                if runtime.progress_frames >= self.settings.head_turn_hold_frames:
                    runtime.phase = "back"
                    runtime.progress_frames = 0
                    self._message = (
                        "Turn detected. Now face the camera again and hold still."
                    )
                else:
                    self._message = "Hold that head turn for a moment."
            else:
                runtime.progress_frames = 0
                self._message = runtime.spec.instruction
            return

        if runtime.phase == "back":
            return_threshold = max(
                0.05, self.settings.head_turn_threshold * 0.35
            )
            if abs(observation.yaw) <= return_threshold:
                runtime.progress_frames += 1
                if runtime.progress_frames >= self.settings.head_turn_hold_frames:
                    runtime.phase = "done"
                    self._message = "Head turn and return detected."
                else:
                    self._message = "Hold your face toward the camera."
            else:
                runtime.progress_frames = 0
                self._message = "Return your face toward the camera."
            return

    @staticmethod
    def _challenge_complete(runtime: _ChallengeRuntime) -> bool:
        return runtime.phase == "done"

    def _advance(self, now: float) -> None:
        self._index += 1
        if self._index >= len(self.challenges):
            self._status = ActiveStatus.PASSED
            self._message = "All active liveness challenges passed."
            return
        self._status = ActiveStatus.IN_PROGRESS
        self._begin_current_challenge(now)

    # ------------------------------------------------------------------
    # Snapshot
    # ------------------------------------------------------------------
    def snapshot(self, now: float | None = None) -> ActiveLivenessSnapshot:
        timestamp = self._clock() if now is None else now
        finished = self._status in (
            ActiveStatus.PASSED,
            ActiveStatus.TIMED_OUT,
            ActiveStatus.FAILED,
        )
        if finished or self._runtime is None:
            kind = None if self._status is ActiveStatus.PASSED else (
                self.challenges[self._index].kind
                if self._index < len(self.challenges)
                else None
            )
            instruction = (
                ""
                if self._status is ActiveStatus.PASSED
                else self.challenges[self._index].instruction
                if self._index < len(self.challenges)
                else ""
            )
            remaining = 0.0
        else:
            kind = self._runtime.spec.kind
            instruction = self._runtime.spec.instruction
            elapsed = 0.0
            if self._started_at is not None:
                elapsed = timestamp - self._started_at
            challenge_elapsed = 0.0
            if self._challenge_started_at is not None:
                challenge_elapsed = timestamp - self._challenge_started_at
            remaining = max(
                0.0,
                min(
                    self._runtime.spec.timeout_seconds - challenge_elapsed,
                    self.settings.total_timeout_seconds - elapsed,
                ),
            )

        return ActiveLivenessSnapshot(
            status=self._status,
            challenge_kind=kind,
            instruction=instruction,
            message=self._message,
            challenge_index=self._index,
            challenge_count=len(self.challenges),
            challenges=tuple(spec.kind for spec in self.challenges),
            time_remaining_seconds=remaining,
            face_count=self._face_count,
        )
