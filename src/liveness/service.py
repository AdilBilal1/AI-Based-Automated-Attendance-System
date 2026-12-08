"""Frame orchestration for liveness checks.

The service owns no UI and makes no attendance decision. It detects faces,
updates the randomized active challenge, runs MiniFASNetV2 on the single face,
and returns a combined result. Frame images are used in memory only.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass

import numpy as np

from src.config import LivenessSettings
from src.enrollment.face_encoder import DetectedFace, FaceEncoder
from src.errors import LivenessModelError
from src.liveness.active import (
    ActiveLivenessSession,
    ActiveLivenessSnapshot,
    ChallengeSpec,
    select_challenges,
)
from src.liveness.combined import LivenessDecision, combine_liveness
from src.liveness.passive import PassiveLivenessDetector, PassiveLivenessResult
from src.liveness.signals import FaceObservation, build_observation


@dataclass(frozen=True)
class FrameLivenessResult:
    face_count: int
    face: DetectedFace | None
    passive: PassiveLivenessResult | None
    passive_error: str | None
    active: ActiveLivenessSnapshot
    decision: LivenessDecision
    latency_ms: float


class LivenessService:
    def __init__(
        self,
        encoder: FaceEncoder,
        passive_detector: PassiveLivenessDetector,
        settings: LivenessSettings | None = None,
        *,
        rng: random.Random | None = None,
        clock=time.monotonic,
    ):
        self.encoder = encoder
        self.passive_detector = passive_detector
        self.settings = settings or passive_detector.settings
        self._rng = rng
        self._clock = clock
        self._active = ActiveLivenessSession(
            self.settings,
            rng=rng,
            clock=clock,
        )

    @property
    def active(self) -> ActiveLivenessSession:
        return self._active

    def reset(
        self,
        *,
        challenges: tuple[ChallengeSpec, ...] | None = None,
    ) -> ActiveLivenessSnapshot:
        """Begin a fresh randomized challenge sequence."""
        self._active = ActiveLivenessSession(
            self.settings,
            rng=self._rng,
            clock=self._clock,
            challenges=challenges or select_challenges(self.settings, self._rng),
        )
        return self._active.snapshot()

    def start(self, now: float | None = None) -> ActiveLivenessSnapshot:
        return self._active.start(now)

    def process_frame(
        self,
        frame: np.ndarray,
        now: float | None = None,
        *,
        passive_threshold: float | None = None,
    ) -> FrameLivenessResult:
        timestamp = self._clock() if now is None else float(now)
        started = time.perf_counter()

        faces = self.encoder.detect(frame)
        face_count = len(faces)
        face = faces[0] if face_count == 1 else None

        if face is None:
            observation = FaceObservation(face_count=face_count)
        else:
            observation = build_observation(frame, face)

        active = self._active.update(observation, now=timestamp)

        passive: PassiveLivenessResult | None = None
        passive_error: str | None = None
        if face is not None:
            try:
                passive = self.passive_detector.predict(
                    frame,
                    face,
                    threshold=passive_threshold,
                )
            except LivenessModelError as exc:
                passive_error = str(exc)
            except Exception as exc:  # defensive: never kill the page loop
                passive_error = f"{type(exc).__name__}: {exc}"

        decision = combine_liveness(
            passive,
            active,
            passive_error=passive_error,
        )
        latency_ms = (time.perf_counter() - started) * 1000.0
        return FrameLivenessResult(
            face_count=face_count,
            face=face,
            passive=passive,
            passive_error=passive_error,
            active=active,
            decision=decision,
            latency_ms=latency_ms,
        )

