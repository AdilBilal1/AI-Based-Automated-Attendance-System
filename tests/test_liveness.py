"""Unit tests for Phase 4 liveness logic.

These tests use mocked models, synthetic frames and fake clocks. They verify
preprocessing, class mapping, thresholds, challenge state and combined
decisions. They do **not** measure real presentation-attack accuracy.
"""

from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from src.config import LivenessSettings
from src.enrollment.face_encoder import DetectedFace
from src.errors import CameraError, FrameValidationError, LivenessModelError
from src.liveness.active import (
    ActiveLivenessSession,
    ActiveStatus,
    BlinkDetector,
    ChallengeKind,
    ChallengeSpec,
    select_challenges,
)
from src.liveness.combined import LivenessStatus, combine_liveness
from src.liveness.passive import (
    PassiveLivenessDetector,
    PassiveLivenessResult,
    crop_face_2_7,
)
from src.liveness.service import LivenessService
from src.liveness.signals import FaceObservation, yaw_proxy
from src.model_loader import MiniFASNetV2Model, SpoofPrediction
from src.ui.threaded_camera import ThreadedCamera


def make_face(
    *,
    x: float = 50,
    y: float = 50,
    width: float = 100,
    height: float = 100,
    nose_x: float | None = None,
) -> DetectedFace:
    row = np.zeros(15, dtype=np.float32)
    row[0:4] = [x, y, width, height]
    row[4], row[5] = x + width * 0.30, y + height * 0.35
    row[6], row[7] = x + width * 0.70, y + height * 0.35
    row[8] = x + width / 2 if nose_x is None else nose_x
    row[9] = y + height * 0.55
    row[10], row[11] = x + width * 0.35, y + height * 0.75
    row[12], row[13] = x + width * 0.65, y + height * 0.75
    row[14] = 0.99
    return DetectedFace(x, y, width, height, 0.99, row)


def make_frame(height: int = 240, width: int = 240) -> np.ndarray:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:] = (90, 110, 130)
    return frame


class _ConstantLiveModel(torch.nn.Module):
    """A torch module with fixed logits, used through the real wrapper."""

    def __init__(self, logits: tuple[float, float, float]):
        super().__init__()
        self.logits = logits
        self.seen: torch.Tensor | None = None

    def forward(self, tensor):  # noqa: D401 - torch module
        self.seen = tensor.detach().clone()
        return torch.tensor([self.logits], dtype=torch.float32)


def _fake_prediction(
    probabilities: tuple[float, float, float],
    *,
    threshold: float = 0.5,
) -> SpoofPrediction:
    probs = np.asarray(probabilities, dtype=np.float32)
    index = int(np.argmax(probs))
    names = ("fake_class_0", "live", "fake_class_2")
    return SpoofPrediction(
        probabilities=probs,
        live_score=float(probs[1]),
        spoof_score=float(1.0 - probs[1]),
        label_index=index,
        label=names[index],
        is_live=bool(probs[1] >= threshold),
        threshold=threshold,
    )


class _FakeFormatter:
    """Callable model wrapper that records the crop passed to it."""

    def __init__(self, probabilities=(0.1, 0.8, 0.1)):
        self.probabilities = probabilities
        self.crop: np.ndarray | None = None
        self.threshold: float | None = None

    def predict(self, crop, *, live_threshold=0.5):
        self.crop = crop.copy()
        self.threshold = live_threshold
        return _fake_prediction(self.probabilities, threshold=live_threshold)


def _active_snapshot(
    *,
    status: ActiveStatus = ActiveStatus.PASSED,
    face_count: int = 1,
    index: int = 2,
    count: int = 2,
    message: str = "done",
) -> "object":
    from src.liveness.active import ActiveLivenessSnapshot

    return ActiveLivenessSnapshot(
        status=status,
        challenge_kind=None,
        instruction="",
        message=message,
        challenge_index=index,
        challenge_count=count,
        challenges=(ChallengeKind.TURN_LEFT, ChallengeKind.BLINK),
        time_remaining_seconds=0.0,
        face_count=face_count,
    )


def _passive(
    live_score: float,
    *,
    threshold: float = 0.5,
) -> PassiveLivenessResult:
    return PassiveLivenessResult(
        live_score=live_score,
        spoof_score=1.0 - live_score,
        label="live" if live_score >= threshold else "fake_class_0",
        label_index=1 if live_score >= threshold else 0,
        is_live=live_score >= threshold,
        threshold=threshold,
        probabilities=(1.0 - live_score, live_score, 0.0),
        face_box=(0, 0, 10, 10),
    )


# ---------------------------------------------------------------------------
# Preprocessing and model wrapper
# ---------------------------------------------------------------------------
def test_crop_uses_2_7_scale_and_clips_to_frame() -> None:
    frame = make_frame()
    face = make_face()
    crop = crop_face_2_7(frame, face)
    # 100 * 2.7 = 270 around centre (100, 100): -35..235 clipped to 0..235.
    assert crop.shape == (235, 235, 3)
    assert crop.flags["C_CONTIGUOUS"]

    small_face = make_face(x=10, y=10, width=20, height=20)
    small_crop = crop_face_2_7(frame, small_face)
    # 20 * 2.7 = 54 around centre (20, 20): -7..47 clipped to 0..47.
    assert small_crop.shape == (47, 47, 3)


def test_crop_preserves_bgr_values_without_dividing_by_255() -> None:
    frame = make_frame()
    frame[40:180, 40:180] = (10, 20, 30)
    face = make_face()
    formatter = _FakeFormatter()
    detector = PassiveLivenessDetector(formatter, LivenessSettings())
    result = detector.predict(frame, face)

    assert formatter.crop is not None
    assert formatter.crop.dtype == np.uint8
    assert int(formatter.crop.min()) >= 0
    assert int(formatter.crop.max()) <= 255
    # A pixel from the solid crop area must be unchanged, not /255.
    assert tuple(int(v) for v in formatter.crop[100, 100]) == (10, 20, 30)
    assert result.live_score == pytest.approx(0.8)


def test_real_wrapper_tensor_shape_range_and_class_mapping() -> None:
    model = _ConstantLiveModel((1.0, 3.0, 0.2))
    wrapper = MiniFASNetV2Model(model, Path("dummy.pth"))
    crop = np.full((80, 80, 3), 200, dtype=np.uint8)
    prediction = wrapper.predict(crop, live_threshold=0.5)

    assert prediction.probabilities.shape == (3,)
    assert prediction.probabilities.sum() == pytest.approx(1.0, abs=1e-6)
    assert prediction.label_index == 1
    assert prediction.label == "live"
    assert prediction.is_live is True
    assert prediction.live_score == pytest.approx(
        prediction.probabilities[1]
    )
    assert model.seen is not None
    assert tuple(model.seen.shape) == (1, 3, 80, 80)
    assert float(model.seen.min()) == pytest.approx(200.0)
    assert float(model.seen.max()) == pytest.approx(200.0)


def test_real_wrapper_maps_fake_classes() -> None:
    model = _ConstantLiveModel((5.0, -1.0, 0.0))
    wrapper = MiniFASNetV2Model(model, Path("dummy.pth"))
    prediction = wrapper.predict(np.zeros((80, 80, 3), dtype=np.uint8))
    assert prediction.label_index == 0
    assert prediction.label == "fake_class_0"
    assert prediction.is_live is False


def test_passive_threshold_is_configurable() -> None:
    formatter = _FakeFormatter((0.1, 0.8, 0.1))
    settings = LivenessSettings(passive_live_threshold=0.9)
    detector = PassiveLivenessDetector(formatter, settings)
    frame = make_frame()
    face = make_face()

    rejected = detector.predict(frame, face)
    assert rejected.is_live is False
    assert rejected.threshold == 0.9

    accepted = detector.predict(frame, face, threshold=0.5)
    assert accepted.is_live is True
    assert accepted.threshold == 0.5


def test_liveness_settings_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FACE_ATTENDANCE_PASSIVE_LIVE_THRESHOLD", "0.7")
    monkeypatch.setenv("FACE_ATTENDANCE_LIVENESS_CHALLENGE_COUNT", "1")
    settings = LivenessSettings.from_env()
    assert settings.passive_live_threshold == 0.7
    assert settings.challenge_count == 1


def test_invalid_settings_are_rejected() -> None:
    with pytest.raises(ValueError):
        LivenessSettings(passive_live_threshold=1.5)
    with pytest.raises(ValueError):
        LivenessSettings(challenge_count=0)
    with pytest.raises(ValueError):
        LivenessSettings(blink_drop_ratio=0.9, blink_recover_ratio=0.5)


def test_model_output_shape_is_validated() -> None:
    class BadFormatter:
        def predict(self, crop, *, live_threshold=0.5):
            return SpoofPrediction(
                probabilities=np.array([0.5, 0.2], dtype=np.float32),
                live_score=0.2,
                spoof_score=0.8,
                label_index=1,
                label="live",
                is_live=False,
                threshold=live_threshold,
            )

    detector = PassiveLivenessDetector(BadFormatter(), LivenessSettings())
    with pytest.raises(LivenessModelError, match="expected"):
        detector.predict(make_frame(), make_face())


# ---------------------------------------------------------------------------
# Challenge selection and state
# ---------------------------------------------------------------------------
def test_challenge_selection_is_random_and_unique() -> None:
    settings = LivenessSettings(challenge_count=2)
    results = {
        tuple(spec.kind for spec in select_challenges(settings, random.Random(seed)))
        for seed in range(12)
    }
    assert len(results) > 1
    for order in results:
        assert len(order) == 2
        assert len(set(order)) == 2


def test_challenge_timeout_is_enforced() -> None:
    settings = LivenessSettings(
        challenge_count=1,
        challenge_timeout_seconds=1.0,
        total_timeout_seconds=5.0,
    )
    spec = ChallengeSpec(ChallengeKind.TURN_LEFT, "turn", 1.0)
    session = ActiveLivenessSession(settings, challenges=(spec,))
    session.start(now=0.0)
    snapshot = session.update(FaceObservation(face_count=1), now=1.5)
    assert snapshot.status is ActiveStatus.TIMED_OUT
    assert "timed out" in snapshot.message


def test_total_timeout_is_enforced() -> None:
    settings = LivenessSettings(
        challenge_count=2,
        challenge_timeout_seconds=1.0,
        total_timeout_seconds=1.0,
    )
    specs = (
        ChallengeSpec(ChallengeKind.TURN_LEFT, "turn", 1.0),
        ChallengeSpec(ChallengeKind.BLINK, "blink", 1.0),
    )
    session = ActiveLivenessSession(settings, challenges=specs)
    session.start(now=0.0)
    snapshot = session.update(FaceObservation(face_count=1), now=1.5)
    assert snapshot.status is ActiveStatus.TIMED_OUT
    assert "total" in snapshot.message.lower()


def test_blink_detector_requires_close_then_reopen() -> None:
    detector = BlinkDetector(0.55, 0.80)
    assert detector.update(100.0, 100.0) is False
    assert detector.update(40.0, 100.0) is False
    assert detector.update(90.0, 100.0) is True
    assert detector.blink_count == 1


def test_blink_detector_ignores_gentle_noise() -> None:
    detector = BlinkDetector(0.55, 0.80)
    assert detector.update(70.0, 100.0) is False
    assert detector.update(85.0, 100.0) is False
    assert detector.blink_count == 0


def test_head_turn_and_return_sequence_passes() -> None:
    settings = LivenessSettings(
        challenge_count=1,
        challenge_timeout_seconds=5.0,
        total_timeout_seconds=10.0,
        head_turn_threshold=0.18,
        head_turn_hold_frames=2,
    )
    spec = ChallengeSpec(ChallengeKind.TURN_RIGHT, "turn right", 5.0)
    session = ActiveLivenessSession(settings, challenges=(spec,))
    session.start(now=0.0)

    face = make_face(nose_x=130)  # (130 - 100) / 100 = +0.30
    assert yaw_proxy(face) == pytest.approx(0.30)
    out = FaceObservation(face_count=1, yaw=0.30, eye_openness=100.0)
    assert session.update(out, now=0.1).status is ActiveStatus.IN_PROGRESS
    assert session.update(out, now=0.2).status is ActiveStatus.IN_PROGRESS
    back = FaceObservation(face_count=1, yaw=0.0, eye_openness=100.0)
    assert session.update(back, now=0.3).status is ActiveStatus.IN_PROGRESS
    snapshot = session.update(back, now=0.4)
    assert snapshot.status is ActiveStatus.PASSED


def test_wrong_direction_does_not_pass() -> None:
    settings = LivenessSettings(
        challenge_count=1,
        challenge_timeout_seconds=2.0,
        total_timeout_seconds=5.0,
        head_turn_hold_frames=2,
    )
    spec = ChallengeSpec(ChallengeKind.TURN_RIGHT, "turn right", 2.0)
    session = ActiveLivenessSession(settings, challenges=(spec,))
    session.start(now=0.0)
    wrong = FaceObservation(face_count=1, yaw=-0.5, eye_openness=100.0)
    for step in range(3):
        snapshot = session.update(wrong, now=0.1 + step * 0.1)
    assert snapshot.status is ActiveStatus.IN_PROGRESS


# ---------------------------------------------------------------------------
# Multiple faces and combined decision
# ---------------------------------------------------------------------------
class _FixedEncoder:
    def __init__(self, faces: list[DetectedFace]):
        self.faces = faces

    def detect(self, frame):
        return list(self.faces)


def test_multiple_faces_are_rejected() -> None:
    encoder = _FixedEncoder([make_face(), make_face(x=150)])
    formatter = _FakeFormatter((0.1, 0.9, 0.0))
    settings = LivenessSettings(challenge_count=1)
    service = LivenessService(
        encoder,
        PassiveLivenessDetector(formatter, settings),
        settings,
    )
    result = service.process_frame(make_frame())
    assert result.face_count == 2
    assert result.passive is None
    assert result.decision.status is LivenessStatus.REJECTED_MULTIPLE_FACES
    assert result.decision.verified is False


def test_combined_requires_both_checks() -> None:
    passed = _active_snapshot()
    live = _passive(0.9)
    spoof = _passive(0.2)

    verified = combine_liveness(live, passed)
    assert verified.status is LivenessStatus.VERIFIED
    assert verified.verified is True

    passive_failed = combine_liveness(spoof, passed)
    assert passive_failed.status is LivenessStatus.REJECTED_SPOOF
    assert passive_failed.verified is False

    active_failed = combine_liveness(
        live,
        _active_snapshot(status=ActiveStatus.TIMED_OUT, message="timeout"),
    )
    assert active_failed.status is LivenessStatus.REJECTED_CHALLENGE
    assert active_failed.verified is False

    in_progress = combine_liveness(
        live,
        _active_snapshot(status=ActiveStatus.IN_PROGRESS, message="turn"),
    )
    assert in_progress.status is LivenessStatus.PENDING
    assert in_progress.verified is False

    no_passive = combine_liveness(None, passed)
    assert no_passive.status is LivenessStatus.PENDING


def test_combined_rejects_multiple_faces_even_if_scores_pass() -> None:
    decision = combine_liveness(
        _passive(0.99),
        _active_snapshot(face_count=2),
    )
    assert decision.status is LivenessStatus.REJECTED_MULTIPLE_FACES
    assert decision.verified is False


def test_combined_reports_model_error() -> None:
    decision = combine_liveness(
        None,
        _active_snapshot(status=ActiveStatus.IN_PROGRESS),
        passive_error="model unavailable",
    )
    assert decision.status is LivenessStatus.ERROR
    assert decision.verified is False
    assert "model unavailable" in decision.message


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------
def test_missing_model_checkpoint_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken_loader(*args, **kwargs):
        raise RuntimeError("weights missing")

    monkeypatch.setattr(
        "src.liveness.passive.load_minifasnet",
        broken_loader,
    )
    with pytest.raises(LivenessModelError, match="MiniFASNetV2"):
        PassiveLivenessDetector.from_pretrained()


def test_detection_error_propagates_from_service() -> None:
    class BrokenEncoder:
        def detect(self, frame):
            raise FrameValidationError("bad frame")

    settings = LivenessSettings()
    service = LivenessService(
        BrokenEncoder(),
        PassiveLivenessDetector(_FakeFormatter(), settings),
        settings,
    )
    with pytest.raises(FrameValidationError):
        service.process_frame(make_frame())


def test_camera_error_is_surfaced_by_threaded_camera() -> None:
    class BrokenCamera:
        def __init__(self, index):
            raise CameraError("camera unavailable")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    camera = ThreadedCamera(0, camera_factory=BrokenCamera)
    camera.start()
    deadline = time.monotonic() + 2.0
    _, error = camera.latest_frame()
    while error is None and time.monotonic() < deadline:
        time.sleep(0.02)
        _, error = camera.latest_frame()
    camera.stop()
    assert error is not None
    assert "camera unavailable" in error
