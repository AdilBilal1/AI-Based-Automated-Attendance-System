"""Passive anti-spoofing with the verified MiniFASNetV2 checkpoint.

Preprocessing follows the upstream Silent-Face-Anti-Spoofing pipeline:

1. Expand the detected face box by 2.7 around its centre.
2. Clip the expanded box to the frame.
3. Take the BGR crop and let the model resize it to 80x80.
4. Keep pixel values in 0..255; the upstream model does **not** divide by 255.

The model's class 1 is live. Classes 0 and 2 are the two fake classes. A high
live probability is evidence from a pretrained model, not proof that a
presentation is genuine.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.config import LivenessSettings
from src.enrollment.face_encoder import DetectedFace
from src.errors import LivenessModelError
from src.model_loader import MiniFASNetV2Model, SpoofPrediction, load_minifasnet

UPSTREAM_CROP_SCALE = 2.7


def validate_frame(frame: np.ndarray) -> None:
    if not isinstance(frame, np.ndarray):
        raise LivenessModelError("Frame must be a NumPy array")
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise LivenessModelError(
            f"Frame must be HxWx3 BGR, got shape {getattr(frame, 'shape', None)}"
        )
    if frame.dtype != np.uint8:
        raise LivenessModelError(f"Frame must be uint8, got {frame.dtype}")
    if frame.shape[0] < 2 or frame.shape[1] < 2:
        raise LivenessModelError("Frame is too small")


def crop_face_2_7(
    frame: np.ndarray,
    face: DetectedFace,
    *,
    scale: float = UPSTREAM_CROP_SCALE,
) -> np.ndarray:
    """Return the upstream 2.7-scale BGR face crop, clipped to the frame."""
    validate_frame(frame)
    if not isinstance(face, DetectedFace):
        raise LivenessModelError("face must be a DetectedFace")
    if scale <= 1.0:
        raise ValueError("scale must be greater than 1")
    if face.width <= 0 or face.height <= 0:
        raise LivenessModelError("Detected face has a non-positive size")

    height, width = frame.shape[:2]
    centre_x = face.x + face.width / 2.0
    centre_y = face.y + face.height / 2.0
    half_width = face.width * scale / 2.0
    half_height = face.height * scale / 2.0

    x1 = max(0, int(round(centre_x - half_width)))
    y1 = max(0, int(round(centre_y - half_height)))
    x2 = min(width, int(round(centre_x + half_width)))
    y2 = min(height, int(round(centre_y + half_height)))
    if x2 - x1 < 8 or y2 - y1 < 8:
        raise LivenessModelError(
            "Face crop is too small for MiniFASNet (minimum 8x8 pixels)."
        )

    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        raise LivenessModelError("Face crop is empty")
    return np.ascontiguousarray(crop)


@dataclass(frozen=True)
class PassiveLivenessResult:
    live_score: float
    spoof_score: float
    label: str
    label_index: int
    is_live: bool
    threshold: float
    probabilities: tuple[float, float, float]
    face_box: tuple[int, int, int, int]


class PassiveLivenessDetector:
    """CPU MiniFASNetV2 wrapper with explicit output validation."""

    def __init__(
        self,
        model: MiniFASNetV2Model,
        settings: LivenessSettings | None = None,
    ):
        self.model = model
        self.settings = settings or LivenessSettings()

    @classmethod
    def from_pretrained(
        cls,
        settings: LivenessSettings | None = None,
    ) -> "PassiveLivenessDetector":
        try:
            model = load_minifasnet()
        except Exception as exc:
            raise LivenessModelError(
                "Could not load the verified MiniFASNetV2 checkpoint. "
                "Do not download or substitute weights; run "
                "scripts/download_models.py only if the file is missing."
            ) from exc
        return cls(model, settings)

    def predict(
        self,
        frame: np.ndarray,
        face: DetectedFace,
        *,
        threshold: float | None = None,
    ) -> PassiveLivenessResult:
        live_threshold = (
            self.settings.passive_live_threshold
            if threshold is None
            else float(threshold)
        )
        if not 0.0 <= live_threshold <= 1.0:
            raise LivenessModelError("Passive threshold must be in [0, 1]")
        if (
            face.width < self.settings.min_face_width
            or face.height < self.settings.min_face_width
        ):
            raise LivenessModelError(
                f"Face is too small for passive checking "
                f"({face.width:.0f}x{face.height:.0f}px; minimum "
                f"{self.settings.min_face_width}px per side)."
            )

        crop = crop_face_2_7(frame, face)
        try:
            prediction = self.model.predict(crop, live_threshold=live_threshold)
        except Exception as exc:
            raise LivenessModelError(
                f"MiniFASNetV2 inference failed: {type(exc).__name__}: {exc}"
            ) from exc

        probabilities = self._validate_prediction(prediction, live_threshold)
        return PassiveLivenessResult(
            live_score=float(probabilities[1]),
            spoof_score=float(1.0 - probabilities[1]),
            label=prediction.label,
            label_index=int(prediction.label_index),
            is_live=bool(probabilities[1] >= live_threshold),
            threshold=float(live_threshold),
            probabilities=(
                float(probabilities[0]),
                float(probabilities[1]),
                float(probabilities[2]),
            ),
            face_box=face.box,
        )

    @staticmethod
    def _validate_prediction(
        prediction: SpoofPrediction,
        threshold: float,
    ) -> np.ndarray:
        probabilities = np.asarray(prediction.probabilities, dtype=np.float64)
        if probabilities.shape != (3,):
            raise LivenessModelError(
                f"MiniFASNet returned {probabilities.shape} probabilities; "
                "expected (3,)."
            )
        if not np.all(np.isfinite(probabilities)):
            raise LivenessModelError("MiniFASNet returned non-finite probabilities")
        if np.any(probabilities < 0.0) or np.any(probabilities > 1.0):
            raise LivenessModelError(
                "MiniFASNet probabilities must be in [0, 1]"
            )
        total = float(np.sum(probabilities))
        if not np.isclose(total, 1.0, atol=1e-4):
            raise LivenessModelError(
                f"MiniFASNet probabilities sum to {total:.6f}; expected 1.0"
            )
        expected_index = int(np.argmax(probabilities))
        if int(prediction.label_index) != expected_index:
            raise LivenessModelError(
                "MiniFASNet label index does not match the probability argmax"
            )
        if not np.isclose(
            float(prediction.live_score),
            float(probabilities[1]),
            atol=1e-5,
        ):
            raise LivenessModelError(
                "MiniFASNet live score does not match class-1 probability"
            )
        if bool(prediction.is_live) != bool(probabilities[1] >= threshold):
            raise LivenessModelError(
                "MiniFASNet live decision does not match the configured threshold"
            )
        return probabilities
