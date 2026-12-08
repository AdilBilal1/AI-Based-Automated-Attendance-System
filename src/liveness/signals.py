"""Landmark-derived signals for active liveness challenges.

YuNet provides five landmarks per face: right eye, left eye, nose tip, right
mouth corner and left mouth corner. It does not provide eyelid contours, so a
true eye-aspect-ratio blink detector is not possible from the landmark set
alone. Instead, ``eye_openness`` measures high-frequency texture in small
patches around both eye centres with a Laplacian variance. It is a heuristic,
not a validated blink detector; it is used only as one active challenge and is
combined with the passive model.

``yaw_proxy`` is the nose-tip horizontal offset from the eye midpoint,
normalized by face width. Positive values point toward the right side of the
image/screen.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.enrollment.face_encoder import DetectedFace
from src.errors import LivenessChallengeError
from src.liveness.passive import validate_frame


@dataclass(frozen=True)
class FaceObservation:
    """One frame's active-liveness signals."""

    face_count: int
    yaw: float = 0.0
    eye_openness: float | None = None


def _landmarks(face: DetectedFace) -> tuple[float, float, float, float, float, float]:
    if not isinstance(face, DetectedFace):
        raise LivenessChallengeError("face must be a DetectedFace")
    row = np.asarray(face.row, dtype=np.float64).reshape(-1)
    if row.size < 15:
        raise LivenessChallengeError(
            f"YuNet row has {row.size} values; 15 are required for landmarks"
        )
    right_eye_x, right_eye_y = float(row[4]), float(row[5])
    left_eye_x, left_eye_y = float(row[6]), float(row[7])
    nose_x, nose_y = float(row[8]), float(row[9])
    values = (right_eye_x, right_eye_y, left_eye_x, left_eye_y, nose_x, nose_y)
    if not all(np.isfinite(value) for value in values):
        raise LivenessChallengeError("Face landmarks contain non-finite values")
    return values


def yaw_proxy(face: DetectedFace) -> float:
    """Normalized nose offset; positive means the nose is toward screen right."""
    right_eye_x, _, left_eye_x, _, nose_x, _ = _landmarks(face)
    if face.width <= 0:
        raise LivenessChallengeError("Face width must be positive")
    eye_mid_x = (right_eye_x + left_eye_x) / 2.0
    return float((nose_x - eye_mid_x) / float(face.width))


def eye_openness(frame: np.ndarray, face: DetectedFace) -> float | None:
    """Return a Laplacian-variance texture score for the two eye regions."""
    validate_frame(frame)
    right_eye_x, right_eye_y, left_eye_x, left_eye_y, _, _ = _landmarks(face)
    eye_distance = float(
        np.hypot(left_eye_x - right_eye_x, left_eye_y - right_eye_y)
    )
    if eye_distance < 4.0:
        return None

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape[:2]
    half_width = max(3, int(round(eye_distance * 0.38)))
    half_height = max(2, int(round(eye_distance * 0.22)))
    variances: list[float] = []

    for centre_x, centre_y in (
        (right_eye_x, right_eye_y),
        (left_eye_x, left_eye_y),
    ):
        x1 = max(0, int(round(centre_x)) - half_width)
        x2 = min(width, int(round(centre_x)) + half_width)
        y1 = max(0, int(round(centre_y)) - half_height)
        y2 = min(height, int(round(centre_y)) + half_height)
        if x2 - x1 < 4 or y2 - y1 < 3:
            continue
        patch = gray[y1:y2, x1:x2]
        variances.append(float(cv2.Laplacian(patch, cv2.CV_64F).var()))

    if not variances:
        return None
    return float(np.mean(variances))


def build_observation(frame: np.ndarray, face: DetectedFace) -> FaceObservation:
    return FaceObservation(
        face_count=1,
        yaw=yaw_proxy(face),
        eye_openness=eye_openness(frame, face),
    )
