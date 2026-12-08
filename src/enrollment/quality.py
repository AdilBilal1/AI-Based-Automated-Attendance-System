"""Enrollment image quality gates and guided prompts."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from src.config import EnrollmentSettings
from src.enrollment.face_encoder import DetectedFace


@dataclass(frozen=True)
class QualityReport:
    accepted: bool
    reasons: tuple[str, ...]
    face_width: int
    face_height: int
    blur_variance: float
    brightness: float
    detection_score: float

    @property
    def reason_text(self) -> str:
        return " ".join(self.reasons) if self.reasons else "Ready to capture."


def assess_face(
    frame: np.ndarray,
    face: DetectedFace,
    settings: EnrollmentSettings,
) -> QualityReport:
    """Check size, detection confidence, sharpness and exposure.

    A face can be rejected for several reasons at once. The returned metrics
    are for user guidance; they are not anti-spoofing evidence.
    """
    height, width = frame.shape[:2]
    x0 = max(0, min(width - 1, int(round(face.x))))
    y0 = max(0, min(height - 1, int(round(face.y))))
    x1 = max(x0 + 1, min(width, int(round(face.x + face.width))))
    y1 = max(y0 + 1, min(height, int(round(face.y + face.height))))
    crop = frame[y0:y1, x0:x1]

    if crop.size == 0:
        return QualityReport(
            accepted=False,
            reasons=("Face crop is empty.",),
            face_width=0,
            face_height=0,
            blur_variance=0.0,
            brightness=0.0,
            detection_score=face.score,
        )

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    blur_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    face_width = int(round(face.width))
    face_height = int(round(face.height))

    reasons: list[str] = []
    if face.score < settings.min_detection_score:
        reasons.append("Face confidence is too low; face the camera directly.")
    if (
        face_width < settings.min_face_width
        or face_height < settings.min_face_height
    ):
        reasons.append(
            f"Face is too small; move closer "
            f"(minimum {settings.min_face_width}px wide and "
            f"{settings.min_face_height}px high)."
        )
    if blur_variance < settings.min_blur_variance:
        reasons.append("Face is blurry; hold still and clean the camera lens.")
    if brightness < settings.min_brightness:
        reasons.append("Face is too dark; add light from the front.")
    elif brightness > settings.max_brightness:
        reasons.append("Face is too bright; reduce direct light or glare.")

    return QualityReport(
        accepted=not reasons,
        reasons=tuple(reasons),
        face_width=face_width,
        face_height=face_height,
        blur_variance=blur_variance,
        brightness=brightness,
        detection_score=face.score,
    )


@dataclass(frozen=True)
class CapturePrompt:
    title: str
    instruction: str


CAPTURE_PROMPTS: tuple[CapturePrompt, ...] = (
    CapturePrompt("Front, neutral", "Look straight at the camera with a neutral expression."),
    CapturePrompt("Front, neutral again", "Keep facing forward; relax your shoulders."),
    CapturePrompt("Turn slightly left", "Turn your head a little to your left."),
    CapturePrompt("Turn slightly right", "Turn your head a little to your right."),
    CapturePrompt("Look slightly up", "Tilt your face slightly upward."),
    CapturePrompt("Look slightly down", "Tilt your face slightly downward."),
    CapturePrompt("Smile", "Give a natural smile."),
    CapturePrompt("Move closer", "Stay centered and move a little closer to the camera."),
    CapturePrompt("Change lighting", "Angle your face slightly and use a different light direction."),
    CapturePrompt("Front, final sample", "Return to a neutral frontal pose for the last sample."),
)


def prompt_for(index: int) -> CapturePrompt:
    """Return a prompt for the next sample, cycling if needed."""
    if not CAPTURE_PROMPTS:
        raise RuntimeError("No capture prompts are configured")
    return CAPTURE_PROMPTS[index % len(CAPTURE_PROMPTS)]
