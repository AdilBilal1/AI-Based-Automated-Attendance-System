"""Pure OpenCV drawing for recognition results (no Streamlit dependency)."""

from __future__ import annotations

import cv2
import numpy as np

from src.recognition.matching import RecognitionStatus
from src.recognition.service import FaceRecognition, FrameRecognition

STATUS_COLORS: dict[RecognitionStatus, tuple[int, int, int]] = {
    RecognitionStatus.KNOWN: (40, 180, 40),
    RecognitionStatus.UNKNOWN: (0, 0, 255),
    RecognitionStatus.AMBIGUOUS: (0, 165, 255),
    RecognitionStatus.ERROR: (128, 128, 255),
}


def _put_label(
    image: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: tuple[int, int, int],
) -> None:
    cv2.putText(
        image,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 0),
        3,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        text,
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        1,
        cv2.LINE_AA,
    )


def draw_face_result(
    image: np.ndarray,
    result: FaceRecognition,
) -> None:
    x, y, w, h = result.face.box
    color = STATUS_COLORS[result.status]
    cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)

    if result.status is RecognitionStatus.KNOWN and result.student is not None:
        first = result.student.full_name
        second = f"{result.student.roll_number}  {result.best_score or 0.0:.3f}"
    elif result.status is RecognitionStatus.AMBIGUOUS:
        first = "Ambiguous"
        second = "not assigned"
    elif result.status is RecognitionStatus.ERROR:
        first = "Recognition error"
        second = ""
    else:
        first = "Unknown"
        second = (
            f"best {result.best_score:.3f}" if result.best_score is not None else ""
        )

    text_y = max(20, y - 8)
    _put_label(image, first, x, text_y, color)
    if second:
        _put_label(image, second, x, text_y + 20, color)


def draw_frame_result(
    frame: np.ndarray,
    result: FrameRecognition,
) -> np.ndarray:
    """Return a BGR preview with boxes and names; the frame is not saved."""
    preview = frame.copy()
    for face_result in result.faces:
        draw_face_result(preview, face_result)

    height = preview.shape[0]
    cv2.putText(
        preview,
        f"Enrolled: {result.student_count} students, "
        f"{result.template_count} templates",
        (12, max(20, height - 44)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        preview,
        f"threshold {result.threshold:.3f}  margin "
        f"{result.ambiguity_margin:.3f}  {result.latency_ms:.1f} ms",
        (12, max(20, height - 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    return preview
