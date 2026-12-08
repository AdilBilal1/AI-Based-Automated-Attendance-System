"""OpenCV drawing helpers for the liveness page.

The helpers only annotate the in-memory frame copy; nothing is written to
disk.
"""

from __future__ import annotations

import cv2
import numpy as np

from src.liveness.combined import LivenessStatus
from src.liveness.service import FrameLivenessResult

_COLOURS = {
    LivenessStatus.VERIFIED: (0, 180, 0),
    LivenessStatus.PENDING: (0, 165, 255),
    LivenessStatus.REJECTED_SPOOF: (0, 0, 255),
    LivenessStatus.REJECTED_CHALLENGE: (0, 0, 255),
    LivenessStatus.REJECTED_MULTIPLE_FACES: (0, 0, 255),
    LivenessStatus.ERROR: (128, 0, 128),
}


def draw_liveness_result(
    frame: np.ndarray,
    result: FrameLivenessResult,
) -> np.ndarray:
    preview = frame.copy()
    if result.face is not None:
        x, y, width, height = result.face.box
        colour = _COLOURS.get(result.decision.status, (255, 255, 255))
        cv2.rectangle(preview, (x, y), (x + width, y + height), colour, 2)
        label = result.decision.status.value
        if result.passive is not None:
            label += f" live={result.passive.live_score:.2f}"
        cv2.putText(
            preview,
            label,
            (max(0, x), max(18, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            colour,
            2,
            cv2.LINE_AA,
        )
        if result.passive is not None:
            for index, probability in enumerate(result.passive.probabilities):
                class_y = y + height + 18 + index * 18
                cv2.putText(
                    preview,
                    f"class {index}: {probability:.2f}",
                    (max(0, x), min(preview.shape[0] - 4, class_y)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    colour,
                    1,
                    cv2.LINE_AA,
                )
    elif result.face_count > 1:
        cv2.putText(
            preview,
            f"{result.face_count} faces - rejected",
            (12, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )
    return preview
