"""Locally attached webcam access with clear failure messages."""

from __future__ import annotations

import cv2
import numpy as np

from src.errors import CameraError


class Webcam:
    """A small wrapper around ``cv2.VideoCapture``.

    The class never fabricates frames. If the camera cannot be opened or a
    frame cannot be read, it raises :class:`CameraError`.
    """

    def __init__(
        self,
        index: int = 0,
        *,
        width: int = 640,
        height: int = 480,
    ):
        if index < 0:
            raise ValueError("Camera index must be non-negative")
        self.index = int(index)
        self.width = int(width)
        self.height = int(height)
        self._capture: cv2.VideoCapture | None = None

    def open(self) -> "Webcam":
        if self._capture is not None and self._capture.isOpened():
            return self

        capture = cv2.VideoCapture(self.index)
        if not capture.isOpened():
            capture.release()
            # V4L2 is the common Linux backend. Try it explicitly if the
            # default backend failed, without changing the requested device.
            capture = cv2.VideoCapture(self.index, cv2.CAP_V4L2)

        if not capture.isOpened():
            capture.release()
            raise CameraError(
                f"Could not open camera index {self.index}. "
                "Check that a webcam is connected, that it is not in use by "
                "another application, and that the user has permission to "
                "access /dev/video*."
            )

        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._capture = capture
        return self

    def read(self) -> np.ndarray:
        if self._capture is None or not self._capture.isOpened():
            raise CameraError("Camera is not open. Call open() first.")
        ok, frame = self._capture.read()
        if not ok or frame is None or frame.size == 0:
            raise CameraError(
                "Camera opened but no frame could be read. "
                "Try unplugging/reconnecting the camera or use another index."
            )
        return frame

    def release(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    @property
    def is_open(self) -> bool:
        return self._capture is not None and self._capture.isOpened()

    def __enter__(self) -> "Webcam":
        return self.open()

    def __exit__(self, exc_type, exc, tb) -> None:
        self.release()
