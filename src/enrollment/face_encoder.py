"""YuNet detection + SFace embedding wrapper.

This module reuses the verified loaders and does not duplicate model code.
"""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass

import cv2
import numpy as np

from src.errors import FrameValidationError
from src.model_loader import load_sface, load_yunet


@dataclass(frozen=True)
class DetectedFace:
    x: float
    y: float
    width: float
    height: float
    score: float
    row: np.ndarray  # Full 15-value YuNet row, including 5 landmarks

    @property
    def box(self) -> tuple[int, int, int, int]:
        return (
            int(round(self.x)),
            int(round(self.y)),
            int(round(self.width)),
            int(round(self.height)),
        )


class FaceEncoder:
    """Detect faces and create 128-D SFace embeddings on CPU."""

    def __init__(
        self,
        detector: cv2.FaceDetectorYN,
        recognizer: cv2.FaceRecognizerSF,
        *,
        embedding_dimension: int = 128,
    ):
        self.detector = detector
        self.recognizer = recognizer
        self.embedding_dimension = int(embedding_dimension)
        # YuNet keeps the most recent input size on the detector object, so
        # concurrent detect() calls from two Streamlit sessions could make a
        # frame use another frame's size. Serialise model access; inference is
        # already CPU-bound and single-station.
        self._lock = threading.Lock()

    @classmethod
    def from_pretrained(
        cls,
        models_dir: str | os.PathLike[str] | None = None,
    ) -> "FaceEncoder":
        """Load the existing verified YuNet and SFace models."""
        return cls(load_yunet(models_dir), load_sface(models_dir))

    def detect(self, frame: np.ndarray) -> list[DetectedFace]:
        self._validate_frame(frame)
        height, width = frame.shape[:2]
        try:
            with self._lock:
                self.detector.setInputSize((int(width), int(height)))
                _, faces = self.detector.detect(frame)
        except cv2.error as exc:
            raise FrameValidationError(f"YuNet detection failed: {exc}") from exc

        if faces is None or len(faces) == 0:
            return []

        detected: list[DetectedFace] = []
        for row in faces:
            detected.append(
                DetectedFace(
                    x=float(row[0]),
                    y=float(row[1]),
                    width=float(row[2]),
                    height=float(row[3]),
                    score=float(row[14]),
                    row=np.asarray(row, dtype=np.float32).copy(),
                )
            )
        return detected

    def embed(self, frame: np.ndarray, face: DetectedFace) -> np.ndarray:
        """Align the face with SFace and return a validated (1, 128) embedding."""
        self._validate_frame(frame)
        if not isinstance(face, DetectedFace):
            raise FrameValidationError("face must be a DetectedFace")

        try:
            with self._lock:
                aligned = self.recognizer.alignCrop(frame, face.row)
        except cv2.error as exc:
            raise FrameValidationError(f"SFace alignment failed: {exc}") from exc

        if aligned is None or aligned.shape != (112, 112, 3):
            raise FrameValidationError(
                f"SFace alignment returned an unexpected shape: "
                f"{None if aligned is None else aligned.shape}"
            )

        try:
            with self._lock:
                feature = self.recognizer.feature(aligned)
        except cv2.error as exc:
            raise FrameValidationError(f"SFace feature extraction failed: {exc}") from exc

        if feature is None:
            raise FrameValidationError("SFace returned no embedding")
        vector = np.asarray(feature, dtype=np.float32)
        if vector.size != self.embedding_dimension:
            raise FrameValidationError(
                f"SFace returned {vector.size} values; expected "
                f"{self.embedding_dimension}"
            )
        vector = vector.reshape(1, self.embedding_dimension)
        if not np.all(np.isfinite(vector)):
            raise FrameValidationError("SFace returned non-finite embedding values")
        return vector

    @staticmethod
    def _validate_frame(frame: np.ndarray) -> None:
        if frame is None:
            raise FrameValidationError("Frame is missing")
        if not isinstance(frame, np.ndarray):
            raise FrameValidationError("Frame must be a NumPy array")
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise FrameValidationError(
                f"Frame must be HxWx3 BGR, got shape {frame.shape}"
            )
        if frame.dtype != np.uint8:
            raise FrameValidationError(
                f"Frame must be uint8 BGR, got dtype {frame.dtype}"
            )
        if frame.shape[0] < 2 or frame.shape[1] < 2:
            raise FrameValidationError("Frame is too small")
