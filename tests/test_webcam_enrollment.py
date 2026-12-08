"""Webcam-flow tests that do not require physical camera hardware.

The real device is not opened here. These tests exercise the same capture and
threading code paths with deterministic frame sources, so CI/headless systems
can run them. The actual webcam was probed separately and its status is
reported in the task summary.
"""

from __future__ import annotations

import time

import numpy as np

from src.errors import CameraError
from src.ui.threaded_camera import ThreadedCamera


class FakeFrameSource:
    def __init__(self, frame: np.ndarray, count: int = 10):
        self.frame = frame
        self.count = count

    def read(self) -> np.ndarray:
        return self.frame.copy()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


class FailingFrameSource:
    def __init__(self, index: int):
        self.index = index

    def __enter__(self):
        raise CameraError("Test camera unavailable")

    def __exit__(self, exc_type, exc, tb) -> None:
        return None


def test_webcam_style_capture_flow(service, registration, source_frame) -> None:
    # Simulates a webcam delivering ten frames to the service. The frames are
    # real photographs and the embeddings come from the real SFace model.
    fake_webcam = FakeFrameSource(source_frame)
    session = service.start_session(registration)
    for _ in range(10):
        result = service.add_sample(session, fake_webcam.read())
        assert result.accepted, result.reason
    saved = service.finalize(session)
    assert saved.embedding_count == 10


def test_threaded_camera_latest_frame(source_frame) -> None:
    camera = ThreadedCamera(
        camera_factory=lambda index: FakeFrameSource(source_frame)
    )
    try:
        camera.start()
        deadline = time.monotonic() + 2.0
        frame = None
        while time.monotonic() < deadline:
            frame, error = camera.latest_frame()
            assert error is None
            if frame is not None:
                break
            time.sleep(0.02)
        assert frame is not None
        assert frame.shape == source_frame.shape
    finally:
        camera.stop()
    assert not camera.is_running


def test_threaded_camera_reports_open_failure() -> None:
    camera = ThreadedCamera(camera_factory=FailingFrameSource)
    try:
        camera.start()
        deadline = time.monotonic() + 2.0
        error = None
        while time.monotonic() < deadline:
            _, error = camera.latest_frame()
            if error:
                break
            time.sleep(0.02)
        assert error is not None
        assert "unavailable" in error.lower()
    finally:
        camera.stop()
