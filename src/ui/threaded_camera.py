"""Background webcam reader for the Streamlit live preview.

Streamlit reruns the page script frequently, so the camera must not be opened
and closed on every rerun. This thread keeps only the latest frame in memory.
"""

from __future__ import annotations

import threading
import time
from typing import Callable

import numpy as np

from src.enrollment.camera import Webcam
from src.errors import CameraError


class ThreadedCamera:
    def __init__(
        self,
        index: int = 0,
        *,
        camera_factory: Callable[..., Webcam] = Webcam,
    ):
        self.index = int(index)
        self._camera_factory = camera_factory
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._latest: np.ndarray | None = None
        self._error: str | None = None
        self._last_frame_at: float | None = None

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._latest = None
            self._error = None
            self._thread = threading.Thread(
                target=self._run,
                name=f"webcam-{self.index}",
                daemon=True,
            )
            self._thread.start()

    def _run(self) -> None:
        try:
            with self._camera_factory(self.index) as camera:
                while not self._stop_event.is_set():
                    frame = camera.read()
                    with self._lock:
                        self._latest = frame
                        self._last_frame_at = time.monotonic()
                        self._error = None
                    time.sleep(0.01)
        except CameraError as exc:
            with self._lock:
                self._error = str(exc)
        except Exception as exc:  # never let a camera thread kill the UI
            with self._lock:
                self._error = f"Camera thread failed: {type(exc).__name__}: {exc}"

    def latest_frame(self) -> tuple[np.ndarray | None, str | None]:
        with self._lock:
            frame = None if self._latest is None else self._latest.copy()
            return frame, self._error

    def stop(self) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        self._thread = None
        with self._lock:
            self._latest = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def last_frame_at(self) -> float | None:
        with self._lock:
            return self._last_frame_at
