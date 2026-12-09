"""Background webcam reader for the Streamlit live preview.

Streamlit reruns the page script frequently, so the camera must not be opened
and closed on every rerun. This thread keeps only the latest frame in memory.

The reader is deliberately throttled to ``target_fps`` instead of busy-spinning
on ``read()``. On low-end laptops a tight read loop keeps a CPU core awake for
no benefit, because the UI only samples the latest frame a few times a second.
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
        target_fps: float = 30.0,
    ):
        if target_fps <= 0:
            raise ValueError("target_fps must be positive")
        self.index = int(index)
        self.target_fps = float(target_fps)
        self._camera_factory = camera_factory
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._latest: np.ndarray | None = None
        self._error: str | None = None
        self._last_frame_at: float | None = None
        self._frame_id = 0

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            # Create a fresh event for every run. Reusing one event would let
            # a late-stopping reader be resurrected by the next start().
            stop_event = threading.Event()
            self._stop_event = stop_event
            self._latest = None
            self._error = None
            self._last_frame_at = None
            self._thread = threading.Thread(
                target=self._run,
                args=(stop_event,),
                name=f"webcam-{self.index}",
                daemon=True,
            )
            self._thread.start()

    def _run(self, stop_event: threading.Event) -> None:
        interval = 1.0 / self.target_fps
        try:
            with self._camera_factory(self.index) as camera:
                while not stop_event.is_set():
                    frame_started = time.monotonic()
                    frame = camera.read()
                    with self._lock:
                        self._latest = frame
                        self._last_frame_at = frame_started
                        self._frame_id += 1
                        self._error = None
                    remaining = interval - (time.monotonic() - frame_started)
                    if remaining > 0:
                        # wait() wakes immediately on stop, unlike sleep().
                        stop_event.wait(remaining)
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

    def snapshot(self) -> tuple[np.ndarray | None, str | None, int]:
        """Return the latest frame plus a monotonically increasing frame id.

        Callers can use the id to skip recomputing inference for a frame they
        have already processed.
        """
        with self._lock:
            frame = None if self._latest is None else self._latest.copy()
            return frame, self._error, int(self._frame_id)

    def stop(self) -> None:
        with self._lock:
            self._stop_event.set()
            thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        with self._lock:
            if thread is self._thread and (thread is None or not thread.is_alive()):
                self._thread = None
                self._latest = None
                self._last_frame_at = None

    @property
    def is_running(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive()

    @property
    def last_frame_at(self) -> float | None:
        with self._lock:
            return self._last_frame_at

    @property
    def frame_id(self) -> int:
        with self._lock:
            return int(self._frame_id)
