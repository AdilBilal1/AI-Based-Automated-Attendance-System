"""Shared, cached Streamlit resources.

Every page used to declare its own ``@st.cache_resource`` helpers. Streamlit
keys resource caches per function, so moving from Registration to Recognition
loaded a second copy of the SFace model and opened a second webcam. On a
low-end laptop that doubled RAM use and usually made the second camera open
fail because the device was still held by the first page.

The helpers in this module are imported by every page, so the database
connection helper, the face encoder and the physical camera are shared for the
whole Streamlit process. Resources are still cached by Streamlit and are only
created on first use.
"""

from __future__ import annotations

import atexit
import threading

import streamlit as st

from src.config import resolve_db_path
from src.db.database import Database
from src.enrollment.face_encoder import FaceEncoder
from src.liveness.passive import PassiveLivenessDetector
from src.ui.threaded_camera import ThreadedCamera


class CameraManager:
    """Own exactly one physical camera at a time across all pages."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._camera: ThreadedCamera | None = None
        self._index: int | None = None

    def get(self, index: int = 0) -> ThreadedCamera:
        index = int(index)
        with self._lock:
            if self._camera is not None and self._index == index:
                return self._camera
            previous = self._camera
            if previous is not None:
                previous.stop()
            camera = ThreadedCamera(index)
            self._camera = camera
            self._index = index
            return camera

    def stop(self) -> None:
        with self._lock:
            camera = self._camera
            self._camera = None
            self._index = None
        if camera is not None:
            camera.stop()


@st.cache_resource(show_spinner=False)
def get_database() -> Database:
    database = Database(resolve_db_path())
    database.initialize()
    return database


@st.cache_resource(show_spinner=False)
def get_encoder() -> FaceEncoder:
    return FaceEncoder.from_pretrained()


@st.cache_resource(show_spinner=False)
def get_passive_detector() -> PassiveLivenessDetector:
    """Load MiniFASNetV2 once and share it between the liveness pages."""
    return PassiveLivenessDetector.from_pretrained()


@st.cache_resource(show_spinner=False)
def get_camera_manager() -> CameraManager:
    manager = CameraManager()
    atexit.register(manager.stop)
    return manager
