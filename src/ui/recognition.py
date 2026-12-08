"""Streamlit real-time recognition page.

All matching logic lives in ``src.recognition``. This module only renders
results and handles the camera. It never records attendance and never saves
frames or face images.
"""

from __future__ import annotations

import atexit

import cv2
import numpy as np
import streamlit as st

from src.config import (
    RecognitionSettings,
    resolve_db_path,
    resolve_key_path,
)
from src.db.database import Database
from src.enrollment.face_encoder import FaceEncoder
from src.errors import ApplicationError, KeyManagementError
from src.recognition.service import FrameRecognition, RecognitionService
from src.recognition.visualize import draw_frame_result
from src.security.embedding_cipher import EmbeddingCipher
from src.security.key_manager import key_location_warning
from src.ui.threaded_camera import ThreadedCamera

CAMERA_ENABLED_KEY = "recognition_camera_enabled"


@st.cache_resource(show_spinner=False)
def _get_services() -> tuple[
    RecognitionService, RecognitionSettings, Database, str, str, str | None
]:
    database = Database(resolve_db_path())
    database.initialize()
    encoder = FaceEncoder.from_pretrained()
    key_path = resolve_key_path()
    # Do not silently create a new key: a fresh key cannot decrypt existing
    # enrollments, and it would hide the real problem. A missing key is only
    # tolerated while there are no templates; the service raises a clear error
    # as soon as an enrolled template needs decrypting.
    key_error: str | None = None
    try:
        cipher = EmbeddingCipher.from_key_file(key_path, create=False)
    except KeyManagementError as exc:
        cipher = None
        key_error = str(exc)
    settings = RecognitionSettings.from_env()
    service = RecognitionService(database, encoder, cipher, settings)
    return (
        service,
        settings,
        database,
        str(database.path),
        str(key_path),
        key_error,
    )


@st.cache_resource(show_spinner=False)
def _get_camera(index: int = 0) -> ThreadedCamera:
    camera = ThreadedCamera(index)
    atexit.register(camera.stop)
    return camera


def _results_rows(result: FrameRecognition) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for index, face in enumerate(result.faces, start=1):
        rows.append(
            {
                "Face": index,
                "Status": face.status.value,
                "Name": face.student.full_name if face.student else "-",
                "Roll number": face.student.roll_number if face.student else "-",
                "Score": (
                    f"{face.best_score:.3f}" if face.best_score is not None else "-"
                ),
                "Note": face.reason,
            }
        )
    return rows


def _render_live(
    service: RecognitionService,
    camera: ThreadedCamera,
    threshold: float,
    ambiguity_margin: float,
) -> None:
    if st.session_state.get(CAMERA_ENABLED_KEY, True):
        if not camera.is_running:
            camera.start()
    else:
        st.info("Camera is stopped. Click **Retry camera** to resume.")
        return

    @st.fragment(run_every=0.25)
    def live_fragment() -> None:
        frame, camera_error = camera.latest_frame()
        if camera_error:
            st.error(camera_error)
            st.info(
                "The server process could not read the webcam. Use the browser "
                "snapshot fallback below, or run `scripts/recognize_cli.py` "
                "from a graphical terminal."
            )
            return
        if frame is None:
            st.info("Waiting for the first camera frame...")
            return

        try:
            result = service.recognize_frame(
                frame,
                threshold=threshold,
                ambiguity_margin=ambiguity_margin,
            )
        except ApplicationError as exc:
            st.error(f"Recognition failed: {exc}")
            return

        preview = draw_frame_result(frame, result)
        st.image(
            cv2.cvtColor(preview, cv2.COLOR_BGR2RGB),
            channels="RGB",
            use_container_width=True,
        )

        if not result.faces:
            st.info("No face detected. Ask one or more people to face the camera.")
        else:
            known = sum(1 for face in result.faces if face.status.value == "known")
            unknown = sum(1 for face in result.faces if face.status.value == "unknown")
            ambiguous = sum(
                1 for face in result.faces if face.status.value == "ambiguous"
            )
            errors = sum(1 for face in result.faces if face.status.value == "error")
            st.caption(
                f"{len(result.faces)} face(s): {known} known, {unknown} unknown, "
                f"{ambiguous} ambiguous, {errors} error(s). "
                f"Frame recognition took {result.latency_ms:.1f} ms."
            )
            st.dataframe(
                _results_rows(result),
                hide_index=True,
                use_container_width=True,
            )

    live_fragment()

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Retry camera", key="recognition_retry_camera"):
            st.session_state[CAMERA_ENABLED_KEY] = True
            camera.stop()
            camera.start()
            st.rerun()
    with col2:
        if st.button("Stop camera", key="recognition_stop_camera"):
            st.session_state[CAMERA_ENABLED_KEY] = False
            camera.stop()
            st.rerun()


def render() -> None:
    st.title("Real-time face recognition")
    st.caption(
        "Phase 3 · cosine matching against encrypted Phase 2 enrollments · "
        "no attendance is recorded and no liveness/anti-spoofing decision is made."
    )

    with st.spinner("Loading verified YuNet/SFace models and enrolled templates..."):
        try:
            (
                service,
                settings,
                _database,
                db_path,
                key_path,
                key_error,
            ) = _get_services()
            templates = service.load_templates(force=False)
        except Exception as exc:
            st.error(
                "Could not initialize recognition. "
                f"{type(exc).__name__}: {exc}"
            )
            st.stop()
            return

    warning = key_location_warning(key_path)
    if warning:
        st.warning(warning)

    with st.sidebar:
        st.header("Recognition policy")
        threshold = st.slider(
            "Cosine similarity threshold",
            min_value=0.0,
            max_value=1.0,
            value=float(settings.threshold),
            step=0.001,
            help=(
                "A face is accepted only when its best student score is at or "
                "above this value. The default is an uncalibrated starting "
                "point; calibrate it on consented validation data."
            ),
        )
        ambiguity_margin = st.slider(
            "Ambiguity margin",
            min_value=0.0,
            max_value=0.5,
            value=float(settings.ambiguity_margin),
            step=0.005,
            help=(
                "If the best two students are closer than this, the face is "
                "reported as Ambiguous instead of being assigned to one."
            ),
        )
        if st.button("Reload enrolled faces", key="recognition_reload_templates"):
            try:
                templates = service.reload_templates()
            except ApplicationError as exc:
                st.error(str(exc))
            else:
                st.success(
                    f"Loaded {templates.student_count} students, "
                    f"{templates.template_count} templates."
                )
                st.rerun()

        st.divider()
        st.subheader("System")
        st.write(f"Database: `{db_path}`")
        st.write(f"Encryption key: `{key_path}`")
        st.write(
            f"Enrolled: {templates.student_count} students, "
            f"{templates.template_count} templates"
        )
        if key_error:
            st.info(
                "The encryption key is not available yet. This is harmless "
                "while no students are enrolled; enroll a student first or "
                "restore the original key."
            )
        st.write("Models: YuNet + SFace (CPU)")
        st.divider()
        st.caption(
            "The threshold default (0.363) is OpenCV's SFace example value. "
            "It has not been validated for this project. See "
            "docs/RECOGNITION.md for calibration and evaluation."
        )

    if templates.is_empty:
        st.warning(
            "No enrolled students were found. Register students on the "
            "**Registration** page first; recognition will not assign names "
            "until at least one consented student has encrypted embeddings."
        )
        return

    camera = _get_camera(0)
    _render_live(service, camera, threshold, ambiguity_margin)

    with st.expander("Camera fallback: browser snapshot"):
        st.caption(
            "Use this if the server cannot access a webcam. The snapshot is "
            "processed in memory and is not saved."
        )
        uploaded = st.camera_input(
            "Take a browser snapshot", key="recognition_browser_snapshot"
        )
        if uploaded is not None and st.button(
            "Recognize this snapshot",
            key="recognition_use_snapshot",
        ):
            data = np.frombuffer(uploaded.getvalue(), dtype=np.uint8)
            browser_frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if browser_frame is None:
                st.error("Could not decode the browser snapshot.")
            else:
                try:
                    result = service.recognize_frame(
                        browser_frame,
                        threshold=threshold,
                        ambiguity_margin=ambiguity_margin,
                    )
                except ApplicationError as exc:
                    st.error(f"Recognition failed: {exc}")
                else:
                    preview = draw_frame_result(browser_frame, result)
                    st.image(
                        cv2.cvtColor(preview, cv2.COLOR_BGR2RGB),
                        channels="RGB",
                        use_container_width=True,
                    )
                    if result.faces:
                        st.dataframe(
                            _results_rows(result),
                            hide_index=True,
                            use_container_width=True,
                        )
                    else:
                        st.info("No face was detected in the snapshot.")
