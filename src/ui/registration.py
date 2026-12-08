"""Streamlit registration and deletion page.

The UI only calls the service layer. Model loading, database access and
encryption live under ``src/`` and can be tested without Streamlit.
"""

from __future__ import annotations

import atexit
from datetime import date

import cv2
import numpy as np
import streamlit as st

from src.config import EnrollmentSettings, resolve_db_path, resolve_key_path
from src.db.database import Database
from src.enrollment.face_encoder import FaceEncoder
from src.enrollment.quality import assess_face, prompt_for
from src.enrollment.service import (
    EnrollmentResult,
    EnrollmentService,
    EnrollmentSession,
    RegistrationInput,
    SampleResult,
)
from src.errors import ApplicationError
from src.security.embedding_cipher import EmbeddingCipher
from src.security.key_manager import key_location_warning
from src.ui.threaded_camera import ThreadedCamera

SESSION_KEY = "active_enrollment_session"
LAST_SAMPLE_KEY = "last_sample_result"
LAST_RESULT_KEY = "last_enrollment_result"


@st.cache_resource(show_spinner=False)
def _get_services() -> tuple[
    EnrollmentService, FaceEncoder, EnrollmentSettings, Database, str, str
]:
    database = Database(resolve_db_path())
    database.initialize()
    encoder = FaceEncoder.from_pretrained()
    key_path = resolve_key_path()
    cipher = EmbeddingCipher.from_key_file(key_path)
    settings = EnrollmentSettings()
    service = EnrollmentService(database, encoder, cipher, settings)
    return service, encoder, settings, database, str(database.path), str(key_path)


@st.cache_resource(show_spinner=False)
def _get_camera(index: int = 0) -> ThreadedCamera:
    camera = ThreadedCamera(index)
    atexit.register(camera.stop)
    return camera


def _draw_preview(
    frame: np.ndarray,
    faces,
    settings: EnrollmentSettings,
) -> tuple[np.ndarray, str | None, bool]:
    """Draw detection boxes and return (BGR preview, message, capture_ready)."""
    preview = frame.copy()
    message: str | None = None
    ready = False

    if len(faces) == 0:
        message = "No face detected. Center one face in the frame."
    elif len(faces) > 1:
        message = f"{len(faces)} faces detected. Only one person may be enrolled."
    else:
        report = assess_face(frame, faces[0], settings)
        ready = report.accepted
        message = report.reason_text

    for face in faces:
        x, y, w, h = face.box
        if len(faces) == 1:
            report = assess_face(frame, face, settings)
            color = (40, 180, 40) if report.accepted else (0, 165, 255)
        else:
            color = (0, 0, 255)
        cv2.rectangle(preview, (x, y), (x + w, y + h), color, 2)
        cv2.putText(
            preview,
            f"{face.score:.2f}",
            (x, max(20, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            1,
            cv2.LINE_AA,
        )

    return preview, message, ready


def _render_live_capture(
    service: EnrollmentService,
    encoder: FaceEncoder,
    settings: EnrollmentSettings,
    session: EnrollmentSession,
    camera: ThreadedCamera,
) -> None:
    st.subheader("Live enrollment")
    st.caption(
        "The box turns green when the face passes size, sharpness and "
        "lighting checks. Raw frames are processed in memory only."
    )

    prompt = prompt_for(session.sample_count)
    st.markdown(f"**Next pose: {prompt.title}** — {prompt.instruction}")

    progress_value = min(
        session.sample_count / settings.min_samples,
        1.0,
    )
    st.progress(
        progress_value,
        text=f"{session.sample_count} / {settings.min_samples} valid samples",
    )

    if not camera.is_running:
        camera.start()

    @st.fragment(run_every=0.25)
    def live_fragment() -> None:
        frame, camera_error = camera.latest_frame()
        if camera_error:
            st.error(camera_error)
            st.info(
                "If the server cannot access a camera, use the browser "
                "snapshot fallback below or run `scripts/enroll_cli.py` "
                "from a terminal on the laptop."
            )
            return
        if frame is None:
            st.info("Waiting for the first camera frame...")
            return

        try:
            faces = encoder.detect(frame)
        except ApplicationError as exc:
            st.error(f"Detection failed: {exc}")
            return

        preview, message, ready = _draw_preview(frame, faces, settings)
        st.image(
            cv2.cvtColor(preview, cv2.COLOR_BGR2RGB),
            channels="RGB",
            use_container_width=True,
        )

        if message:
            if ready:
                st.success(message)
            else:
                st.warning(message)

        if st.button(
            "Capture sample",
            type="primary",
            disabled=not ready or session.sample_count >= settings.max_samples,
            key="capture_sample_button",
        ):
            result = service.add_sample(session, frame)
            st.session_state[LAST_SAMPLE_KEY] = result
            st.rerun()

    live_fragment()

    result: SampleResult | None = st.session_state.get(LAST_SAMPLE_KEY)
    if result is not None:
        if result.accepted:
            st.success(f"Accepted. {result.sample_count} valid sample(s) captured.")
        else:
            st.error(result.reason)

    if session.sample_count >= settings.min_samples:
        st.success(
            f"Minimum of {settings.min_samples} samples reached. "
            "You can save the enrollment or capture more."
        )
        if st.button("Save enrollment", type="primary", key="save_enrollment_button"):
            try:
                saved: EnrollmentResult = service.finalize(session)
            except ApplicationError as exc:
                st.error(str(exc))
            else:
                camera.stop()
                st.session_state.pop(SESSION_KEY, None)
                st.session_state.pop(LAST_SAMPLE_KEY, None)
                st.session_state[LAST_RESULT_KEY] = saved
                st.rerun()

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Retry camera", key="retry_camera_button"):
            camera.stop()
            camera.start()
            st.rerun()
    with col2:
        if st.button("Cancel enrollment", key="cancel_enrollment_button"):
            service.cancel_session(session)
            camera.stop()
            st.session_state.pop(SESSION_KEY, None)
            st.session_state.pop(LAST_SAMPLE_KEY, None)
            st.rerun()

    # Browser-camera fallback for systems where the Python process cannot
    # access the server's webcam. It uses the same service path.
    with st.expander("Camera fallback: browser snapshot"):
        st.caption(
            "Use this only if the live server camera is unavailable. "
            "The snapshot is processed in memory and is not saved."
        )
        uploaded = st.camera_input("Take a browser snapshot", key="browser_snapshot")
        if uploaded is not None and st.button(
            "Use this browser snapshot",
            key="use_browser_snapshot_button",
        ):
            data = np.frombuffer(uploaded.getvalue(), dtype=np.uint8)
            browser_frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if browser_frame is None:
                st.error("Could not decode the browser snapshot.")
            else:
                result = service.add_sample(session, browser_frame)
                st.session_state[LAST_SAMPLE_KEY] = result
                st.rerun()


def _render_registration_tab(
    service: EnrollmentService,
    encoder: FaceEncoder,
    settings: EnrollmentSettings,
) -> None:
    st.markdown(
        "Register a student, then capture at least "
        f"**{settings.min_samples}** valid face samples. "
        "Only encrypted SFace embeddings are stored; raw face images are not."
    )

    saved: EnrollmentResult | None = st.session_state.get(LAST_RESULT_KEY)
    if saved is not None:
        st.success(
            f"Saved {saved.full_name} ({saved.roll_number}) with "
            f"{saved.embedding_count} encrypted embeddings. "
            f"Student ID: {saved.student_id}."
        )

    session: EnrollmentSession | None = st.session_state.get(SESSION_KEY)

    if session is None:
        with st.form("student_registration_form"):
            full_name = st.text_input("Full name", max_chars=120)
            roll_number = st.text_input(
                "University roll number",
                max_chars=64,
                help="Roll numbers are unique and case-insensitive.",
            )
            course = st.text_input("Course", max_chars=120)
            registration_date = st.date_input(
                "Registration date",
                value=date.today(),
                max_value=date.today(),
            )
            st.markdown("**Biometric consent**")
            st.caption(settings.retention_policy)
            consent = st.checkbox(
                "I have explained the biometric processing and the student "
                "explicitly consents to enrollment and storage.",
                value=False,
            )
            submitted = st.form_submit_button("Start enrollment", type="primary")

        if submitted:
            try:
                registration = RegistrationInput(
                    full_name=full_name,
                    roll_number=roll_number,
                    course=course,
                    registration_date=registration_date,
                    consent_given=consent,
                )
                new_session = service.start_session(registration)
            except ApplicationError as exc:
                st.error(str(exc))
            else:
                st.session_state[SESSION_KEY] = new_session
                st.session_state.pop(LAST_SAMPLE_KEY, None)
                st.session_state[LAST_RESULT_KEY] = None
                st.rerun()
        return

    registration = session.registration
    st.info(
        f"Enrolling **{registration.full_name}** ({registration.roll_number}) "
        f"for **{registration.course}**."
    )
    camera = _get_camera(0)
    _render_live_capture(service, encoder, settings, session, camera)


def _render_delete_tab(service: EnrollmentService) -> None:
    st.subheader("Delete a student")
    st.warning(
        "Deletion removes the student row, consent record and all face "
        "embeddings. This cannot be undone; the student would need to "
        "enroll again."
    )

    try:
        summaries = service.list_summaries()
    except ApplicationError as exc:
        st.error(str(exc))
        return

    if not summaries:
        st.info("No registered students yet.")
        return

    st.dataframe(
        [
            {
                "Student ID": item.id,
                "Name": item.full_name,
                "Roll number": item.roll_number,
                "Course": item.course,
                "Registered": item.registration_date,
                "Embeddings": item.embedding_count,
                "Consent date": item.consent_date or "Missing",
            }
            for item in summaries
        ],
        hide_index=True,
        use_container_width=True,
    )

    with st.form("delete_student_form"):
        roll_number = st.text_input("Roll number to delete")
        confirmed = st.checkbox(
            "I confirm that the student requested deletion or the retention "
            "period has ended."
        )
        submitted = st.form_submit_button("Delete student and embeddings")

    if submitted:
        if not confirmed:
            st.error("Confirm the deletion first.")
            return
        try:
            deleted = service.delete_student_by_roll(roll_number)
        except ApplicationError as exc:
            st.error(str(exc))
        else:
            st.success(
                f"Deleted {deleted.roll_number} and "
                f"{deleted.embeddings_deleted} encrypted embedding(s)."
            )
            st.rerun()


def render() -> None:
    st.title("Student registration and face enrollment")
    st.caption(
        "Phase 2 · encrypted SFace enrollment · no attendance or "
        "anti-spoofing decisions are made on this page."
    )

    with st.spinner("Loading verified YuNet/SFace models and database..."):
        try:
            service, encoder, settings, _database, db_path, key_path = _get_services()
        except Exception as exc:
            st.error(
                "Could not initialize the registration service. "
                f"{type(exc).__name__}: {exc}"
            )
            st.stop()
            return

    warning = key_location_warning(key_path)
    if warning:
        st.warning(warning)

    with st.sidebar:
        st.header("System")
        st.write(f"Database: `{db_path}`")
        st.write(f"Encryption key: `{key_path}`")
        st.write(f"Models: YuNet + SFace (CPU)")
        st.write(f"Minimum samples: {settings.min_samples}")
        st.divider()
        st.subheader("Privacy")
        st.write(
            "Raw frames exist only in memory. Embeddings are encrypted at "
            "rest with a key stored outside the database. The key file is "
            "not committed to Git."
        )
        st.write(
            "This phase does not use MiniFASNet for an anti-spoofing "
            "decision; liveness is a later phase."
        )

    registration_tab, deletion_tab = st.tabs(["Register and enroll", "Delete student"])
    with registration_tab:
        _render_registration_tab(service, encoder, settings)
    with deletion_tab:
        _render_delete_tab(service)
