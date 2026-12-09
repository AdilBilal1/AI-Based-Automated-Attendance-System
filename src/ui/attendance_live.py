"""Streamlit page for Phase 5 live attendance marking.

Rendering only. All liveness, recognition, consent and attendance rules live
in ``src.liveness``, ``src.recognition`` and ``src.attendance``. Ordinary
recognition users cannot modify attendance records from this page.
"""

from __future__ import annotations

import cv2
import numpy as np
import streamlit as st

from src.attendance.service import (
    AttendanceMarkOutcome,
    AttendanceMarkStatus,
    AttendanceService,
)
from src.config import (
    LivenessSettings,
    RecognitionSettings,
    resolve_key_path,
)
from src.errors import ApplicationError, KeyManagementError
from src.liveness.service import LivenessService
from src.liveness.visualize import draw_liveness_result
from src.recognition.service import RecognitionService
from src.security.embedding_cipher import EmbeddingCipher
from src.ui.resources import (
    get_camera_manager,
    get_database,
    get_encoder,
    get_passive_detector,
)
from src.ui.threaded_camera import ThreadedCamera

CAMERA_ENABLED_KEY = "attendance_camera_enabled"
LAST_OUTCOME_KEY = "attendance_last_outcome"


@st.cache_resource(show_spinner=False)
def _get_services() -> tuple[
    AttendanceService,
    LivenessService,
    RecognitionService,
    LivenessSettings,
    RecognitionSettings,
    str | None,
]:
    database = get_database()
    encoder = get_encoder()

    liveness_settings = LivenessSettings.from_env()
    passive_detector = get_passive_detector()
    liveness_service = LivenessService(encoder, passive_detector, liveness_settings)

    key_error: str | None = None
    try:
        cipher = EmbeddingCipher.from_key_file(resolve_key_path(), create=False)
    except KeyManagementError as exc:
        cipher = None
        key_error = str(exc)

    recognition_settings = RecognitionSettings.from_env()
    recognition_service = RecognitionService(
        database, encoder, cipher, recognition_settings
    )
    attendance_service = AttendanceService(database)
    return (
        attendance_service,
        liveness_service,
        recognition_service,
        liveness_settings,
        recognition_settings,
        key_error,
    )


def _render_outcome(outcome: AttendanceMarkOutcome) -> None:
    status = outcome.status
    if status is AttendanceMarkStatus.PRESENT:
        st.success(
            f"**Present** — {outcome.student_name} ({outcome.roll_number}) "
            f"recorded at {outcome.attendance.marked_at if outcome.attendance else ''}."
        )
    elif status is AttendanceMarkStatus.ALREADY_RECORDED:
        st.info(
            f"**Already recorded** — {outcome.student_name} "
            f"({outcome.roll_number}): {outcome.message}"
        )
    elif status is AttendanceMarkStatus.UNKNOWN_PERSON:
        st.warning("**Unknown person** — No matching enrolled student found.")
    elif status is AttendanceMarkStatus.AMBIGUOUS_IDENTITY:
        st.warning(
            "**Ambiguous identity** — Multiple candidates are too close in score."
        )
    elif status is AttendanceMarkStatus.LIVENESS_FAILED:
        st.error(f"**Liveness verification failed** — {outcome.message}")
    elif status is AttendanceMarkStatus.NO_ACTIVE_SESSION:
        st.warning("**No active session** — Ask an administrator to start a session.")
    elif status is AttendanceMarkStatus.SESSION_CLOSED:
        st.warning("**Session closed** — Attendance cannot be marked for closed sessions.")
    elif status is AttendanceMarkStatus.CONSENT_REQUIRED:
        st.warning(
            "**Consent required** — Student biometric consent is absent or withdrawn."
        )
    elif status is AttendanceMarkStatus.MULTIPLE_FACES:
        st.warning(f"**Multiple faces** — {outcome.message}")
    elif status is AttendanceMarkStatus.LIVENESS_PENDING:
        st.info(f"Liveness check in progress: {outcome.message}")
    elif status is AttendanceMarkStatus.NO_FACE:
        st.info("Position one face clearly in front of the camera.")
    else:
        st.error(outcome.message)


def _render_live_camera(
    attendance_service: AttendanceService,
    liveness_service: LivenessService,
    recognition_service: RecognitionService,
    camera: ThreadedCamera,
    session_id: int,
    passive_threshold: float,
    recognition_threshold: float,
    ambiguity_margin: float,
) -> None:
    if not st.session_state.get(CAMERA_ENABLED_KEY, True):
        st.info("Camera is stopped. Click **Start / Retry camera** to resume.")
        return
    if not camera.is_running:
        camera.start()

    @st.fragment(run_every=0.25)
    def live_fragment() -> None:
        frame, camera_error = camera.latest_frame()
        if camera_error:
            st.error(f"**Camera unavailable** — {camera_error}")
            st.info(
                "Use the browser snapshot fallback below, or ask an administrator "
                "to record attendance manually."
            )
            return
        if frame is None:
            st.info("Waiting for the first camera frame...")
            return

        try:
            outcome = attendance_service.mark_from_frame(
                session_id,
                frame,
                liveness_service=liveness_service,
                recognition_service=recognition_service,
                passive_threshold=passive_threshold,
                recognition_threshold=recognition_threshold,
                ambiguity_margin=ambiguity_margin,
            )
        except ApplicationError as exc:
            st.error(f"Attendance check error: {exc}")
            return

        st.session_state[LAST_OUTCOME_KEY] = outcome
        if outcome.liveness is not None:
            preview = draw_liveness_result(frame, outcome.liveness)
        else:
            preview = frame

        st.image(
            cv2.cvtColor(preview, cv2.COLOR_BGR2RGB),
            channels="RGB",
            width="stretch",
        )
        _render_outcome(outcome)

        if outcome.liveness is not None:
            active = outcome.liveness.active
            col1, col2, col3 = st.columns(3)
            with col1:
                score = (
                    f"{outcome.liveness.passive.live_score:.3f}"
                    if outcome.liveness.passive is not None
                    else "n/a"
                )
                st.metric("Passive live score", score)
            with col2:
                st.metric(
                    "Active challenge",
                    f"{min(active.challenge_index + 1, active.challenge_count)}"
                    f"/{active.challenge_count}",
                )
            with col3:
                st.metric(
                    "Time remaining",
                    f"{active.time_remaining_seconds:.1f}s",
                )
            st.caption(f"Challenge instruction: **{active.instruction}**")

    live_fragment()


def _render_snapshot_fallback(
    attendance_service: AttendanceService,
    liveness_service: LivenessService,
    recognition_service: RecognitionService,
    session_id: int,
    passive_threshold: float,
    recognition_threshold: float,
    ambiguity_margin: float,
) -> None:
    st.subheader("Browser camera snapshot")
    snapshot = st.camera_input(
        "Capture a frame for attendance verification",
        key="attendance_snapshot_input",
    )
    if snapshot is None:
        return
    raw = np.frombuffer(snapshot.getvalue(), dtype=np.uint8)
    frame = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if frame is None:
        st.error("Could not decode the captured image.")
        return

    try:
        outcome = attendance_service.mark_from_frame(
            session_id,
            frame,
            liveness_service=liveness_service,
            recognition_service=recognition_service,
            passive_threshold=passive_threshold,
            recognition_threshold=recognition_threshold,
            ambiguity_margin=ambiguity_margin,
        )
    except ApplicationError as exc:
        st.error(f"Attendance check error: {exc}")
        return
    _render_outcome(outcome)


def render() -> None:
    st.title("Live Attendance")
    st.caption(
        "Requires active class session, passive + active liveness verification, "
        "unambiguous face recognition, and valid biometric consent. "
        "Raw images are never saved."
    )

    with st.spinner("Loading models, attendance storage and encryption key..."):
        try:
            (
                attendance_service,
                liveness_service,
                recognition_service,
                liveness_settings,
                recognition_settings,
                key_error,
            ) = _get_services()
        except Exception as exc:
            st.error(
                "Could not initialize live attendance. "
                f"{type(exc).__name__}: {exc}"
            )
            st.stop()
            return

    if key_error:
        st.warning(
            f"Encryption key notice: {key_error}. Recognition cannot decrypt "
            "enrolled templates until the key file is available."
        )

    active_sessions = attendance_service.list_sessions(status="active")
    if not active_sessions:
        st.warning(
            "**No active session** — There are currently no active class sessions. "
            "An administrator must create and start a session in **Attendance Admin**."
        )
        return

    session_options = {
        s.id: f"{s.course_code} · {s.course_name} ({s.session_date} {s.start_time}-{s.end_time})"
        for s in active_sessions
    }
    selected_session_id = st.selectbox(
        "Active class session",
        options=list(session_options.keys()),
        format_func=lambda sid: session_options[sid],
    )

    with st.sidebar:
        st.subheader("Live verification controls")
        passive_threshold = st.slider(
            "Passive live threshold",
            min_value=0.0,
            max_value=1.0,
            value=float(liveness_settings.passive_live_threshold),
            step=0.05,
        )
        recognition_threshold = st.slider(
            "Recognition threshold",
            min_value=0.0,
            max_value=1.0,
            value=float(recognition_settings.threshold),
            step=0.01,
        )
        ambiguity_margin = st.slider(
            "Ambiguity margin",
            min_value=0.0,
            max_value=0.5,
            value=float(recognition_settings.ambiguity_margin),
            step=0.01,
        )
        camera_index = st.number_input(
            "Camera index", min_value=0, max_value=10, value=0, step=1
        )
        if st.button("Reset liveness challenge", width="stretch"):
            liveness_service.reset()
            liveness_service.start()
            st.rerun()

        camera = get_camera_manager().get(int(camera_index))
        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("Start / Retry camera", width="stretch"):
                st.session_state[CAMERA_ENABLED_KEY] = True
                camera.start()
        with col_b:
            if st.button("Stop camera", width="stretch"):
                st.session_state[CAMERA_ENABLED_KEY] = False
                camera.stop()

    col_left, col_right = st.columns([2, 1])
    with col_left:
        _render_live_camera(
            attendance_service,
            liveness_service,
            recognition_service,
            camera,
            int(selected_session_id),
            passive_threshold,
            recognition_threshold,
            ambiguity_margin,
        )
        with st.expander("Browser snapshot fallback (if server webcam is unavailable)"):
            _render_snapshot_fallback(
                attendance_service,
                liveness_service,
                recognition_service,
                int(selected_session_id),
                passive_threshold,
                recognition_threshold,
                ambiguity_margin,
            )

    with col_right:
        st.subheader("Session attendance")
        records = attendance_service.list_session_attendance(int(selected_session_id))
        st.metric("Recorded students", len(records))
        if records:
            st.dataframe(
                [
                    {
                        "Roll": r.roll_number,
                        "Name": r.full_name,
                        "Status": r.status,
                        "Time": r.marked_at,
                    }
                    for r in records
                ],
                width="stretch",
                hide_index=True,
            )
        else:
            st.caption("No attendance recorded yet for this session.")
