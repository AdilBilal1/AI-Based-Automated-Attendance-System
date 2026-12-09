"""Streamlit page for passive and active liveness testing.

Rendering only. All checks live in ``src.liveness``; this module never marks
attendance and never writes frames or face images.
"""

from __future__ import annotations

import cv2
import numpy as np
import streamlit as st

from src.config import LivenessSettings
from src.errors import ApplicationError
from src.liveness.combined import LivenessStatus
from src.liveness.service import LivenessService
from src.liveness.visualize import draw_liveness_result
from src.ui.resources import (
    get_camera_manager,
    get_encoder,
    get_passive_detector,
)
from src.ui.threaded_camera import ThreadedCamera

CAMERA_ENABLED_KEY = "liveness_camera_enabled"
STARTED_KEY = "liveness_started"


@st.cache_resource(show_spinner=False)
def _get_service() -> tuple[LivenessService, LivenessSettings]:
    settings = LivenessSettings.from_env()
    encoder = get_encoder()
    detector = get_passive_detector()
    return LivenessService(encoder, detector, settings), settings


def _render_live(
    service: LivenessService,
    camera: ThreadedCamera,
    threshold: float,
) -> None:
    camera_enabled = bool(st.session_state.get(CAMERA_ENABLED_KEY, True))
    if camera_enabled:
        if not camera.is_running:
            camera.start()
    else:
        st.info("Camera is stopped. Click **Retry camera** to resume.")

    @st.fragment(run_every=0.25)
    def live_fragment() -> None:
        frame, camera_error = camera.latest_frame()
        if camera_error:
            st.error(camera_error)
            st.info(
                "The server process could not read the webcam. Run the "
                "Streamlit app from a graphical session, check the camera "
                "index, or use the browser snapshot fallback below."
            )
            return
        if frame is None:
            st.info("Waiting for the first camera frame...")
            return

        try:
            result = service.process_frame(frame, passive_threshold=threshold)
        except ApplicationError as exc:
            st.error(f"Liveness check failed: {exc}")
            return

        preview = draw_liveness_result(frame, result)
        st.image(
            cv2.cvtColor(preview, cv2.COLOR_BGR2RGB),
            channels="RGB",
            width="stretch",
        )

        active = result.active
        col1, col2, col3 = st.columns(3)
        with col1:
            if result.passive is None:
                st.metric("Passive live score", "n/a")
            else:
                st.metric(
                    "Passive live score",
                    f"{result.passive.live_score:.3f}",
                    delta=f"threshold {result.passive.threshold:.3f}",
                    delta_color="off",
                )
        with col2:
            st.metric(
                "Challenge",
                f"{min(active.challenge_index + 1, active.challenge_count)}"
                f"/{active.challenge_count}",
            )
        with col3:
            st.metric(
                "Time remaining",
                f"{active.time_remaining_seconds:.1f}s",
            )

        if result.passive is not None:
            probabilities = ", ".join(
                f"class {index}: {value:.3f}"
                for index, value in enumerate(result.passive.probabilities)
            )
            st.caption(
                f"MiniFASNetV2 probabilities (class 1 = live): {probabilities}"
            )

        st.subheader("Active challenge")
        st.write(f"**{active.instruction}**")
        st.caption(active.message)

        if active.status.value in ("timed_out", "failed"):
            st.error(
                "The active challenge did not complete in time. Press "
                "**New liveness check** to try again."
            )
        elif active.passed:
            st.success("All active challenges passed.")
        else:
            order = " → ".join(kind.value.replace("_", " ") for kind in active.challenges)
            st.caption(f"Randomized order: {order}")

        if result.decision.status is LivenessStatus.VERIFIED:
            st.success(result.decision.message)
        elif result.decision.rejected:
            st.error(result.decision.message)
        else:
            st.warning(result.decision.message)

        st.caption(
            f"Passive: {result.decision.passive_message} "
            f"Active: {result.decision.active_message}"
        )
        st.caption(
            f"This frame took {result.latency_ms:.1f} ms (detection, passive "
            "model and landmark checks; CPU). No attendance was recorded."
        )

    if camera_enabled:
        live_fragment()

    col1, col2, col3 = st.columns(3)
    with col1:
        if st.button("New liveness check", key="liveness_restart"):
            service.reset()
            st.session_state[STARTED_KEY] = True
            st.session_state[CAMERA_ENABLED_KEY] = True
            camera.stop()
            camera.start()
            st.rerun()
    with col2:
        if st.button("Retry camera", key="liveness_retry_camera"):
            st.session_state[CAMERA_ENABLED_KEY] = True
            camera.stop()
            camera.start()
            st.rerun()
    with col3:
        if st.button("Stop camera", key="liveness_stop_camera"):
            st.session_state[CAMERA_ENABLED_KEY] = False
            camera.stop()
            st.rerun()


def _render_snapshot(
    service: LivenessService,
    threshold: float,
) -> None:
    with st.expander("Camera fallback: browser snapshot"):
        st.caption(
            "A single snapshot cannot prove liveness: the passive score is "
            "shown, but the active challenges require a live sequence. The "
            "snapshot is processed in memory and is not saved."
        )
        uploaded = st.camera_input(
            "Take a browser snapshot", key="liveness_browser_snapshot"
        )
        if uploaded is None:
            return
        if not st.button(
            "Check this snapshot",
            key="liveness_use_snapshot",
        ):
            return
        data = np.frombuffer(uploaded.getvalue(), dtype=np.uint8)
        frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if frame is None:
            st.error("Could not decode the browser snapshot.")
            return
        try:
            result = service.process_frame(
                frame,
                passive_threshold=threshold,
            )
        except ApplicationError as exc:
            st.error(f"Liveness check failed: {exc}")
            return
        preview = draw_liveness_result(frame, result)
        st.image(
            cv2.cvtColor(preview, cv2.COLOR_BGR2RGB),
            channels="RGB",
            width="stretch",
        )
        if result.passive is not None:
            st.write(
                f"Passive live score: **{result.passive.live_score:.3f}** "
                f"(threshold {result.passive.threshold:.3f}, "
                f"label `{result.passive.label}`)."
            )
        st.warning(
            "A snapshot is not a liveness verification. Active challenges "
            "must be completed on a live camera sequence."
        )


def render() -> None:
    st.title("Liveness and anti-spoofing test")
    st.caption(
        "Phase 4 · MiniFASNetV2 passive check plus randomized blink/head-turn "
        "challenges · no attendance is recorded."
    )

    with st.spinner("Loading the verified MiniFASNetV2 checkpoint and YuNet..."):
        try:
            service, settings = _get_service()
        except Exception as exc:
            st.error(
                "Could not initialize liveness checks. "
                f"{type(exc).__name__}: {exc}"
            )
            st.stop()
            return

    with st.sidebar:
        st.header("Liveness policy")
        threshold = st.slider(
            "Passive live threshold",
            min_value=0.0,
            max_value=1.0,
            value=float(settings.passive_live_threshold),
            step=0.005,
            help=(
                "MiniFASNetV2's class-1 live probability must be at or above "
                "this value. The default is an uncalibrated starting point; "
                "calibrate it with real presentation attacks."
            ),
        )
        st.write(
            f"Active challenges: {settings.challenge_count} "
            f"(order randomized)"
        )
        st.write(
            f"Per-challenge timeout: {settings.challenge_timeout_seconds:.1f}s"
        )
        st.write(f"Total timeout: {settings.total_timeout_seconds:.1f}s")
        st.caption(
            "Models: YuNet + MiniFASNetV2 (CPU). Values are configurable with "
            "environment variables; see docs/LIVENESS.md."
        )
        st.divider()
        st.caption(
            "A high passive score is evidence from a pretrained model, not "
            "proof that a presentation is genuine. Test on your own attacks "
            "before making any security claim."
        )

    if not st.session_state.get(STARTED_KEY, False):
        st.info(
            "Press **Start liveness check** to begin. Keep exactly one face "
            "in view; the system will ask for a randomized blink or head "
            "turn sequence."
        )
        if st.button("Start liveness check", key="liveness_start"):
            service.reset()
            st.session_state[STARTED_KEY] = True
            st.session_state[CAMERA_ENABLED_KEY] = True
            st.rerun()
    else:
        camera = get_camera_manager().get(0)
        _render_live(service, camera, threshold)
        _render_snapshot(service, threshold)
