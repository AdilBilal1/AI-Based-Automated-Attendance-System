"""Streamlit administrator dashboard for Phase 5 attendance management.

Rendering only. All SQL queries, authorization checks, validation, audit
logging and CSV formatting live in ``src.attendance.service``.
"""

from __future__ import annotations

import time
from datetime import date, time as dt_time

import streamlit as st

from src.attendance.service import (
    AdminActor,
    AttendanceMarkStatus,
    AttendanceService,
    verify_admin_passcode,
)
from src.config import using_default_admin_passcode
from src.db.attendance_repositories import ATTENDANCE_STATUSES
from src.errors import ApplicationError
from src.ui.resources import get_database

ADMIN_SESSION_KEY = "attendance_admin_actor"
ADMIN_ATTEMPTS_KEY = "attendance_admin_failed_attempts"
ADMIN_LOCK_UNTIL_KEY = "attendance_admin_lock_until"

MAX_ADMIN_ATTEMPTS = 5
ADMIN_LOCK_SECONDS = 30.0


@st.cache_resource(show_spinner=False)
def _get_service() -> AttendanceService:
    return AttendanceService(get_database())


def _render_admin_gate() -> AdminActor | None:
    actor = st.session_state.get(ADMIN_SESSION_KEY)
    with st.sidebar:
        st.subheader("Administrator access")
        if isinstance(actor, AdminActor) and actor.is_admin:
            st.success(f"Unlocked as **{actor.username}**")
            if st.button("Lock administrator session", width="stretch"):
                st.session_state.pop(ADMIN_SESSION_KEY, None)
                st.session_state.pop(ADMIN_ATTEMPTS_KEY, None)
                st.session_state.pop(ADMIN_LOCK_UNTIL_KEY, None)
                st.rerun()
            return actor

        if using_default_admin_passcode():
            st.warning(
                "The default administrator passcode is active. Set "
                "`FACE_ATTENDANCE_ADMIN_PASSCODE` before using this on a shared "
                "or networked machine."
            )

        lock_until = float(st.session_state.get(ADMIN_LOCK_UNTIL_KEY, 0.0))
        now = time.monotonic()
        if now < lock_until:
            st.error(
                f"Too many failed attempts. Try again in "
                f"{lock_until - now:.0f} second(s)."
            )
            return None

        with st.form("admin_unlock_form"):
            username = st.text_input("Admin name", value="admin")
            passcode = st.text_input(
                "Admin passcode",
                type="password",
                help="Configured via FACE_ATTENDANCE_ADMIN_PASSCODE.",
            )
            submitted = st.form_submit_button(
                "Unlock admin controls", width="stretch"
            )
            if submitted:
                if not username.strip():
                    st.error("Admin name is required.")
                elif verify_admin_passcode(passcode):
                    st.session_state.pop(ADMIN_ATTEMPTS_KEY, None)
                    st.session_state.pop(ADMIN_LOCK_UNTIL_KEY, None)
                    unlocked = AdminActor(username=username.strip(), is_admin=True)
                    st.session_state[ADMIN_SESSION_KEY] = unlocked
                    st.rerun()
                else:
                    attempts = int(st.session_state.get(ADMIN_ATTEMPTS_KEY, 0)) + 1
                    st.session_state[ADMIN_ATTEMPTS_KEY] = attempts
                    if attempts >= MAX_ADMIN_ATTEMPTS:
                        st.session_state[ADMIN_ATTEMPTS_KEY] = 0
                        st.session_state[ADMIN_LOCK_UNTIL_KEY] = (
                            time.monotonic() + ADMIN_LOCK_SECONDS
                        )
                        st.error(
                            "Invalid administrator passcode. Too many failed "
                            f"attempts; locked for {ADMIN_LOCK_SECONDS:.0f} seconds."
                        )
                    else:
                        remaining = MAX_ADMIN_ATTEMPTS - attempts
                        st.error(
                            "Invalid administrator passcode. "
                            f"{remaining} attempt(s) remaining before a "
                            "temporary lock."
                        )
    return None


def _render_courses_tab(
    service: AttendanceService, actor: AdminActor | None
) -> None:
    st.subheader("Course management")
    if actor is None:
        st.info("Unlock administrator access in the sidebar to add or edit courses.")
    else:
        with st.form("create_course_form", clear_on_submit=True):
            col1, col2, col3 = st.columns(3)
            with col1:
                code = st.text_input("Course code", placeholder="CS-301")
            with col2:
                name = st.text_input("Course name", placeholder="Computer Vision")
            with col3:
                instructor = st.text_input("Instructor", placeholder="Dr. Khan")
            if st.form_submit_button("Add course"):
                try:
                    created = service.create_course(
                        actor, code=code, name=name, instructor=instructor
                    )
                    st.success(f"Created course {created.code} — {created.name}.")
                except ApplicationError as exc:
                    st.error(str(exc))

    courses = service.list_courses(include_inactive=True)
    if not courses:
        st.caption("No courses created yet.")
        return

    st.dataframe(
        [
            {
                "ID": c.id,
                "Code": c.code,
                "Name": c.name,
                "Instructor": c.instructor or "-",
                "Active": "Yes" if c.active else "No",
                "Created": c.created_at,
            }
            for c in courses
        ],
        width="stretch",
        hide_index=True,
    )

    if actor is not None:
        with st.expander("Update or toggle course status"):
            course_map = {c.id: c for c in courses}
            selected_id = st.selectbox(
                "Select course",
                options=list(course_map.keys()),
                format_func=lambda cid: f"{course_map[cid].code} — {course_map[cid].name}",
                key="edit_course_select",
            )
            selected = course_map[int(selected_id)]
            with st.form("edit_course_form"):
                new_name = st.text_input("Course name", value=selected.name)
                new_instructor = st.text_input(
                    "Instructor", value=selected.instructor
                )
                col_u, col_t = st.columns(2)
                with col_u:
                    save_btn = st.form_submit_button("Save details")
                with col_t:
                    toggle_label = (
                        "Deactivate course" if selected.active else "Activate course"
                    )
                    toggle_btn = st.form_submit_button(toggle_label)
                if save_btn:
                    try:
                        service.update_course(
                            actor,
                            selected.id,
                            name=new_name,
                            instructor=new_instructor,
                        )
                        st.success("Course updated.")
                        st.rerun()
                    except ApplicationError as exc:
                        st.error(str(exc))
                if toggle_btn:
                    try:
                        service.set_course_active(
                            actor, selected.id, not bool(selected.active)
                        )
                        st.success("Course status updated.")
                        st.rerun()
                    except ApplicationError as exc:
                        st.error(str(exc))


def _render_sessions_tab(
    service: AttendanceService, actor: AdminActor | None
) -> None:
    st.subheader("Class-session management")
    active_courses = service.list_courses(include_inactive=False)
    if actor is None:
        st.info("Unlock administrator access in the sidebar to manage sessions.")
    elif not active_courses:
        st.warning("Create an active course before scheduling a class session.")
    else:
        course_labels = {c.id: f"{c.code} — {c.name}" for c in active_courses}
        with st.form("create_session_form"):
            course_id = st.selectbox(
                "Course",
                options=list(course_labels.keys()),
                format_func=lambda cid: course_labels[cid],
            )
            col1, col2, col3 = st.columns(3)
            with col1:
                session_date = st.date_input("Session date", value=date.today())
            with col2:
                start_time = st.time_input("Start time", value=dt_time(9, 0))
            with col3:
                end_time = st.time_input("End time", value=dt_time(10, 0))
            if st.form_submit_button("Create class session"):
                try:
                    created = service.create_session(
                        actor,
                        course_id=int(course_id),
                        session_date=session_date.isoformat(),
                        start_time=start_time.strftime("%H:%M"),
                        end_time=end_time.strftime("%H:%M"),
                    )
                    st.success(
                        f"Scheduled session #{created.id} for {created.course_code} "
                        f"on {created.session_date}."
                    )
                except ApplicationError as exc:
                    st.error(str(exc))

    sessions = service.list_sessions()
    if not sessions:
        st.caption("No class sessions scheduled yet.")
        return

    st.dataframe(
        [
            {
                "ID": s.id,
                "Course": f"{s.course_code} ({s.course_name})",
                "Date": s.session_date,
                "Time": f"{s.start_time}-{s.end_time}",
                "Status": s.status,
                "Started": s.started_at or "-",
                "Closed": s.closed_at or "-",
            }
            for s in sessions
        ],
        width="stretch",
        hide_index=True,
    )

    if actor is not None:
        session_map = {s.id: s for s in sessions}
        selected_id = st.selectbox(
            "Select session to start or close",
            options=list(session_map.keys()),
            format_func=lambda sid: (
                f"#{sid} · {session_map[sid].course_code} "
                f"({session_map[sid].session_date} {session_map[sid].start_time}) "
                f"[{session_map[sid].status}]"
            ),
            key="session_lifecycle_select",
        )
        col_start, col_close = st.columns(2)
        with col_start:
            if st.button("Start session", width="stretch"):
                try:
                    service.start_session(actor, int(selected_id))
                    st.success(f"Session #{selected_id} is now active.")
                    st.rerun()
                except ApplicationError as exc:
                    st.error(str(exc))
        with col_close:
            if st.button("Close session", width="stretch"):
                try:
                    service.close_session(actor, int(selected_id))
                    st.success(f"Session #{selected_id} is now closed.")
                    st.rerun()
                except ApplicationError as exc:
                    st.error(str(exc))


def _select_course_and_session(
    service: AttendanceService, *, key_prefix: str
) -> int | None:
    courses = service.list_courses(include_inactive=True)
    if not courses:
        st.caption("No courses available.")
        return None
    course_options = {0: "All courses"} | {
        c.id: f"{c.code} — {c.name}" for c in courses
    }
    selected_course = st.selectbox(
        "Filter by course",
        options=list(course_options.keys()),
        format_func=lambda cid: course_options[cid],
        key=f"{key_prefix}_course",
    )
    sessions = service.list_sessions(
        course_id=None if selected_course == 0 else int(selected_course)
    )
    if not sessions:
        st.caption("No sessions found for the selected course.")
        return None
    session_options = {
        s.id: (
            f"#{s.id} · {s.course_code} · {s.session_date} "
            f"{s.start_time}-{s.end_time} [{s.status}]"
        )
        for s in sessions
    }
    selected_session = st.selectbox(
        "Class session",
        options=list(session_options.keys()),
        format_func=lambda sid: session_options[sid],
        key=f"{key_prefix}_session",
    )
    return int(selected_session)


def _render_records_tab(service: AttendanceService) -> None:
    st.subheader("Attendance records")
    session_id = _select_course_and_session(service, key_prefix="records")
    if session_id is None:
        return

    col1, col2 = st.columns([2, 1])
    with col1:
        search = st.text_input(
            "Search by student name or roll number", key="records_search"
        )
    with col2:
        status_filter = st.selectbox(
            "Status filter",
            options=("all",) + ATTENDANCE_STATUSES,
            key="records_status_filter",
        )

    rows = service.list_session_attendance(
        session_id,
        search=search or None,
        status=None if status_filter == "all" else status_filter,
    )
    st.metric("Matching records", len(rows))
    if not rows:
        st.caption("No attendance records match the current filters.")
        return

    st.dataframe(
        [
            {
                "Record ID": r.attendance_id,
                "Roll Number": r.roll_number,
                "Student Name": r.full_name,
                "Status": r.status,
                "Timestamp": r.marked_at,
                "Source": r.source,
                "Marked By": r.marked_by,
                "Note": r.note,
            }
            for r in rows
        ],
        width="stretch",
        hide_index=True,
    )


def _render_corrections_tab(
    service: AttendanceService, actor: AdminActor | None
) -> None:
    st.subheader("Administrator corrections & manual fallback")
    if actor is None:
        st.warning(
            "Administrator authorization is required to mark manual attendance "
            "or correct records."
        )
        return

    col_manual, col_correct = st.columns(2)

    with col_manual:
        st.markdown("#### Manual attendance fallback")
        st.caption(
            "Use when face recognition or the webcam fails. Cannot be used on "
            "closed sessions and obeys the once-per-student-per-session rule."
        )
        open_sessions = [
            s for s in service.list_sessions() if s.status != "closed"
        ]
        students = service.list_enrolled_students()
        if not open_sessions:
            st.info("No open (scheduled or active) sessions available.")
        elif not students:
            st.info("No active enrolled students found.")
        else:
            session_map = {
                s.id: f"#{s.id} · {s.course_code} ({s.session_date} {s.start_time}) [{s.status}]"
                for s in open_sessions
            }
            student_map = {
                s.id: f"{s.roll_number} — {s.full_name}" for s in students
            }
            with st.form("manual_attendance_form"):
                target_session = st.selectbox(
                    "Session",
                    options=list(session_map.keys()),
                    format_func=lambda sid: session_map[sid],
                )
                target_student = st.selectbox(
                    "Student",
                    options=list(student_map.keys()),
                    format_func=lambda sid: student_map[sid],
                )
                status = st.selectbox("Status", options=ATTENDANCE_STATUSES)
                reason = st.text_input(
                    "Reason (required)",
                    placeholder="Camera unavailable during class",
                )
                note = st.text_input("Note (optional)")
                if st.form_submit_button("Record manual attendance"):
                    try:
                        outcome = service.mark_manual_attendance(
                            actor,
                            session_id=int(target_session),
                            student_id=int(target_student),
                            status=status,
                            reason=reason,
                            note=note,
                        )
                        if outcome.status is AttendanceMarkStatus.ALREADY_RECORDED:
                            st.info(outcome.message)
                        else:
                            st.success(outcome.message)
                    except ApplicationError as exc:
                        st.error(str(exc))

    with col_correct:
        st.markdown("#### Correct existing attendance record")
        session_id = _select_course_and_session(service, key_prefix="correct")
        if session_id is not None:
            records = service.list_session_attendance(session_id)
            if not records:
                st.caption("No attendance records in this session to correct.")
            else:
                rec_map = {
                    r.attendance_id: (
                        f"#{r.attendance_id} · {r.roll_number} ({r.full_name}) "
                        f"[{r.status}]"
                    )
                    for r in records
                }
                with st.form("correct_attendance_form"):
                    target_rec_id = st.selectbox(
                        "Attendance record",
                        options=list(rec_map.keys()),
                        format_func=lambda aid: rec_map[aid],
                    )
                    new_status = st.selectbox(
                        "New status", options=ATTENDANCE_STATUSES
                    )
                    reason = st.text_input(
                        "Correction reason (required)",
                        placeholder="Approved medical excuse",
                    )
                    note = st.text_input("Updated note (optional)")
                    if st.form_submit_button("Apply correction"):
                        try:
                            updated = service.correct_attendance(
                                actor,
                                attendance_id=int(target_rec_id),
                                new_status=new_status,
                                reason=reason,
                                note=note or None,
                            )
                            st.success(
                                f"Updated record #{updated.id} to {updated.status}."
                            )
                        except ApplicationError as exc:
                            st.error(str(exc))

    st.divider()
    st.markdown("#### Correction & audit history")
    history = service.list_correction_history(limit=200)
    if not history:
        st.caption("No audit entries recorded yet.")
    else:
        st.dataframe(
            [
                {
                    "Audit ID": h.id,
                    "Attendance ID": h.attendance_id,
                    "Session ID": h.session_id,
                    "Roll": h.roll_number,
                    "Student": h.full_name,
                    "Action": h.action,
                    "Old Status": h.old_status or "-",
                    "New Status": h.new_status or "-",
                    "Reason": h.reason,
                    "Performed By": h.performed_by,
                    "Performed At": h.performed_at,
                }
                for h in history
            ],
            width="stretch",
            hide_index=True,
        )


def _render_export_tab(service: AttendanceService) -> None:
    st.subheader("CSV export")
    session_id = _select_course_and_session(service, key_prefix="export")
    if session_id is None:
        return

    session = service.get_session(session_id)
    rows = service.list_session_attendance(session_id)
    csv_payload = service.export_session_csv(session_id)

    st.write(
        f"**{session.course_code} — {session.course_name}** · "
        f"{session.session_date} ({session.start_time}-{session.end_time}) · "
        f"{len(rows)} record(s)"
    )
    filename = f"attendance_{session.course_code}_{session.session_date}_s{session.id}.csv"
    st.download_button(
        label="Download session attendance CSV",
        data=csv_payload,
        file_name=filename,
        mime="text/csv",
        width="content",
    )
    if rows:
        st.dataframe(
            [
                {
                    "Roll": r.roll_number,
                    "Name": r.full_name,
                    "Status": r.status,
                    "Source": r.source,
                    "Timestamp": r.marked_at,
                    "Note": r.note,
                }
                for r in rows
            ],
            width="stretch",
            hide_index=True,
        )


def render() -> None:
    st.title("Attendance Administration")
    st.caption(
        "Manage courses and class sessions, review attendance records, apply "
        "audited administrator corrections, and export CSV reports."
    )

    with st.spinner("Opening attendance database..."):
        try:
            service = _get_service()
        except Exception as exc:
            st.error(
                "Could not open the attendance database. "
                f"{type(exc).__name__}: {exc}"
            )
            st.stop()
            return

    actor = _render_admin_gate()

    tabs = st.tabs(
        [
            "Course management",
            "Class-session management",
            "Attendance records",
            "Administrator corrections",
            "CSV export",
        ]
    )
    with tabs[0]:
        _render_courses_tab(service, actor)
    with tabs[1]:
        _render_sessions_tab(service, actor)
    with tabs[2]:
        _render_records_tab(service)
    with tabs[3]:
        _render_corrections_tab(service, actor)
    with tabs[4]:
        _render_export_tab(service)
