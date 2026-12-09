"""UI-independent attendance management service.

Coordinates course and class-session lifecycle, live liveness + recognition
attendance marking, duplicate prevention, administrator manual fallback,
correction auditing, and CSV export.
"""

from __future__ import annotations

import csv
import hmac
import io
from dataclasses import dataclass
from datetime import date, time as dt_time
from enum import Enum

import numpy as np

from src.config import resolve_admin_passcode
from src.db.attendance_repositories import (
    ATTENDANCE_STATUSES,
    AttendanceAuditRepository,
    AttendanceAuditView,
    AttendanceRecord,
    AttendanceRepository,
    AttendanceView,
    ClassSessionRecord,
    ClassSessionRepository,
    CourseRecord,
    CourseRepository,
    SessionWithCourse,
)
from src.db.database import Database
from src.db.repositories import (
    ConsentRepository,
    StudentRecord,
    StudentRepository,
    utc_now_iso,
)
from src.errors import (
    AdminAuthorizationError,
    AttendanceValidationError,
    SessionStateError,
    StudentNotFoundError,
)
from src.liveness.combined import LivenessStatus
from src.liveness.service import FrameLivenessResult, LivenessService
from src.recognition.matching import RecognitionStatus
from src.recognition.service import FrameRecognition, RecognitionService


class AttendanceMarkStatus(str, Enum):
    PRESENT = "present"
    ALREADY_RECORDED = "already_recorded"
    UNKNOWN_PERSON = "unknown_person"
    AMBIGUOUS_IDENTITY = "ambiguous_identity"
    LIVENESS_FAILED = "liveness_failed"
    LIVENESS_PENDING = "liveness_pending"
    MULTIPLE_FACES = "multiple_faces"
    NO_FACE = "no_face"
    CONSENT_REQUIRED = "consent_required"
    NO_ACTIVE_SESSION = "no_active_session"
    SESSION_CLOSED = "session_closed"
    RECOGNITION_ERROR = "recognition_error"


@dataclass(frozen=True)
class AdminActor:
    """Authenticated administrator identity for privileged operations."""

    username: str
    is_admin: bool = True


@dataclass(frozen=True)
class AttendanceMarkOutcome:
    status: AttendanceMarkStatus
    message: str
    recorded: bool
    student_id: int | None = None
    student_name: str | None = None
    roll_number: str | None = None
    session_id: int | None = None
    attendance: AttendanceRecord | None = None
    liveness: FrameLivenessResult | None = None
    recognition: FrameRecognition | None = None


def verify_admin_passcode(passcode: str) -> bool:
    """Constant-time check against the configured administrator passcode."""
    expected = resolve_admin_passcode()
    return hmac.compare_digest(passcode.strip(), expected)


def _require_admin(actor: AdminActor | None) -> AdminActor:
    if actor is None or not actor.is_admin or not actor.username.strip():
        raise AdminAuthorizationError(
            "Administrator authorization is required to perform this action."
        )
    return AdminActor(username=actor.username.strip(), is_admin=True)


def _require_non_empty(value: str, field: str, *, max_length: int = 200) -> str:
    cleaned = " ".join(value.strip().split())
    if not cleaned:
        raise AttendanceValidationError(f"{field} is required.")
    if len(cleaned) > max_length:
        raise AttendanceValidationError(
            f"{field} must be at most {max_length} characters."
        )
    return cleaned


def _validate_date(value: str) -> str:
    cleaned = value.strip()
    try:
        parsed = date.fromisoformat(cleaned)
    except ValueError as exc:
        raise AttendanceValidationError(
            f"Invalid session date {value!r}; expected YYYY-MM-DD."
        ) from exc
    return parsed.isoformat()


def _validate_time(value: str, field: str) -> dt_time:
    cleaned = value.strip()
    try:
        return dt_time.fromisoformat(cleaned)
    except ValueError as exc:
        raise AttendanceValidationError(
            f"Invalid {field} {value!r}; expected HH:MM."
        ) from exc


def _validate_status(status: str) -> str:
    cleaned = status.strip().lower()
    if cleaned not in ATTENDANCE_STATUSES:
        raise AttendanceValidationError(
            f"Invalid attendance status {status!r}; expected one of "
            f"{', '.join(ATTENDANCE_STATUSES)}."
        )
    return cleaned


def _csv_safe(value: object) -> object:
    """Neutralise spreadsheet formula injection in exported text cells.

    A cell beginning with =, +, -, @, TAB or CR is interpreted as a formula by
    spreadsheet applications. Prefixing it with an apostrophe keeps the text
    visible while preventing execution. Numeric values are left untouched.
    """
    if value is None:
        return ""
    if isinstance(value, (int, float)):
        return value
    text = str(value)
    if text[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + text
    return text


class AttendanceService:
    """Course, session, live attendance, admin correction and CSV export."""

    def __init__(self, database: Database):
        self.database = database

    # ------------------------------------------------------------------
    # Course management
    # ------------------------------------------------------------------
    def create_course(
        self,
        actor: AdminActor,
        *,
        code: str,
        name: str,
        instructor: str = "",
    ) -> CourseRecord:
        _require_admin(actor)
        clean_code = _require_non_empty(code, "Course code", max_length=32).upper()
        clean_name = _require_non_empty(name, "Course name", max_length=120)
        clean_instructor = " ".join(instructor.strip().split())[:120]
        with self.database.transaction() as conn:
            course_id = CourseRepository.create(
                conn,
                code=clean_code,
                name=clean_name,
                instructor=clean_instructor,
            )
            return CourseRepository.get_by_id(conn, course_id)

    def list_courses(self, *, include_inactive: bool = True) -> list[CourseRecord]:
        with self.database.connect() as conn:
            return CourseRepository.list_all(
                conn, include_inactive=include_inactive
            )

    def update_course(
        self,
        actor: AdminActor,
        course_id: int,
        *,
        name: str,
        instructor: str = "",
    ) -> CourseRecord:
        _require_admin(actor)
        clean_name = _require_non_empty(name, "Course name", max_length=120)
        clean_instructor = " ".join(instructor.strip().split())[:120]
        with self.database.transaction() as conn:
            return CourseRepository.update_details(
                conn,
                course_id,
                name=clean_name,
                instructor=clean_instructor,
            )

    def set_course_active(
        self,
        actor: AdminActor,
        course_id: int,
        active: bool,
    ) -> CourseRecord:
        _require_admin(actor)
        with self.database.transaction() as conn:
            return CourseRepository.set_active(conn, course_id, active)

    # ------------------------------------------------------------------
    # Class-session management
    # ------------------------------------------------------------------
    def create_session(
        self,
        actor: AdminActor,
        *,
        course_id: int,
        session_date: str,
        start_time: str,
        end_time: str,
    ) -> SessionWithCourse:
        _require_admin(actor)
        iso_date = _validate_date(session_date)
        parsed_start = _validate_time(start_time, "start time")
        parsed_end = _validate_time(end_time, "end time")
        if parsed_end <= parsed_start:
            raise AttendanceValidationError(
                "Session end time must be after start time."
            )
        with self.database.transaction() as conn:
            course = CourseRepository.get_by_id(conn, course_id)
            if not course.active:
                raise AttendanceValidationError(
                    f"Course {course.code} is inactive and cannot schedule sessions."
                )
            session_id = ClassSessionRepository.create(
                conn,
                course_id=course_id,
                session_date=iso_date,
                start_time=parsed_start.strftime("%H:%M"),
                end_time=parsed_end.strftime("%H:%M"),
            )
            return ClassSessionRepository.get_with_course(conn, session_id)

    def start_session(
        self, actor: AdminActor, session_id: int
    ) -> ClassSessionRecord:
        _require_admin(actor)
        with self.database.transaction() as conn:
            session = ClassSessionRepository.get_by_id(conn, session_id)
            if session.status == "closed":
                raise SessionStateError(
                    "Closed sessions cannot be reopened."
                )
            if session.status == "active":
                raise SessionStateError(
                    "Class session is already active."
                )
            return ClassSessionRepository.set_status(
                conn,
                session_id,
                "active",
                started_at=utc_now_iso(),
            )

    def close_session(
        self, actor: AdminActor, session_id: int
    ) -> ClassSessionRecord:
        _require_admin(actor)
        with self.database.transaction() as conn:
            session = ClassSessionRepository.get_by_id(conn, session_id)
            if session.status == "closed":
                raise SessionStateError(
                    "Class session is already closed."
                )
            return ClassSessionRepository.set_status(
                conn,
                session_id,
                "closed",
                closed_at=utc_now_iso(),
            )

    def list_sessions(
        self,
        *,
        course_id: int | None = None,
        status: str | None = None,
    ) -> list[SessionWithCourse]:
        with self.database.connect() as conn:
            return ClassSessionRepository.list_with_course(
                conn, course_id=course_id, status=status
            )

    def get_session(self, session_id: int) -> SessionWithCourse:
        with self.database.connect() as conn:
            return ClassSessionRepository.get_with_course(conn, session_id)

    # ------------------------------------------------------------------
    # Live attendance workflow
    # ------------------------------------------------------------------
    def _check_session_active(
        self, session_id: int | None
    ) -> AttendanceMarkOutcome | None:
        if session_id is None:
            return AttendanceMarkOutcome(
                status=AttendanceMarkStatus.NO_ACTIVE_SESSION,
                message="No active session selected.",
                recorded=False,
            )
        with self.database.connect() as conn:
            session = ClassSessionRepository.get_by_id(conn, session_id)
        if session.status == "closed":
            return AttendanceMarkOutcome(
                status=AttendanceMarkStatus.SESSION_CLOSED,
                message="This class session is closed.",
                recorded=False,
                session_id=session_id,
            )
        if session.status != "active":
            return AttendanceMarkOutcome(
                status=AttendanceMarkStatus.NO_ACTIVE_SESSION,
                message="Selected class session has not been started.",
                recorded=False,
                session_id=session_id,
            )
        return None

    def mark_from_frame(
        self,
        session_id: int | None,
        frame: np.ndarray,
        *,
        liveness_service: LivenessService,
        recognition_service: RecognitionService,
        now: float | None = None,
        passive_threshold: float | None = None,
        recognition_threshold: float | None = None,
        ambiguity_margin: float | None = None,
        marked_by: str = "system:face",
    ) -> AttendanceMarkOutcome:
        """Run the full Phase 5 attendance pipeline on a single live frame.

        Order of checks:
        1. Active session check.
        2. Existing liveness service (passive MiniFASNetV2 + active challenge).
        3. Require single face and combined liveness pass.
        4. Existing recognition service.
        5. Require exactly one unambiguous KNOWN student.
        6. Inside a write transaction: confirm active student, valid latest
           biometric consent, active session, and insert at most once per
           (student_id, session_id).
        """
        session_error = self._check_session_active(session_id)
        if session_error is not None:
            return session_error

        assert session_id is not None
        liveness_result = liveness_service.process_frame(
            frame,
            now=now,
            passive_threshold=passive_threshold,
        )

        if liveness_result.face_count == 0:
            return AttendanceMarkOutcome(
                status=AttendanceMarkStatus.NO_FACE,
                message="No face detected in frame.",
                recorded=False,
                session_id=session_id,
                liveness=liveness_result,
            )

        if liveness_result.face_count > 1:
            return AttendanceMarkOutcome(
                status=AttendanceMarkStatus.MULTIPLE_FACES,
                message="Multiple faces detected; only one person can mark attendance.",
                recorded=False,
                session_id=session_id,
                liveness=liveness_result,
            )

        decision = liveness_result.decision
        if decision.rejected:
            return AttendanceMarkOutcome(
                status=AttendanceMarkStatus.LIVENESS_FAILED,
                message=f"Liveness verification failed: {decision.message}",
                recorded=False,
                session_id=session_id,
                liveness=liveness_result,
            )

        if not decision.verified:
            return AttendanceMarkOutcome(
                status=AttendanceMarkStatus.LIVENESS_PENDING,
                message=decision.message,
                recorded=False,
                session_id=session_id,
                liveness=liveness_result,
            )

        # The liveness step already detected exactly one face on this frame;
        # reuse that detection instead of running YuNet a second time.
        detected_faces = (
            [liveness_result.face] if liveness_result.face is not None else None
        )
        recognition_result = recognition_service.recognize_frame(
            frame,
            threshold=recognition_threshold,
            ambiguity_margin=ambiguity_margin,
            detected_faces=detected_faces,
        )
        if len(recognition_result.faces) == 0:
            return AttendanceMarkOutcome(
                status=AttendanceMarkStatus.NO_FACE,
                message="No face detected during recognition.",
                recorded=False,
                session_id=session_id,
                liveness=liveness_result,
                recognition=recognition_result,
            )
        if len(recognition_result.faces) > 1:
            return AttendanceMarkOutcome(
                status=AttendanceMarkStatus.MULTIPLE_FACES,
                message="Multiple faces detected; only one person can mark attendance.",
                recorded=False,
                session_id=session_id,
                liveness=liveness_result,
                recognition=recognition_result,
            )

        face_rec = recognition_result.faces[0]
        if face_rec.status is RecognitionStatus.UNKNOWN:
            return AttendanceMarkOutcome(
                status=AttendanceMarkStatus.UNKNOWN_PERSON,
                message="Unknown person.",
                recorded=False,
                session_id=session_id,
                liveness=liveness_result,
                recognition=recognition_result,
            )
        if face_rec.status is RecognitionStatus.AMBIGUOUS:
            return AttendanceMarkOutcome(
                status=AttendanceMarkStatus.AMBIGUOUS_IDENTITY,
                message="Ambiguous identity.",
                recorded=False,
                session_id=session_id,
                liveness=liveness_result,
                recognition=recognition_result,
            )
        if face_rec.status is RecognitionStatus.ERROR or face_rec.student is None:
            return AttendanceMarkOutcome(
                status=AttendanceMarkStatus.RECOGNITION_ERROR,
                message=face_rec.reason,
                recorded=False,
                session_id=session_id,
                liveness=liveness_result,
                recognition=recognition_result,
            )

        return self._record_verified_student(
            session_id=session_id,
            student_id=face_rec.student.student_id,
            marked_by=marked_by,
            liveness=liveness_result,
            recognition=recognition_result,
        )

    def _record_verified_student(
        self,
        *,
        session_id: int,
        student_id: int,
        marked_by: str,
        liveness: FrameLivenessResult | None,
        recognition: FrameRecognition | None,
    ) -> AttendanceMarkOutcome:
        with self.database.transaction() as conn:
            try:
                student = StudentRepository.get_by_id(conn, student_id)
            except StudentNotFoundError:
                return AttendanceMarkOutcome(
                    status=AttendanceMarkStatus.UNKNOWN_PERSON,
                    message="Unknown person.",
                    recorded=False,
                    session_id=session_id,
                    liveness=liveness,
                    recognition=recognition,
                )

            if not student.active:
                return AttendanceMarkOutcome(
                    status=AttendanceMarkStatus.UNKNOWN_PERSON,
                    message="Student enrollment is inactive.",
                    recorded=False,
                    session_id=session_id,
                    liveness=liveness,
                    recognition=recognition,
                )

            latest_consent = ConsentRepository.latest_for_student(conn, student.id)
            if latest_consent is None or latest_consent.consent_given != 1:
                return AttendanceMarkOutcome(
                    status=AttendanceMarkStatus.CONSENT_REQUIRED,
                    message="Biometric consent is absent or withdrawn.",
                    recorded=False,
                    student_id=student.id,
                    student_name=student.full_name,
                    roll_number=student.roll_number,
                    session_id=session_id,
                    liveness=liveness,
                    recognition=recognition,
                )

            session = ClassSessionRepository.get_by_id(conn, session_id)
            if session.status == "closed":
                return AttendanceMarkOutcome(
                    status=AttendanceMarkStatus.SESSION_CLOSED,
                    message="This class session is closed.",
                    recorded=False,
                    session_id=session_id,
                    liveness=liveness,
                    recognition=recognition,
                )
            if session.status != "active":
                return AttendanceMarkOutcome(
                    status=AttendanceMarkStatus.NO_ACTIVE_SESSION,
                    message="Selected class session is not active.",
                    recorded=False,
                    session_id=session_id,
                    liveness=liveness,
                    recognition=recognition,
                )

            existing = AttendanceRepository.get_by_student_session(
                conn, student_id=student.id, session_id=session_id
            )
            if existing is not None:
                return AttendanceMarkOutcome(
                    status=AttendanceMarkStatus.ALREADY_RECORDED,
                    message="Attendance already recorded for this session.",
                    recorded=False,
                    student_id=student.id,
                    student_name=student.full_name,
                    roll_number=student.roll_number,
                    session_id=session_id,
                    attendance=existing,
                    liveness=liveness,
                    recognition=recognition,
                )

            now_iso = utc_now_iso()
            attendance_id = AttendanceRepository.insert_if_absent(
                conn,
                student_id=student.id,
                session_id=session_id,
                marked_at=now_iso,
                status="present",
                source="face",
                marked_by=marked_by,
                created_at=now_iso,
            )
            if attendance_id is None:
                existing = AttendanceRepository.get_by_student_session(
                    conn, student_id=student.id, session_id=session_id
                )
                return AttendanceMarkOutcome(
                    status=AttendanceMarkStatus.ALREADY_RECORDED,
                    message="Attendance already recorded for this session.",
                    recorded=False,
                    student_id=student.id,
                    student_name=student.full_name,
                    roll_number=student.roll_number,
                    session_id=session_id,
                    attendance=existing,
                    liveness=liveness,
                    recognition=recognition,
                )

            record = AttendanceRepository.get_by_id(conn, attendance_id)
            AttendanceAuditRepository.add(
                conn,
                attendance_id=attendance_id,
                student_id=student.id,
                session_id=session_id,
                action="marked",
                old_status=None,
                new_status="present",
                old_marked_at=None,
                new_marked_at=now_iso,
                reason="Automated face recognition and liveness verification",
                performed_by=marked_by,
                performed_at=now_iso,
            )
            return AttendanceMarkOutcome(
                status=AttendanceMarkStatus.PRESENT,
                message="Present",
                recorded=True,
                student_id=student.id,
                student_name=student.full_name,
                roll_number=student.roll_number,
                session_id=session_id,
                attendance=record,
                liveness=liveness,
                recognition=recognition,
            )

    # ------------------------------------------------------------------
    # Administrator attendance operations
    # ------------------------------------------------------------------
    def list_session_attendance(
        self,
        session_id: int,
        *,
        search: str | None = None,
        status: str | None = None,
    ) -> list[AttendanceView]:
        clean_status = _validate_status(status) if status else None
        with self.database.connect() as conn:
            ClassSessionRepository.get_by_id(conn, session_id)
            return AttendanceRepository.list_for_session(
                conn, session_id, search=search, status=clean_status
            )

    def list_enrolled_students(self) -> list[StudentRecord]:
        with self.database.connect() as conn:
            return [s for s in StudentRepository.list_all(conn) if s.active]

    def mark_manual_attendance(
        self,
        actor: AdminActor,
        *,
        session_id: int,
        student_id: int,
        status: str = "present",
        reason: str,
        note: str = "",
    ) -> AttendanceMarkOutcome:
        admin = _require_admin(actor)
        clean_status = _validate_status(status)
        clean_reason = _require_non_empty(
            reason, "Manual attendance reason", max_length=500
        )
        clean_note = " ".join(note.strip().split())[:500] or clean_reason

        with self.database.transaction() as conn:
            student = StudentRepository.get_by_id(conn, student_id)
            if not student.active:
                raise AttendanceValidationError(
                    f"Student {student.roll_number} is inactive."
                )
            session = ClassSessionRepository.get_by_id(conn, session_id)
            if session.status == "closed":
                raise SessionStateError(
                    "Cannot mark attendance for a closed session."
                )

            existing = AttendanceRepository.get_by_student_session(
                conn, student_id=student.id, session_id=session_id
            )
            if existing is not None:
                return AttendanceMarkOutcome(
                    status=AttendanceMarkStatus.ALREADY_RECORDED,
                    message="Attendance already recorded for this session.",
                    recorded=False,
                    student_id=student.id,
                    student_name=student.full_name,
                    roll_number=student.roll_number,
                    session_id=session_id,
                    attendance=existing,
                )

            now_iso = utc_now_iso()
            attendance_id = AttendanceRepository.insert_if_absent(
                conn,
                student_id=student.id,
                session_id=session_id,
                marked_at=now_iso,
                status=clean_status,
                source="manual",
                marked_by=admin.username,
                note=clean_note,
                created_at=now_iso,
            )
            if attendance_id is None:
                existing = AttendanceRepository.get_by_student_session(
                    conn, student_id=student.id, session_id=session_id
                )
                return AttendanceMarkOutcome(
                    status=AttendanceMarkStatus.ALREADY_RECORDED,
                    message="Attendance already recorded for this session.",
                    recorded=False,
                    student_id=student.id,
                    student_name=student.full_name,
                    roll_number=student.roll_number,
                    session_id=session_id,
                    attendance=existing,
                )

            record = AttendanceRepository.get_by_id(conn, attendance_id)
            AttendanceAuditRepository.add(
                conn,
                attendance_id=attendance_id,
                student_id=student.id,
                session_id=session_id,
                action="manual_marked",
                old_status=None,
                new_status=clean_status,
                old_marked_at=None,
                new_marked_at=now_iso,
                reason=clean_reason,
                performed_by=admin.username,
                performed_at=now_iso,
            )
            return AttendanceMarkOutcome(
                status=AttendanceMarkStatus.PRESENT,
                message=f"Manual attendance recorded ({clean_status}).",
                recorded=True,
                student_id=student.id,
                student_name=student.full_name,
                roll_number=student.roll_number,
                session_id=session_id,
                attendance=record,
            )

    def correct_attendance(
        self,
        actor: AdminActor,
        *,
        attendance_id: int,
        new_status: str,
        reason: str,
        note: str | None = None,
        new_marked_at: str | None = None,
    ) -> AttendanceRecord:
        admin = _require_admin(actor)
        clean_status = _validate_status(new_status)
        clean_reason = _require_non_empty(
            reason, "Correction reason", max_length=500
        )
        clean_note = (
            " ".join(note.strip().split())[:500] if note is not None else None
        )

        with self.database.transaction() as conn:
            current = AttendanceRepository.get_by_id(conn, attendance_id)
            target_marked_at = (
                new_marked_at.strip()
                if new_marked_at and new_marked_at.strip()
                else current.marked_at
            )
            now_iso = utc_now_iso()
            updated = AttendanceRepository.update_status(
                conn,
                attendance_id,
                status=clean_status,
                marked_at=target_marked_at,
                note=clean_note,
                updated_at=now_iso,
            )
            AttendanceAuditRepository.add(
                conn,
                attendance_id=attendance_id,
                student_id=current.student_id,
                session_id=current.session_id,
                action="corrected",
                old_status=current.status,
                new_status=updated.status,
                old_marked_at=current.marked_at,
                new_marked_at=updated.marked_at,
                reason=clean_reason,
                performed_by=admin.username,
                performed_at=now_iso,
            )
            return updated

    def list_correction_history(
        self,
        *,
        session_id: int | None = None,
        attendance_id: int | None = None,
        limit: int = 200,
    ) -> list[AttendanceAuditView]:
        with self.database.connect() as conn:
            if session_id is not None:
                return AttendanceAuditRepository.list_for_session(conn, session_id)
            if attendance_id is not None:
                records = AttendanceAuditRepository.list_for_attendance(
                    conn, attendance_id
                )
                views: list[AttendanceAuditView] = []
                for row in records:
                    student = StudentRepository.get_by_id(conn, row.student_id)
                    views.append(
                        AttendanceAuditView(
                            id=row.id,
                            attendance_id=row.attendance_id,
                            student_id=row.student_id,
                            full_name=student.full_name,
                            roll_number=student.roll_number,
                            session_id=row.session_id,
                            action=row.action,
                            old_status=row.old_status,
                            new_status=row.new_status,
                            old_marked_at=row.old_marked_at,
                            new_marked_at=row.new_marked_at,
                            reason=row.reason,
                            performed_by=row.performed_by,
                            performed_at=row.performed_at,
                        )
                    )
                return views
            return AttendanceAuditRepository.list_all(conn, limit=limit)

    def export_session_csv(
        self,
        session_id: int,
        *,
        search: str | None = None,
        status: str | None = None,
    ) -> str:
        """Export session attendance rows as RFC 4180 CSV."""
        rows = self.list_session_attendance(
            session_id, search=search, status=status
        )
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(
            [
                "attendance_id",
                "roll_number",
                "full_name",
                "course_code",
                "course_name",
                "session_id",
                "session_date",
                "start_time",
                "end_time",
                "status",
                "source",
                "marked_at",
                "marked_by",
                "note",
            ]
        )
        for item in rows:
            writer.writerow(
                [
                    item.attendance_id,
                    _csv_safe(item.roll_number),
                    _csv_safe(item.full_name),
                    _csv_safe(item.course_code),
                    _csv_safe(item.course_name),
                    item.session_id,
                    _csv_safe(item.session_date),
                    _csv_safe(item.start_time),
                    _csv_safe(item.end_time),
                    _csv_safe(item.status),
                    _csv_safe(item.source),
                    _csv_safe(item.marked_at),
                    _csv_safe(item.marked_by),
                    _csv_safe(item.note),
                ]
            )
        return buffer.getvalue()
