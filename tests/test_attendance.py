"""Phase 5 attendance management tests against temporary SQLite databases."""

from __future__ import annotations

import csv
import io
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from src.attendance.service import (
    AdminActor,
    AttendanceMarkStatus,
    AttendanceService,
    verify_admin_passcode,
)
from src.config import LivenessSettings, RecognitionSettings, resolve_admin_passcode
from src.db.attendance_repositories import AttendanceRepository
from src.db.database import Database
from src.db.repositories import ConsentRepository, EmbeddingRepository, StudentRepository
from src.enrollment.face_encoder import DetectedFace, FaceEncoder
from src.enrollment.service import EnrollmentService, RegistrationInput
from src.errors import (
    AdminAuthorizationError,
    AttendanceValidationError,
    DuplicateCourseCodeError,
    SessionStateError,
)
from src.liveness.active import ActiveLivenessSnapshot, ActiveStatus, ChallengeKind
from src.liveness.combined import LivenessDecision, LivenessStatus
from src.liveness.passive import PassiveLivenessResult
from src.liveness.service import FrameLivenessResult
from src.recognition.service import RecognitionService
from src.security.embedding_cipher import EmbeddingCipher


class _FakeLivenessService:
    """Deterministic stand-in for LivenessService to test all decision paths."""

    def __init__(
        self,
        *,
        face_count: int = 1,
        is_live: bool = True,
        status: LivenessStatus = LivenessStatus.VERIFIED,
        reason: str = "Passive and active checks passed.",
    ):
        self.face_count = face_count
        self.is_live = is_live
        self.status = status
        self.reason = reason

    def process_frame(
        self,
        frame: np.ndarray,
        now: float | None = None,
        *,
        passive_threshold: float | None = None,
    ) -> FrameLivenessResult:
        challenge_status = (
            ActiveStatus.PASSED
            if self.is_live
            else (
                ActiveStatus.TIMED_OUT
                if self.status is LivenessStatus.REJECTED_CHALLENGE
                else ActiveStatus.FAILED
            )
        )
        active = ActiveLivenessSnapshot(
            status=challenge_status,
            challenge_kind=ChallengeKind.BLINK,
            instruction="Blink once",
            message=self.reason,
            challenge_index=0,
            challenge_count=1,
            challenges=(ChallengeKind.BLINK,),
            time_remaining_seconds=5.0,
            face_count=self.face_count,
        )
        passive = (
            PassiveLivenessResult(
                live_score=0.95 if self.is_live else 0.10,
                spoof_score=0.05 if self.is_live else 0.90,
                label="live" if self.is_live else "spoof",
                label_index=1 if self.is_live else 0,
                is_live=self.is_live,
                threshold=0.5,
                probabilities=(0.05, 0.95, 0.0) if self.is_live else (0.90, 0.10, 0.0),
                face_box=(0, 0, 80, 80),
            )
            if self.face_count == 1
            else None
        )
        decision = LivenessDecision(
            status=self.status,
            verified=self.is_live,
            message=self.reason,
            passive_message=self.reason,
            active_message=self.reason,
            face_count=self.face_count,
            passive_live_score=0.95 if self.is_live else 0.10,
            passive_threshold=0.5,
        )
        return FrameLivenessResult(
            face_count=self.face_count,
            face=None,
            passive=passive,
            passive_error=None,
            active=active,
            decision=decision,
            latency_ms=1.0,
        )


@pytest.fixture
def admin() -> AdminActor:
    return AdminActor(username="admin-test", is_admin=True)


@pytest.fixture
def attendance_service(db: Database) -> AttendanceService:
    return AttendanceService(db)


@pytest.fixture
def enrolled_student_id(
    service: EnrollmentService,
    registration: RegistrationInput,
    source_frame: np.ndarray,
    settings,
) -> int:
    session = service.start_session(registration)
    for _ in range(settings.min_samples):
        assert service.add_sample(session, source_frame).accepted
    result = service.finalize(session)
    return result.student_id


@pytest.fixture
def recognition_service(
    db: Database, encoder: FaceEncoder, cipher: EmbeddingCipher
) -> RecognitionService:
    return RecognitionService(db, encoder, cipher, RecognitionSettings())


def _create_active_session(
    attendance_service: AttendanceService, admin: AdminActor
) -> int:
    course = attendance_service.create_course(
        admin, code="CS-301", name="Computer Vision", instructor="Dr. Ada"
    )
    session = attendance_service.create_session(
        admin,
        course_id=course.id,
        session_date="2026-12-08",
        start_time="09:00",
        end_time="10:30",
    )
    attendance_service.start_session(admin, session.id)
    return session.id


def test_migration_preserves_phase2_data_and_adds_phase5_tables(
    tmp_path: Path,
    encoder: FaceEncoder,
    source_frame: np.ndarray,
    cipher: EmbeddingCipher,
) -> None:
    db_path = tmp_path / "legacy_phase2.db"
    with sqlite3.connect(str(db_path)) as conn:
        conn.executescript(
            """
            PRAGMA foreign_keys = ON;
            CREATE TABLE students (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                roll_number TEXT NOT NULL COLLATE NOCASE UNIQUE,
                course TEXT NOT NULL,
                registration_date TEXT NOT NULL,
                active INTEGER NOT NULL DEFAULT 1,
                created_at TEXT NOT NULL
            );
            CREATE TABLE face_embeddings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL,
                embedding BLOB NOT NULL,
                dimension INTEGER NOT NULL,
                model_name TEXT NOT NULL,
                model_version TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE
            );
            CREATE TABLE consent_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL,
                consent_given INTEGER NOT NULL,
                consent_date TEXT NOT NULL,
                retention_policy TEXT NOT NULL,
                policy_version TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE
            );
            PRAGMA user_version = 0;
            """
        )
        faces = encoder.detect(source_frame)
        token = cipher.encrypt(encoder.embed(source_frame, faces[0]))
        conn.execute(
            "INSERT INTO students (full_name, roll_number, course, registration_date, created_at) "
            "VALUES ('Legacy Student', 'LEG-001', 'CS-101', '2026-12-01', '2026-12-01T00:00:00+00:00')"
        )
        conn.execute(
            "INSERT INTO consent_records (student_id, consent_given, consent_date, retention_policy, policy_version, created_at) "
            "VALUES (1, 1, '2026-12-01', 'policy', 'v1', '2026-12-01T00:00:00+00:00')"
        )
        conn.execute(
            "INSERT INTO face_embeddings (student_id, embedding, dimension, model_name, model_version, created_at) "
            "VALUES (1, ?, 128, 'SFace', '2021dec', '2026-12-01T00:00:00+00:00')",
            (token,),
        )
        conn.commit()

    migrated = Database(db_path)
    migrated.initialize()

    assert migrated.schema_version() == 1
    assert set(migrated.table_names()) == {
        "attendance",
        "attendance_audit",
        "class_sessions",
        "consent_records",
        "courses",
        "face_embeddings",
        "students",
    }
    with migrated.connect() as conn:
        assert StudentRepository.count(conn) == 1
        student = StudentRepository.get_by_roll(conn, "LEG-001")
        assert student.full_name == "Legacy Student"
        assert ConsentRepository.latest_for_student(conn, student.id).consent_given == 1
        templates = EmbeddingRepository.list_recognition_templates(conn)
        assert len(templates) == 1
        decrypted = cipher.decrypt(templates[0].embedding)
        assert decrypted.shape == (1, 128)


def test_course_creation_validation_and_authorization(
    attendance_service: AttendanceService, admin: AdminActor
) -> None:
    with pytest.raises(AdminAuthorizationError):
        attendance_service.create_course(
            AdminActor(username="user", is_admin=False),
            code="CS-101",
            name="Intro",
        )

    course = attendance_service.create_course(
        admin, code="cs-101", name="Intro to CS", instructor="Dr. Turing"
    )
    assert course.code == "CS-101"
    assert course.active == 1

    with pytest.raises(DuplicateCourseCodeError):
        attendance_service.create_course(
            admin, code="CS-101", name="Duplicate"
        )


def test_session_creation_start_and_closure(
    attendance_service: AttendanceService, admin: AdminActor
) -> None:
    course = attendance_service.create_course(
        admin, code="CS-202", name="Algorithms"
    )
    with pytest.raises(AttendanceValidationError):
        attendance_service.create_session(
            admin,
            course_id=course.id,
            session_date="2026-12-08",
            start_time="11:00",
            end_time="10:00",
        )

    session = attendance_service.create_session(
        admin,
        course_id=course.id,
        session_date="2026-12-08",
        start_time="09:00",
        end_time="10:00",
    )
    assert session.status == "scheduled"

    started = attendance_service.start_session(admin, session.id)
    assert started.status == "active"
    assert started.started_at is not None

    closed = attendance_service.close_session(admin, session.id)
    assert closed.status == "closed"
    assert closed.closed_at is not None

    with pytest.raises(SessionStateError):
        attendance_service.start_session(admin, session.id)


def test_successful_attendance_marking_and_duplicate_prevention(
    attendance_service: AttendanceService,
    admin: AdminActor,
    enrolled_student_id: int,
    recognition_service: RecognitionService,
    source_frame: np.ndarray,
    db: Database,
) -> None:
    session_id = _create_active_session(attendance_service, admin)
    liveness = _FakeLivenessService(is_live=True, status=LivenessStatus.VERIFIED)

    first = attendance_service.mark_from_frame(
        session_id,
        source_frame,
        liveness_service=liveness,  # type: ignore[arg-type]
        recognition_service=recognition_service,
    )
    assert first.status is AttendanceMarkStatus.PRESENT
    assert first.recorded is True
    assert first.student_id == enrolled_student_id
    assert first.attendance is not None
    original_ts = first.attendance.marked_at

    second = attendance_service.mark_from_frame(
        session_id,
        source_frame,
        liveness_service=liveness,  # type: ignore[arg-type]
        recognition_service=recognition_service,
    )
    assert second.status is AttendanceMarkStatus.ALREADY_RECORDED
    assert second.recorded is False
    assert second.message == "Attendance already recorded for this session."
    assert second.attendance is not None
    assert second.attendance.marked_at == original_ts

    with db.connect() as conn:
        assert AttendanceRepository.count(conn) == 1


def test_database_unique_constraint_prevents_duplicate_rows(
    attendance_service: AttendanceService,
    admin: AdminActor,
    enrolled_student_id: int,
    db: Database,
) -> None:
    session_id = _create_active_session(attendance_service, admin)
    with db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO attendance
                (student_id, session_id, marked_at, status, source, marked_by, note, created_at)
            VALUES (?, ?, '2026-12-08T09:00:00+00:00', 'present', 'face', 'system', '', '2026-12-08T09:00:00+00:00')
            """,
            (enrolled_student_id, session_id),
        )
    with pytest.raises(sqlite3.IntegrityError):
        with db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO attendance
                    (student_id, session_id, marked_at, status, source, marked_by, note, created_at)
                VALUES (?, ?, '2026-12-08T09:05:00+00:00', 'present', 'face', 'system', '', '2026-12-08T09:05:00+00:00')
                """,
                (enrolled_student_id, session_id),
            )


def test_concurrent_duplicate_attempts_record_only_once(
    attendance_service: AttendanceService,
    admin: AdminActor,
    enrolled_student_id: int,
    recognition_service: RecognitionService,
    source_frame: np.ndarray,
    db: Database,
) -> None:
    session_id = _create_active_session(attendance_service, admin)
    recognition_service.load_templates(force=True)
    liveness = _FakeLivenessService(is_live=True, status=LivenessStatus.VERIFIED)

    def attempt() -> AttendanceMarkStatus:
        outcome = attendance_service.mark_from_frame(
            session_id,
            source_frame,
            liveness_service=liveness,  # type: ignore[arg-type]
            recognition_service=recognition_service,
        )
        return outcome.status

    with ThreadPoolExecutor(max_workers=6) as pool:
        statuses = list(pool.map(lambda _: attempt(), range(8)))

    assert statuses.count(AttendanceMarkStatus.PRESENT) == 1
    assert statuses.count(AttendanceMarkStatus.ALREADY_RECORDED) == 7
    with db.connect() as conn:
        assert AttendanceRepository.count(conn) == 1


def test_unknown_person_rejection(
    attendance_service: AttendanceService,
    admin: AdminActor,
    recognition_service: RecognitionService,
    source_frame: np.ndarray,
    db: Database,
) -> None:
    # No students enrolled -> unknown person
    session_id = _create_active_session(attendance_service, admin)
    liveness = _FakeLivenessService(is_live=True, status=LivenessStatus.VERIFIED)

    outcome = attendance_service.mark_from_frame(
        session_id,
        source_frame,
        liveness_service=liveness,  # type: ignore[arg-type]
        recognition_service=recognition_service,
    )
    assert outcome.status is AttendanceMarkStatus.UNKNOWN_PERSON
    assert outcome.recorded is False
    with db.connect() as conn:
        assert AttendanceRepository.count(conn) == 0


def test_ambiguous_recognition_rejection(
    attendance_service: AttendanceService,
    admin: AdminActor,
    service: EnrollmentService,
    source_frame: np.ndarray,
    recognition_service: RecognitionService,
    settings,
    db: Database,
) -> None:
    # Enroll two different students with the same face image -> scores tie -> AMBIGUOUS
    for idx in (1, 2):
        reg = RegistrationInput(
            full_name=f"Twin Student {idx}",
            roll_number=f"TWIN-{idx}",
            course="CS-301",
            registration_date=date.today(),
            consent_given=True,
        )
        s = service.start_session(reg)
        for _ in range(settings.min_samples):
            assert service.add_sample(s, source_frame).accepted
        service.finalize(s)

    session_id = _create_active_session(attendance_service, admin)
    liveness = _FakeLivenessService(is_live=True, status=LivenessStatus.VERIFIED)

    outcome = attendance_service.mark_from_frame(
        session_id,
        source_frame,
        liveness_service=liveness,  # type: ignore[arg-type]
        recognition_service=recognition_service,
    )
    assert outcome.status is AttendanceMarkStatus.AMBIGUOUS_IDENTITY
    assert outcome.recorded is False
    with db.connect() as conn:
        assert AttendanceRepository.count(conn) == 0


@pytest.mark.parametrize(
    "liveness_status",
    [LivenessStatus.REJECTED_SPOOF, LivenessStatus.REJECTED_CHALLENGE],
)
def test_liveness_failure_and_timeout_rejection(
    attendance_service: AttendanceService,
    admin: AdminActor,
    enrolled_student_id: int,
    recognition_service: RecognitionService,
    source_frame: np.ndarray,
    db: Database,
    liveness_status: LivenessStatus,
) -> None:
    session_id = _create_active_session(attendance_service, admin)
    liveness = _FakeLivenessService(
        is_live=False,
        status=liveness_status,
        reason="Spoof or challenge timeout",
    )

    outcome = attendance_service.mark_from_frame(
        session_id,
        source_frame,
        liveness_service=liveness,  # type: ignore[arg-type]
        recognition_service=recognition_service,
    )
    assert outcome.status is AttendanceMarkStatus.LIVENESS_FAILED
    assert outcome.recorded is False
    with db.connect() as conn:
        assert AttendanceRepository.count(conn) == 0


def test_multiple_face_rejection(
    attendance_service: AttendanceService,
    admin: AdminActor,
    enrolled_student_id: int,
    recognition_service: RecognitionService,
    source_frame: np.ndarray,
    db: Database,
) -> None:
    session_id = _create_active_session(attendance_service, admin)
    liveness = _FakeLivenessService(
        face_count=2, is_live=False, status=LivenessStatus.REJECTED_MULTIPLE_FACES
    )

    outcome = attendance_service.mark_from_frame(
        session_id,
        source_frame,
        liveness_service=liveness,  # type: ignore[arg-type]
        recognition_service=recognition_service,
    )
    assert outcome.status is AttendanceMarkStatus.MULTIPLE_FACES
    assert outcome.recorded is False
    with db.connect() as conn:
        assert AttendanceRepository.count(conn) == 0


def test_withdrawn_consent_rejection(
    attendance_service: AttendanceService,
    admin: AdminActor,
    enrolled_student_id: int,
    recognition_service: RecognitionService,
    source_frame: np.ndarray,
    db: Database,
) -> None:
    session_id = _create_active_session(attendance_service, admin)
    # Withdraw consent by appending consent_given=0
    with db.transaction() as conn:
        ConsentRepository.add(
            conn,
            student_id=enrolled_student_id,
            consent_given=False,
            consent_date="2099-01-01T00:00:00+00:00",
            retention_policy="withdrawn",
            policy_version="2026-12-v1",
            created_at="2099-01-01T00:00:00+00:00",
        )

    liveness = _FakeLivenessService(is_live=True, status=LivenessStatus.VERIFIED)
    outcome = attendance_service.mark_from_frame(
        session_id,
        source_frame,
        liveness_service=liveness,  # type: ignore[arg-type]
        recognition_service=recognition_service,
    )
    assert outcome.status is AttendanceMarkStatus.CONSENT_REQUIRED
    assert outcome.recorded is False
    with db.connect() as conn:
        assert AttendanceRepository.count(conn) == 0


def test_closed_session_rejection(
    attendance_service: AttendanceService,
    admin: AdminActor,
    enrolled_student_id: int,
    recognition_service: RecognitionService,
    source_frame: np.ndarray,
    db: Database,
) -> None:
    session_id = _create_active_session(attendance_service, admin)
    attendance_service.close_session(admin, session_id)
    liveness = _FakeLivenessService(is_live=True, status=LivenessStatus.VERIFIED)

    outcome = attendance_service.mark_from_frame(
        session_id,
        source_frame,
        liveness_service=liveness,  # type: ignore[arg-type]
        recognition_service=recognition_service,
    )
    assert outcome.status is AttendanceMarkStatus.SESSION_CLOSED
    assert outcome.recorded is False

    with pytest.raises(SessionStateError):
        attendance_service.mark_manual_attendance(
            admin,
            session_id=session_id,
            student_id=enrolled_student_id,
            status="present",
            reason="Should fail on closed session",
        )
    with db.connect() as conn:
        assert AttendanceRepository.count(conn) == 0


def test_manual_attendance_correction_audit_and_csv_export(
    attendance_service: AttendanceService,
    admin: AdminActor,
    enrolled_student_id: int,
) -> None:
    session_id = _create_active_session(attendance_service, admin)

    # Ordinary user cannot mark manually or correct
    non_admin = AdminActor(username="student", is_admin=False)
    with pytest.raises(AdminAuthorizationError):
        attendance_service.mark_manual_attendance(
            non_admin,
            session_id=session_id,
            student_id=enrolled_student_id,
            status="present",
            reason="Unauthorized",
        )

    # Reason is mandatory
    with pytest.raises(AttendanceValidationError):
        attendance_service.mark_manual_attendance(
            admin,
            session_id=session_id,
            student_id=enrolled_student_id,
            status="present",
            reason="   ",
        )

    manual = attendance_service.mark_manual_attendance(
        admin,
        session_id=session_id,
        student_id=enrolled_student_id,
        status="late",
        reason="Webcam hardware failure",
    )
    assert manual.recorded is True
    assert manual.attendance is not None
    attendance_id = manual.attendance.id

    # Manual duplicate is also blocked
    dup_manual = attendance_service.mark_manual_attendance(
        admin,
        session_id=session_id,
        student_id=enrolled_student_id,
        status="present",
        reason="Retry",
    )
    assert dup_manual.status is AttendanceMarkStatus.ALREADY_RECORDED
    assert dup_manual.recorded is False

    # Correction requires reason and writes audit history
    with pytest.raises(AttendanceValidationError):
        attendance_service.correct_attendance(
            admin,
            attendance_id=attendance_id,
            new_status="excused",
            reason="",
        )

    corrected = attendance_service.correct_attendance(
        admin,
        attendance_id=attendance_id,
        new_status="excused",
        reason="Approved medical note",
    )
    assert corrected.status == "excused"

    history = attendance_service.list_correction_history(session_id=session_id)
    assert len(history) == 2
    assert history[0].action == "manual_marked"
    assert history[0].new_status == "late"
    assert history[0].reason == "Webcam hardware failure"
    assert history[1].action == "corrected"
    assert history[1].old_status == "late"
    assert history[1].new_status == "excused"
    assert history[1].reason == "Approved medical note"
    assert history[1].performed_by == "admin-test"

    # CSV export
    csv_text = attendance_service.export_session_csv(session_id)
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == 1
    assert rows[0]["roll_number"] == "TEST-2026-001"
    assert rows[0]["course_code"] == "CS-301"
    assert rows[0]["status"] == "excused"
    assert rows[0]["source"] == "manual"


def test_admin_passcode_verification(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FACE_ATTENDANCE_ADMIN_PASSCODE", "s3cr3t-pass")
    assert verify_admin_passcode("s3cr3t-pass") is True
    assert verify_admin_passcode("wrong") is False


def test_admin_passcode_is_locked_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a configured passcode the admin gate must reject everything."""
    monkeypatch.delenv("FACE_ATTENDANCE_ADMIN_PASSCODE", raising=False)
    assert resolve_admin_passcode() is None
    assert verify_admin_passcode("") is False
    assert verify_admin_passcode("admin123") is False
    assert verify_admin_passcode("anything") is False
