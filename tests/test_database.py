from __future__ import annotations

import sqlite3
from datetime import date

import pytest

from src.db.database import Database
from src.db.repositories import StudentRepository
from src.enrollment.service import RegistrationInput
from src.errors import ConsentRequiredError, DuplicateRollNumberError, ValidationError


def test_database_creates_required_tables(db: Database) -> None:
    assert db.table_names() == [
        "attendance",
        "attendance_audit",
        "class_sessions",
        "consent_records",
        "courses",
        "face_embeddings",
        "students",
    ]
    assert db.path.exists()
    assert db.schema_version() == 1


def test_student_table_prevents_duplicate_roll_case_insensitively(
    db: Database,
) -> None:
    with db.transaction() as conn:
        StudentRepository.create(
            conn,
            full_name="First Student",
            roll_number="BSCS-001",
            course="CS-301",
            registration_date="2026-12-08",
        )

    with pytest.raises(DuplicateRollNumberError):
        with db.transaction() as conn:
            StudentRepository.create(
                conn,
                full_name="Second Student",
                roll_number="bscs-001",
                course="CS-302",
                registration_date="2026-12-08",
            )

    with db.connect() as conn:
        assert StudentRepository.count(conn) == 1


def test_registration_requires_biometric_consent() -> None:
    registration = RegistrationInput(
        full_name="No Consent",
        roll_number="TEST-001",
        course="CS-301",
        registration_date=date.today(),
        consent_given=False,
    )
    with pytest.raises(ConsentRequiredError):
        registration.normalized()


@pytest.mark.parametrize(
    "overrides",
    [
        {"full_name": " "},
        {"roll_number": " "},
        {"course": " "},
        {"registration_date": "not-a-date"},
        {"registration_date": "2999-01-01"},
    ],
)
def test_registration_rejects_invalid_values(overrides: dict) -> None:
    values = {
        "full_name": "Valid Name",
        "roll_number": "TEST-002",
        "course": "CS-301",
        "registration_date": date.today(),
        "consent_given": True,
    }
    values.update(overrides)
    with pytest.raises(ValidationError):
        RegistrationInput(**values).normalized()


def test_service_rejects_duplicate_roll_before_capture(
    service, registration, source_frame
) -> None:
    session = service.start_session(registration)
    for _ in range(10):
        assert service.add_sample(session, source_frame).accepted
    service.finalize(session)

    duplicate = RegistrationInput(
        full_name="Another Person",
        roll_number=registration.roll_number.lower(),
        course="CS-302",
        registration_date=date.today(),
        consent_given=True,
    )
    with pytest.raises(DuplicateRollNumberError):
        service.start_session(duplicate)
