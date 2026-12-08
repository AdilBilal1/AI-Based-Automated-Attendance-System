"""Tests for Phase 3 recognition logic.

The real-image tests use the repository's real SFace embeddings. Controlled
vectors are used only to exercise decision arithmetic (unknown rejection,
ambiguity, dimension errors); they are not accuracy measurements.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pytest
from cryptography.fernet import Fernet

from src.config import RecognitionSettings
from src.db.database import Database
from src.enrollment.service import RegistrationInput
from src.errors import (
    EmbeddingValidationError,
    RecognitionDataError,
)
from src.recognition.matching import (
    RecognitionStatus,
    StudentMatch,
    StudentTemplates,
    cosine_similarity,
    decide,
    match_embedding,
    validate_embedding,
)
from src.recognition.service import RecognitionService
from src.security.embedding_cipher import EmbeddingCipher


def _enroll(
    service,
    frame: np.ndarray,
    *,
    full_name: str,
    roll_number: str,
    samples: int = 10,
):
    registration = RegistrationInput(
        full_name=full_name,
        roll_number=roll_number,
        course="CS-301",
        registration_date=date.today(),
        consent_given=True,
    )
    session = service.start_session(registration)
    for _ in range(samples):
        result = service.add_sample(session, frame)
        assert result.accepted, result.reason
    return service.finalize(session)


@pytest.fixture
def recognition_settings() -> RecognitionSettings:
    return RecognitionSettings(
        threshold=0.363,
        ambiguity_margin=0.05,
        template_cache_seconds=0.0,
    )


@pytest.fixture
def recognition_service(
    db: Database,
    encoder,
    cipher: EmbeddingCipher,
    recognition_settings: RecognitionSettings,
) -> RecognitionService:
    return RecognitionService(db, encoder, cipher, recognition_settings)


def test_cosine_similarity_is_normalized_and_symmetric() -> None:
    a = np.zeros(128, dtype=np.float32)
    b = np.zeros(128, dtype=np.float32)
    a[0] = 2.0
    b[0] = 7.0
    assert cosine_similarity(a, b) == pytest.approx(1.0)

    c = np.zeros(128, dtype=np.float32)
    c[1] = 1.0
    assert cosine_similarity(a, c) == pytest.approx(0.0)
    assert cosine_similarity(a, -b) == pytest.approx(-1.0)
    assert cosine_similarity(a, b) == cosine_similarity(b, a)


def test_embedding_dimension_validation(recognition_service) -> None:
    with pytest.raises(EmbeddingValidationError):
        validate_embedding(np.zeros(127, dtype=np.float32))
    with pytest.raises(EmbeddingValidationError):
        validate_embedding(np.full(128, np.nan, dtype=np.float32))
    with pytest.raises(EmbeddingValidationError):
        cosine_similarity(np.ones(128), np.ones(127))
    with pytest.raises(EmbeddingValidationError):
        cosine_similarity(np.zeros(128), np.ones(128))
    with pytest.raises(EmbeddingValidationError):
        recognition_service.recognize_embedding(np.zeros((1, 127), dtype=np.float32))


def test_multiple_templates_use_best_score() -> None:
    first = np.zeros(128, dtype=np.float32)
    first[0] = 1.0
    second = np.zeros(128, dtype=np.float32)
    second[1] = 1.0
    student = StudentTemplates(
        student_id=1,
        full_name="Multi Template",
        roll_number="MULTI-1",
        embeddings=(first, second),
    )
    probe = first.reshape(1, 128)
    matches = match_embedding(probe, (student,))
    assert len(matches) == 1
    assert matches[0].best_score == pytest.approx(1.0)


def test_known_student_matching_end_to_end(
    recognition_service,
    service,
    source_frame,
) -> None:
    saved = _enroll(
        service,
        source_frame,
        full_name="Known Student",
        roll_number="KNOWN-001",
    )
    result = recognition_service.recognize_frame(source_frame)

    assert len(result.faces) == 1
    face = result.faces[0]
    assert face.status is RecognitionStatus.KNOWN
    assert face.student is not None
    assert face.student.student_id == saved.student_id
    assert face.student.roll_number == "KNOWN-001"
    assert face.best_score is not None and face.best_score > 0.9
    assert result.student_count == 1
    assert result.template_count == 10


def test_all_faces_in_a_frame_are_processed(
    recognition_service,
    service,
    source_frame,
) -> None:
    saved = _enroll(
        service,
        source_frame,
        full_name="Two Face Frame",
        roll_number="TWO-001",
    )
    two_people = np.hstack([source_frame, source_frame])
    result = recognition_service.recognize_frame(two_people)

    assert len(result.faces) == 2
    assert all(
        face.status is RecognitionStatus.KNOWN for face in result.faces
    )
    assert all(
        face.student is not None
        and face.student.student_id == saved.student_id
        for face in result.faces
    )


def test_multiple_enrolled_templates_per_student(
    recognition_service,
    service,
    source_frame,
) -> None:
    _enroll(
        service,
        source_frame,
        full_name="Template Count",
        roll_number="TEMPLATE-001",
    )
    templates = recognition_service.load_templates(force=True)
    assert templates.student_count == 1
    assert templates.template_count == 10
    assert len(templates.students[0].embeddings) == 10
    assert all(vector.shape == (128,) for vector in templates.students[0].embeddings)


def test_unknown_person_is_rejected(
    recognition_service,
    service,
    source_frame,
) -> None:
    _enroll(
        service,
        source_frame,
        full_name="Enrolled Person",
        roll_number="ENROLLED-001",
    )
    templates = recognition_service.load_templates(force=True)
    stored = templates.students[0].embeddings[0]

    # Controlled probe with similarity -1.0. This tests the threshold decision,
    # not real-world impostor accuracy.
    decision = recognition_service.recognize_embedding(
        (-stored).reshape(1, -1)
    )
    assert decision.status is RecognitionStatus.UNKNOWN
    assert decision.student is None
    assert "below" in decision.reason.lower()


def test_ambiguous_match_is_not_assigned(
    recognition_service,
    service,
    source_frame,
) -> None:
    _enroll(
        service,
        source_frame,
        full_name="First Enrolled",
        roll_number="AMBIG-001",
    )
    _enroll(
        service,
        source_frame,
        full_name="Second Enrolled",
        roll_number="AMBIG-002",
    )

    result = recognition_service.recognize_frame(source_frame)
    assert len(result.faces) == 1
    face = result.faces[0]
    assert face.status is RecognitionStatus.AMBIGUOUS
    assert face.student is None
    assert face.second_best is not None
    assert len(face.candidates) == 2
    assert "ambiguous" in face.reason.lower()


def test_empty_enrollment_database_reports_unknown(
    recognition_service,
    source_frame,
) -> None:
    result = recognition_service.recognize_frame(source_frame)
    assert result.student_count == 0
    assert result.template_count == 0
    assert len(result.faces) == 1
    face = result.faces[0]
    assert face.status is RecognitionStatus.UNKNOWN
    assert face.student is None
    assert "no enrolled students" in face.reason.lower()


def test_decryption_error_is_reported(
    service,
    db,
    encoder,
    source_frame,
    recognition_settings,
) -> None:
    _enroll(
        service,
        source_frame,
        full_name="Encrypted Person",
        roll_number="CRYPTO-001",
    )
    wrong_cipher = EmbeddingCipher(Fernet.generate_key())
    broken = RecognitionService(db, encoder, wrong_cipher, recognition_settings)
    with pytest.raises(RecognitionDataError, match="decrypt"):
        broken.load_templates(force=True)


def test_missing_key_with_no_templates_is_allowed(
    db,
    encoder,
    recognition_settings,
) -> None:
    service = RecognitionService(db, encoder, None, recognition_settings)
    templates = service.load_templates(force=True)
    assert templates.is_empty


def test_missing_key_with_templates_is_reported(
    service,
    db,
    encoder,
    source_frame,
    recognition_settings,
) -> None:
    _enroll(
        service,
        source_frame,
        full_name="Key Person",
        roll_number="KEY-001",
    )
    broken = RecognitionService(db, encoder, None, recognition_settings)
    with pytest.raises(RecognitionDataError, match="key"):
        broken.load_templates(force=True)


def test_database_error_is_reported(
    tmp_path: Path,
    encoder,
    cipher,
    recognition_settings,
) -> None:
    missing = Database(tmp_path / "missing_directory" / "attendance.db")
    broken = RecognitionService(missing, encoder, cipher, recognition_settings)
    with pytest.raises(RecognitionDataError, match="database"):
        broken.load_templates(force=True)


def test_threshold_configuration_and_decisions(monkeypatch) -> None:
    with pytest.raises(ValueError):
        RecognitionSettings(threshold=-0.01)
    with pytest.raises(ValueError):
        RecognitionSettings(threshold=1.01)
    with pytest.raises(ValueError):
        RecognitionSettings(ambiguity_margin=-0.1)

    monkeypatch.setenv("FACE_ATTENDANCE_RECOGNITION_THRESHOLD", "0.72")
    monkeypatch.setenv("FACE_ATTENDANCE_RECOGNITION_AMBIGUITY_MARGIN", "0.02")
    settings = RecognitionSettings.from_env()
    assert settings.threshold == pytest.approx(0.72)
    assert settings.ambiguity_margin == pytest.approx(0.02)
    overridden = RecognitionSettings.from_env(threshold=0.5)
    assert overridden.threshold == pytest.approx(0.5)

    match = StudentMatch(
        student_id=1,
        full_name="Threshold Person",
        roll_number="THRESH-001",
        best_score=0.80,
    )
    assert (
        decide((match,), threshold=0.9, ambiguity_margin=0.05).status
        is RecognitionStatus.UNKNOWN
    )
    assert (
        decide((match,), threshold=0.5, ambiguity_margin=0.05).status
        is RecognitionStatus.KNOWN
    )
