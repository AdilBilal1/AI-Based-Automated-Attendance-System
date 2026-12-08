from __future__ import annotations

import stat
from datetime import date
from pathlib import Path

import numpy as np
import pytest
from cryptography.fernet import Fernet

from src.db.repositories import (
    ConsentRepository,
    EmbeddingRepository,
    StudentRepository,
)
from src.enrollment.service import RegistrationInput
from src.errors import (
    ConsentRequiredError,
    EmbeddingCryptoError,
    EnrollmentIncompleteError,
    StudentNotFoundError,
)
from src.security.embedding_cipher import EmbeddingCipher


def _raw_embedding(frame: np.ndarray, encoder) -> np.ndarray:
    faces = encoder.detect(frame)
    assert len(faces) == 1
    return encoder.embed(frame, faces[0])


def test_registration_persists_consent_and_encrypted_embeddings(
    service,
    enrolled_session,
    source_frame,
    encoder,
    db,
) -> None:
    expected = _raw_embedding(source_frame, encoder)
    result = service.finalize(enrolled_session)

    student = service.get_student(result.student_id)
    assert student.roll_number == "TEST-2026-001"
    assert student.full_name == "Test Subject"
    assert student.course == "CS-301"
    assert result.embedding_count == 10
    assert result.consent_date

    with db.connect() as conn:
        consents = ConsentRepository.list_for_student(conn, student.id)
        stored = EmbeddingRepository.list_for_student(conn, student.id)

    assert len(consents) == 1
    assert consents[0].consent_given == 1
    assert consents[0].retention_policy
    assert consents[0].policy_version
    assert consents[0].consent_date

    assert len(stored) == 10
    assert all(row.dimension == 128 for row in stored)
    assert all(row.model_name == "SFace" for row in stored)
    assert all(row.model_version == "2021dec" for row in stored)

    raw_bytes = np.ascontiguousarray(expected, dtype="<f4").tobytes()
    assert all(row.embedding != raw_bytes for row in stored)
    assert all(len(row.embedding) > len(raw_bytes) for row in stored)

    decrypted = service.get_embeddings(student.id)
    assert len(decrypted) == 10
    for vector in decrypted:
        assert vector.shape == (1, 128)
        assert vector.dtype == np.float32
        assert np.all(np.isfinite(vector))
        np.testing.assert_allclose(vector, expected, rtol=1e-5, atol=1e-5)

    summaries = service.list_summaries()
    assert len(summaries) == 1
    assert summaries[0].embedding_count == 10
    assert summaries[0].consent_date == consents[0].consent_date


def test_encryption_rejects_wrong_key_and_tampered_ciphertext(
    service, enrolled_session, db, cipher
) -> None:
    result = service.finalize(enrolled_session)
    with db.connect() as conn:
        stored = EmbeddingRepository.list_for_student(conn, result.student_id)

    wrong_key_cipher = EmbeddingCipher(Fernet.generate_key())
    with pytest.raises(EmbeddingCryptoError):
        wrong_key_cipher.decrypt(stored[0].embedding)

    tampered = bytearray(stored[0].embedding)
    tampered[-1] ^= 0x01
    with pytest.raises(EmbeddingCryptoError):
        cipher.decrypt(bytes(tampered))

    # The original key must still open the original token.
    assert service.get_embeddings(result.student_id)[0].shape == (1, 128)


def test_key_permissions_and_key_is_outside_database(
    cipher: EmbeddingCipher, key_file: Path, db
) -> None:
    assert key_file.exists()
    assert stat.S_IMODE(key_file.stat().st_mode) == 0o600
    assert key_file.resolve() != db.path.resolve()


def test_embedding_dimension_is_validated(cipher: EmbeddingCipher, source_frame, encoder) -> None:
    expected = _raw_embedding(source_frame, encoder)
    with pytest.raises(EmbeddingCryptoError):
        cipher.encrypt(expected[:, :127])


def test_finalize_requires_minimum_samples(service, registration, source_frame) -> None:
    session = service.start_session(registration)
    for _ in range(9):
        assert service.add_sample(session, source_frame).accepted
    with pytest.raises(EnrollmentIncompleteError):
        service.finalize(session)

    with service.database.connect() as conn:
        assert StudentRepository.count(conn) == 0


def test_deletion_removes_student_consent_and_embeddings(service, enrolled_session, db) -> None:
    result = service.finalize(enrolled_session)
    with db.connect() as conn:
        assert EmbeddingRepository.count_for_student(conn, result.student_id) == 10
        assert ConsentRepository.count_for_student(conn, result.student_id) == 1

    deleted = service.delete_student(result.student_id)
    assert deleted.student_id == result.student_id
    assert deleted.embeddings_deleted == 10

    with db.connect() as conn:
        assert StudentRepository.count(conn) == 0
        assert EmbeddingRepository.count_for_student(conn, result.student_id) == 0
        assert ConsentRepository.count_for_student(conn, result.student_id) == 0

    with pytest.raises(StudentNotFoundError):
        service.get_student(result.student_id)
    with pytest.raises(StudentNotFoundError):
        service.get_embeddings(result.student_id)


def test_delete_by_roll(service, enrolled_session) -> None:
    result = service.finalize(enrolled_session)
    deleted = service.delete_student_by_roll(result.roll_number)
    assert deleted.roll_number == result.roll_number


def test_no_raw_image_files_are_written(
    service, enrolled_session, tmp_path: Path
) -> None:
    service.finalize(enrolled_session)
    image_files = [
        path.name
        for path in tmp_path.rglob("*")
        if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".npy"}
    ]
    assert image_files == []


def test_consent_cannot_be_bypassed_through_start_session(service) -> None:
    registration = RegistrationInput(
        full_name="No Consent",
        roll_number="NO-CONSENT-1",
        course="CS-301",
        registration_date=date.today(),
        consent_given=False,
    )
    with pytest.raises(ConsentRequiredError):
        service.start_session(registration)
    with service.database.connect() as conn:
        assert StudentRepository.count(conn) == 0
