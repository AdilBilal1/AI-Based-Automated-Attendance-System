"""Student registration and face-enrollment service.

The service is UI-independent. It keeps captured embeddings in memory until
the teacher explicitly finalizes the enrollment, then writes the student,
consent record and encrypted embeddings in one transaction.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from datetime import date

import numpy as np

from src.config import EnrollmentSettings
from src.db.database import Database
from src.db.repositories import (
    ConsentRecord,
    ConsentRepository,
    EmbeddingRepository,
    StudentRecord,
    StudentRepository,
    StudentSummary,
    utc_now_iso,
)
from src.enrollment.face_encoder import DetectedFace, FaceEncoder
from src.enrollment.quality import QualityReport, assess_face
from src.errors import (
    ApplicationError,
    ConsentRequiredError,
    DuplicateRollNumberError,
    EnrollmentIncompleteError,
    StudentNotFoundError,
    ValidationError,
)
from src.security.embedding_cipher import EmbeddingCipher


@dataclass(frozen=True)
class RegistrationInput:
    full_name: str
    roll_number: str
    course: str
    registration_date: date | str
    consent_given: bool

    def normalized(self) -> "RegistrationInput":
        full_name = " ".join(self.full_name.split())
        roll_number = self.roll_number.strip()
        course = " ".join(self.course.split())

        if len(full_name) < 2:
            raise ValidationError("Full name must contain at least two characters.")
        if len(full_name) > 120:
            raise ValidationError("Full name is too long.")
        if not roll_number:
            raise ValidationError("University roll number is required.")
        if len(roll_number) > 64:
            raise ValidationError("University roll number is too long.")
        if any(ord(ch) < 32 for ch in roll_number):
            raise ValidationError("University roll number contains control characters.")
        if not course:
            raise ValidationError("Course is required.")
        if len(course) > 120:
            raise ValidationError("Course name is too long.")
        if not self.consent_given:
            raise ConsentRequiredError(
                "Explicit biometric consent is required before enrollment."
            )

        if isinstance(self.registration_date, str):
            try:
                parsed_date = date.fromisoformat(self.registration_date)
            except ValueError as exc:
                raise ValidationError(
                    "Registration date must use YYYY-MM-DD format."
                ) from exc
        elif isinstance(self.registration_date, date):
            parsed_date = self.registration_date
        else:
            raise ValidationError("Registration date is invalid.")

        if parsed_date > date.today():
            raise ValidationError("Registration date cannot be in the future.")

        return RegistrationInput(
            full_name=full_name,
            roll_number=roll_number,
            course=course,
            registration_date=parsed_date.isoformat(),
            consent_given=True,
        )


@dataclass
class EnrollmentSession:
    registration: RegistrationInput
    embeddings: list[np.ndarray] = field(default_factory=list)
    started_at: str = field(default_factory=utc_now_iso)

    @property
    def sample_count(self) -> int:
        return len(self.embeddings)

    def clear(self) -> None:
        """Drop embeddings from memory without writing them anywhere."""
        self.embeddings.clear()


@dataclass(frozen=True)
class SampleResult:
    accepted: bool
    reason: str
    sample_count: int
    required_samples: int
    face_box: tuple[int, int, int, int] | None
    quality: QualityReport | None
    faces_detected: int

    @property
    def complete(self) -> bool:
        return self.sample_count >= self.required_samples


@dataclass(frozen=True)
class EnrollmentResult:
    student_id: int
    full_name: str
    roll_number: str
    course: str
    embedding_count: int
    consent_id: int
    consent_date: str


@dataclass(frozen=True)
class DeletedStudent:
    student_id: int
    roll_number: str
    embeddings_deleted: int


class EnrollmentService:
    def __init__(
        self,
        database: Database,
        encoder: FaceEncoder,
        cipher: EmbeddingCipher,
        settings: EnrollmentSettings | None = None,
    ):
        self.database = database
        self.encoder = encoder
        self.cipher = cipher
        self.settings = settings or EnrollmentSettings()

    # ------------------------------------------------------------------
    # Session lifecycle
    # ------------------------------------------------------------------
    def start_session(self, registration: RegistrationInput) -> EnrollmentSession:
        normalized = registration.normalized()

        # Friendly early check; the UNIQUE constraint remains the source of truth.
        with self.database.connect() as conn:
            existing = StudentRepository.find_by_roll(conn, normalized.roll_number)
        if existing is not None:
            raise DuplicateRollNumberError(
                f"A student with roll number {normalized.roll_number!r} "
                "is already registered."
            )
        return EnrollmentSession(registration=normalized)

    def add_sample(
        self,
        session: EnrollmentSession,
        frame: np.ndarray,
    ) -> SampleResult:
        """Detect, quality-check and embed one webcam frame.

        The frame is used only in memory. No raw image is written to disk.
        """
        if session.sample_count >= self.settings.max_samples:
            return SampleResult(
                accepted=False,
                reason=f"Maximum of {self.settings.max_samples} samples reached.",
                sample_count=session.sample_count,
                required_samples=self.settings.min_samples,
                face_box=None,
                quality=None,
                faces_detected=0,
            )

        try:
            faces = self.encoder.detect(frame)
        except Exception as exc:
            return SampleResult(
                accepted=False,
                reason=f"Could not process frame: {exc}",
                sample_count=session.sample_count,
                required_samples=self.settings.min_samples,
                face_box=None,
                quality=None,
                faces_detected=0,
            )

        if len(faces) == 0:
            return SampleResult(
                accepted=False,
                reason="No face detected. Center your face in the frame.",
                sample_count=session.sample_count,
                required_samples=self.settings.min_samples,
                face_box=None,
                quality=None,
                faces_detected=0,
            )
        if len(faces) > 1:
            return SampleResult(
                accepted=False,
                reason=(
                    f"{len(faces)} faces detected. Only one person may be "
                    "enrolled at a time."
                ),
                sample_count=session.sample_count,
                required_samples=self.settings.min_samples,
                face_box=None,
                quality=None,
                faces_detected=len(faces),
            )

        face: DetectedFace = faces[0]
        quality = assess_face(frame, face, self.settings)
        if not quality.accepted:
            return SampleResult(
                accepted=False,
                reason=quality.reason_text,
                sample_count=session.sample_count,
                required_samples=self.settings.min_samples,
                face_box=face.box,
                quality=quality,
                faces_detected=1,
            )

        try:
            embedding = self.encoder.embed(frame, face)
        except Exception as exc:
            return SampleResult(
                accepted=False,
                reason=f"Embedding failed: {exc}",
                sample_count=session.sample_count,
                required_samples=self.settings.min_samples,
                face_box=face.box,
                quality=quality,
                faces_detected=1,
            )

        if embedding.shape != (1, self.settings.embedding_dimension):
            return SampleResult(
                accepted=False,
                reason=(
                    f"Invalid embedding shape {embedding.shape}; expected "
                    f"(1, {self.settings.embedding_dimension})."
                ),
                sample_count=session.sample_count,
                required_samples=self.settings.min_samples,
                face_box=face.box,
                quality=quality,
                faces_detected=1,
            )

        session.embeddings.append(embedding)
        return SampleResult(
            accepted=True,
            reason="Sample accepted.",
            sample_count=session.sample_count,
            required_samples=self.settings.min_samples,
            face_box=face.box,
            quality=quality,
            faces_detected=1,
        )

    def cancel_session(self, session: EnrollmentSession) -> None:
        session.clear()

    def finalize(self, session: EnrollmentSession) -> EnrollmentResult:
        """Persist the student, consent and encrypted embeddings atomically."""
        if not session.registration.consent_given:
            raise ConsentRequiredError(
                "Explicit biometric consent is required before saving."
            )
        if session.sample_count < self.settings.min_samples:
            raise EnrollmentIncompleteError(
                f"At least {self.settings.min_samples} valid samples are required; "
                f"{session.sample_count} captured."
            )

        # Encrypt first so a crypto error cannot leave a partially written row.
        encrypted: list[bytes] = []
        for embedding in session.embeddings:
            if np.asarray(embedding).size != self.settings.embedding_dimension:
                raise ValidationError(
                    "An embedding has the wrong dimension; enrollment was not saved."
                )
            encrypted.append(self.cipher.encrypt(embedding))

        now = utc_now_iso()
        registration = session.registration
        try:
            with self.database.transaction() as conn:
                student_id = StudentRepository.create(
                    conn,
                    full_name=registration.full_name,
                    roll_number=registration.roll_number,
                    course=registration.course,
                    registration_date=str(registration.registration_date),
                    created_at=now,
                )
                consent_id = ConsentRepository.add(
                    conn,
                    student_id=student_id,
                    consent_given=True,
                    consent_date=now,
                    retention_policy=self.settings.retention_policy,
                    policy_version=self.settings.policy_version,
                    created_at=now,
                )
                inserted = EmbeddingRepository.add_many(
                    conn,
                    student_id=student_id,
                    encrypted_embeddings=encrypted,
                    dimension=self.settings.embedding_dimension,
                    model_name=self.settings.model_name,
                    model_version=self.settings.model_version,
                    created_at=now,
                )
        except sqlite3.IntegrityError as exc:
            if "roll_number" in str(exc):
                raise DuplicateRollNumberError(
                    f"A student with roll number "
                    f"{registration.roll_number!r} is already registered."
                ) from exc
            raise

        session.clear()
        return EnrollmentResult(
            student_id=student_id,
            full_name=registration.full_name,
            roll_number=registration.roll_number,
            course=registration.course,
            embedding_count=inserted,
            consent_id=consent_id,
            consent_date=now,
        )

    # ------------------------------------------------------------------
    # Queries and deletion
    # ------------------------------------------------------------------
    def get_student(self, student_id: int) -> StudentRecord:
        with self.database.connect() as conn:
            return StudentRepository.get_by_id(conn, student_id)

    def get_student_by_roll(self, roll_number: str) -> StudentRecord:
        with self.database.connect() as conn:
            return StudentRepository.get_by_roll(conn, roll_number)

    def list_students(self) -> list[StudentRecord]:
        with self.database.connect() as conn:
            return StudentRepository.list_all(conn)

    def list_summaries(self) -> list[StudentSummary]:
        with self.database.connect() as conn:
            return StudentRepository.list_summaries(conn)

    def get_consent_records(self, student_id: int) -> list[ConsentRecord]:
        with self.database.connect() as conn:
            return ConsentRepository.list_for_student(conn, student_id)

    def get_embeddings(self, student_id: int) -> list[np.ndarray]:
        """Decrypt and return enrolled embeddings for matching/tests."""
        with self.database.connect() as conn:
            StudentRepository.get_by_id(conn, student_id)  # existence check
            stored = EmbeddingRepository.list_for_student(conn, student_id)
        embeddings: list[np.ndarray] = []
        for row in stored:
            if row.dimension != self.settings.embedding_dimension:
                raise ValidationError(
                    f"Stored embedding {row.id} has dimension {row.dimension}; "
                    f"expected {self.settings.embedding_dimension}."
                )
            embeddings.append(self.cipher.decrypt(row.embedding))
        return embeddings

    def delete_student(self, student_id: int) -> DeletedStudent:
        with self.database.transaction() as conn:
            student = StudentRepository.get_by_id(conn, student_id)
            embedding_count = EmbeddingRepository.count_for_student(conn, student_id)
            deleted = StudentRepository.delete(conn, student_id)
            if not deleted:
                raise StudentNotFoundError(f"No student with id {student_id}")
        # Rebuild the DB so deleted pages are not left in free pages. The
        # deletion already committed, so a busy database must not be reported
        # as a failed deletion; secure_delete is enabled on every connection.
        try:
            self.database.vacuum()
        except ApplicationError:
            pass
        return DeletedStudent(
            student_id=student_id,
            roll_number=student.roll_number,
            embeddings_deleted=embedding_count,
        )

    def delete_student_by_roll(self, roll_number: str) -> DeletedStudent:
        with self.database.connect() as conn:
            student = StudentRepository.find_by_roll(conn, roll_number)
        if student is None:
            raise StudentNotFoundError(
                f"No student with roll number {roll_number!r}"
            )
        return self.delete_student(student.id)


