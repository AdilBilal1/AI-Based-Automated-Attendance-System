"""UI-independent real-time recognition service.

The service loads encrypted templates through the Phase 2 repository and
cipher, groups multiple embeddings per student, and matches live SFace
embeddings with cosine similarity. It never writes frames or images and never
performs attendance or liveness decisions.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from dataclasses import dataclass

import numpy as np

from src.config import RecognitionSettings
from src.db.database import Database
from src.db.repositories import EmbeddingRepository, RecognitionTemplateRow
from src.enrollment.face_encoder import DetectedFace, FaceEncoder
from src.errors import (
    EmbeddingCryptoError,
    EmbeddingValidationError,
    FrameValidationError,
    RecognitionDataError,
    ValidationError,
)
from src.recognition.matching import (
    MatchDecision,
    RecognitionStatus,
    StudentMatch,
    StudentTemplates,
    decide,
    match_embedding,
    validate_embedding,
)
from src.security.embedding_cipher import EmbeddingCipher


@dataclass(frozen=True)
class EnrolledTemplates:
    students: tuple[StudentTemplates, ...]
    loaded_at: float

    @property
    def student_count(self) -> int:
        return len(self.students)

    @property
    def template_count(self) -> int:
        return sum(len(student.embeddings) for student in self.students)

    @property
    def is_empty(self) -> bool:
        return not self.students


@dataclass(frozen=True)
class FaceRecognition:
    face: DetectedFace
    status: RecognitionStatus
    student: StudentMatch | None
    best_score: float | None
    second_best: StudentMatch | None
    reason: str
    candidates: tuple[StudentMatch, ...] = ()

    @property
    def label(self) -> str:
        if self.status is RecognitionStatus.KNOWN and self.student is not None:
            return self.student.full_name
        if self.status is RecognitionStatus.AMBIGUOUS:
            return "Ambiguous"
        if self.status is RecognitionStatus.ERROR:
            return "Recognition error"
        return "Unknown"


@dataclass(frozen=True)
class FrameRecognition:
    faces: tuple[FaceRecognition, ...]
    student_count: int
    template_count: int
    threshold: float
    ambiguity_margin: float
    latency_ms: float

    @property
    def has_enrollments(self) -> bool:
        return self.template_count > 0


class RecognitionService:
    """Load templates once (with a short cache) and match every detected face."""

    def __init__(
        self,
        database: Database,
        encoder: FaceEncoder,
        cipher: EmbeddingCipher | None,
        settings: RecognitionSettings | None = None,
    ):
        self.database = database
        self.encoder = encoder
        # ``None`` is allowed only while the enrollment table is empty. This
        # lets a fresh install show "no enrolled students" without creating a
        # new key that could not decrypt existing templates.
        self.cipher = cipher
        self.settings = settings or RecognitionSettings()
        self._templates: EnrolledTemplates | None = None
        self._model_lock = threading.Lock()

    # ------------------------------------------------------------------
    # Template loading
    # ------------------------------------------------------------------
    def load_templates(self, *, force: bool = False) -> EnrolledTemplates:
        """Read, validate and decrypt enrolled templates.

        A short in-memory cache avoids hitting SQLite/decrypting on every video
        frame. ``force=True`` (or the UI reload button) picks up new students.
        """
        if not force and self._templates is not None:
            age = time.monotonic() - self._templates.loaded_at
            if age < self.settings.template_cache_seconds:
                return self._templates

        try:
            with self.database.connect() as conn:
                rows = EmbeddingRepository.list_recognition_templates(conn)
        except sqlite3.Error as exc:
            raise RecognitionDataError(
                "Could not read enrolled face templates from the database. "
                f"Check the database path and permissions ({type(exc).__name__})."
            ) from exc

        if rows and self.cipher is None:
            raise RecognitionDataError(
                "Enrolled face templates exist but the encryption key is "
                "missing or unreadable. Restore the key used during "
                "enrollment; do not create a new key, because it cannot "
                "decrypt existing templates."
            )

        grouped: dict[int, list[np.ndarray]] = {}
        identities: dict[int, tuple[str, str]] = {}
        for row in rows:
            self._validate_row(row)
            if self.cipher is None:  # unreachable after the check above
                raise RecognitionDataError("Encryption cipher is unavailable.")
            try:
                embedding = self.cipher.decrypt(row.embedding)
            except EmbeddingCryptoError as exc:
                raise RecognitionDataError(
                    "Could not decrypt enrolled face templates. The encryption "
                    "key may be missing or different from the one used during "
                    "enrollment. Existing students would need to re-enroll if "
                    "the key was lost."
                ) from exc
            if embedding.shape != (1, self.settings.embedding_dimension):
                raise RecognitionDataError(
                    f"Stored template {row.student_id} decrypted to shape "
                    f"{embedding.shape}; expected "
                    f"(1, {self.settings.embedding_dimension})."
                )
            identities[row.student_id] = (row.full_name, row.roll_number)
            grouped.setdefault(row.student_id, []).append(
                embedding.reshape(-1).astype(np.float32, copy=True)
            )

        students = tuple(
            StudentTemplates(
                student_id=student_id,
                full_name=identities[student_id][0],
                roll_number=identities[student_id][1],
                embeddings=tuple(embeddings),
            )
            for student_id, embeddings in grouped.items()
        )
        templates = EnrolledTemplates(students=students, loaded_at=time.monotonic())
        self._templates = templates
        return templates

    def _validate_row(self, row: RecognitionTemplateRow) -> None:
        if row.dimension != self.settings.embedding_dimension:
            raise RecognitionDataError(
                f"Stored template for student {row.student_id} has dimension "
                f"{row.dimension}; expected {self.settings.embedding_dimension}."
            )

    def reload_templates(self) -> EnrolledTemplates:
        return self.load_templates(force=True)

    # ------------------------------------------------------------------
    # Matching and frame processing
    # ------------------------------------------------------------------
    def _resolve_policy(
        self,
        threshold: float | None,
        ambiguity_margin: float | None,
    ) -> tuple[float, float]:
        chosen_threshold = (
            self.settings.threshold if threshold is None else float(threshold)
        )
        chosen_margin = (
            self.settings.ambiguity_margin
            if ambiguity_margin is None
            else float(ambiguity_margin)
        )
        if not 0.0 <= chosen_threshold <= 1.0:
            raise ValidationError("Recognition threshold must be in [0, 1].")
        if not 0.0 <= chosen_margin <= 1.0:
            raise ValidationError("Ambiguity margin must be in [0, 1].")
        return chosen_threshold, chosen_margin

    def recognize_embedding(
        self,
        probe: np.ndarray,
        *,
        threshold: float | None = None,
        ambiguity_margin: float | None = None,
    ) -> MatchDecision:
        """Match an already-computed embedding against enrolled students."""
        chosen_threshold, chosen_margin = self._resolve_policy(
            threshold, ambiguity_margin
        )
        vector = validate_embedding(
            probe,
            dimension=self.settings.embedding_dimension,
            label="probe embedding",
        )
        templates = self.load_templates()
        matches = match_embedding(
            vector,
            templates.students,
            dimension=self.settings.embedding_dimension,
        )
        return decide(
            matches,
            threshold=chosen_threshold,
            ambiguity_margin=chosen_margin,
        )

    def recognize_frame(
        self,
        frame: np.ndarray,
        *,
        threshold: float | None = None,
        ambiguity_margin: float | None = None,
        detected_faces: list[DetectedFace] | None = None,
    ) -> FrameRecognition:
        """Detect every face, embed it and apply the matching policy.

        ``detected_faces`` lets callers that already ran the same detector on
        this frame (for example the live-attendance liveness step) reuse those
        detections and avoid a second YuNet pass. Pass ``None`` for the normal
        detect-then-recognise path.
        """
        started = time.perf_counter()
        chosen_threshold, chosen_margin = self._resolve_policy(
            threshold, ambiguity_margin
        )
        templates = self.load_templates()

        with self._model_lock:
            faces = (
                list(detected_faces)
                if detected_faces is not None
                else self.encoder.detect(frame)
            )
            recognitions: list[FaceRecognition] = []
            for face in faces:
                try:
                    embedding = self.encoder.embed(frame, face)
                except (FrameValidationError, EmbeddingValidationError) as exc:
                    recognitions.append(
                        FaceRecognition(
                            face=face,
                            status=RecognitionStatus.ERROR,
                            student=None,
                            best_score=None,
                            second_best=None,
                            reason=f"Could not create an embedding: {exc}",
                        )
                    )
                    continue
                decision = self._decide_cached(
                    embedding, templates, chosen_threshold, chosen_margin
                )
                recognitions.append(
                    FaceRecognition(
                        face=face,
                        status=decision.status,
                        student=decision.student,
                        best_score=decision.best_score,
                        second_best=decision.second_best,
                        reason=decision.reason,
                        candidates=decision.candidates,
                    )
                )

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return FrameRecognition(
            faces=tuple(recognitions),
            student_count=templates.student_count,
            template_count=templates.template_count,
            threshold=chosen_threshold,
            ambiguity_margin=chosen_margin,
            latency_ms=elapsed_ms,
        )

    def _decide_cached(
        self,
        embedding: np.ndarray,
        templates: EnrolledTemplates,
        threshold: float,
        ambiguity_margin: float,
    ) -> MatchDecision:
        matches = match_embedding(
            embedding,
            templates.students,
            dimension=self.settings.embedding_dimension,
        )
        return decide(
            matches,
            threshold=threshold,
            ambiguity_margin=ambiguity_margin,
        )
