"""Similarity and decision logic for face recognition.

This module is pure NumPy: it has no database, camera or Streamlit dependency
and can be tested with controlled vectors. The service layer feeds it
embeddings decrypted from the database.

Aggregation policy
------------------
Each student may have several enrolled embeddings. The score for a student is
the **maximum cosine similarity** over all of that student's templates. The
winning student is the student with the highest aggregated score. A face is
assigned to at most one student.

Ambiguity policy
----------------
If the best and second-best students are within ``ambiguity_margin`` of each
other, the face is reported as ambiguous and is not assigned to either one.
This is intentionally conservative: a wrong identification is worse than an
``Unknown`` result.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from src.errors import EmbeddingValidationError


def validate_embedding(
    embedding: np.ndarray,
    *,
    dimension: int = 128,
    label: str = "embedding",
) -> np.ndarray:
    """Validate an embedding and return a contiguous 1-D float32 vector."""
    array = np.asarray(embedding, dtype=np.float32)
    if array.size != dimension:
        raise EmbeddingValidationError(
            f"{label} must contain {dimension} values, got {array.size}"
        )
    vector = np.ascontiguousarray(array.reshape(-1))
    if not np.all(np.isfinite(vector)):
        raise EmbeddingValidationError(f"{label} contains NaN or infinite values")
    return vector


def cosine_similarity(
    a: np.ndarray,
    b: np.ndarray,
    *,
    dimension: int = 128,
) -> float:
    """Return cosine similarity in [-1, 1] for two validated embeddings.

    This is mathematically the same metric as ``FaceRecognizerSF.match`` with
    ``FR_COSINE``: the dot product of the two L2-normalized vectors. A zero
    vector has no direction and is rejected rather than scored.
    """
    vector_a = validate_embedding(a, dimension=dimension, label="first embedding")
    vector_b = validate_embedding(b, dimension=dimension, label="second embedding")
    norm_a = float(np.linalg.norm(vector_a))
    norm_b = float(np.linalg.norm(vector_b))
    if norm_a == 0.0 or norm_b == 0.0:
        raise EmbeddingValidationError("Cannot compare a zero-norm embedding")
    score = float(np.dot(vector_a, vector_b) / (norm_a * norm_b))
    # Guard against tiny floating-point overshoot (e.g. 1.0000000002).
    return float(np.clip(score, -1.0, 1.0))


@dataclass(frozen=True)
class StudentTemplates:
    """All enrolled templates belonging to one student.

    Embeddings are L2-normalised once at construction time so that matching
    only needs a single probe normalisation and cheap dot products per frame.
    This matters on low-end CPUs where recognition runs several times a second.
    """

    student_id: int
    full_name: str
    roll_number: str
    embeddings: tuple[np.ndarray, ...]
    _unit_embeddings: tuple[np.ndarray, ...] = field(
        init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        if not self.embeddings:
            raise EmbeddingValidationError(
                f"Student {self.student_id} has no enrolled embeddings"
            )
        units: list[np.ndarray] = []
        for embedding in self.embeddings:
            vector = np.asarray(embedding, dtype=np.float32).reshape(-1)
            if not np.all(np.isfinite(vector)):
                raise EmbeddingValidationError(
                    f"Student {self.student_id} has a non-finite embedding"
                )
            norm = float(np.linalg.norm(vector))
            if norm == 0.0:
                raise EmbeddingValidationError(
                    f"Student {self.student_id} has a zero-norm embedding"
                )
            units.append(np.ascontiguousarray(vector / norm))
        object.__setattr__(self, "_unit_embeddings", tuple(units))


@dataclass(frozen=True)
class StudentMatch:
    student_id: int
    full_name: str
    roll_number: str
    best_score: float


class RecognitionStatus(str, Enum):
    KNOWN = "known"
    UNKNOWN = "unknown"
    AMBIGUOUS = "ambiguous"
    ERROR = "error"


@dataclass(frozen=True)
class MatchDecision:
    status: RecognitionStatus
    student: StudentMatch | None
    best_score: float | None
    second_best: StudentMatch | None
    reason: str
    candidates: tuple[StudentMatch, ...] = ()


def match_embedding(
    probe: np.ndarray,
    students: tuple[StudentTemplates, ...],
    *,
    dimension: int = 128,
) -> tuple[StudentMatch, ...]:
    """Score a probe against every student, best first.

    For each student the best (maximum) template similarity is used. Ties are
    ordered by student id so repeated runs are deterministic.
    """
    vector = validate_embedding(probe, dimension=dimension, label="probe embedding")
    probe_norm = float(np.linalg.norm(vector))
    if probe_norm == 0.0:
        raise EmbeddingValidationError("Cannot compare a zero-norm embedding")
    unit_probe = vector / probe_norm

    matches: list[StudentMatch] = []
    for student in students:
        if not student.embeddings:
            continue
        best = -1.0
        for template in student._unit_embeddings:
            if template.size != dimension:
                raise EmbeddingValidationError(
                    f"second embedding must contain {dimension} values, "
                    f"got {template.size}"
                )
            score = float(np.clip(np.dot(unit_probe, template), -1.0, 1.0))
            if score > best:
                best = score
        matches.append(
            StudentMatch(
                student_id=student.student_id,
                full_name=student.full_name,
                roll_number=student.roll_number,
                best_score=float(best),
            )
        )
    matches.sort(key=lambda item: (-item.best_score, item.student_id))
    return tuple(matches)


def decide(
    matches: tuple[StudentMatch, ...],
    *,
    threshold: float,
    ambiguity_margin: float,
) -> MatchDecision:
    """Apply threshold and ambiguity rules to sorted student matches."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1]")
    if not 0.0 <= ambiguity_margin <= 1.0:
        raise ValueError("ambiguity_margin must be in [0, 1]")

    if not matches:
        return MatchDecision(
            status=RecognitionStatus.UNKNOWN,
            student=None,
            best_score=None,
            second_best=None,
            reason="No enrolled students are available to match against.",
        )

    best = matches[0]
    second = matches[1] if len(matches) > 1 else None
    candidates = tuple(matches)

    if best.best_score < threshold:
        return MatchDecision(
            status=RecognitionStatus.UNKNOWN,
            student=None,
            best_score=best.best_score,
            second_best=second,
            reason=(
                f"Best similarity {best.best_score:.3f} is below the "
                f"recognition threshold {threshold:.3f}."
            ),
            candidates=candidates,
        )

    if second is not None:
        gap = best.best_score - second.best_score
        if gap <= ambiguity_margin:
            return MatchDecision(
                status=RecognitionStatus.AMBIGUOUS,
                student=None,
                best_score=best.best_score,
                second_best=second,
                reason=(
                    f"Ambiguous match: {best.full_name} ({best.best_score:.3f}) "
                    f"and {second.full_name} ({second.best_score:.3f}) differ "
                    f"by only {gap:.3f}, within the {ambiguity_margin:.3f} "
                    "ambiguity margin."
                ),
                candidates=candidates,
            )

    return MatchDecision(
        status=RecognitionStatus.KNOWN,
        student=best,
        best_score=best.best_score,
        second_best=second,
        reason=f"Matched {best.full_name} ({best.roll_number}).",
        candidates=candidates,
    )
