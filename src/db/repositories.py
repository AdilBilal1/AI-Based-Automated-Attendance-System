"""SQL repositories for students, consent records and encrypted embeddings."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable

from src.errors import DuplicateRollNumberError, StudentNotFoundError


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@dataclass(frozen=True)
class StudentRecord:
    id: int
    full_name: str
    roll_number: str
    course: str
    registration_date: str
    active: int
    created_at: str


@dataclass(frozen=True)
class ConsentRecord:
    id: int
    student_id: int
    consent_given: int
    consent_date: str
    retention_policy: str
    policy_version: str
    created_at: str


@dataclass(frozen=True)
class StoredEmbedding:
    id: int
    student_id: int
    embedding: bytes
    dimension: int
    model_name: str
    model_version: str
    created_at: str


@dataclass(frozen=True)
class StudentSummary:
    id: int
    full_name: str
    roll_number: str
    course: str
    registration_date: str
    embedding_count: int
    consent_date: str | None


@dataclass(frozen=True)
class RecognitionTemplateRow:
    """An encrypted embedding plus the student identity it belongs to."""

    student_id: int
    full_name: str
    roll_number: str
    embedding: bytes
    dimension: int


class StudentRepository:
    @staticmethod
    def create(
        conn: sqlite3.Connection,
        *,
        full_name: str,
        roll_number: str,
        course: str,
        registration_date: str,
        created_at: str | None = None,
    ) -> int:
        try:
            cursor = conn.execute(
                """
                INSERT INTO students
                    (full_name, roll_number, course, registration_date, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    full_name,
                    roll_number,
                    course,
                    registration_date,
                    created_at or utc_now_iso(),
                ),
            )
        except sqlite3.IntegrityError as exc:
            if "students.roll_number" in str(exc) or "UNIQUE" in str(exc).upper():
                raise DuplicateRollNumberError(
                    f"A student with roll number {roll_number!r} is already registered."
                ) from exc
            raise
        return int(cursor.lastrowid)

    @staticmethod
    def get_by_id(conn: sqlite3.Connection, student_id: int) -> StudentRecord:
        row = conn.execute(
            "SELECT * FROM students WHERE id = ?", (student_id,)
        ).fetchone()
        if row is None:
            raise StudentNotFoundError(f"No student with id {student_id}")
        return StudentRecord(**dict(row))

    @staticmethod
    def find_by_roll(
        conn: sqlite3.Connection, roll_number: str
    ) -> StudentRecord | None:
        row = conn.execute(
            "SELECT * FROM students WHERE roll_number = ?", (roll_number,)
        ).fetchone()
        return StudentRecord(**dict(row)) if row else None

    @staticmethod
    def get_by_roll(conn: sqlite3.Connection, roll_number: str) -> StudentRecord:
        student = StudentRepository.find_by_roll(conn, roll_number)
        if student is None:
            raise StudentNotFoundError(
                f"No student with roll number {roll_number!r}"
            )
        return student

    @staticmethod
    def list_all(conn: sqlite3.Connection) -> list[StudentRecord]:
        rows = conn.execute(
            "SELECT * FROM students ORDER BY full_name COLLATE NOCASE, id"
        ).fetchall()
        return [StudentRecord(**dict(row)) for row in rows]

    @staticmethod
    def list_summaries(conn: sqlite3.Connection) -> list[StudentSummary]:
        rows = conn.execute(
            """
            SELECT s.id, s.full_name, s.roll_number, s.course,
                   s.registration_date,
                   COUNT(DISTINCT e.id) AS embedding_count,
                   MAX(c.consent_date) AS consent_date
            FROM students s
            LEFT JOIN face_embeddings e ON e.student_id = s.id
            LEFT JOIN consent_records c ON c.student_id = s.id
            GROUP BY s.id
            ORDER BY s.full_name COLLATE NOCASE, s.id
            """
        ).fetchall()
        return [
            StudentSummary(
                id=int(row["id"]),
                full_name=str(row["full_name"]),
                roll_number=str(row["roll_number"]),
                course=str(row["course"]),
                registration_date=str(row["registration_date"]),
                embedding_count=int(row["embedding_count"]),
                consent_date=(
                    str(row["consent_date"]) if row["consent_date"] else None
                ),
            )
            for row in rows
        ]

    @staticmethod
    def delete(conn: sqlite3.Connection, student_id: int) -> bool:
        cursor = conn.execute("DELETE FROM students WHERE id = ?", (student_id,))
        return cursor.rowcount > 0

    @staticmethod
    def count(conn: sqlite3.Connection) -> int:
        row = conn.execute("SELECT COUNT(*) AS n FROM students").fetchone()
        return int(row["n"])


class ConsentRepository:
    @staticmethod
    def add(
        conn: sqlite3.Connection,
        *,
        student_id: int,
        consent_given: bool,
        consent_date: str,
        retention_policy: str,
        policy_version: str,
        created_at: str | None = None,
    ) -> int:
        cursor = conn.execute(
            """
            INSERT INTO consent_records
                (student_id, consent_given, consent_date, retention_policy,
                 policy_version, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                student_id,
                1 if consent_given else 0,
                consent_date,
                retention_policy,
                policy_version,
                created_at or utc_now_iso(),
            ),
        )
        return int(cursor.lastrowid)

    @staticmethod
    def list_for_student(
        conn: sqlite3.Connection, student_id: int
    ) -> list[ConsentRecord]:
        rows = conn.execute(
            """
            SELECT * FROM consent_records
            WHERE student_id = ?
            ORDER BY consent_date DESC, id DESC
            """,
            (student_id,),
        ).fetchall()
        return [ConsentRecord(**dict(row)) for row in rows]

    @staticmethod
    def latest_for_student(
        conn: sqlite3.Connection, student_id: int
    ) -> ConsentRecord | None:
        records = ConsentRepository.list_for_student(conn, student_id)
        return records[0] if records else None

    @staticmethod
    def count_for_student(conn: sqlite3.Connection, student_id: int) -> int:
        row = conn.execute(
            "SELECT COUNT(*) AS n FROM consent_records WHERE student_id = ?",
            (student_id,),
        ).fetchone()
        return int(row["n"])


class EmbeddingRepository:
    @staticmethod
    def add_many(
        conn: sqlite3.Connection,
        *,
        student_id: int,
        encrypted_embeddings: Iterable[bytes],
        dimension: int,
        model_name: str,
        model_version: str,
        created_at: str | None = None,
    ) -> int:
        timestamp = created_at or utc_now_iso()
        rows = [
            (
                student_id,
                token,
                dimension,
                model_name,
                model_version,
                timestamp,
            )
            for token in encrypted_embeddings
        ]
        conn.executemany(
            """
            INSERT INTO face_embeddings
                (student_id, embedding, dimension, model_name,
                 model_version, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        return len(rows)

    @staticmethod
    def list_for_student(
        conn: sqlite3.Connection, student_id: int
    ) -> list[StoredEmbedding]:
        rows = conn.execute(
            """
            SELECT * FROM face_embeddings
            WHERE student_id = ?
            ORDER BY id
            """,
            (student_id,),
        ).fetchall()
        return [StoredEmbedding(**dict(row)) for row in rows]

    @staticmethod
    def count_for_student(conn: sqlite3.Connection, student_id: int) -> int:
        row = conn.execute(
            "SELECT COUNT(*) AS n FROM face_embeddings WHERE student_id = ?",
            (student_id,),
        ).fetchone()
        return int(row["n"])

    @staticmethod
    def list_recognition_templates(
        conn: sqlite3.Connection,
    ) -> list[RecognitionTemplateRow]:
        """Return active, consented students' encrypted templates.

        Only students with an explicit ``consent_given = 1`` record are
        returned. Decryption happens in the recognition service, never here.
        """
        rows = conn.execute(
            """
            SELECT s.id AS student_id,
                   s.full_name,
                   s.roll_number,
                   e.embedding,
                   e.dimension
            FROM students s
            JOIN face_embeddings e ON e.student_id = s.id
            WHERE s.active = 1
              AND EXISTS (
                  SELECT 1
                  FROM consent_records c
                  WHERE c.student_id = s.id
                    AND c.consent_given = 1
              )
            ORDER BY s.id, e.id
            """
        ).fetchall()
        return [RecognitionTemplateRow(**dict(row)) for row in rows]
