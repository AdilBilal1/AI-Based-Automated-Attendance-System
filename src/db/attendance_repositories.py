"""SQL repositories for courses, class sessions, attendance and audit rows.

All statements are parameterized. These classes do not contain UI, model or
camera code. The attendance service owns transaction boundaries.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from typing import Iterable

from src.db.repositories import utc_now_iso
from src.errors import (
    AttendanceNotFoundError,
    CourseNotFoundError,
    DuplicateCourseCodeError,
    SessionNotFoundError,
)

ATTENDANCE_STATUSES = ("present", "absent", "late", "excused")
SESSION_STATUSES = ("scheduled", "active", "closed")


@dataclass(frozen=True)
class CourseRecord:
    id: int
    code: str
    name: str
    instructor: str
    active: int
    created_at: str


@dataclass(frozen=True)
class ClassSessionRecord:
    id: int
    course_id: int
    session_date: str
    start_time: str
    end_time: str
    status: str
    created_at: str
    started_at: str | None
    closed_at: str | None


@dataclass(frozen=True)
class SessionWithCourse:
    id: int
    course_id: int
    course_code: str
    course_name: str
    session_date: str
    start_time: str
    end_time: str
    status: str
    created_at: str
    started_at: str | None
    closed_at: str | None


@dataclass(frozen=True)
class AttendanceRecord:
    id: int
    student_id: int
    session_id: int
    marked_at: str
    status: str
    source: str
    marked_by: str
    note: str
    created_at: str
    updated_at: str | None


@dataclass(frozen=True)
class AttendanceView:
    attendance_id: int
    student_id: int
    full_name: str
    roll_number: str
    session_id: int
    session_date: str
    start_time: str
    end_time: str
    course_code: str
    course_name: str
    marked_at: str
    status: str
    source: str
    marked_by: str
    note: str


@dataclass(frozen=True)
class AttendanceAuditRecord:
    id: int
    attendance_id: int
    student_id: int
    session_id: int
    action: str
    old_status: str | None
    new_status: str | None
    old_marked_at: str | None
    new_marked_at: str | None
    reason: str
    performed_by: str
    performed_at: str


@dataclass(frozen=True)
class AttendanceAuditView:
    id: int
    attendance_id: int
    student_id: int
    full_name: str
    roll_number: str
    session_id: int
    action: str
    old_status: str | None
    new_status: str | None
    old_marked_at: str | None
    new_marked_at: str | None
    reason: str
    performed_by: str
    performed_at: str


class CourseRepository:
    @staticmethod
    def create(
        conn: sqlite3.Connection,
        *,
        code: str,
        name: str,
        instructor: str = "",
        created_at: str | None = None,
    ) -> int:
        try:
            cursor = conn.execute(
                """
                INSERT INTO courses (code, name, instructor, active, created_at)
                VALUES (?, ?, ?, 1, ?)
                """,
                (code, name, instructor, created_at or utc_now_iso()),
            )
        except sqlite3.IntegrityError as exc:
            if "UNIQUE" in str(exc).upper():
                raise DuplicateCourseCodeError(
                    f"A course with code {code!r} already exists."
                ) from exc
            raise
        return int(cursor.lastrowid)

    @staticmethod
    def get_by_id(conn: sqlite3.Connection, course_id: int) -> CourseRecord:
        row = conn.execute(
            "SELECT * FROM courses WHERE id = ?", (course_id,)
        ).fetchone()
        if row is None:
            raise CourseNotFoundError(f"No course with id {course_id}")
        return CourseRecord(**dict(row))

    @staticmethod
    def get_by_code(conn: sqlite3.Connection, code: str) -> CourseRecord | None:
        row = conn.execute(
            "SELECT * FROM courses WHERE code = ?", (code,)
        ).fetchone()
        return CourseRecord(**dict(row)) if row else None

    @staticmethod
    def list_all(
        conn: sqlite3.Connection,
        *,
        include_inactive: bool = True,
    ) -> list[CourseRecord]:
        where = "" if include_inactive else "WHERE active = 1"
        rows = conn.execute(
            f"SELECT * FROM courses {where} ORDER BY code COLLATE NOCASE, id"
        ).fetchall()
        return [CourseRecord(**dict(row)) for row in rows]

    @staticmethod
    def update_details(
        conn: sqlite3.Connection,
        course_id: int,
        *,
        name: str,
        instructor: str,
    ) -> CourseRecord:
        cursor = conn.execute(
            "UPDATE courses SET name = ?, instructor = ? WHERE id = ?",
            (name, instructor, course_id),
        )
        if cursor.rowcount == 0:
            raise CourseNotFoundError(f"No course with id {course_id}")
        return CourseRepository.get_by_id(conn, course_id)

    @staticmethod
    def set_active(
        conn: sqlite3.Connection,
        course_id: int,
        active: bool,
    ) -> CourseRecord:
        cursor = conn.execute(
            "UPDATE courses SET active = ? WHERE id = ?",
            (1 if active else 0, course_id),
        )
        if cursor.rowcount == 0:
            raise CourseNotFoundError(f"No course with id {course_id}")
        return CourseRepository.get_by_id(conn, course_id)

    @staticmethod
    def count(conn: sqlite3.Connection) -> int:
        row = conn.execute("SELECT COUNT(*) AS n FROM courses").fetchone()
        return int(row["n"])


class ClassSessionRepository:
    @staticmethod
    def create(
        conn: sqlite3.Connection,
        *,
        course_id: int,
        session_date: str,
        start_time: str,
        end_time: str,
        created_at: str | None = None,
    ) -> int:
        cursor = conn.execute(
            """
            INSERT INTO class_sessions
                (course_id, session_date, start_time, end_time, status,
                 created_at)
            VALUES (?, ?, ?, ?, 'scheduled', ?)
            """,
            (
                course_id,
                session_date,
                start_time,
                end_time,
                created_at or utc_now_iso(),
            ),
        )
        return int(cursor.lastrowid)

    @staticmethod
    def get_by_id(
        conn: sqlite3.Connection, session_id: int
    ) -> ClassSessionRecord:
        row = conn.execute(
            "SELECT * FROM class_sessions WHERE id = ?", (session_id,)
        ).fetchone()
        if row is None:
            raise SessionNotFoundError(f"No class session with id {session_id}")
        return ClassSessionRecord(**dict(row))

    @staticmethod
    def get_with_course(
        conn: sqlite3.Connection, session_id: int
    ) -> SessionWithCourse:
        row = conn.execute(
            """
            SELECT cs.*, c.code AS course_code, c.name AS course_name
            FROM class_sessions cs
            JOIN courses c ON c.id = cs.course_id
            WHERE cs.id = ?
            """,
            (session_id,),
        ).fetchone()
        if row is None:
            raise SessionNotFoundError(f"No class session with id {session_id}")
        return SessionWithCourse(**dict(row))

    @staticmethod
    def list_with_course(
        conn: sqlite3.Connection,
        *,
        course_id: int | None = None,
        status: str | None = None,
    ) -> list[SessionWithCourse]:
        clauses: list[str] = []
        params: list[object] = []
        if course_id is not None:
            clauses.append("cs.course_id = ?")
            params.append(course_id)
        if status is not None:
            clauses.append("cs.status = ?")
            params.append(status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = conn.execute(
            f"""
            SELECT cs.*, c.code AS course_code, c.name AS course_name
            FROM class_sessions cs
            JOIN courses c ON c.id = cs.course_id
            {where}
            ORDER BY cs.session_date DESC, cs.start_time DESC, cs.id DESC
            """,
            tuple(params),
        ).fetchall()
        return [SessionWithCourse(**dict(row)) for row in rows]

    @staticmethod
    def set_status(
        conn: sqlite3.Connection,
        session_id: int,
        status: str,
        *,
        started_at: str | None = None,
        closed_at: str | None = None,
    ) -> ClassSessionRecord:
        cursor = conn.execute(
            """
            UPDATE class_sessions
            SET status = ?, started_at = COALESCE(?, started_at),
                closed_at = COALESCE(?, closed_at)
            WHERE id = ?
            """,
            (status, started_at, closed_at, session_id),
        )
        if cursor.rowcount == 0:
            raise SessionNotFoundError(f"No class session with id {session_id}")
        return ClassSessionRepository.get_by_id(conn, session_id)

    @staticmethod
    def count(conn: sqlite3.Connection) -> int:
        row = conn.execute("SELECT COUNT(*) AS n FROM class_sessions").fetchone()
        return int(row["n"])


class AttendanceRepository:
    @staticmethod
    def get_by_id(conn: sqlite3.Connection, attendance_id: int) -> AttendanceRecord:
        row = conn.execute(
            "SELECT * FROM attendance WHERE id = ?", (attendance_id,)
        ).fetchone()
        if row is None:
            raise AttendanceNotFoundError(
                f"No attendance record with id {attendance_id}"
            )
        return AttendanceRecord(**dict(row))

    @staticmethod
    def get_by_student_session(
        conn: sqlite3.Connection,
        *,
        student_id: int,
        session_id: int,
    ) -> AttendanceRecord | None:
        row = conn.execute(
            """
            SELECT * FROM attendance
            WHERE student_id = ? AND session_id = ?
            """,
            (student_id, session_id),
        ).fetchone()
        return AttendanceRecord(**dict(row)) if row else None

    @staticmethod
    def insert_if_absent(
        conn: sqlite3.Connection,
        *,
        student_id: int,
        session_id: int,
        marked_at: str,
        status: str,
        source: str,
        marked_by: str,
        note: str = "",
        created_at: str | None = None,
    ) -> int | None:
        """Insert once, relying on the (student_id, session_id) unique key.

        Returns the new row id, or ``None`` when a record already exists. The
        ON CONFLICT target is narrow, so unrelated integrity errors still
        raise instead of being silently ignored.
        """
        cursor = conn.execute(
            """
            INSERT INTO attendance
                (student_id, session_id, marked_at, status, source,
                 marked_by, note, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(student_id, session_id) DO NOTHING
            """,
            (
                student_id,
                session_id,
                marked_at,
                status,
                source,
                marked_by,
                note,
                created_at or utc_now_iso(),
            ),
        )
        if cursor.rowcount == 0:
            return None
        return int(cursor.lastrowid)

    @staticmethod
    def update_status(
        conn: sqlite3.Connection,
        attendance_id: int,
        *,
        status: str,
        marked_at: str,
        note: str | None = None,
        updated_at: str | None = None,
    ) -> AttendanceRecord:
        cursor = conn.execute(
            """
            UPDATE attendance
            SET status = ?, marked_at = ?,
                note = COALESCE(?, note), updated_at = ?
            WHERE id = ?
            """,
            (
                status,
                marked_at,
                note,
                updated_at or utc_now_iso(),
                attendance_id,
            ),
        )
        if cursor.rowcount == 0:
            raise AttendanceNotFoundError(
                f"No attendance record with id {attendance_id}"
            )
        return AttendanceRepository.get_by_id(conn, attendance_id)

    @staticmethod
    def list_for_session(
        conn: sqlite3.Connection,
        session_id: int,
        *,
        search: str | None = None,
        status: str | None = None,
    ) -> list[AttendanceView]:
        clauses = ["a.session_id = ?"]
        params: list[object] = [session_id]
        if status is not None:
            clauses.append("a.status = ?")
            params.append(status)
        if search:
            clauses.append(
                "(s.full_name LIKE ? COLLATE NOCASE OR "
                "s.roll_number LIKE ? COLLATE NOCASE)"
            )
            pattern = f"%{search.strip()}%"
            params.extend([pattern, pattern])
        rows = conn.execute(
            f"""
            SELECT a.id AS attendance_id, a.student_id, s.full_name,
                   s.roll_number, a.session_id, cs.session_date,
                   cs.start_time, cs.end_time, c.code AS course_code,
                   c.name AS course_name, a.marked_at, a.status, a.source,
                   a.marked_by, a.note
            FROM attendance a
            JOIN students s ON s.id = a.student_id
            JOIN class_sessions cs ON cs.id = a.session_id
            JOIN courses c ON c.id = cs.course_id
            WHERE {' AND '.join(clauses)}
            ORDER BY s.full_name COLLATE NOCASE, s.id
            """,
            tuple(params),
        ).fetchall()
        return [AttendanceView(**dict(row)) for row in rows]

    @staticmethod
    def count(conn: sqlite3.Connection) -> int:
        row = conn.execute("SELECT COUNT(*) AS n FROM attendance").fetchone()
        return int(row["n"])


class AttendanceAuditRepository:
    @staticmethod
    def add(
        conn: sqlite3.Connection,
        *,
        attendance_id: int,
        student_id: int,
        session_id: int,
        action: str,
        old_status: str | None,
        new_status: str | None,
        old_marked_at: str | None,
        new_marked_at: str | None,
        reason: str,
        performed_by: str,
        performed_at: str | None = None,
    ) -> int:
        cursor = conn.execute(
            """
            INSERT INTO attendance_audit
                (attendance_id, student_id, session_id, action, old_status,
                 new_status, old_marked_at, new_marked_at, reason,
                 performed_by, performed_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                attendance_id,
                student_id,
                session_id,
                action,
                old_status,
                new_status,
                old_marked_at,
                new_marked_at,
                reason,
                performed_by,
                performed_at or utc_now_iso(),
            ),
        )
        return int(cursor.lastrowid)

    @staticmethod
    def list_for_attendance(
        conn: sqlite3.Connection, attendance_id: int
    ) -> list[AttendanceAuditRecord]:
        rows = conn.execute(
            """
            SELECT * FROM attendance_audit
            WHERE attendance_id = ?
            ORDER BY performed_at, id
            """,
            (attendance_id,),
        ).fetchall()
        return [AttendanceAuditRecord(**dict(row)) for row in rows]

    @staticmethod
    def list_for_session(
        conn: sqlite3.Connection, session_id: int
    ) -> list[AttendanceAuditView]:
        rows = conn.execute(
            """
            SELECT aa.id, aa.attendance_id, aa.student_id, s.full_name,
                   s.roll_number, aa.session_id, aa.action, aa.old_status,
                   aa.new_status, aa.old_marked_at, aa.new_marked_at,
                   aa.reason, aa.performed_by, aa.performed_at
            FROM attendance_audit aa
            JOIN students s ON s.id = aa.student_id
            WHERE aa.session_id = ?
            ORDER BY aa.performed_at, aa.id
            """,
            (session_id,),
        ).fetchall()
        return [AttendanceAuditView(**dict(row)) for row in rows]

    @staticmethod
    def list_all(
        conn: sqlite3.Connection, *, limit: int = 200
    ) -> list[AttendanceAuditView]:
        rows = conn.execute(
            """
            SELECT aa.id, aa.attendance_id, aa.student_id, s.full_name,
                   s.roll_number, aa.session_id, aa.action, aa.old_status,
                   aa.new_status, aa.old_marked_at, aa.new_marked_at,
                   aa.reason, aa.performed_by, aa.performed_at
            FROM attendance_audit aa
            JOIN students s ON s.id = aa.student_id
            ORDER BY aa.performed_at DESC, aa.id DESC
            LIMIT ?
            """,
            (int(limit),),
        ).fetchall()
        return [AttendanceAuditView(**dict(row)) for row in rows]


def validated_statuses(values: Iterable[str]) -> tuple[str, ...]:
    return tuple(str(value) for value in values)
