-- Application schema.
--
-- Phase 2 tables (students, consent_records, face_embeddings) are created
-- with IF NOT EXISTS and are never dropped or altered here. Phase 5 adds
-- courses, class_sessions, attendance and an append-only correction audit.
--
-- Database.initialize() applies this idempotently and records the schema
-- version in PRAGMA user_version. Existing rows are preserved.

PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS students (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    full_name         TEXT NOT NULL CHECK (length(trim(full_name)) > 0),
    roll_number       TEXT NOT NULL COLLATE NOCASE UNIQUE,
    course            TEXT NOT NULL CHECK (length(trim(course)) > 0),
    registration_date TEXT NOT NULL,
    active            INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0, 1)),
    created_at        TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS face_embeddings (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id    INTEGER NOT NULL,
    embedding     BLOB NOT NULL,
    dimension     INTEGER NOT NULL CHECK (dimension = 128),
    model_name    TEXT NOT NULL,
    model_version TEXT NOT NULL,
    created_at    TEXT NOT NULL,
    FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_face_embeddings_student
    ON face_embeddings(student_id);

CREATE TABLE IF NOT EXISTS consent_records (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id       INTEGER NOT NULL,
    consent_given    INTEGER NOT NULL CHECK (consent_given IN (0, 1)),
    consent_date     TEXT NOT NULL,
    retention_policy TEXT NOT NULL,
    policy_version   TEXT NOT NULL,
    created_at       TEXT NOT NULL,
    FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_consent_records_student
    ON consent_records(student_id);

-- ---------------------------------------------------------------------------
-- Phase 5: courses, class sessions, attendance and correction audit
-- ---------------------------------------------------------------------------

CREATE TABLE IF NOT EXISTS courses (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    code        TEXT NOT NULL COLLATE NOCASE UNIQUE
                    CHECK (length(trim(code)) > 0),
    name        TEXT NOT NULL CHECK (length(trim(name)) > 0),
    instructor  TEXT NOT NULL DEFAULT '',
    active      INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0, 1)),
    created_at  TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_courses_active
    ON courses(active, code);

CREATE TABLE IF NOT EXISTS class_sessions (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    course_id    INTEGER NOT NULL,
    session_date TEXT NOT NULL,
    start_time   TEXT NOT NULL,
    end_time     TEXT NOT NULL,
    status       TEXT NOT NULL DEFAULT 'scheduled'
                     CHECK (status IN ('scheduled', 'active', 'closed')),
    created_at   TEXT NOT NULL,
    started_at   TEXT,
    closed_at    TEXT,
    FOREIGN KEY (course_id) REFERENCES courses(id) ON DELETE RESTRICT
);

CREATE INDEX IF NOT EXISTS idx_class_sessions_course_date
    ON class_sessions(course_id, session_date, start_time);
CREATE INDEX IF NOT EXISTS idx_class_sessions_status
    ON class_sessions(status, session_date);

CREATE TABLE IF NOT EXISTS attendance (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id INTEGER NOT NULL,
    session_id INTEGER NOT NULL,
    marked_at  TEXT NOT NULL,
    status     TEXT NOT NULL DEFAULT 'present'
                   CHECK (status IN ('present', 'absent', 'late', 'excused')),
    source     TEXT NOT NULL DEFAULT 'face'
                   CHECK (source IN ('face', 'manual')),
    marked_by  TEXT NOT NULL,
    note       TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT,
    CONSTRAINT uq_attendance_student_session UNIQUE (student_id, session_id),
    FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
    FOREIGN KEY (session_id) REFERENCES class_sessions(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_attendance_session
    ON attendance(session_id, marked_at);
CREATE INDEX IF NOT EXISTS idx_attendance_student
    ON attendance(student_id, marked_at);

-- Append-only audit rows. Corrections update attendance.status in place but
-- never delete audit history.
CREATE TABLE IF NOT EXISTS attendance_audit (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    attendance_id INTEGER NOT NULL,
    student_id    INTEGER NOT NULL,
    session_id    INTEGER NOT NULL,
    action        TEXT NOT NULL
                      CHECK (action IN ('marked', 'manual_marked', 'corrected')),
    old_status    TEXT,
    new_status    TEXT,
    old_marked_at TEXT,
    new_marked_at TEXT,
    reason        TEXT NOT NULL CHECK (length(trim(reason)) > 0),
    performed_by  TEXT NOT NULL CHECK (length(trim(performed_by)) > 0),
    performed_at  TEXT NOT NULL,
    FOREIGN KEY (attendance_id) REFERENCES attendance(id) ON DELETE CASCADE,
    FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
    FOREIGN KEY (session_id) REFERENCES class_sessions(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_attendance_audit_attendance
    ON attendance_audit(attendance_id, performed_at);
CREATE INDEX IF NOT EXISTS idx_attendance_audit_session
    ON attendance_audit(session_id, performed_at);
