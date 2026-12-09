# Phase 5: Attendance Management

This document describes the Phase 5 attendance management architecture, database
schema, marking workflow, administrator controls, and known limitations.

## 1. Database changes and migration

Phase 5 extends `src/db/schema.sql` with four tables while preserving all
existing Phase 2/3 tables (`students`, `consent_records`, `face_embeddings`)
using `CREATE TABLE IF NOT EXISTS`:

- `courses`: course code (`COLLATE NOCASE UNIQUE`), name, instructor, `active`
  flag, and `created_at`.
- `class_sessions`: `course_id` (foreign key to `courses(id)` with
  `ON DELETE RESTRICT`), `session_date`, `start_time`, `end_time`, `status`
  (`scheduled`, `active`, `closed`), `created_at`, `started_at`, and `closed_at`.
- `attendance`: `student_id`, `session_id`, `marked_at`, `status` (`present`,
  `absent`, `late`, `excused`), `source` (`face`, `manual`), `marked_by`,
  `note`, `created_at`, and `updated_at`.
  - Enforces `CONSTRAINT uq_attendance_student_session UNIQUE (student_id, session_id)`
    with foreign keys to `students(id)` and `class_sessions(id)`.
- `attendance_audit`: append-only audit log recording `marked`, `manual_marked`,
  and `corrected` events with `old_status`, `new_status`, `old_marked_at`,
  `new_marked_at`, `reason`, `performed_by`, and `performed_at`.

### Migration and backup procedure

`Database.initialize()` applies `src/db/schema.sql` idempotently and sets
`PRAGMA user_version = 1`. Existing rows in `students`, `consent_records`,
and `face_embeddings` are never dropped or overwritten.

Before upgrading or migrating a production database, create a consistent online
backup using SQLite's backup API:

```bash
.venv/bin/python -c "from src.db.database import Database; Database().backup_to('data/attendance.backup.db')"
```

## 2. Live attendance marking workflow

`AttendanceService.mark_from_frame` enforces the following sequence:

1. Confirm a class session is selected and its status is `active`.
2. Capture/receive the in-memory webcam frame (raw frames are never saved).
3. Run `LivenessService.process_frame` (MiniFASNetV2 passive check + randomized
   active challenge).
4. Reject if 0 faces, multiple faces, failed passive check, failed active
   challenge, or challenge timeout.
5. Run `RecognitionService.recognize_frame`.
6. Require exactly one unambiguous `KNOWN` student (unknown and ambiguous
   matches never record attendance).
7. Inside a `BEGIN IMMEDIATE` SQLite transaction:
   - Confirm the student exists and is `active`.
   - Confirm the student's latest `consent_records` row has `consent_given = 1`.
   - Re-confirm the class session is still `active`.
   - Check for an existing attendance record and insert with
     `ON CONFLICT(student_id, session_id) DO NOTHING`.
   - Write an `attendance_audit` entry.

## 3. Once-per-student-per-session rule

Duplicate attendance is prevented at both layers:

- **Application layer**: checks `AttendanceRepository.get_by_student_session`
  inside the write transaction and returns `"Attendance already recorded for
  this session."` while preserving the original `marked_at` timestamp.
- **Database layer**: `UNIQUE(student_id, session_id)` guarantees at most one
  row per student per session even under concurrent requests.

## 4. Administrator permissions, manual fallback, and auditing

Ordinary recognition users on **Live Attendance** (`pages/3_Live_Attendance.py`)
cannot create courses, manage sessions, mark manual attendance, or modify
existing records.

Privileged operations in **Attendance Admin** (`pages/4_Attendance_Admin.py`)
and `AttendanceService` require an authenticated `AdminActor` unlocked with the
administrator passcode (`FACE_ATTENDANCE_ADMIN_PASSCODE`). There is **no
default passcode**: if the environment variable is unset, the admin gate stays
locked and rejects every attempt until an operator configures a strong
passcode.

- **Manual fallback**: When the webcam or face recognition fails, an
  administrator can record `present`, `late`, `excused`, or `absent` manually
  for an open (non-closed) session. A non-empty reason is mandatory, and the
  once-per-student-per-session rule still applies.
- **Correction auditing**: Updating an existing attendance record requires a
  non-empty reason and appends an immutable row to `attendance_audit` capturing
  the previous and new status, timestamps, reason, administrator name, and UTC
  timestamp.

## 5. Running the application and exporting CSV

```bash
cd /path/to/this/project
export FACE_ATTENDANCE_ADMIN_PASSCODE="your-strong-passcode"
.venv/bin/streamlit run app.py
```

To export attendance to CSV:
1. Open **Attendance Admin** in the Streamlit sidebar.
2. Select the **CSV export** tab.
3. Choose the course and class session, then click **Download session
   attendance CSV**.

## 6. Known limitations

- Recognition and liveness thresholds (`DEFAULT_RECOGNITION_THRESHOLD = 0.363`,
  `DEFAULT_PASSIVE_LIVE_THRESHOLD = 0.5`) are uncalibrated starting values;
  calibrate them on consented validation data before relying on them in
  production.
- Active liveness relies on YuNet landmark and eye-texture heuristics rather than
  3D depth sensors.
- Administrator authentication uses a shared passcode (`FACE_ATTENDANCE_ADMIN_PASSCODE`)
  suitable for single-station deployment; multi-user deployments should place
  the app behind per-user institutional authentication.
