# Phase 2 — Student registration and face enrollment

This phase adds student records, consent tracking, guided webcam capture and
encrypted SFace embeddings. It deliberately does **not** add attendance,
recognition matching policy, liveness, or anti-spoofing decisions.

## Architecture

```text
app.py / Streamlit page
        │
        ▼
src/ui/registration.py
        │  calls service only
        ▼
src/enrollment/service.py ──────► src/enrollment/face_encoder.py
        │                              │
        │                              ├─ src/model_loader.py (YuNet/SFace)
        │                              └─ src/enrollment/quality.py
        ├──► src/security/embedding_cipher.py
        │          └─ src/security/key_manager.py
        └──► src/db/database.py
                   └─ src/db/repositories.py
```

The existing `src/model_loader.py` and `src/minifasnet.py` were reused
unchanged. MiniFASNet is not called by this phase.

## Files

| File | Purpose |
|---|---|
| `app.py` | Streamlit entry point |
| `src/ui/registration.py` | Registration, live preview, save/cancel, deletion UI |
| `src/ui/threaded_camera.py` | Background webcam reader for the live preview |
| `src/enrollment/face_encoder.py` | Reuses YuNet + SFace; returns validated 128-D embeddings |
| `src/enrollment/quality.py` | Size/confidence/blur/brightness gates and 10 pose prompts |
| `src/enrollment/camera.py` | Local `cv2.VideoCapture` wrapper with clear errors |
| `src/enrollment/service.py` | Session lifecycle, atomic finalize, queries, deletion |
| `src/db/schema.sql` | `students`, `face_embeddings`, `consent_records` |
| `src/db/database.py` | SQLite connections, WAL, foreign keys, secure delete |
| `src/db/repositories.py` | SQL repositories and row dataclasses |
| `src/security/key_manager.py` | Fernet key creation/loading outside the DB |
| `src/security/embedding_cipher.py` | Authenticated encryption of embedding blobs |
| `src/config.py` | Paths, policy text and quality thresholds |
| `src/errors.py` | User-safe application exceptions |
| `scripts/enroll_cli.py` | Guided terminal webcam enrollment |
| `tests/` | Database, service, encryption, quality and webcam-flow tests |

## Database schema

### `students`

- `id` primary key
- `full_name`
- `roll_number` — **UNIQUE, `COLLATE NOCASE`** (duplicate roll numbers are
  rejected case-insensitively)
- `course`
- `registration_date` (`YYYY-MM-DD`)
- `active`
- `created_at` (UTC ISO timestamp)

### `face_embeddings`

- `student_id` foreign key, `ON DELETE CASCADE`
- `embedding` encrypted Fernet token (BLOB)
- `dimension` constrained to 128
- `model_name` (`SFace`), `model_version` (`2021dec`)
- `created_at`

Multiple embeddings per student are stored. No image path or image blob column
exists.

### `consent_records`

- `student_id` foreign key, `ON DELETE CASCADE`
- `consent_given`
- `consent_date`
- `retention_policy`
- `policy_version`
- `created_at`

## Enrollment flow

1. Teacher fills name, roll number, course and registration date.
2. Teacher confirms the student gave **explicit biometric consent**.
3. `EnrollmentService.start_session()` validates the fields, consent and
   duplicate roll number. Nothing is written yet.
4. The webcam page detects faces with YuNet. Exactly one face is required.
5. Quality gates reject small, low-confidence, blurry, dark or overexposed
   faces.
6. Ten guided prompts cover frontal, left/right angle, up/down, smile,
   distance and lighting changes.
7. Each accepted frame is aligned with `FaceRecognizerSF.alignCrop()` and
   embedded with SFace. The frame itself is discarded.
8. When at least 10 embeddings are collected, **Save enrollment** encrypts them
   and inserts the student, consent row and all embeddings in one transaction.
9. The in-memory embeddings are cleared after saving or canceling.

## Privacy and security

- Raw frames are never written to disk by this project. The only persistent
  face data is an encrypted 128-D embedding.
- Fernet provides authenticated encryption. A wrong key or modified token is
  rejected.
- The key defaults to `~/.config/face-attendance/embedding.key` with mode
  `0600`, outside the SQLite database and outside the repository.
- The environment variable `FACE_ATTENDANCE_KEY_FILE` or the `--key-file`
  option can override the location. Keys are ignored by `.gitignore`
  (`*.key`, `secrets/`, `.env`).
- **Back up the key separately.** If it is lost, existing embeddings cannot be
  decrypted and students must re-enroll.
- The database directory is created with mode `0700`; the DB file is set to
  `0600`. SQLite runs with `foreign_keys=ON`, WAL, `secure_delete=ON` and a
  `VACUUM` after deletion.
- Deleting a student cascades to consent and embedding rows, then vacuums the
  database.
- The retention policy and policy version are stored in `consent_records` and
  shown in the UI.
- No fake students or seed embeddings are inserted into the application
  database. Automated tests use temporary databases, real SFace embeddings
  from the repository test image, and are deleted after the test.

## Run the registration interface

```bash
cd "/home/adil/Downloads/AI/ASS 4"
source .venv/bin/activate
streamlit run app.py
```

Then open the URL printed by Streamlit (normally
`http://localhost:8501`). The sidebar shows the database and key paths.

If the Python process cannot access the webcam, use the **Camera fallback:
browser snapshot** expander, or run the terminal flow:

```bash
python scripts/enroll_cli.py \
  --name "Student Name" \
  --roll "BSCS-2026-001" \
  --course "CS-301" \
  --consent
```

CLI controls: `SPACE` capture, `U` undo, `F` save, `Q` cancel. A minimum of 10
valid samples is required. The CLI never saves images.

Fresh environment setup:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-torch-cpu.txt
# Models are already present; if not:
python scripts/download_models.py
```

## Tests

```bash
source .venv/bin/activate
python -m pytest tests -q
```

Tests cover:

- database creation and required tables;
- duplicate roll-number rejection (including case differences);
- student registration and consent persistence;
- embedding storage and retrieval;
- Fernet encryption/decryption, wrong key and tampering;
- embedding dimension validation;
- key file permissions and key location outside the DB;
- deletion/cascade cleanup;
- blurry, small, no-face and multiple-face rejection;
- ten-sample progress;
- webcam-style frame flow with a deterministic frame source;
- threaded camera success and camera-open failure.

### Test status

Run on 2026-12-08 with the repository `.venv`:

```text
26 passed
```

The physical webcam probe (`cv2.VideoCapture(0)`) opened and returned a
640×480 frame. A full 10-sample physical enrollment was **not** performed in
the automated run because it requires a person to present a face and the
project must not save camera images. The service path was exercised with
deterministic real-image frames instead. Report any manual hardware result
separately if you perform it.

## Known limitations for this phase

- The quality gates are starting thresholds, not validated accuracy results.
- Prompts guide head angle/expression/lighting, but this phase does not verify
  that a specific pose was actually achieved.
- No duplicate-face check across different students is performed yet.
- No recognition, matching threshold, attendance marking or anti-spoofing
  decision exists yet.
- Streamlit's browser-snapshot fallback is not live video; the server-side
  camera preview is the primary live path.
- Local webcam access depends on the OS user having permission for
  `/dev/video*`. Use `--camera 1` if index 0 is not the desired device.
