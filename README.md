# Automated Attendance via Face Recognition

University project implementing student registration/enrollment, real-time
face recognition, passive + active liveness verification, and Phase 5
attendance management.

## Quick start

```bash
cd /path/to/this/project          # e.g. the cloned repository root
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-torch-cpu.txt -r requirements.txt
python scripts/download_models.py # fetch + checksum-verify model weights
streamlit run app.py
```

The Streamlit sidebar contains the registration page, **Recognition**
(`pages/1_Recognition.py`), **Liveness** (`pages/2_Liveness.py`), **Live
Attendance** (`pages/3_Live_Attendance.py`), and **Attendance Admin**
(`pages/4_Attendance_Admin.py`).

Terminal webcam enrollment:

```bash
python scripts/enroll_cli.py \
  --name "Student Name" --roll "BSCS-2026-001" \
  --course "CS-301" --consent
```

Terminal recognition:

```bash
python scripts/recognize_cli.py --threshold 0.40
```

Validate a threshold on consented held-out data (no accuracy is claimed until
you run this on real validation data):

```bash
python scripts/evaluate_recognition.py --data-dir /path/to/validation_data
```

Tests:

```bash
python -m pytest tests -q
```

## Documentation

- [Pretrained model sources and licenses](docs/MODELS.md)
- [Phase 2 enrollment design and operations](docs/ENROLLMENT.md)
- [Phase 3 recognition, thresholds and evaluation](docs/RECOGNITION.md)
- [Phase 4 liveness, thresholds and APCER/BPCER procedure](docs/LIVENESS.md)
- [Phase 5 attendance management, workflow, admin and CSV export](docs/ATTENDANCE.md)
- [Model download/verification](models/README.md)

## Privacy summary

Only encrypted 128-dimensional SFace embeddings are stored. Raw face images
are processed in memory and are not persisted. The encryption key lives under
`~/.config/face-attendance/` by default and is never stored in the database or
committed to Git. Students can be deleted with their consent and embedding
records.

## Current components

- YuNet face detection
- SFace face recognition embeddings
- MiniFASNetV2 passive anti-spoofing with the upstream 2.7-scale crop
- SQLite student/consent/embedding storage
- Streamlit registration, deletion, recognition and liveness pages
- Guided webcam enrollment with 10+ valid samples
- Live multi-face recognition with cosine similarity, configurable threshold,
  ambiguity rejection and `Unknown` labels
- Offline FAR/FRR/precision/recall/F1 and latency evaluation script
- Randomized blink/head-turn active liveness with timeouts and multiple-face
  rejection
- Conservative combined liveness decision and APCER/BPCER arithmetic
- Phase 5 course & class-session management, live liveness + recognition
  attendance marking, once-per-student-per-session enforcement, administrator
  manual fallback, append-only correction auditing, and CSV export
