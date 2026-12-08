# Phase 3 — Real-time face recognition

This phase adds live recognition on top of the Phase 2 enrollments. It detects
all faces in a webcam frame, embeds each face with SFace, and compares the
embedding against encrypted enrolled templates using cosine similarity.

It deliberately does **not**:

- record attendance, create attendance tables, or mark anyone present;
- run MiniFASNet, liveness, or anti-spoofing decisions;
- save webcam frames or face images;
- modify or download model weights.

## Architecture

```text
pages/1_Recognition.py  +  scripts/recognize_cli.py
                 │
                 ▼
        src/ui/recognition.py  (Streamlit rendering only)
                 │
                 ▼
        src/recognition/service.py
          ├─ load encrypted templates via src/db + src/security
          ├─ src/recognition/matching.py   (cosine + decision policy)
          ├─ src/enrollment/face_encoder.py (YuNet + SFace)
          └─ src/recognition/visualize.py  (OpenCV drawing only)

scripts/evaluate_recognition.py
          └─ src/recognition/evaluation.py (FAR/FRR/precision/recall/F1)
```

The recognition service is UI-independent and has no Streamlit import. The
existing `src/model_loader.py`, `src/enrollment/face_encoder.py`, database,
repositories, encryption key manager and cipher are reused unchanged.

## Files

| File | Purpose |
|---|---|
| `src/recognition/matching.py` | Embedding validation, cosine similarity, best-per-student aggregation, threshold/ambiguity decisions |
| `src/recognition/service.py` | Template loading/decryption, caching, per-frame recognition |
| `src/recognition/evaluation.py` | FAR/FRR/precision/recall/F1, threshold sweep, latency statistics |
| `src/recognition/visualize.py` | Bounding boxes, names, roll numbers, Unknown/Ambiguous labels |
| `src/ui/recognition.py` | Streamlit recognition page and live camera preview |
| `pages/1_Recognition.py` | Streamlit multipage entry |
| `scripts/recognize_cli.py` | Terminal webcam recognition |
| `scripts/evaluate_recognition.py` | Validation-set evaluation and threshold sweep |
| `tests/test_recognition.py` | Recognition service and matching tests |
| `tests/test_recognition_evaluation.py` | Metric arithmetic tests |
| `src/config.py` | `RecognitionSettings`, env vars and default threshold |
| `src/db/repositories.py` | `EmbeddingRepository.list_recognition_templates()` |

## Matching method

1. YuNet detects every face in the frame.
2. Each face is aligned with `FaceRecognizerSF.alignCrop()` and embedded with
   `feature()`. The result must be finite and exactly 128 values.
3. Enrolled templates are loaded through
   `EmbeddingRepository.list_recognition_templates()`, which returns only
   active students with an explicit `consent_given = 1` record. Each template
   is decrypted with the Phase 2 `EmbeddingCipher`; encryption is never
   bypassed.
4. For each student, the score is the **maximum cosine similarity across that
   student's templates**. Multiple enrollment samples therefore help if any
   one sample resembles the live pose/lighting.
5. Students are sorted by score, then student id.
6. A face is assigned to **at most one** student.

### Threshold and ambiguity rules

- If the best student score is below `threshold`, the face is `Unknown`.
- If the best and second-best students are within `ambiguity_margin` of each
  other, the face is `Ambiguous` and is not assigned to either student.
  Equal scores always count as ambiguous, even with a margin of `0`.
- Otherwise the best student is assigned.

This is conservative by design: an ambiguous or low-confidence face is shown
as `Unknown`/`Ambiguous` rather than guessed.

## Configuration

`RecognitionSettings` is in `src/config.py`.

| Setting | Default | Meaning |
|---|---|---|
| `threshold` | `0.363` | Cosine similarity needed to accept a student |
| `ambiguity_margin` | `0.05` | Required gap between best and second-best student |
| `template_cache_seconds` | `15` | In-memory template cache before re-reading/decrypting |

Set them with environment variables:

```bash
export FACE_ATTENDANCE_RECOGNITION_THRESHOLD=0.40
export FACE_ATTENDANCE_RECOGNITION_AMBIGUITY_MARGIN=0.05
```

Or use the Streamlit sidebar slider, or:

```bash
python scripts/recognize_cli.py --threshold 0.40 --ambiguity-margin 0.05
```

### About the default threshold

`0.363` is the cosine-similarity example value printed by OpenCV's SFace
demo. It is **not** a calibrated threshold and **not** an accuracy claim for
this project. The correct threshold depends on the cameras, lighting,
enrollment images, and student population you actually use.

An overly low threshold accepts impostors; an overly high threshold rejects
genuine students. Calibrate on consented validation data before using this for
anything consequential.

## Run recognition

Streamlit:

```bash
cd "/home/adil/Downloads/AI/ASS 4"
source .venv/bin/activate
streamlit run app.py
```

Use the sidebar page selector to open **1_Recognition** (the recognition page).
The original registration page remains the main page.

Terminal:

```bash
python scripts/recognize_cli.py --threshold 0.40
```

Controls:

- `Q` quit
- `R` reload enrolled templates (picks up newly registered students)
- `SPACE` is not used; recognition is continuous and never records attendance.

If no students are enrolled, the page says so and does not guess. If the
camera cannot be opened, the error explains how to check the device and offers
the browser-snapshot fallback on the Streamlit page.

## Calibrating the threshold with consented validation data

Do not tune the threshold on the same images used for enrollment and then call
the result an accuracy measurement. Use held-out images and people, with
explicit consent and any required ethics approval.

Recommended collection:

- For each gallery identity, keep enrollment images and separate probe images
  from different sessions.
- Include multiple identities, both genders where relevant, different skin
  tones, glasses, facial hair, and the lighting conditions of the classroom.
- Include **impostor** people who are not enrolled in the gallery. Without
  impostors, FAR cannot be estimated.
- Use images with exactly one face. Do not crop a group photo if it leaves
  multiple detected faces.
- Keep validation images outside the repository if your policy requires it;
  `validation_data/` is ignored by Git.

Layout:

```text
validation_data/
  gallery/
    alice/   enroll_01.jpg enroll_02.jpg
    bob/     enroll_01.jpg enroll_02.jpg
  probes/
    alice/   probe_session2_01.jpg
    bob/     probe_session2_01.jpg
  impostors/            # optional but required for FAR
    stranger_a/ probe_01.jpg
    stranger_b/ probe_01.jpg
```

Then run:

```bash
python scripts/evaluate_recognition.py \
  --data-dir /path/to/validation_data \
  --threshold 0.40 \
  --step 0.01 \
  --output reports/recognition_report.json
```

The script:

1. Embeds every gallery image and groups all images of an identity into that
   student's templates (the same best-per-student aggregation as live mode).
2. Embeds each genuine probe and scores it against the gallery.
3. Optionally embeds impostor probes and scores them against the same gallery.
4. Applies the same threshold and ambiguity rules as live recognition.
5. Prints FAR, FRR, precision, recall, F1, TP/FP/TN/FN, the threshold sweep,
   the best-F1 point, the closest-to-EER point, and embedding/matching latency.

Typical reading:

- **FAR**: impostor probes accepted as any student, divided by impostor
  probes.
- **FRR**: genuine probes not accepted as the correct student (rejected,
  ambiguous, or misidentified), divided by genuine probes.
- **Precision**: correct accepted identifications divided by all accepted
  identifications.
- **Recall**: correct accepted identifications divided by genuine probes.
- **F1**: harmonic mean of precision and recall.
- **Latency**: measured on the evaluation machine; it is not a guarantee for
  other hardware.

Choose a threshold based on the acceptable FAR/FRR trade-off for your use.
Record the validation set, threshold, ambiguity margin, camera, lighting and
date with any reported result. These numbers describe only that validation set.

### Evaluation status

The evaluation script and metric arithmetic are unit-tested with synthetic
score records. **No real accuracy evaluation was run for this project** because
no consented validation dataset was provided. This document does not claim
FAR, FRR, precision, recall, F1 or latency results for real students.

## Tests

```bash
source .venv/bin/activate
python -m pytest tests -q
```

Recognition tests cover:

- embedding dimension validation and zero/non-finite rejection;
- cosine similarity behaviour and symmetry;
- multiple templates per student with best-score aggregation;
- known-student matching end-to-end with real SFace embeddings;
- unknown-person rejection below the threshold;
- ambiguous matches being left unassigned;
- empty enrollment database;
- wrong-key/decryption failure and database failure messages;
- threshold configuration through constructor and environment variables.

The metric tests check FAR/FRR/precision/recall/F1 arithmetic and ambiguity
counting with synthetic scores. They are unit tests, not an accuracy
evaluation.

## Limitations

- The default threshold is uncalibrated.
- Recognition quality depends on enrollment image quality, camera, lighting,
  pose, occlusion, and the number of enrolled people.
- The gallery is closed-set in the sense that it contains the enrolled
  students; an unknown person who happens to resemble an enrolled template can
  still be a false accept.
- No duplicate-identity check prevents the same person from being enrolled
  under two roll numbers; if that happens, those two students can become
  ambiguous.
- No liveness/anti-spoofing is present. A printed photo or replay may be
  recognized. MiniFASNet remains unused in this phase.
- No attendance is recorded, no attendance table is created, and no match is
  stored.
- No temporal smoothing or multi-frame voting is applied; each processed frame
  is independent.
- Multiple faces are recognized independently. Two faces of the same enrolled
  student would each be labeled with that student; they are not merged.
- CPU latency grows with the number of faces and templates. The template cache
  reduces database/decryption work, but matching is still linear in the number
  of enrolled templates.
- Validation images must be collected with consent and handled under the same
  privacy policy as embeddings. The project never writes webcam frames.

## Privacy

- Templates are decrypted in memory only, and only for the lifetime of the
  recognition service/template cache.
- The encryption key is loaded from outside the database; recognition does not
  create a replacement key if it is missing.
- No raw frames or face crops are written by the service, UI, CLI, or
  evaluation script.
- The evaluation script reads validation images from disk but writes only an
  optional JSON report of scores/counts, never images.
- `validation_data/`, `data/`, keys and secrets are ignored by `.gitignore`.
