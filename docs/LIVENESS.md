# Phase 4 — Liveness detection and anti-spoofing

This phase adds a **testing page** that combines:

1. **Passive anti-spoofing** with the existing verified MiniFASNetV2
   checkpoint.
2. **Active liveness challenges** (randomized blink / turn left / turn right)
   driven by YuNet face landmarks and a small eye-region texture heuristic.

It deliberately does **not**:

- record attendance, create attendance tables, or mark a student present;
- save webcam frames, face crops, videos or challenge state to disk;
- change Phase 2 enrollment, the database schema, or Phase 3 recognition;
- download or modify model weights;
- run recognition at all on the liveness page.

A liveness pass on this page is evidence that the configured checks succeeded
for that sequence. It is **not** a guarantee that every printed photo, phone
screen or replayed video is detected.

## Architecture

```text
pages/2_Liveness.py
        │
        ▼
src/ui/liveness.py              Streamlit rendering + camera only
        │
        ▼
src/liveness/service.py         frame orchestration, no UI
  ├─ src/liveness/passive.py    MiniFASNetV2 + upstream 2.7 crop
  ├─ src/liveness/signals.py    YuNet landmarks → yaw / eye texture
  ├─ src/liveness/active.py     randomized challenges + timeouts
  ├─ src/liveness/combined.py   conservative combined decision
  └─ src/liveness/visualize.py  in-memory OpenCV annotation

src/liveness/evaluation.py      pure APCER/BPCER arithmetic
```

`src/liveness/*` has no Streamlit import and never calls recognition,
enrollment, the database or the encryption key. `src/model_loader.py`,
`src/minifasnet.py`, YuNet/SFace and all weights are reused unchanged.

## Files

| File | Purpose |
|---|---|
| `src/liveness/passive.py` | 2.7-scale crop, MiniFASNetV2 wrapper, output validation |
| `src/liveness/signals.py` | Head-turn yaw proxy and eye-region texture |
| `src/liveness/active.py` | Random challenge selection, blink/turn state, timeouts |
| `src/liveness/combined.py` | Passive + active + face-count decision |
| `src/liveness/service.py` | Per-frame orchestration |
| `src/liveness/visualize.py` | Box, status and probability overlay |
| `src/liveness/evaluation.py` | APCER/BPCER metric arithmetic |
| `src/ui/liveness.py` | Streamlit page |
| `pages/2_Liveness.py` | Streamlit multipage entry |
| `tests/test_liveness.py` | Preprocessing, model, challenge, combined, error tests |
| `tests/test_liveness_evaluation.py` | APCER/BPCER arithmetic tests |
| `src/config.py` | `LivenessSettings` and environment variables |
| `src/errors.py` | `LivenessError`, `LivenessModelError`, `LivenessChallengeError` |

## Passive anti-spoofing

### Preprocessing

The detector follows the upstream Silent-Face-Anti-Spoofing crop convention:

1. Take the YuNet face box.
2. Expand it by **2.7** around its centre.
3. Clip the expanded box to the frame.
4. Keep the BGR crop and let the model resize it to **80×80**.
5. Pass pixel values in **0..255**. The upstream model does **not** divide by
   255, so this project does not either.

The 2.7 crop is used as-is. It is not replaced with the SFace-aligned 112×112
crop used by recognition.

The wrapper validates:

- frame is `H×W×3` `uint8`;
- crop is non-empty and at least 8×8 before resizing;
- face is large enough (default 64 px per side, configurable);
- output is exactly three probabilities;
- probabilities are finite, in `[0, 1]`, and sum to 1;
- the label index matches the probability argmax;
- the live score equals class-1 probability;
- the live decision matches the configured threshold.

### Class mapping

The existing wrapper uses the upstream class order:

| Index | Label | Meaning |
|---|---|---|
| 0 | `fake_class_0` | fake |
| 1 | `live` | live |
| 2 | `fake_class_2` | fake |

The live score is always `probability[1]`. Upstream does not document a
reliable print-vs-replay split for the two fake classes, so this project does
not invent one.

## Active liveness challenges

A new session randomly selects a unique subset of `challenge_count` kinds
(default 2) and shuffles their order:

- `blink`;
- `turn_left`;
- `turn_right`.

### Head turn

YuNet provides eye centres and a nose tip. The head-turn signal is a
**normalized yaw proxy**:

```text
yaw = (nose_x - eye_midpoint_x) / face_width
```

Positive means the nose is toward the right side of the image. A turn requires
the absolute value to exceed `head_turn_threshold` for
`head_turn_hold_frames` consecutive frames, then the face must return near the
centre for the same number of frames.

This is a 2-D landmark heuristic. It does not measure true 3-D head pose and
can be fooled by a sufficiently interactive replay.

### Blink

YuNet's five landmarks do **not** include eyelid contours, so a real
eye-aspect-ratio blink detector is not possible from the landmark set alone.
This project uses a deliberately modest alternative: the variance of a
Laplacian applied to small patches around both eye centres.

The first frames build a baseline. A blink is counted only when the texture
drops below `baseline × blink_drop_ratio` (eyes closed / much less detail) and
then recovers above `baseline × blink_recover_ratio`. This is a **heuristic**,
not a validated blink detector. Poor lighting, glasses, make-up, distance and
camera blur can all change it. It is only one check, and the passive model must
also pass.

### Time limits and face count

- Each challenge has `challenge_timeout_seconds` (default 10 s).
- The whole session has `total_timeout_seconds` (default 30 s).
- A timed-out session is **rejected** and must be restarted.
- Exactly one face is required. Zero faces pauses progress; two or more faces
  reset challenge progress and produce a rejection. A single detected face is
  never treated as proof of liveness by itself.
- Challenge order and choice use `random.SystemRandom` by default. Tests inject
  a seeded `random.Random`.

## Combined decision

| Condition | Result |
|---|---|
| Passive model error | `error` |
| More than one face | `rejected_multiple_faces` |
| Challenge timed out/failed | `rejected_challenge` |
| No face | `pending` |
| No passive result yet | `pending` |
| Live probability below threshold | `rejected_spoof` |
| Passive passes, active not complete | `pending` |
| Passive passes, all challenges passed, exactly one face | `verified` |

Both checks must pass on the evaluated frame/sequence before `verified` is
reported. Failed, timed-out and ambiguous checks are never upgraded to a pass.
The UI lists the passive and active reasons separately.

## Configuration

`LivenessSettings` in `src/config.py`:

| Setting | Default | Environment variable |
|---|---|---|
| `passive_live_threshold` | `0.5` | `FACE_ATTENDANCE_PASSIVE_LIVE_THRESHOLD` |
| `challenge_count` | `2` | `FACE_ATTENDANCE_LIVENESS_CHALLENGE_COUNT` |
| `challenge_timeout_seconds` | `10` | `FACE_ATTENDANCE_LIVENESS_CHALLENGE_TIMEOUT` |
| `head_turn_threshold` | `0.18` | `FACE_ATTENDANCE_LIVENESS_HEAD_TURN_THRESHOLD` |
| `total_timeout_seconds` | `30` | — |
| `head_turn_hold_frames` | `3` | — |
| `blink_baseline_frames` | `8` | — |
| `blink_drop_ratio` | `0.55` | — |
| `blink_recover_ratio` | `0.80` | — |
| `min_face_width` | `64` | — |

The Streamlit sidebar also exposes the passive threshold for the current
session.

`0.5` is a neutral starting value, not a calibrated operating point. Lowering
it accepts more presentations (including attacks); raising it rejects more
genuine people. Calibrate it separately for the target camera, lighting and
attack set. `head_turn_threshold` and the blink ratios are even more
camera-dependent.

## Run the liveness page

```bash
cd "/home/adil/Downloads/AI/ASS 4"
source .venv/bin/activate
streamlit run app.py
```

Open **2_Liveness** in the Streamlit sidebar, then press **Start liveness
check**. The page shows:

- the face box and a colour-coded status;
- the MiniFASNetV2 class probabilities and live score;
- the current randomized challenge instruction;
- challenge progress and remaining time;
- the final combined status.

**New liveness check** resets the random challenges. **Stop camera** closes the
preview. The browser-snapshot fallback can show a passive score, but it cannot
complete active challenges and is explicitly **not** a liveness verification.

Camera failure and missing-model errors are shown as readable messages; the
page does not crash. The camera thread is the same one used by Phase 3, so only
one preview should run at a time.

## Tests

```bash
source .venv/bin/activate
python -m pytest tests -q
```

The liveness tests cover:

- 2.7-scale crop dimensions and clipping;
- BGR pixel preservation in 0..255 (no `/255`);
- tensor shape `1×3×80×80`, output probabilities and class mapping;
- configurable passive threshold and environment settings;
- invalid settings and invalid model output;
- random unique challenge selection;
- per-challenge and total timeouts;
- blink close-then-reopen logic and noise rejection;
- head-turn direction, hold and return logic;
- multiple-face rejection;
- combined decision for verified, spoof, timeout, pending and model error;
- missing checkpoint, detection error and camera error paths;
- APCER/BPCER arithmetic.

These are **unit and integration tests with mocked models and synthetic
frames**, plus one real-model smoke test during development. They do not prove
real-world liveness accuracy.

The combined Phase 2/3/4 suite was run with:

```text
$ python -m pytest tests -q
........................................................................ [ 98%]
.                                                                        [100%]
73 passed in 9.79s
```

The Streamlit page was also checked with `streamlit.testing.v1.AppTest`: it
renders the threshold slider and start button with no exceptions, and clicking
start reaches the camera-waiting state without crashing.

## Consent-based presentation-attack evaluation

No real presentation-attack evaluation was run for this project. The results
below are not reported because there is no consented test population. The
following procedure is provided so the numbers can be measured honestly.

### Ethics and data handling

- Obtain explicit consent from every live participant and anyone whose face
  appears in a printed photo, phone image or replay video.
- Use only participants who agreed to presentation-attack testing. Do not use
  public figures or scraped images.
- Keep images/videos outside Git (`validation_data/` is ignored) and delete
  them according to the project's retention policy.
- Record only de-identified scores and labels in reports. The application
  never writes frames, but the evaluation process may read test media.

### Test population

Recruit enough participants to report per-person variability; small samples
give wide confidence intervals. Include:

- multiple genuine live participants, ideally 20+;
- different skin tones, glasses, facial hair, head coverings where relevant;
- printed photographs (matte and glossy if available);
- phone-screen photographs (different brightness levels);
- replayed videos (including a video of the enrolled person blinking/turning);
- several lighting conditions: normal room, dim, bright window/backlight;
- several camera distances and angles.

For each participant and attack type, record many presentations rather than a
single shot. Keep bona fide and attack sessions separate.

### Suggested layout and labels

```text
validation_data/
  bona_fide/          # live participants, consented
  printed_photo/      # each file one presentation
  phone_screen/
  replay_video/
```

If using videos, sample frames or use one score per presentation consistently;
do not mix frame-level and presentation-level counting in one APCER.

### Metrics

At a chosen passive threshold:

- **BPCER** = rejected bona fide presentations / all bona fide presentations.
- **APCER(attack type)** = accepted attack presentations / all presentations of
  that attack type.
- **Overall APCER** = accepted attacks / all attacks (secondary summary; report
  per-type APCER as the primary result).

`src/liveness/evaluation.py` implements these definitions. Example with
recorded live scores:

```python
from src.liveness.evaluation import PresentationScore, evaluate_scores

samples = [
    PresentationScore("bona_fide", 0.93),
    PresentationScore("bona_fide", 0.41),
    PresentationScore("printed_photo", 0.72),
    PresentationScore("phone_screen", 0.18),
]
result = evaluate_scores(samples, threshold=0.5)
print(result.bpcer)
for rate in result.attacks:
    print(rate.attack_type, rate.apcer)
```

Report separately for each attack type and each lighting/distance condition
where sample size allows. Also report:

- the threshold and all active-challenge settings;
- participant count and presentations per condition;
- camera model, resolution and distance;
- median and 95th-percentile latency;
- CPU model, thread count, RAM usage and whether other applications ran;
- every failure mode observed (glasses, backlight, motion blur, multiple
  faces, challenge misinterpretation).

### Latency and CPU (smoke measurement only)

On this development machine, using the repository's test photograph
(512×512, one face) and the CPU-only configuration:

- passive model only: median ≈ 58 ms per call over 20 calls after warm-up;
- full frame (YuNet detection + passive + landmark signals): median ≈ 88 ms;
- process maximum RSS after model load and one frame: ≈ 395 MB.

These are single-machine smoke numbers, not a benchmark or a guarantee for an
8 GB laptop. The first call is slower while torch/OpenCV initialise, and the UI
runs detection on a background camera thread plus Streamlit reruns. Measure on
the target machine before claiming a frame rate.

## Limitations

- MiniFASNetV2 is a pretrained model evaluated outside this project. Its output
  is not proof of reliable spoof detection.
- The default passive threshold is uncalibrated.
- The blink signal is eye-region texture, not eyelid geometry; it can false
  positive/negative under different lighting, glasses or distance.
- The head-turn signal is a 2-D nose offset; a replay video showing the same
  turns can pass it.
- There is no depth sensor, IR camera, challenge-response to a random on-screen
  code, or 3-D structure check.
- A single frame with both checks passing can still be an attack; the page
  reports the configured checks, not ground truth.
- Multiple faces are rejected, but a small background face may be missed by
  YuNet; detection quality affects the decision.
- No temporal smoothing across the whole session beyond challenge hold frames.
- No attendance marking, no student identification on this page, and no
  database writes.
- No data is saved, so an incident cannot be reviewed later from this page.

## Privacy

- Frames are read in memory by the camera thread, processed and discarded.
- The liveness page never writes images, crops, videos or JSON.
- No encryption key or Phase 2/3 database is touched.
- Test media for evaluation must be collected with consent and stored outside
  the repository.
