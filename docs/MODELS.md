# Pretrained model integration

This document records where each model came from, how it is loaded, and what
was verified. It does not report recognition or anti-spoofing accuracy. A
single-image smoke test only proves that the weights and APIs work.

## 1. Environment tested

| Component | Version |
|---|---|
| OS | Ubuntu 26.04 (Linux x86_64) |
| Python | 3.12.3 |
| OpenCV | 5.1.0 (`opencv-contrib-python` 5.1.0.95) |
| PyTorch | 2.15.0+cpu |
| NumPy | 2.5.5 |
| Device | CPU only (`torch.cuda.is_available() == False`) |

The loader is also written for OpenCV 4.8+ and PyTorch 2.x. The SFace cosine
constant changed name across OpenCV releases (`FaceRecognizerSF_FR_COSINE` vs
older spellings); `src/model_loader.py` handles both.

## 2. Sources, files and licenses

### YuNet — face detection

- Official source page:
  https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
- Downloaded file:
  https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
- Local file: `models/face_detection_yunet_2023mar.onnx`
- License: **MIT**
  https://github.com/opencv/opencv_zoo/blob/main/models/face_detection_yunet/LICENSE
- SHA-256:
  `8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4`
- Input: BGR `uint8` image. This 2023mar export has a fixed input shape, so
  call `detector.setInputSize((width, height))` for the actual frame.
- Output: an `N x 15` float32 array containing `x, y, w, h`, five facial
  landmarks, and a detection score.

The 2023mar checkpoint was chosen because it is the widely used stable
OpenCV Zoo export and works with OpenCV 4.x and the OpenCV 5.1 runtime used
here. OpenCV Zoo also publishes a newer `2026may` export; it was **not**
downloaded, to avoid duplicate models and an untested change.

### SFace — face recognition

- Official source page:
  https://github.com/opencv/opencv_zoo/tree/main/models/face_recognition_sface
- Downloaded file:
  https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx
- Local file: `models/face_recognition_sface_2021dec.onnx`
- License: **Apache-2.0**
  https://github.com/opencv/opencv_zoo/blob/main/models/face_recognition_sface/LICENSE
- SHA-256:
  `0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79`
- Input: a 112x112 aligned BGR crop produced by
  `FaceRecognizerSF.alignCrop(frame, face_row)`.
- Output: a `1 x 128` float32 embedding. Use `FaceRecognizerSF.match(...)`
  with cosine distance; the feature is not unit-normalized.

Model card notes: SFace is a MobileFaceNet trained with the SFace loss; the
ONNX conversion is provided by OpenCV Zoo. Recognition thresholds are not set
in this phase and must be calibrated later on real, consented data.

### MiniFASNetV2 — face anti-spoofing

- Official repository:
  https://github.com/minivision-ai/Silent-Face-Anti-Spoofing
- Downloaded file:
  https://github.com/minivision-ai/Silent-Face-Anti-Spoofing/raw/master/resources/anti_spoof_models/2.7_80x80_MiniFASNetV2.pth
- Local file: `models/2.7_80x80_MiniFASNetV2.pth`
- License: **Apache-2.0**
  https://github.com/minivision-ai/Silent-Face-Anti-Spoofing/blob/master/LICENSE
- SHA-256:
  `a5eb02e1843f19b5386b953cc4c9f011c3f985d0ee2bb9819eea9a142099bec0`
- Architecture source:
  `src/model_lib/MiniFASNet.py` in the same repository. A trimmed copy is in
  `src/minifasnet.py`, with the original attribution and Apache-2.0 notice.
- Input: 80x80 BGR face crop, float32 values **0..255**, NCHW. The upstream
  `ToTensor` does not divide by 255 and does not swap BGR to RGB. This is
  preserved exactly in the wrapper.
- Output: three logits. After softmax, **class index 1 is live**; indices 0
  and 2 are fake. This follows the upstream `test.py`, which prints "Real
  Face" only when `argmax == 1`. The upstream code does not document a
  reliable print-vs-replay distinction for classes 0 and 2.
- The checkpoint state dict uses a `module.` prefix; the loader strips it and
  loads with `strict=True`.
- The upstream demo fuses several MiniFASNet variants. This project loads
  only MiniFASNetV2, so its raw live probability is **not** numerically
  comparable to the fused score in the upstream demo.
- Upstream crops an expanded face region at scale 2.7 before resizing to
  80x80. The earlier smoke test fed the SFace-aligned 112x112 crop only to
  exercise the model API; that is **not** the official inference
  preprocessing. Phase 4 implements the upstream 2.7-scale crop in
  `src/liveness/passive.py`; see [LIVENESS.md](LIVENESS.md).

The model was trained by Minivision on data that is not part of this
repository. Use it for academic/research work, cite the original project, and
review the upstream license before redistributing the weights.

## 3. Files added for this phase

```text
src/
├── __init__.py
├── model_loader.py        # verification + CPU loaders + MiniFASNet wrapper
└── minifasnet.py          # official MiniFASNetV2 architecture
scripts/
├── download_models.py     # official URLs, atomic downloads, SHA-256 checks
└── test_models.py         # load + inference compatibility smoke test
models/
├── README.md
├── checksums.sha256
├── face_detection_yunet_2023mar.onnx
├── face_recognition_sface_2021dec.onnx
└── 2.7_80x80_MiniFASNetV2.pth
```

No attendance, database, enrollment or dashboard code was added.

## 4. Setup

### CPU-only environment

```bash
cd "/home/adil/Downloads/AI/ASS 4"
python3.12 -m venv .venv
source .venv/bin/activate

# System Python may lack ensurepip; get-pip works without sudo:
# curl -sS https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py
# .venv/bin/python /tmp/get-pip.py

pip install -r requirements.txt

# CPU-only PyTorch (do this instead of the default PyPI CUDA wheel):
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Verified pins are listed in `requirements.txt`; newer compatible versions are
acceptable, but re-run the smoke test after changing OpenCV or PyTorch.

### Download models

```bash
python scripts/download_models.py
```

The script:

- uses only the official URLs above;
- skips files that already exist with the pinned size and SHA-256;
- downloads to a temporary `.part` file and renames only after verification;
- never falls back to a different model;
- prints the exact HTTP/network/checksum error and exits non-zero on failure;
- writes `models/checksums.sha256` after success.

Useful variants:

```bash
python scripts/download_models.py --verify-only
python scripts/download_models.py --force
```

`--force` re-downloads valid files; the default never downloads duplicates.

### Run the smoke test

```bash
python scripts/test_models.py
python scripts/test_models.py --image /path/to/one-clear-face.jpg
```

The default test image is `tests/assets/lena.jpg`, taken from OpenCV's sample
data (`opencv/opencv`, `samples/data/lena.jpg`). It contains one frontal face
and is used only to exercise the APIs. It is not training or evaluation data.

The test checks:

1. every file exists, has the expected size and SHA-256;
2. YuNet loads and detects a face;
3. SFace aligns the face and returns a `(1, 128)` embedding;
4. a feature compared with itself has cosine similarity near 1.0;
5. MiniFASNetV2 loads with `strict=True` and returns three probabilities that
   sum to 1;
6. all inference runs on CPU.

A successful run ends with:

```text
All three models are present, verified, and runnable on CPU.
No attendance logic was executed.
```

## 5. Loading API

```python
from src.model_loader import load_all_models

models = load_all_models()          # CPU by default
detector = models.yunet
recognizer = models.sface
anti_spoof = models.minifasnet

# Per frame:
detector.setInputSize((frame.shape[1], frame.shape[0]))
_, faces = detector.detect(frame)

# Per detected face:
aligned = recognizer.alignCrop(frame, faces[0])
embedding = recognizer.feature(aligned)       # (1, 128)
prediction = anti_spoof.predict(aligned, live_threshold=0.5)
print(prediction.live_score, prediction.is_live)
```

`load_all_models` verifies all files first. Individual loaders
(`load_yunet`, `load_sface`, `load_minifasnet`) verify only the file they
need. Errors use `ModelFileError` (missing/corrupt file) or `ModelLoadError`
(incompatible runtime), with actionable messages.

## 6. Compatibility and error handling

| Situation | Behaviour |
|---|---|
| Missing file | `ModelFileError` listing the exact path and download command |
| Wrong size or SHA-256 | Refuses to load; asks for a clean download |
| Plain `opencv-python` installed | `ModelLoadError`; instructs to install `opencv-contrib-python` |
| SFace constant renamed | Loader resolves either OpenCV spelling |
| PyTorch missing | `ModelLoadError` with the CPU wheel install command |
| GPU requested | `ValueError`; this phase supports CPU only |
| State dict has `module.` prefix | Prefix stripped automatically |
| State dict mismatch | `ModelLoadError` with missing/unexpected key samples |
| Partial/failed download | Temporary file removed; non-zero exit; no substitute model |

An OpenCV 5.1 warning similar to this may appear when creating YuNet:

```text
[ WARN] setPreferableTarget Targets are not supported by the new graph engine
```

It was observed during the successful YuNet load/detect test and is an
OpenCV runtime message, not a model failure. The smoke test still passes.

## 7. What is deliberately not done yet

- Recognition threshold selection or face matching policy
- Blink/head-turn/LBP liveness state machine
- Database, enrollment, attendance marking, Streamlit UI
- Any accuracy, FAR/FRR, APCER/BPCER or latency claim

Those belong to later phases and require real, consented test data.
