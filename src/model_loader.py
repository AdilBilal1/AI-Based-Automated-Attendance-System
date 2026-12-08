"""Verified loaders for the project's pretrained models (CPU inference).

Models
------
1. YuNet face detector (ONNX, OpenCV DNN)
2. SFace face recognizer (ONNX, OpenCV contrib)
3. MiniFASNetV2 face anti-spoofing (PyTorch state dict)

The module deliberately contains no webcam or attendance logic. It only
verifies, loads and minimally exercises the models.

Run ``python scripts/download_models.py`` to fetch the weights, then
``python scripts/test_models.py`` to check compatibility.
"""

from __future__ import annotations

import hashlib
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"
MODELS_DIR_ENV = "FACE_ATTENDANCE_MODELS_DIR"


class ModelError(RuntimeError):
    """Base class for model-related failures."""


class ModelFileError(ModelError):
    """A model file is missing, incomplete or has the wrong checksum."""


class ModelLoadError(ModelError):
    """A model exists but the current runtime cannot load it."""


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    filename: str
    url: str
    sha256: str
    size_bytes: int
    license_name: str
    license_url: str
    source_page: str
    input_description: str
    output_description: str
    notes: str = ""

    @property
    def file_size_mb(self) -> float:
        return self.size_bytes / (1024 * 1024)


# Official upstream files. SHA-256 values and sizes were recorded from the
# files downloaded from these exact URLs. They are pinned so an incomplete
# download or a silently changed upstream file is detected instead of loaded.
MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        key="yunet",
        display_name="YuNet face detector",
        filename="face_detection_yunet_2023mar.onnx",
        url=(
            "https://github.com/opencv/opencv_zoo/raw/main/"
            "models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
        ),
        sha256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        size_bytes=232589,
        license_name="MIT",
        license_url=(
            "https://github.com/opencv/opencv_zoo/blob/main/"
            "models/face_detection_yunet/LICENSE"
        ),
        source_page=(
            "https://github.com/opencv/opencv_zoo/tree/main/"
            "models/face_detection_yunet"
        ),
        input_description="BGR uint8 image (any size); setInputSize() per frame",
        output_description="N x 15 array: x, y, w, h, 5 landmarks, score",
        notes="OpenCV's official OpenCV Zoo model card.",
    ),
    ModelSpec(
        key="sface",
        display_name="SFace face recognizer",
        filename="face_recognition_sface_2021dec.onnx",
        url=(
            "https://github.com/opencv/opencv_zoo/raw/main/"
            "models/face_recognition_sface/face_recognition_sface_2021dec.onnx"
        ),
        sha256="0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
        size_bytes=38696353,
        license_name="Apache-2.0",
        license_url=(
            "https://github.com/opencv/opencv_zoo/blob/main/"
            "models/face_recognition_sface/LICENSE"
        ),
        source_page=(
            "https://github.com/opencv/opencv_zoo/tree/main/"
            "models/face_recognition_sface"
        ),
        input_description="112x112 aligned BGR crop from FaceRecognizerSF.alignCrop",
        output_description="1 x 128 float32 embedding; compare with cosine distance",
        notes="OpenCV's official OpenCV Zoo model card.",
    ),
    ModelSpec(
        key="minifasnetv2",
        display_name="MiniFASNetV2 anti-spoofing model",
        filename="2.7_80x80_MiniFASNetV2.pth",
        url=(
            "https://github.com/minivision-ai/Silent-Face-Anti-Spoofing/raw/"
            "master/resources/anti_spoof_models/2.7_80x80_MiniFASNetV2.pth"
        ),
        sha256="a5eb02e1843f19b5386b953cc4c9f011c3f985d0ee2bb9819eea9a142099bec0",
        size_bytes=1849453,
        license_name="Apache-2.0",
        license_url=(
            "https://github.com/minivision-ai/Silent-Face-Anti-Spoofing/"
            "blob/master/LICENSE"
        ),
        source_page=(
            "https://github.com/minivision-ai/Silent-Face-Anti-Spoofing/"
            "tree/master/resources/anti_spoof_models"
        ),
        input_description="80x80 BGR crop, float32 range 0..255, NCHW",
        output_description="3 class logits: class 1 = live, classes 0/2 = spoof",
        notes=(
            "Official MiniFASNetV2 checkpoint. Class order follows the upstream "
            "test.py, where label 1 is reported as the real face."
        ),
    ),
)

MODEL_BY_KEY: dict[str, ModelSpec] = {spec.key: spec for spec in MODEL_SPECS}

# OpenCV renamed this constant between releases; support both spellings.
SFACE_COSINE = getattr(
    cv2,
    "FaceRecognizerSF_FR_COSINE",
    getattr(cv2, "FaceRecognizerSF_DISTTYPE_COSINE", None),
)
if SFACE_COSINE is None:
    raise ImportError(
        "This OpenCV build does not expose an SFace cosine constant. "
        "Install opencv-contrib-python, not plain opencv-python."
    )


def resolve_models_dir(models_dir: str | os.PathLike[str] | None = None) -> Path:
    """Return the models directory, honouring an explicit path or env var."""
    if models_dir is not None:
        path = Path(models_dir).expanduser()
    else:
        env_value = os.environ.get(MODELS_DIR_ENV)
        path = Path(env_value).expanduser() if env_value else DEFAULT_MODELS_DIR
    return path.resolve()


def sha256_file(path: str | os.PathLike[str], chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class ModelFileStatus:
    spec: ModelSpec
    path: Path
    exists: bool
    size_ok: bool
    hash_ok: bool
    actual_size: int | None = None
    actual_sha256: str | None = None

    @property
    def ok(self) -> bool:
        return self.exists and self.size_ok and self.hash_ok

    def describe(self) -> str:
        if not self.exists:
            return f"MISSING: {self.path}"
        if not self.size_ok:
            return (
                f"SIZE MISMATCH: {self.path} is {self.actual_size} bytes, "
                f"expected {self.spec.size_bytes}"
            )
        if not self.hash_ok:
            return (
                f"SHA-256 MISMATCH: {self.path}\n"
                f"  expected {self.spec.sha256}\n"
                f"  actual   {self.actual_sha256}"
            )
        hash_note = (
            f", sha256={self.actual_sha256[:12]}..."
            if self.actual_sha256
            else ", hash not checked"
        )
        return (
            f"OK: {self.spec.display_name} "
            f"({self.spec.file_size_mb:.2f} MiB{hash_note})"
        )


def verify_models(
    models_dir: str | os.PathLike[str] | None = None,
    *,
    check_hash: bool = True,
    raise_on_error: bool = True,
    specs: Iterable[ModelSpec] = MODEL_SPECS,
) -> dict[str, ModelFileStatus]:
    """Check that every expected model exists, has the right size and hash.

    Set ``raise_on_error=False`` to inspect all failures before deciding what
    to do. When True, a single :class:`ModelFileError` lists every bad file.
    """
    root = resolve_models_dir(models_dir)
    statuses: dict[str, ModelFileStatus] = {}

    for spec in specs:
        path = root / spec.filename
        if not path.is_file():
            statuses[spec.key] = ModelFileStatus(
                spec=spec, path=path, exists=False, size_ok=False, hash_ok=False
            )
            continue

        actual_size = path.stat().st_size
        size_ok = actual_size == spec.size_bytes
        actual_hash = sha256_file(path) if check_hash else None
        hash_ok = (actual_hash == spec.sha256) if check_hash else True
        statuses[spec.key] = ModelFileStatus(
            spec=spec,
            path=path,
            exists=True,
            size_ok=size_ok,
            hash_ok=hash_ok,
            actual_size=actual_size,
            actual_sha256=actual_hash,
        )

    if raise_on_error:
        failures = [s for s in statuses.values() if not s.ok]
        if failures:
            lines = [
                f"Model verification failed in {root}:",
                *[f"  - {status.describe()}" for status in failures],
                "",
                "Fix with:",
                "  python scripts/download_models.py",
                "Do not substitute a different model file.",
            ]
            raise ModelFileError("\n".join(lines))

    return statuses


def _verified_path(
    key: str,
    models_dir: str | os.PathLike[str] | None,
) -> Path:
    try:
        spec = MODEL_BY_KEY[key]
    except KeyError as exc:
        raise ModelError(f"Unknown model key: {key!r}") from exc

    status = verify_models(models_dir, specs=(spec,))[key]
    if not status.ok:
        raise ModelFileError(status.describe())
    return status.path


def load_yunet(
    models_dir: str | os.PathLike[str] | None = None,
    *,
    input_size: tuple[int, int] = (320, 320),
    score_threshold: float = 0.9,
    nms_threshold: float = 0.3,
    top_k: int = 5000,
) -> cv2.FaceDetectorYN:
    """Load YuNet with OpenCV DNN and set a safe default input size.

    ``input_size`` is ``(width, height)``. Call ``setInputSize`` again with the
    actual frame dimensions before ``detect``.
    """
    path = _verified_path("yunet", models_dir)
    width, height = (int(v) for v in input_size)
    if width <= 0 or height <= 0:
        raise ValueError(f"input_size must be positive, got {input_size!r}")

    try:
        detector = cv2.FaceDetectorYN.create(
            str(path),
            "",
            (width, height),
            float(score_threshold),
            float(nms_threshold),
            int(top_k),
        )
    except cv2.error as exc:
        raise ModelLoadError(
            "YuNet could not be loaded by this OpenCV build.\n"
            f"  OpenCV: {cv2.__version__}\n"
            f"  File:   {path}\n"
            "Use opencv-contrib-python (tested with 4.8+ and 5.1) and the "
            "official ONNX file.\n"
            f"  OpenCV error: {exc}"
        ) from exc

    if detector is None:
        raise ModelLoadError(f"OpenCV returned no YuNet detector for {path}")
    detector.setInputSize((width, height))
    return detector


def load_sface(
    models_dir: str | os.PathLike[str] | None = None,
) -> cv2.FaceRecognizerSF:
    """Load the SFace recognizer. Requires opencv-contrib-python."""
    path = _verified_path("sface", models_dir)
    try:
        recognizer = cv2.FaceRecognizerSF.create(str(path), "")
    except cv2.error as exc:
        raise ModelLoadError(
            "SFace could not be loaded by this OpenCV build.\n"
            f"  OpenCV: {cv2.__version__}\n"
            f"  File:   {path}\n"
            "Install opencv-contrib-python; plain opencv-python does not "
            "provide cv2.FaceRecognizerSF.\n"
            f"  OpenCV error: {exc}"
        ) from exc

    if recognizer is None:
        raise ModelLoadError(f"OpenCV returned no SFace recognizer for {path}")
    return recognizer


@dataclass(frozen=True)
class SpoofPrediction:
    probabilities: np.ndarray
    live_score: float
    spoof_score: float
    label_index: int
    label: str
    is_live: bool
    threshold: float


class MiniFASNetV2Model:
    """CPU wrapper around the official MiniFASNetV2 checkpoint.

    The model consumes a BGR face crop resized to 80x80 with pixel values in
    the range 0..255. The upstream code does **not** divide by 255, so this
    wrapper preserves that preprocessing exactly.
    """

    INPUT_SIZE = 80
    LIVE_CLASS_INDEX = 1
    # Upstream's test.py treats class 1 as live and all other classes as fake.
    # It does not document a reliable print-vs-replay split for classes 0/2.
    CLASS_NAMES = ("fake_class_0", "live", "fake_class_2")

    def __init__(self, model: Any, path: Path):
        self.model = model
        self.path = path
        self.model.eval()

    def predict(
        self,
        face_bgr: np.ndarray,
        *,
        live_threshold: float = 0.5,
    ) -> SpoofPrediction:
        if not 0.0 <= live_threshold <= 1.0:
            raise ValueError("live_threshold must be in [0, 1]")

        if face_bgr is None or face_bgr.size == 0:
            raise ValueError("face_bgr is empty")
        if face_bgr.ndim != 3 or face_bgr.shape[2] != 3:
            raise ValueError(
                f"face_bgr must be HxWx3 BGR, got shape {face_bgr.shape}"
            )

        import torch

        crop = cv2.resize(
            face_bgr, (self.INPUT_SIZE, self.INPUT_SIZE),
            interpolation=cv2.INTER_LINEAR,
        )
        tensor = self._to_tensor(crop, torch)
        with torch.inference_mode():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        live_score = float(probs[self.LIVE_CLASS_INDEX])
        label_index = int(np.argmax(probs))
        return SpoofPrediction(
            probabilities=probs.astype(np.float32, copy=False),
            live_score=live_score,
            spoof_score=1.0 - live_score,
            label_index=label_index,
            label=self.CLASS_NAMES[label_index],
            is_live=live_score >= live_threshold,
            threshold=float(live_threshold),
        )

    @staticmethod
    def _to_tensor(crop_bgr: np.ndarray, torch_module: Any) -> Any:
        # Upstream ToTensor: HWC BGR -> CHW float32, no /255 and no RGB swap.
        tensor = torch_module.from_numpy(
            crop_bgr.astype(np.float32).transpose(2, 0, 1)
        )
        return tensor.unsqueeze(0)


def load_minifasnet(
    models_dir: str | os.PathLike[str] | None = None,
    *,
    device: str = "cpu",
    num_threads: int | None = None,
) -> MiniFASNetV2Model:
    """Load the official MiniFASNetV2 weights on CPU.

    Torch is imported lazily so YuNet/SFace can be used without PyTorch.
    """
    if device != "cpu":
        raise ValueError(
            "This project is CPU-only. Pass device='cpu'; GPU inference is "
            "not part of the supported configuration."
        )

    path = _verified_path("minifasnetv2", models_dir)

    try:
        import torch
    except ImportError as exc:
        raise ModelLoadError(
            "PyTorch is required for MiniFASNetV2. Install the CPU wheel:\n"
            "  pip install torch --index-url "
            "https://download.pytorch.org/whl/cpu"
        ) from exc

    if num_threads is None:
        cpu_count = os.cpu_count() or 1
        num_threads = max(1, min(4, cpu_count))
    if num_threads < 1:
        raise ValueError("num_threads must be >= 1")
    torch.set_num_threads(int(num_threads))

    try:
        state_dict = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:  # TypeError on old torch, pickle/format errors
        raise ModelLoadError(
            "Could not read the MiniFASNetV2 checkpoint.\n"
            f"  File: {path}\n"
            f"  Torch: {torch.__version__}\n"
            "The file may be incomplete, or this PyTorch version may not "
            "support weights_only loading.\n"
            f"  Error: {type(exc).__name__}: {exc}"
        ) from exc

    if not isinstance(state_dict, dict) or not state_dict:
        raise ModelLoadError(
            f"MiniFASNetV2 checkpoint is not a non-empty state dict: {path}"
        )

    # Imported here so YuNet/SFace can be used on systems without PyTorch.
    from src.minifasnet import MiniFASNetV2

    # The official checkpoint uses DataParallel prefixes.
    cleaned_state = {
        (key[7:] if key.startswith("module.") else key): value
        for key, value in state_dict.items()
    }

    model = MiniFASNetV2(conv6_kernel=(5, 5)).to("cpu")
    try:
        model.load_state_dict(cleaned_state, strict=True)
    except RuntimeError as exc:
        model_keys = set(model.state_dict())
        file_keys = set(cleaned_state)
        missing = sorted(model_keys - file_keys)[:5]
        unexpected = sorted(file_keys - model_keys)[:5]
        raise ModelLoadError(
            "MiniFASNetV2 weights do not match the model definition.\n"
            f"  File: {path}\n"
            f"  Missing keys (first 5): {missing}\n"
            f"  Unexpected keys (first 5): {unexpected}\n"
            "Use the official 2.7_80x80_MiniFASNetV2.pth checkpoint and keep "
            "conv6_kernel=(5, 5).\n"
            f"  Torch error: {exc}"
        ) from exc

    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    return MiniFASNetV2Model(model, path)


@dataclass
class LoadedModels:
    yunet: cv2.FaceDetectorYN
    sface: cv2.FaceRecognizerSF
    minifasnet: MiniFASNetV2Model
    paths: dict[str, Path]
    opencv_version: str = field(default_factory=lambda: cv2.__version__)
    torch_version: str = ""
    python_version: str = field(
        default_factory=lambda: sys.version.split()[0]
    )


def load_all_models(
    models_dir: str | os.PathLike[str] | None = None,
    *,
    num_threads: int | None = None,
) -> LoadedModels:
    """Verify and load all three models on CPU."""
    root = resolve_models_dir(models_dir)
    statuses = verify_models(root)
    import torch

    return LoadedModels(
        yunet=load_yunet(root),
        sface=load_sface(root),
        minifasnet=load_minifasnet(root, num_threads=num_threads),
        paths={key: status.path for key, status in statuses.items()},
        torch_version=torch.__version__,
    )


def cosine_similarity(
    recognizer: cv2.FaceRecognizerSF,
    feature_a: np.ndarray,
    feature_b: np.ndarray,
) -> float:
    """Convenience wrapper around SFace's cosine match."""
    if feature_a is None or feature_b is None:
        raise ValueError("Both SFace features are required")
    try:
        return float(recognizer.match(feature_a, feature_b, SFACE_COSINE))
    except cv2.error as exc:
        raise ModelError(f"SFace cosine match failed: {exc}") from exc
