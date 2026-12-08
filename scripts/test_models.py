#!/usr/bin/env python3
"""Smoke-test the pretrained models on CPU.

This script proves that the files can be verified, loaded and called. It is
NOT an accuracy evaluation: it uses one test image and reports no recognition
or anti-spoofing performance metrics.

Usage:
    python scripts/test_models.py
    python scripts/test_models.py --image path/to/face.jpg
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src.model_loader import (  # noqa: E402
    MODEL_SPECS,
    ModelError,
    cosine_similarity,
    load_minifasnet,
    load_sface,
    load_yunet,
    resolve_models_dir,
    verify_models,
)

DEFAULT_IMAGE = PROJECT_ROOT / "tests" / "assets" / "lena.jpg"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify and load YuNet, SFace and MiniFASNetV2 on CPU."
    )
    parser.add_argument("--models-dir", default=None)
    parser.add_argument(
        "--image",
        default=str(DEFAULT_IMAGE),
        help="Image containing exactly one clear face for the smoke test.",
    )
    parser.add_argument(
        "--live-threshold",
        type=float,
        default=0.5,
        help="MiniFASNet live-probability threshold (default: 0.5).",
    )
    return parser.parse_args()


def section(title: str) -> None:
    print(f"\n{title}")
    print("-" * len(title))


def main() -> int:
    args = parse_args()
    models_dir = resolve_models_dir(args.models_dir)

    print("Environment")
    print(f"  Python:  {sys.version.split()[0]}")
    print(f"  OpenCV:  {cv2.__version__}")
    print(f"  CPU:     {platform.processor() or platform.machine()}")
    print(f"  Threads: {os.cpu_count() or 'unknown'} logical CPU(s)")
    print(f"  Models:  {models_dir}")

    section("1. File verification (existence, size, SHA-256)")
    statuses = verify_models(models_dir, raise_on_error=False)
    for spec in MODEL_SPECS:
        status = statuses[spec.key]
        print(f"  [{ 'OK' if status.ok else 'FAIL' }] {spec.display_name}")
        print(f"         {status.describe()}")
        if status.exists and status.actual_size is not None:
            print(f"         actual size: {status.actual_size} bytes")

    if any(not status.ok for status in statuses.values()):
        print(
            "\nModel verification failed. Run:\n"
            "  python scripts/download_models.py\n"
            "Do not substitute a different model file.",
            file=sys.stderr,
        )
        return 1

    section("2. Loading all models (CPU)")
    try:
        # A lower threshold keeps this smoke test stable across OpenCV versions;
        # production thresholds belong to the detection service.
        yunet = load_yunet(models_dir, score_threshold=0.6)
        print("  [OK] YuNet detector loaded via cv2.FaceDetectorYN")

        sface = load_sface(models_dir)
        print("  [OK] SFace recognizer loaded via cv2.FaceRecognizerSF")

        minifasnet = load_minifasnet(models_dir, device="cpu")
        print("  [OK] MiniFASNetV2 loaded via PyTorch on CPU")
    except ModelError as exc:
        print(f"\nMODEL LOAD FAILED:\n{exc}", file=sys.stderr)
        return 1

    section("3. Inference compatibility check")
    image_path = Path(args.image).expanduser()
    if not image_path.is_file():
        print(
            f"Test image not found: {image_path}\n"
            "Pass --image with a photo containing one clear face.",
            file=sys.stderr,
        )
        return 1

    image = cv2.imread(str(image_path))
    if image is None:
        print(
            f"OpenCV could not decode the test image: {image_path}",
            file=sys.stderr,
        )
        return 1
    print(f"  Test image: {image_path} ({image.shape[1]}x{image.shape[0]})")

    height, width = image.shape[:2]
    yunet.setInputSize((width, height))
    _, faces = yunet.detect(image)
    if faces is None or len(faces) == 0:
        print(
            "YuNet ran successfully but found no face in the test image. "
            "Use --image with a clear frontal face.",
            file=sys.stderr,
        )
        return 1

    # Largest detected face, for a stable smoke test.
    face = max(faces, key=lambda row: float(row[2] * row[3]))
    x, y, w, h = (float(v) for v in face[:4])
    score = float(face[-1])
    print(f"  YuNet faces: {len(faces)}")
    print(f"  Selected face: x={x:.1f}, y={y:.1f}, w={w:.1f}, h={h:.1f}, score={score:.3f}")

    aligned = sface.alignCrop(image, face)
    if aligned is None or aligned.shape != (112, 112, 3):
        print(f"SFace alignCrop returned an unexpected result: {aligned!r}", file=sys.stderr)
        return 1
    print(f"  SFace aligned crop: {aligned.shape}")

    feature = sface.feature(aligned)
    if feature is None or feature.shape != (1, 128):
        print(f"SFace feature returned an unexpected shape: {feature!r}", file=sys.stderr)
        return 1
    print(f"  SFace embedding: {feature.shape}, dtype={feature.dtype}")

    self_similarity = cosine_similarity(sface, feature, feature)
    print(f"  SFace self-cosine similarity: {self_similarity:.6f}")
    if self_similarity < 0.99:
        print(
            "Unexpected: a feature compared with itself should be ~1.0.",
            file=sys.stderr,
        )
        return 1

    try:
        prediction = minifasnet.predict(
            aligned, live_threshold=args.live_threshold
        )
    except (ValueError, RuntimeError) as exc:
        print(f"MiniFASNet inference failed: {exc}", file=sys.stderr)
        return 1

    print(f"  MiniFASNet probabilities: {np.round(prediction.probabilities, 6)}")
    print(f"  MiniFASNet live score: {prediction.live_score:.6f}")
    print(f"  MiniFASNet threshold: {prediction.threshold:.3f}")
    print(f"  MiniFASNet decision: {'LIVE' if prediction.is_live else 'SPOOF'}")
    print(
        "  Note: one image is only a loading/API check. It is not a validated "
        "anti-spoofing accuracy result."
    )

    if not np.isclose(float(prediction.probabilities.sum()), 1.0, atol=1e-5):
        print("MiniFASNet probabilities do not sum to 1.", file=sys.stderr)
        return 1

    section("Result")
    print("  All three models are present, verified, and runnable on CPU.")
    print("  No attendance logic was executed.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:  # keep the smoke test readable
        print(f"\nUnexpected failure: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
