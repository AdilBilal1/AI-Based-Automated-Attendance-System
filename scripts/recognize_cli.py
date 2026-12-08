#!/usr/bin/env python3
"""Live face recognition from a local webcam.

This uses the same recognition service as the Streamlit page. It draws names,
roll numbers, Unknown/Ambiguous labels and scores. It never saves frames and
does not record attendance or make anti-spoofing decisions.

Example:
    python scripts/recognize_cli.py --threshold 0.363
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2  # noqa: E402

from src.config import RecognitionSettings  # noqa: E402
from src.db.database import Database  # noqa: E402
from src.enrollment.camera import Webcam  # noqa: E402
from src.enrollment.face_encoder import FaceEncoder  # noqa: E402
from src.errors import ApplicationError, CameraError, KeyManagementError  # noqa: E402
from src.recognition.service import RecognitionService  # noqa: E402
from src.recognition.visualize import draw_frame_result  # noqa: E402
from src.security.embedding_cipher import EmbeddingCipher  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Recognize enrolled students from a webcam (no attendance)."
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help=(
            "Cosine similarity threshold. Defaults to "
            "FACE_ATTENDANCE_RECOGNITION_THRESHOLD or 0.363 (uncalibrated)."
        ),
    )
    parser.add_argument(
        "--ambiguity-margin",
        type=float,
        default=None,
        help="Required gap between the best two students (default 0.05).",
    )
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default 0)")
    parser.add_argument("--db", default=None, help="SQLite path override")
    parser.add_argument("--key-file", default=None, help="Encryption key path override")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    overrides: dict[str, object] = {}
    if args.threshold is not None:
        overrides["threshold"] = args.threshold
    if args.ambiguity_margin is not None:
        overrides["ambiguity_margin"] = args.ambiguity_margin
    try:
        settings = RecognitionSettings.from_env(**overrides)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    database = Database(args.db)
    database.initialize()
    try:
        encoder = FaceEncoder.from_pretrained()
    except Exception as exc:
        print(f"ERROR loading models: {exc}", file=sys.stderr)
        return 1
    try:
        cipher = EmbeddingCipher.from_key_file(args.key_file, create=False)
    except KeyManagementError:
        # Allowed only while there are no enrolled templates. If templates
        # exist, load_templates() below raises a clear key error.
        cipher = None

    service = RecognitionService(database, encoder, cipher, settings)
    try:
        templates = service.load_templates(force=True)
    except ApplicationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if templates.is_empty:
        print(
            "No enrolled students were found. Register at least one student "
            "first with scripts/enroll_cli.py or the Streamlit Registration "
            "page.",
            file=sys.stderr,
        )
        return 1

    print(f"Database: {database.path}")
    print(
        f"Enrolled: {templates.student_count} students, "
        f"{templates.template_count} templates"
    )
    print(
        f"Threshold: {settings.threshold:.3f}  "
        f"Ambiguity margin: {settings.ambiguity_margin:.3f}"
    )
    print(
        "The threshold is a starting point, not a validated accuracy result. "
        "Calibrate with scripts/evaluate_recognition.py."
    )
    print("Q quit | R reload enrolled faces. No frames are saved.")

    try:
        with Webcam(args.camera) as camera:
            while True:
                frame = camera.read()
                try:
                    result = service.recognize_frame(frame)
                except ApplicationError as exc:
                    print(f"Recognition error: {exc}", file=sys.stderr)
                    continue

                cv2.imshow(
                    "Face recognition - Phase 3",
                    draw_frame_result(frame, result),
                )
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    return 0
                if key == ord("r"):
                    try:
                        templates = service.reload_templates()
                    except ApplicationError as exc:
                        print(f"ERROR reloading templates: {exc}", file=sys.stderr)
                    else:
                        print(
                            f"Reloaded {templates.student_count} students, "
                            f"{templates.template_count} templates."
                        )
    except CameraError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except cv2.error as exc:
        print(
            "ERROR: OpenCV could not create the preview window. "
            "Run this from a graphical desktop or use the Streamlit page.\n"
            f"{exc}",
            file=sys.stderr,
        )
        return 1
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        raise SystemExit(130)
