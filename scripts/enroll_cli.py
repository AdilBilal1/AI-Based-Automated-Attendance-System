#!/usr/bin/env python3
"""Guided webcam enrollment from a terminal.

This is the most reliable local webcam path. It uses the same service and
models as the Streamlit page and never saves raw images.

Example:
    python scripts/enroll_cli.py \
        --name "Student Name" --roll "BSCS-2026-001" \
        --course "CS-301" --consent
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2  # noqa: E402

from src.config import EnrollmentSettings  # noqa: E402
from src.db.database import Database  # noqa: E402
from src.enrollment.camera import Webcam  # noqa: E402
from src.enrollment.face_encoder import FaceEncoder  # noqa: E402
from src.enrollment.quality import assess_face, prompt_for  # noqa: E402
from src.enrollment.service import (  # noqa: E402
    EnrollmentService,
    RegistrationInput,
    SampleResult,
)
from src.errors import ApplicationError, CameraError  # noqa: E402
from src.security.embedding_cipher import EmbeddingCipher  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Register a student from a webcam.")
    parser.add_argument("--name", required=True, help="Student full name")
    parser.add_argument("--roll", required=True, help="University roll number")
    parser.add_argument("--course", required=True, help="Course")
    parser.add_argument(
        "--date",
        default=date.today().isoformat(),
        help="Registration date YYYY-MM-DD (default: today)",
    )
    parser.add_argument(
        "--consent",
        action="store_true",
        help="Confirm the student explicitly consented to biometric enrollment",
    )
    parser.add_argument("--camera", type=int, default=0, help="Camera index (default 0)")
    parser.add_argument("--db", default=None, help="SQLite path override")
    parser.add_argument("--key-file", default=None, help="Encryption key path override")
    parser.add_argument(
        "--samples",
        type=int,
        default=10,
        help="Required valid samples; minimum 10 (default 10)",
    )
    return parser.parse_args()


def draw_overlay(
    frame,
    faces,
    settings: EnrollmentSettings,
    session,
    required: int,
    message: str,
):
    preview = frame.copy()
    for face in faces:
        x, y, w, h = face.box
        color = (0, 255, 0) if len(faces) == 1 else (0, 0, 255)
        if len(faces) == 1:
            report = assess_face(frame, face, settings)
            if not report.accepted:
                color = (0, 165, 255)
        cv2.rectangle(preview, (x, y), (x + w, y + h), color, 2)

    prompt = prompt_for(session.sample_count)
    cv2.putText(
        preview,
        f"{session.sample_count}/{required}  {prompt.title}",
        (20, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        preview,
        prompt.instruction,
        (20, 62),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        preview,
        message[:95],
        (20, preview.shape[0] - 46),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (60, 220, 255) if faces else (0, 0, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        preview,
        "SPACE capture | U undo | F save | Q cancel",
        (20, preview.shape[0] - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return preview


def main() -> int:
    args = parse_args()
    if not args.consent:
        print(
            "ERROR: explicit consent is required. Obtain consent and re-run "
            "with --consent.",
            file=sys.stderr,
        )
        return 2
    if args.samples < 10:
        print("ERROR: at least 10 valid samples are required.", file=sys.stderr)
        return 2

    settings = EnrollmentSettings(
        min_samples=args.samples,
        max_samples=max(20, args.samples),
    )
    database = Database(args.db)
    database.initialize()
    try:
        encoder = FaceEncoder.from_pretrained()
    except Exception as exc:
        print(f"ERROR loading models: {exc}", file=sys.stderr)
        return 1
    try:
        cipher = EmbeddingCipher.from_key_file(args.key_file)
    except Exception as exc:
        print(f"ERROR loading encryption key: {exc}", file=sys.stderr)
        return 1

    service = EnrollmentService(database, encoder, cipher, settings)
    try:
        registration = RegistrationInput(
            full_name=args.name,
            roll_number=args.roll,
            course=args.course,
            registration_date=args.date,
            consent_given=True,
        )
        session = service.start_session(registration)
    except ApplicationError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f"Database: {database.path}")
    print(f"Required samples: {args.samples}")
    print("No raw images are saved. Press SPACE to capture, Q to cancel.")
    print(
        "Lighting/angle prompts are guidance; anti-spoofing decisions are not "
        "part of Phase 2."
    )

    message = "Center one face in the frame."
    try:
        with Webcam(args.camera) as camera:
            while True:
                frame = camera.read()
                try:
                    faces = encoder.detect(frame)
                except ApplicationError as exc:
                    faces = []
                    message = f"Detection error: {exc}"

                if len(faces) == 1:
                    report = assess_face(frame, faces[0], settings)
                    message = report.reason_text
                elif len(faces) == 0:
                    message = "No face detected. Center one face in the frame."
                else:
                    message = f"{len(faces)} faces detected. Only one person allowed."

                preview = draw_overlay(
                    frame, faces, settings, session, args.samples, message
                )
                cv2.imshow("Face enrollment - Phase 2", preview)
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    service.cancel_session(session)
                    print("Canceled. Nothing was saved.")
                    return 1

                if key == ord("u"):
                    if session.embeddings:
                        session.embeddings.pop()
                        print(f"Removed last sample; {session.sample_count} remain.")
                    continue

                if key == ord("f"):
                    if session.sample_count < args.samples:
                        print(
                            f"Need {args.samples} samples; "
                            f"only {session.sample_count} captured."
                        )
                        continue
                    try:
                        saved = service.finalize(session)
                    except ApplicationError as exc:
                        print(f"ERROR: {exc}", file=sys.stderr)
                        continue
                    print(
                        f"Saved student #{saved.student_id}: {saved.full_name} "
                        f"({saved.roll_number}), {saved.embedding_count} "
                        "encrypted embeddings."
                    )
                    return 0

                if key == 32:  # SPACE
                    result: SampleResult = service.add_sample(session, frame)
                    if result.accepted:
                        print(
                            f"Accepted {result.sample_count}/{args.samples}: "
                            f"{prompt_for(result.sample_count - 1).title}"
                        )
                    else:
                        print(f"Rejected: {result.reason}")
    except CameraError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except cv2.error as exc:
        print(
            "ERROR: OpenCV could not create the preview window. "
            "Use the Streamlit page or run this from a graphical desktop.\n"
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
        print("\nInterrupted. Nothing was saved.", file=sys.stderr)
        raise SystemExit(130)
