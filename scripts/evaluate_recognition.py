#!/usr/bin/env python3
"""Evaluate recognition on consented validation images.

This script measures FAR, FRR, precision, recall, F1 and latency on *your*
validation data. It does not insert anything into the application database, it
does not save images, and it does not turn results into an accuracy claim.

Expected directory layout::

    validation_data/
      gallery/
        alice/   img1.jpg img2.jpg ...
        bob/     img1.jpg ...
      probes/
        alice/   probe1.jpg ...
        bob/     probe1.jpg ...
      impostors/          # optional, people not in gallery
        stranger/ probe1.jpg ...

Run:
    python scripts/evaluate_recognition.py --data-dir /path/to/validation_data

The script prints a threshold sweep and the metrics at the chosen threshold.
Use only images collected with explicit consent and permitted by your ethics
approval.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src.config import RecognitionSettings  # noqa: E402
from src.enrollment.face_encoder import FaceEncoder  # noqa: E402
from src.recognition.evaluation import (  # noqa: E402
    ProbeScore,
    best_by_f1,
    closest_to_eer,
    evaluate_probes,
    latency_stats,
    threshold_sweep,
)
from src.recognition.matching import (  # noqa: E402
    StudentTemplates,
    match_embedding,
)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate face recognition on consented validation images."
    )
    parser.add_argument(
        "--data-dir",
        required=True,
        type=Path,
        help="Directory containing gallery/, probes/ and optional impostors/.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Operating threshold (default: env or 0.363, uncalibrated).",
    )
    parser.add_argument(
        "--ambiguity-margin",
        type=float,
        default=None,
        help="Ambiguity margin (default: env or 0.05).",
    )
    parser.add_argument(
        "--step",
        type=float,
        default=0.01,
        help="Threshold sweep step (default 0.01).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON report path (contains scores/counts, not images).",
    )
    return parser.parse_args()


def _images_by_identity(root: Path) -> dict[str, list[Path]]:
    if not root.is_dir():
        raise FileNotFoundError(f"Directory not found: {root}")
    result: dict[str, list[Path]] = {}
    for identity_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        images = sorted(
            path
            for path in identity_dir.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if images:
            result[identity_dir.name] = images
    return result


def _embed_path(
    encoder: FaceEncoder, path: Path, *, dimension: int
) -> np.ndarray:
    frame = cv2.imread(str(path))
    if frame is None:
        raise ValueError(f"Could not read image: {path}")
    faces = encoder.detect(frame)
    if len(faces) != 1:
        raise ValueError(
            f"{path} contains {len(faces)} detected faces; evaluation images "
            "must contain exactly one face."
        )
    embedding = encoder.embed(frame, faces[0])
    if embedding.size != dimension:
        raise ValueError(
            f"{path} produced {embedding.size} values; expected {dimension}."
        )
    return embedding.reshape(-1).astype(np.float32, copy=True)


def _probe_scores(
    true_id: int | None,
    probe: np.ndarray,
    students: tuple[StudentTemplates, ...],
    *,
    dimension: int,
) -> ProbeScore:
    matches = match_embedding(probe, students, dimension=dimension)
    if not matches:
        raise ValueError("Gallery is empty; cannot score probes.")
    second = matches[1] if len(matches) > 1 else None
    return ProbeScore(
        true_student_id=true_id,
        top_student_id=matches[0].student_id,
        top_score=matches[0].best_score,
        second_student_id=second.student_id if second else None,
        second_score=second.best_score if second else None,
    )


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
    if not 0.0 < args.step <= 1.0:
        print("ERROR: --step must be in (0, 1].", file=sys.stderr)
        return 2

    data_dir: Path = args.data_dir
    try:
        gallery = _images_by_identity(data_dir / "gallery")
        probes = _images_by_identity(data_dir / "probes")
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    # Impostor images are optional; without them FAR cannot be estimated.
    impostors: dict[str, list[Path]] = {}
    impostor_root = data_dir / "impostors"
    if impostor_root.is_dir():
        try:
            impostors = _images_by_identity(impostor_root)
        except FileNotFoundError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 2

    if not gallery:
        print(
            "ERROR: gallery/ must contain at least one identity subfolder with "
            "images.",
            file=sys.stderr,
        )
        return 2
    if not probes:
        print(
            "ERROR: probes/ must contain genuine probe images grouped by the "
            "same identity names as gallery/. Leave-one-out over gallery/ is "
            "intentionally not used because it would score each image against "
            "itself.",
            file=sys.stderr,
        )
        return 2

    identity_names = sorted(gallery)
    identity_ids = {name: index + 1 for index, name in enumerate(identity_names)}

    try:
        encoder = FaceEncoder.from_pretrained()
    except Exception as exc:
        print(f"ERROR loading models: {exc}", file=sys.stderr)
        return 1

    print(
        "Embedding gallery images with YuNet + SFace (CPU). "
        "This can take a while on a laptop."
    )
    gallery_vectors: dict[int, list[np.ndarray]] = {
        identity_ids[name]: [] for name in identity_names
    }
    try:
        for name in identity_names:
            for path in gallery[name]:
                gallery_vectors[identity_ids[name]].append(
                    _embed_path(encoder, path, dimension=settings.embedding_dimension)
                )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    students = tuple(
        StudentTemplates(
            student_id=identity_ids[name],
            full_name=name,
            roll_number=name,
            embeddings=tuple(gallery_vectors[identity_ids[name]]),
        )
        for name in identity_names
    )

    scores: list[ProbeScore] = []
    embedding_latencies: list[float] = []
    matching_latencies: list[float] = []

    try:
        for name in sorted(probes):
            if name not in identity_ids:
                print(
                    f"ERROR: probes/{name} has no matching gallery/{name} "
                    "identity folder.",
                    file=sys.stderr,
                )
                return 2
            for path in probes[name]:
                started = time.perf_counter()
                probe = _embed_path(
                    encoder, path, dimension=settings.embedding_dimension
                )
                embedding_latencies.append((time.perf_counter() - started) * 1000.0)

                started = time.perf_counter()
                scores.append(
                    _probe_scores(
                        identity_ids[name],
                        probe,
                        students,
                        dimension=settings.embedding_dimension,
                    )
                )
                matching_latencies.append((time.perf_counter() - started) * 1000.0)

        for name in sorted(impostors):
            for path in impostors[name]:
                started = time.perf_counter()
                probe = _embed_path(
                    encoder, path, dimension=settings.embedding_dimension
                )
                embedding_latencies.append((time.perf_counter() - started) * 1000.0)

                started = time.perf_counter()
                scores.append(
                    _probe_scores(
                        None,
                        probe,
                        students,
                        dimension=settings.embedding_dimension,
                    )
                )
                matching_latencies.append((time.perf_counter() - started) * 1000.0)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if not scores:
        print("ERROR: no probes were loaded.", file=sys.stderr)
        return 2

    genuine_count = sum(1 for score in scores if score.is_genuine)
    impostor_count = len(scores) - genuine_count
    print(
        f"Loaded {len(identity_names)} gallery identities, "
        f"{sum(len(paths) for paths in gallery.values())} gallery images, "
        f"{genuine_count} genuine probes and {impostor_count} impostor probes."
    )
    if impostor_count == 0:
        print(
            "WARNING: no impostor probes were supplied, so FAR cannot be "
            "estimated. Add impostors/<person>/ images for a meaningful FAR."
        )

    operating = evaluate_probes(
        scores,
        threshold=settings.threshold,
        ambiguity_margin=settings.ambiguity_margin,
    )
    steps = int(round(1.0 / args.step))
    thresholds = [round(index * args.step, 6) for index in range(steps + 1)]
    sweep = threshold_sweep(
        scores,
        thresholds=thresholds,
        ambiguity_margin=settings.ambiguity_margin,
    )
    best_f1 = best_by_f1(sweep)
    eer = closest_to_eer(sweep)

    embed_latency = latency_stats(embedding_latencies)
    match_latency = latency_stats(matching_latencies)

    print("\nOperating point")
    print(f"  threshold            : {operating.threshold:.3f}")
    print(f"  ambiguity margin     : {operating.ambiguity_margin:.3f}")
    print(
        f"  genuine / impostor   : {operating.genuine_count} / "
        f"{operating.impostor_count}"
    )
    print(f"  FAR                  : {operating.far_text()}")
    print(f"  FRR                  : {operating.frr_text()}")
    print(f"  precision            : {operating.precision_text()}")
    print(f"  recall               : {operating.recall_text()}")
    print(f"  F1                   : {operating.f1_text()}")
    print(
        f"  TP / FP / TN / FN    : {operating.true_positives} / "
        f"{operating.false_positives} / {operating.true_negatives} / "
        f"{operating.false_negatives}"
    )
    print(
        f"  accepted impostors   : {operating.accepted_impostors}; "
        f"misidentified genuine: {operating.misidentified}"
    )

    print("\nThreshold sweep (every", f"{args.step:.3f}):")
    print("  threshold     FAR      FRR      precision  recall    F1")
    for item in sweep:
        print(
            f"  {item.threshold:9.3f}  {item.far_text():7s}  "
            f"{item.frr_text():7s}  {item.precision_text():9s}  "
            f"{item.recall_text():7s}  {item.f1_text()}"
        )

    if best_f1 is not None:
        print(
            f"\nBest F1 on this sweep: {best_f1.f1_text()} at threshold "
            f"{best_f1.threshold:.3f} (FAR {best_f1.far_text()}, "
            f"FRR {best_f1.frr_text()})."
        )
    if eer is not None:
        print(
            f"Closest to EER on this sweep: threshold {eer.threshold:.3f} "
            f"(FAR {eer.far_text()}, FRR {eer.frr_text()})."
        )

    if embed_latency is not None:
        print(
            f"\nEmbedding latency: mean {embed_latency.mean_ms:.1f} ms, "
            f"median {embed_latency.median_ms:.1f} ms, "
            f"p95 {embed_latency.p95_ms:.1f} ms over "
            f"{embed_latency.samples} probes."
        )
    if match_latency is not None:
        print(
            f"Matching latency: mean {match_latency.mean_ms:.2f} ms, "
            f"median {match_latency.median_ms:.2f} ms, "
            f"p95 {match_latency.p95_ms:.2f} ms."
        )

    print(
        "\nThese numbers describe only the supplied validation set. They are "
        "not a general accuracy claim for other people, cameras or lighting."
    )

    if args.output is not None:
        report = {
            "data_dir": str(data_dir),
            "gallery_identities": len(identity_names),
            "gallery_images": sum(len(paths) for paths in gallery.values()),
            "genuine_probes": genuine_count,
            "impostor_probes": impostor_count,
            "operating_point": asdict(operating),
            "sweep": [asdict(item) for item in sweep],
            "best_f1": asdict(best_f1) if best_f1 else None,
            "closest_eer": asdict(eer) if eer else None,
            "embedding_latency": asdict(embed_latency) if embed_latency else None,
            "matching_latency": asdict(match_latency) if match_latency else None,
            "note": (
                "Metrics describe only the supplied validation set; they are "
                "not a general accuracy claim. No images were written."
            ),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote JSON report to {args.output}")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        raise SystemExit(130)
