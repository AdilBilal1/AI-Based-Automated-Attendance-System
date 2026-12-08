#!/usr/bin/env python3
"""Download and verify the three official pretrained models.

Usage:
    python scripts/download_models.py
    python scripts/download_models.py --verify-only
    python scripts/download_models.py --force

Existing files with a matching SHA-256 are never downloaded again. A failed
download never falls back to a different model; it reports the exact URL and
error and exits non-zero.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.model_loader import (  # noqa: E402
    MODEL_SPECS,
    ModelFileError,
    ModelSpec,
    resolve_models_dir,
    sha256_file,
    verify_models,
)

USER_AGENT = "face-attendance-model-downloader/1.0"
TIMEOUT_SECONDS = 120
CHUNK_SIZE = 1024 * 1024


class DownloadError(RuntimeError):
    pass


def _human_size(num_bytes: int) -> str:
    return f"{num_bytes / (1024 * 1024):.2f} MiB"


def download_file(spec: ModelSpec, destination: Path) -> None:
    """Download one official file atomically and verify size + SHA-256."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {spec.display_name}")
    print(f"  from {spec.url}")

    request = urllib.request.Request(spec.url, headers={"User-Agent": USER_AGENT})
    temp_name: str | None = None
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            expected_header = response.headers.get("Content-Length")
            if expected_header is not None:
                expected = int(expected_header)
                if expected != spec.size_bytes:
                    raise DownloadError(
                        "Server reported {actual} bytes but the pinned size is "
                        "{expected}. Refusing to save a different file.\n"
                        "  URL: {url}".format(
                            actual=expected,
                            expected=spec.size_bytes,
                            url=spec.url,
                        )
                    )

            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=str(destination.parent),
                prefix=f".{destination.name}.",
                suffix=".part",
                delete=False,
            ) as handle:
                temp_name = handle.name
                downloaded = 0
                while True:
                    chunk = response.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    handle.write(chunk)
                    downloaded += len(chunk)
            print(f"  saved {_human_size(downloaded)}")

        actual_size = os.path.getsize(temp_name)
        if actual_size != spec.size_bytes:
            raise DownloadError(
                f"Incomplete download: got {actual_size} bytes, expected "
                f"{spec.size_bytes}. The server or connection may have failed."
            )

        actual_sha = sha256_file(temp_name)
        if actual_sha != spec.sha256:
            raise DownloadError(
                "SHA-256 check failed; the downloaded file is not the pinned "
                "official file.\n"
                f"  expected: {spec.sha256}\n"
                f"  actual:   {actual_sha}\n"
                "Refusing to install it. Check the source URL; do not use an "
                "unrelated replacement model."
            )

        os.replace(temp_name, destination)
        temp_name = None
        print(f"  verified sha256: {spec.sha256}")
    except urllib.error.HTTPError as exc:
        raise DownloadError(
            f"HTTP {exc.code} ({exc.reason}) for {spec.url}.\n"
            "The upstream file may have moved. Inspect the official source "
            "page; do not substitute a different model."
        ) from exc
    except urllib.error.URLError as exc:
        raise DownloadError(
            f"Network error for {spec.url}: {exc.reason}.\n"
            "Check the connection/proxy and retry."
        ) from exc
    except TimeoutError as exc:
        raise DownloadError(
            f"Timed out after {TIMEOUT_SECONDS}s downloading {spec.url}."
        ) from exc
    except OSError as exc:
        raise DownloadError(
            f"Could not write {destination} or read {spec.url}: {exc}.\n"
            "Check disk space and directory permissions."
        ) from exc
    finally:
        if temp_name and os.path.exists(temp_name):
            os.unlink(temp_name)


def write_checksum_file(models_dir: Path) -> Path:
    """Write a sha256sum-compatible checksum file for manual verification."""
    lines = []
    for spec in MODEL_SPECS:
        path = models_dir / spec.filename
        if path.is_file():
            lines.append(f"{sha256_file(path)}  models/{spec.filename}")
    checksum_path = models_dir / "checksums.sha256"
    checksum_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return checksum_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download and verify YuNet, SFace and MiniFASNetV2 weights."
    )
    parser.add_argument(
        "--models-dir",
        default=None,
        help=(
            "Destination directory (default: project models/, or "
            "FACE_ATTENDANCE_MODELS_DIR)."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even when a valid file already exists.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Check existing files and do not download anything.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    models_dir = resolve_models_dir(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    print(f"Models directory: {models_dir}")

    failures: list[str] = []
    for spec in MODEL_SPECS:
        destination = models_dir / spec.filename
        if destination.is_file():
            actual_size = destination.stat().st_size
            actual_sha = sha256_file(destination)
            valid = (
                actual_size == spec.size_bytes and actual_sha == spec.sha256
            )
            if valid and not args.force:
                print(f"Already present: {spec.filename} (verified, skipping)")
                continue
            if valid and args.force:
                print(f"Valid file present; re-downloading due to --force: {spec.filename}")
            elif args.verify_only:
                failures.append(
                    f"{destination} exists but is invalid "
                    f"(size={actual_size}, sha256={actual_sha})."
                )
                continue
            else:
                print(
                    f"Existing file is invalid; replacing it: {destination}"
                )

        if args.verify_only:
            failures.append(f"Missing: {destination}")
            continue

        try:
            download_file(spec, destination)
        except DownloadError as exc:
            failures.append(str(exc))
            print(f"  ERROR: {exc}", file=sys.stderr)

    print("\nVerification:")
    statuses = verify_models(models_dir, raise_on_error=False)
    for spec in MODEL_SPECS:
        print(f"  {statuses[spec.key].describe()}")

    bad = [status for status in statuses.values() if not status.ok]
    if failures or bad:
        print("\nModel setup is incomplete.", file=sys.stderr)
        for failure in failures:
            print(f"  - {failure}", file=sys.stderr)
        print(
            "No alternative model was downloaded. Fix the reported issue and "
            "re-run this script.",
            file=sys.stderr,
        )
        return 1

    checksum_path = write_checksum_file(models_dir)
    print(f"Checksums written to {checksum_path}")
    print("\nAll models are present and verified.")
    print("Licenses/sources:")
    for spec in MODEL_SPECS:
        print(f"  {spec.display_name}: {spec.license_name}")
        print(f"    source:  {spec.source_page}")
        print(f"    license: {spec.license_url}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted; partial files were removed.", file=sys.stderr)
        raise SystemExit(130)
    except ModelFileError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
