"""Face-embedding encryption key management.

The key is stored in a file outside the SQLite database (by default under
``~/.config/face-attendance/``) with owner-only permissions. The key is never
written to the database, logs, or the repository.
"""

from __future__ import annotations

import os
import stat
from pathlib import Path

from cryptography.fernet import Fernet

from src.config import PROJECT_ROOT, resolve_key_path
from src.errors import KeyManagementError


def _secure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path.parent, 0o700)
    except OSError as exc:
        raise KeyManagementError(
            f"Could not secure the key directory {path.parent}: {exc}"
        ) from exc


def _read_key_bytes(path: Path) -> bytes:
    try:
        key = path.read_bytes().strip()
    except OSError as exc:
        raise KeyManagementError(f"Could not read encryption key {path}: {exc}") from exc
    try:
        Fernet(key)  # validate format without storing the key anywhere
    except (ValueError, TypeError) as exc:
        raise KeyManagementError(
            f"Encryption key file is invalid: {path}. "
            "Restore the correct key or delete it only if all existing "
            "embeddings can be re-enrolled."
        ) from exc
    return key


def _enforce_owner_only(path: Path) -> None:
    try:
        mode = stat.S_IMODE(path.stat().st_mode)
        if mode & (stat.S_IRWXG | stat.S_IRWXO):
            os.chmod(path, 0o600)
    except OSError as exc:
        raise KeyManagementError(
            f"Could not enforce permissions on encryption key {path}: {exc}"
        ) from exc


def load_key(path: str | os.PathLike[str] | None = None) -> bytes:
    """Load an existing key; raise if it does not exist or is invalid."""
    key_path = resolve_key_path(path)
    if not key_path.exists():
        raise KeyManagementError(
            f"Encryption key not found at {key_path}. "
            "Run the registration app once to create it."
        )
    _enforce_owner_only(key_path)
    return _read_key_bytes(key_path)


def create_key(
    path: str | os.PathLike[str] | None = None,
    *,
    overwrite: bool = False,
) -> Path:
    """Create a new Fernet key with mode 0600. Refuses to overwrite by default."""
    key_path = resolve_key_path(path)
    _secure_parent(key_path)

    if key_path.exists() and not overwrite:
        raise KeyManagementError(
            f"Encryption key already exists at {key_path}. "
            "Refusing to overwrite it; existing embeddings would become unreadable."
        )

    key = Fernet.generate_key()
    if overwrite:
        temp_path = key_path.with_name(f".{key_path.name}.{os.getpid()}.tmp")
        try:
            fd = os.open(
                temp_path,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                0o600,
            )
            with os.fdopen(fd, "wb") as handle:
                handle.write(key)
            os.replace(temp_path, key_path)
        finally:
            if temp_path.exists():
                temp_path.unlink()
    else:
        try:
            fd = os.open(
                key_path,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                0o600,
            )
        except FileExistsError as exc:
            raise KeyManagementError(
                f"Encryption key already exists at {key_path}."
            ) from exc
        with os.fdopen(fd, "wb") as handle:
            handle.write(key)

    _enforce_owner_only(key_path)
    return key_path


def load_or_create_key(path: str | os.PathLike[str] | None = None) -> bytes:
    """Load the key, creating it on first use.

    The default path is outside the project. Tests and deployments can pass an
    explicit path or set ``FACE_ATTENDANCE_KEY_FILE``.
    """
    key_path = resolve_key_path(path)
    if key_path.exists():
        _enforce_owner_only(key_path)
        return _read_key_bytes(key_path)
    create_key(key_path)
    return _read_key_bytes(key_path)


def key_location_warning(path: str | os.PathLike[str] | None = None) -> str | None:
    """Warn (do not fail) when the key was placed inside the project folder."""
    key_path = resolve_key_path(path)
    try:
        key_path.relative_to(PROJECT_ROOT)
    except ValueError:
        return None
    return (
        f"Warning: the encryption key is inside the project folder ({key_path}). "
        "Keep it outside Git and add it to .gitignore."
    )
