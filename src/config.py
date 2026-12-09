"""Application paths plus enrollment, recognition and liveness settings.

Values can be overridden with environment variables for tests and deployments.
No secrets belong in this module.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DB_PATH = DEFAULT_DATA_DIR / "attendance.db"
DEFAULT_KEY_PATH = Path.home() / ".config" / "face-attendance" / "embedding.key"

DB_PATH_ENV = "FACE_ATTENDANCE_DB_PATH"
KEY_PATH_ENV = "FACE_ATTENDANCE_KEY_FILE"
ADMIN_PASSCODE_ENV = "FACE_ATTENDANCE_ADMIN_PASSCODE"
# There is intentionally no default passcode. Shipping a known fallback such as
# "admin123" turns every forgotten configuration into a hardcoded backdoor, so
# the admin gate stays locked until an operator sets the environment variable.
DEFAULT_ADMIN_PASSCODE: str | None = None

# Recognition threshold environment variables. The threshold can also be set
# in the Streamlit sidebar or with the CLI --threshold flag.
RECOGNITION_THRESHOLD_ENV = "FACE_ATTENDANCE_RECOGNITION_THRESHOLD"
RECOGNITION_AMBIGUITY_ENV = "FACE_ATTENDANCE_RECOGNITION_AMBIGUITY_MARGIN"

# 0.363 is the cosine-similarity example value printed by OpenCV's SFace demo.
# It is only a starting point: it has NOT been calibrated or validated on this
# project's cameras, students or lighting. Calibrate on consented validation
# data with scripts/evaluate_recognition.py before relying on it.
DEFAULT_RECOGNITION_THRESHOLD = 0.363
DEFAULT_AMBIGUITY_MARGIN = 0.05

# Liveness settings. All values are starting points, not validated accuracy
# claims. They are configurable because camera, distance and lighting change
# the passive score and the landmark-based challenge signals.
PASSIVE_LIVE_THRESHOLD_ENV = "FACE_ATTENDANCE_PASSIVE_LIVE_THRESHOLD"
CHALLENGE_COUNT_ENV = "FACE_ATTENDANCE_LIVENESS_CHALLENGE_COUNT"
CHALLENGE_TIMEOUT_ENV = "FACE_ATTENDANCE_LIVENESS_CHALLENGE_TIMEOUT"
HEAD_TURN_THRESHOLD_ENV = "FACE_ATTENDANCE_LIVENESS_HEAD_TURN_THRESHOLD"

DEFAULT_PASSIVE_LIVE_THRESHOLD = 0.5

DEFAULT_RETENTION_POLICY = (
    "Face embeddings are stored only for attendance during the student's "
    "enrollment period. Raw camera images are never stored. A student may "
    "request deletion at any time; deleting the student removes the consent "
    "record and all face embeddings."
)
DEFAULT_POLICY_VERSION = "2026-12-v1"


def resolve_db_path(path: str | os.PathLike[str] | None = None) -> Path:
    """Resolve the SQLite database path (explicit, env, then project default)."""
    if path is not None:
        return Path(path).expanduser().resolve()
    env_value = os.environ.get(DB_PATH_ENV)
    if env_value:
        return Path(env_value).expanduser().resolve()
    return DEFAULT_DB_PATH.resolve()


def resolve_key_path(path: str | os.PathLike[str] | None = None) -> Path:
    """Resolve the encryption-key path. The default is outside the repository."""
    if path is not None:
        return Path(path).expanduser().resolve()
    env_value = os.environ.get(KEY_PATH_ENV)
    if env_value:
        return Path(env_value).expanduser().resolve()
    return DEFAULT_KEY_PATH.expanduser().resolve()


def resolve_admin_passcode() -> str | None:
    """Return the configured administrator passcode, or ``None`` if unset.

    The passcode must come from ``FACE_ATTENDANCE_ADMIN_PASSCODE``; it is
    never logged or displayed. When it is missing, callers must treat the
    admin area as locked rather than falling back to a shared default.
    """
    env_value = os.environ.get(ADMIN_PASSCODE_ENV)
    if env_value is not None and env_value.strip():
        return env_value.strip()
    return DEFAULT_ADMIN_PASSCODE


@dataclass(frozen=True)
class EnrollmentSettings:
    """Quality gates and enrollment policy.

    Thresholds are deliberately conservative starting values, not claims of
    validated accuracy. They can be tuned on the target laptop and camera.
    """

    min_samples: int = 10
    max_samples: int = 20
    min_face_width: int = 120
    min_face_height: int = 120
    min_detection_score: float = 0.9
    min_blur_variance: float = 60.0
    min_brightness: float = 50.0
    max_brightness: float = 210.0
    embedding_dimension: int = 128
    model_name: str = "SFace"
    model_version: str = "2021dec"
    retention_policy: str = DEFAULT_RETENTION_POLICY
    policy_version: str = DEFAULT_POLICY_VERSION

    def __post_init__(self) -> None:
        if self.min_samples < 10:
            raise ValueError("At least 10 enrollment samples are required")
        if self.max_samples < self.min_samples:
            raise ValueError("max_samples must be >= min_samples")
        if self.embedding_dimension != 128:
            raise ValueError("SFace embeddings must be 128-dimensional")
        if self.min_face_width <= 0 or self.min_face_height <= 0:
            raise ValueError("Minimum face size must be positive")
        if not 0.0 <= self.min_detection_score <= 1.0:
            raise ValueError("min_detection_score must be in [0, 1]")
        if self.min_blur_variance < 0:
            raise ValueError("min_blur_variance must be non-negative")
        if not 0 <= self.min_brightness < self.max_brightness <= 255:
            raise ValueError("Brightness bounds must satisfy 0 <= min < max <= 255")
        if not self.retention_policy.strip():
            raise ValueError("Retention policy text is required")


@dataclass(frozen=True)
class RecognitionSettings:
    """Matching policy for real-time recognition.

    ``threshold`` is a cosine-similarity acceptance cutoff. The default is a
    documented example value from OpenCV's SFace demo, not a calibrated
    accuracy result for this project. Calibrate it on consented validation
    data (see docs/RECOGNITION.md) and override it with
    ``FACE_ATTENDANCE_RECOGNITION_THRESHOLD``, the Streamlit sidebar, or the
    CLI flag.

    ``ambiguity_margin`` is the minimum required gap between the best and
    second-best student. A face whose two best students are within this margin
    is reported as ambiguous and is NOT assigned to either student.
    """

    threshold: float = DEFAULT_RECOGNITION_THRESHOLD
    ambiguity_margin: float = DEFAULT_AMBIGUITY_MARGIN
    embedding_dimension: int = 128
    model_name: str = "SFace"
    model_version: str = "2021dec"
    template_cache_seconds: float = 15.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")
        if not 0.0 <= self.ambiguity_margin <= 1.0:
            raise ValueError("ambiguity_margin must be in [0, 1]")
        if self.embedding_dimension != 128:
            raise ValueError("SFace embeddings must be 128-dimensional")
        if self.template_cache_seconds < 0:
            raise ValueError("template_cache_seconds must be non-negative")

    @classmethod
    def from_env(cls, **overrides: object) -> "RecognitionSettings":
        """Build settings from environment variables plus explicit overrides."""
        values: dict[str, object] = {}
        raw_threshold = os.environ.get(RECOGNITION_THRESHOLD_ENV)
        if raw_threshold is not None:
            try:
                values["threshold"] = float(raw_threshold)
            except ValueError as exc:
                raise ValueError(
                    f"{RECOGNITION_THRESHOLD_ENV} must be a number, "
                    f"got {raw_threshold!r}"
                ) from exc
        raw_margin = os.environ.get(RECOGNITION_AMBIGUITY_ENV)
        if raw_margin is not None:
            try:
                values["ambiguity_margin"] = float(raw_margin)
            except ValueError as exc:
                raise ValueError(
                    f"{RECOGNITION_AMBIGUITY_ENV} must be a number, "
                    f"got {raw_margin!r}"
                ) from exc
        values.update(overrides)
        return cls(**values)  # type: ignore[arg-type]


@dataclass(frozen=True)
class LivenessSettings:
    """Passive and active liveness policy.

    ``passive_live_threshold`` is applied to MiniFASNetV2's class-1 live
    probability. ``head_turn_threshold`` is a normalized nose-offset proxy.
    ``blink_drop_ratio`` and ``blink_recover_ratio`` are relative to a short
    baseline of eye-region texture.

    None of these values has been validated as a reliable spoof detector for
    this project's cameras. They must be calibrated with real presentation
    attacks under the procedure in docs/LIVENESS.md.
    """

    passive_live_threshold: float = DEFAULT_PASSIVE_LIVE_THRESHOLD
    challenge_count: int = 2
    challenge_timeout_seconds: float = 10.0
    total_timeout_seconds: float = 30.0
    head_turn_threshold: float = 0.18
    head_turn_hold_frames: int = 3
    blink_baseline_frames: int = 8
    blink_drop_ratio: float = 0.55
    blink_recover_ratio: float = 0.80
    min_face_width: int = 64

    def __post_init__(self) -> None:
        if not 0.0 <= self.passive_live_threshold <= 1.0:
            raise ValueError("passive_live_threshold must be in [0, 1]")
        if not 1 <= self.challenge_count <= 3:
            raise ValueError("challenge_count must be between 1 and 3")
        if self.challenge_timeout_seconds <= 0:
            raise ValueError("challenge_timeout_seconds must be positive")
        if self.total_timeout_seconds < self.challenge_timeout_seconds:
            raise ValueError(
                "total_timeout_seconds must be >= challenge_timeout_seconds"
            )
        if not 0.0 < self.head_turn_threshold <= 1.0:
            raise ValueError("head_turn_threshold must be in (0, 1]")
        if self.head_turn_hold_frames < 1:
            raise ValueError("head_turn_hold_frames must be >= 1")
        if self.blink_baseline_frames < 2:
            raise ValueError("blink_baseline_frames must be >= 2")
        if not 0.0 < self.blink_drop_ratio < self.blink_recover_ratio <= 1.0:
            raise ValueError(
                "blink ratios must satisfy 0 < drop < recover <= 1"
            )
        if self.min_face_width <= 0:
            raise ValueError("min_face_width must be positive")

    @classmethod
    def from_env(cls, **overrides: object) -> "LivenessSettings":
        values: dict[str, object] = {}
        parsers = (
            ("passive_live_threshold", PASSIVE_LIVE_THRESHOLD_ENV, float),
            ("challenge_count", CHALLENGE_COUNT_ENV, int),
            ("challenge_timeout_seconds", CHALLENGE_TIMEOUT_ENV, float),
            ("head_turn_threshold", HEAD_TURN_THRESHOLD_ENV, float),
        )
        for field_name, env_name, parser in parsers:
            raw = os.environ.get(env_name)
            if raw is None:
                continue
            try:
                values[field_name] = parser(raw)
            except ValueError as exc:
                raise ValueError(
                    f"{env_name} must be a valid {parser.__name__}, got {raw!r}"
                ) from exc
        values.update(overrides)
        return cls(**values)  # type: ignore[arg-type]

