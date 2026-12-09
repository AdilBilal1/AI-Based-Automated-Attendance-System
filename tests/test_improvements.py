"""Regression tests for the optimisation and hardening pass.

These tests pin behaviour that is easy to break silently:

- pre-normalised template matching must stay numerically equivalent to the
  public pairwise cosine implementation;
- recognition must be able to reuse detections supplied by the caller instead
  of running YuNet twice in the attendance pipeline;
- CSV export must neutralise spreadsheet formula prefixes.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.attendance.service import _csv_safe
from src.config import RecognitionSettings
from src.recognition.matching import (
    StudentTemplates,
    cosine_similarity,
    match_embedding,
)
from src.recognition.service import RecognitionService


def test_normalised_matching_matches_pairwise_cosine() -> None:
    rng = np.random.default_rng(2026)
    templates = tuple(
        rng.normal(size=128).astype(np.float32) for _ in range(5)
    )
    student = StudentTemplates(
        student_id=1,
        full_name="Regression Subject",
        roll_number="REG-001",
        embeddings=templates,
    )
    probe = rng.normal(size=128).astype(np.float32)

    matches = match_embedding(probe, (student,))
    expected = max(
        cosine_similarity(probe, template) for template in templates
    )
    assert matches[0].best_score == pytest.approx(expected, abs=1e-6)


def test_student_templates_reject_zero_norm_embedding() -> None:
    with pytest.raises(Exception):
        StudentTemplates(
            student_id=1,
            full_name="Zero",
            roll_number="ZERO",
            embeddings=(np.zeros(128, dtype=np.float32),),
        )


def test_recognition_reuses_supplied_detections(
    db, encoder, cipher, source_frame, monkeypatch
) -> None:
    service = RecognitionService(
        db, encoder, cipher, RecognitionSettings(template_cache_seconds=0.0)
    )
    original_detect = encoder.detect
    calls = {"count": 0}

    def counting_detect(frame):
        calls["count"] += 1
        return original_detect(frame)

    monkeypatch.setattr(encoder, "detect", counting_detect)
    faces = original_detect(source_frame)
    assert faces, "test image must contain a detectable face"

    service.recognize_frame(source_frame, detected_faces=faces)
    assert calls["count"] == 0

    service.recognize_frame(source_frame)
    assert calls["count"] == 1


def test_csv_safe_neutralises_formula_prefixes() -> None:
    assert _csv_safe("=1+1") == "'=1+1"
    assert _csv_safe("+cmd") == "'+cmd"
    assert _csv_safe("-2+2") == "'-2+2"
    assert _csv_safe("@SUM(A1)") == "'@SUM(A1)"
    assert _csv_safe("\tlead") == "'\tlead"
    assert _csv_safe("Normal Name") == "Normal Name"
    assert _csv_safe(42) == 42
    assert _csv_safe(None) == ""
