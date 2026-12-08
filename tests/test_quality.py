from __future__ import annotations

import cv2
import numpy as np


def test_no_face_is_rejected(service, registration) -> None:
    session = service.start_session(registration)
    blank = np.full((480, 640, 3), 128, dtype=np.uint8)
    result = service.add_sample(session, blank)
    assert not result.accepted
    assert "No face" in result.reason
    assert session.sample_count == 0


def test_multiple_faces_are_rejected(service, registration, source_frame) -> None:
    session = service.start_session(registration)
    two_people = np.hstack([source_frame, source_frame])
    result = service.add_sample(session, two_people)
    assert not result.accepted
    assert result.faces_detected == 2
    assert "one person" in result.reason.lower()
    assert session.sample_count == 0


def test_blurry_face_is_rejected(service, registration, source_frame) -> None:
    session = service.start_session(registration)
    blurry = cv2.GaussianBlur(source_frame, (7, 7), 0)
    result = service.add_sample(session, blurry)
    assert not result.accepted
    assert "blurry" in result.reason.lower()
    assert session.sample_count == 0


def test_small_face_is_rejected(service, registration, source_frame) -> None:
    session = service.start_session(registration)
    small = cv2.resize(source_frame, None, fx=0.8, fy=0.8, interpolation=cv2.INTER_AREA)
    result = service.add_sample(session, small)
    assert not result.accepted
    assert "too small" in result.reason.lower()
    assert session.sample_count == 0


def test_progress_and_multi_sample_capture(service, registration, source_frame) -> None:
    session = service.start_session(registration)
    for expected_count in range(1, 11):
        result = service.add_sample(session, source_frame)
        assert result.accepted, result.reason
        assert result.sample_count == expected_count
        assert result.required_samples == 10
        assert result.complete is (expected_count >= 10)
    assert session.sample_count == 10
