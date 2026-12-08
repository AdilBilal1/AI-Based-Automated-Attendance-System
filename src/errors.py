"""Application-level exceptions with user-safe messages."""

from __future__ import annotations


class ApplicationError(RuntimeError):
    """Base class for expected application failures."""


class ValidationError(ApplicationError):
    """Submitted registration data is invalid."""


class ConsentRequiredError(ApplicationError):
    """Enrollment was attempted without explicit biometric consent."""


class DuplicateRollNumberError(ApplicationError):
    """A student with this university roll number already exists."""


class StudentNotFoundError(ApplicationError):
    """No matching student record exists."""


class EnrollmentIncompleteError(ApplicationError):
    """The enrollment does not have enough valid samples."""


class KeyManagementError(ApplicationError):
    """The embedding encryption key is missing, unsafe, or invalid."""


class EmbeddingCryptoError(ApplicationError):
    """An embedding could not be encrypted or decrypted safely."""


class CameraError(ApplicationError):
    """A webcam could not be opened or read."""


class FrameValidationError(ApplicationError):
    """A frame or detected face is not usable by the encoder."""


class RecognitionError(ApplicationError):
    """Base class for recognition failures."""


class RecognitionDataError(RecognitionError):
    """Enrolled templates could not be read or decrypted."""


class EmbeddingValidationError(RecognitionError):
    """A live or enrolled embedding is malformed or incompatible."""


class LivenessError(ApplicationError):
    """Base class for liveness failures."""


class LivenessModelError(LivenessError):
    """MiniFASNet preprocessing or output was invalid."""


class LivenessChallengeError(LivenessError):
    """An active liveness challenge could not be run or was invalid."""


class AttendanceError(ApplicationError):
    """Base class for attendance-management failures."""


class AttendanceValidationError(AttendanceError):
    """An administrator supplied invalid attendance, course or session input."""


class CourseNotFoundError(AttendanceError):
    """No course exists with the requested identifier."""


class DuplicateCourseCodeError(AttendanceError):
    """A course with this code already exists."""


class SessionNotFoundError(AttendanceError):
    """No class session exists with the requested identifier."""


class SessionStateError(AttendanceError):
    """The requested session state transition is not allowed."""


class AttendanceNotFoundError(AttendanceError):
    """No attendance record exists with the requested identifier."""


class AdminAuthorizationError(AttendanceError):
    """An administrator-only action was attempted without authorization."""

