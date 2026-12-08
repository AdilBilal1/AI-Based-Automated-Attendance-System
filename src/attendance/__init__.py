"""Phase 5 attendance management package."""

from src.attendance.service import (
    AdminActor,
    AttendanceMarkOutcome,
    AttendanceMarkStatus,
    AttendanceService,
    verify_admin_passcode,
)

__all__ = [
    "AdminActor",
    "AttendanceMarkOutcome",
    "AttendanceMarkStatus",
    "AttendanceService",
    "verify_admin_passcode",
]
