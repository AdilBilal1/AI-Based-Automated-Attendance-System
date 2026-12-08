"""Streamlit multipage entry: Phase 5 attendance administration."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402

st.set_page_config(
    page_title="Face Attendance · Admin",
    page_icon="📋",
    layout="wide",
)

from src.ui.attendance_admin import render  # noqa: E402

render()
