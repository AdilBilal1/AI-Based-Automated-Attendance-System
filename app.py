"""Streamlit entry point for Phase 2 student registration and enrollment."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(
    page_title="Face Attendance · Registration",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

from src.ui.registration import render  # noqa: E402

render()
