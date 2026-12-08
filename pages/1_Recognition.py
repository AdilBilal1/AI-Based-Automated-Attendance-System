"""Streamlit multipage entry: real-time recognition."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st  # noqa: E402

st.set_page_config(
    page_title="Face Attendance · Recognition",
    page_icon="🎥",
    layout="wide",
)

from src.ui.recognition import render  # noqa: E402

render()
