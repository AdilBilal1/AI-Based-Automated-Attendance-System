"""Streamlit entry point for Phase 2 student registration and enrollment."""

from __future__ import annotations

import streamlit as st

st.set_page_config(
    page_title="Face Attendance · Registration",
    page_icon="🎓",
    layout="wide",
)

from src.ui.registration import render  # noqa: E402

render()
