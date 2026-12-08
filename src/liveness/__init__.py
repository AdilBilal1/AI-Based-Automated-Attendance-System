"""Liveness checks for the attendance project.

Modules
-------
``passive``  MiniFASNetV2 anti-spoofing (upstream 2.7-scale crop).
``signals``  YuNet-landmark head-turn and eye-texture measurements.
``active``   randomized, time-limited active challenges.
``combined`` conservative combination of passive and active evidence.
``service``  frame orchestration used by the Streamlit page and tests.

No module in this package records attendance, marks a student present, or
saves frames/images.
"""
