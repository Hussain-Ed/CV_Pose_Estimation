#!/usr/bin/env python
# coding: utf-8

"""
Configuration module for Pull-Up activity classification pipeline.
Computer Vision Assignment — Hussain | DUET
"""

# ─────────────────────────────────────────────
# VIDEO & OUTPUT PATHS
# ─────────────────────────────────────────────

VIDEO_SOURCE   = "pullup.mp4"          # <-- place your downloaded video here
OUTPUT_VIDEO   = "output_skeleton.mp4"
OUTPUT_ANGLES  = "joint_angles_plot.png"
OUTPUT_ACTIVITY = "activity_classification.png"

# ─────────────────────────────────────────────
# MediaPipe CONFIDENCE THRESHOLDS
# ─────────────────────────────────────────────

MIN_DETECTION_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE  = 0.5

# ─────────────────────────────────────────────
# TEMPORAL SMOOTHING
# ─────────────────────────────────────────────

SMOOTHING_WINDOW = 5   # frames to average; increase for more smoothing

# ─────────────────────────────────────────────
# ACTIVITY CLASSIFICATION THRESHOLDS
# ─────────────────────────────────────────────

# Elbow angle (degrees) thresholds derived from pull-up biomechanics:
#   - Top position (chin above bar) → elbow heavily flexed → small angle
#   - Bottom position (arms extended) → elbow nearly straight → large angle

THRESHOLD_UP   = 70    # elbow angle <= this  → "Pull-Up Up"
THRESHOLD_DOWN = 145   # elbow angle >= this  → "Pull-Up Down"

# ─────────────────────────────────────────────
# GROUND TRUTH SEGMENTS
# ─────────────────────────────────────────────
# Format: (start_frame, end_frame, label)
#
# HOW TO SET THESE:
#   1. Run main.py once first without GT accuracy (it still works).
#   2. Open output_skeleton.mp4 and note frame numbers for each phase.
#   3. Update the segments below accordingly.
#   4. Re-run to get accurate classification scores.
#
# These are placeholder values — adjust after watching the output video.

GT_SEGMENTS = [
    (0,   28,  "Pull-Up Down"),
    (29,  52,  "Pull-Up Up"),
    (53,  80,  "Pull-Up Down"),
    (81,  104, "Pull-Up Up"),
    (105, 131, "Pull-Up Down"),
    (132, 155, "Pull-Up Up"),
    (156, 188, "Pull-Up Down"),
    (189, 208, "Pull-Up Up"),
    (209, 243, "Pull-Up Down"),
    (244, 263, "Pull-Up Up"),
    (264, 300, "Pull-Up Down"),
    (301, 318, "Pull-Up Up"),
    (319, 359, "Pull-Up Down"),
]