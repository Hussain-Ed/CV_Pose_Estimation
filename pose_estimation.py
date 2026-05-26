#!/usr/bin/env python
# coding: utf-8

"""
Pose Estimation Module — Pull-Up Activity Classification
=========================================================
Responsibilities:
  1. Open the source video using OpenCV.
  2. Run MediaPipe Pose on each frame to extract 33 body keypoints.
  3. Apply temporal smoothing on keypoint coordinates to reduce jitter.
  4. Compute three joint angles per frame:
       - Right Elbow  : shoulder(12) → elbow(14) → wrist(16)
       - Right Shoulder: hip(24)     → shoulder(12) → elbow(14)
       - Right Hip    : shoulder(12) → hip(24)    → knee(26)
  5. Perform inline activity classification for real-time rep counting.
  6. Overlay skeleton, angle values, activity label, and rep counter.
  7. Write the annotated video to disk.
  8. Return all angle data for downstream analysis in rule_engine.py.
"""

import cv2
import numpy as np
from collections import deque
import mediapipe as mp
import mediapipe.python.solutions.pose as mp_pose_lib
import mediapipe.python.solutions.drawing_utils as mp_drawing_lib
import mediapipe.python.solutions.drawing_styles as mp_style_lib
import config


# ─────────────────────────────────────────────────────────────────────────────
# GEOMETRY HELPER
# ─────────────────────────────────────────────────────────────────────────────

def compute_angle(a, b, c):
    """
    Calculate the angle (in degrees) at vertex b formed by points a–b–c.

    Uses the dot product of vectors b→a and b→c:
        cos(θ) = (b→a · b→c) / (|b→a| × |b→c|)

    Returns a float in [0, 180].
    """
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    c = np.array(c, dtype=float)

    ba = a - b
    bc = c - b

    cosine = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-9)
    cosine = np.clip(cosine, -1.0, 1.0)   # guard against floating-point drift

    return float(np.degrees(np.arccos(cosine)))


# ─────────────────────────────────────────────────────────────────────────────
# INLINE CLASSIFIER (for real-time rep counting inside the video loop)
# ─────────────────────────────────────────────────────────────────────────────

def classify_inline(elbow_angle):
    """
    Classify current frame activity based solely on the elbow angle.

    Pull-Up Up   → elbow flexed tight (small angle, chin above bar)
    Pull-Up Down → elbow extended     (large angle, arms straight)
    Transition   → between thresholds (body moving through range)
    """
    if np.isnan(elbow_angle):
        return "Unknown"
    if elbow_angle <= config.THRESHOLD_UP:
        return "Pull-Up Up"
    if elbow_angle >= config.THRESHOLD_DOWN:
        return "Pull-Up Down"
    return "Transition"


# ─────────────────────────────────────────────────────────────────────────────
# MAIN PROCESSING FUNCTION
# ─────────────────────────────────────────────────────────────────────────────

def process_video(source=None, output_path=None):
    """
    Process the pull-up video end-to-end.

    Returns a dict with:
        frames   — array of frame indices
        elbow    — array of right elbow angles per frame
        shoulder — array of right shoulder angles per frame
        hip      — array of right hip angles per frame
        fps      — frames per second of source video
        total    — total number of frames processed
        reps     — pull-up repetitions counted
    """
    source      = source      or config.VIDEO_SOURCE
    output_path = output_path or config.OUTPUT_VIDEO

    # ── MediaPipe setup ──────────────────────────────────────────────────────
    mp_pose    = mp_pose_lib
    mp_drawing = mp_drawing_lib
    mp_style   = mp_style_lib
    pose = mp_pose.Pose(
        min_detection_confidence=config.MIN_DETECTION_CONFIDENCE,
        min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE
    )

    # ── Video I/O ────────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise FileNotFoundError(
            f"Cannot open video: '{source}'\n"
            "Make sure the file is in the same directory as main.py.\n"
            "Download the video with: yt-dlp <YouTube_URL> -o pullup.mp4"
        )

    fps    = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    print(f"\nSource    : {source}")
    print(f"FPS       : {fps}  |  Resolution: {width}×{height}")
    print(f"Output    : {output_path}\n")

    # ── Smoothing buffers — one per landmark (33 total) ──────────────────────
    # Each buffer stores the last SMOOTHING_WINDOW (x, y) pixel coords.
    # We average across the buffer to reduce per-frame jitter.
    smooth_buf = [deque(maxlen=config.SMOOTHING_WINDOW) for _ in range(33)]

    # ── Storage arrays ───────────────────────────────────────────────────────
    frame_indices  = []
    elbow_angles   = []
    shoulder_angles = []
    hip_angles     = []

    # ── Rep counter state ────────────────────────────────────────────────────
    reps           = 0
    prev_activity  = "Pull-Up Down"   # assume start from bottom position

    frame_idx = 0

    # ═════════════════════════════════════════════════════════════════════════
    # FRAME LOOP
    # ═════════════════════════════════════════════════════════════════════════
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Convert BGR (OpenCV default) → RGB (MediaPipe requirement)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Run pose detection
        results = pose.process(rgb)

        annotated  = frame.copy()
        elbow_a    = np.nan
        shoulder_a = np.nan
        hip_a      = np.nan
        activity   = "Unknown"

        if results.pose_landmarks:
            lms = results.pose_landmarks.landmark

            # ── Extract raw pixel coordinates for all 33 landmarks ───────────
            raw_pts = [
                (int(lms[i].x * width), int(lms[i].y * height))
                for i in range(33)
            ]

            # ── Push into smoothing buffers and compute running means ─────────
            for i, pt in enumerate(raw_pts):
                smooth_buf[i].append(pt)

            smoothed = [
                (
                    int(np.mean([p[0] for p in smooth_buf[i]])),
                    int(np.mean([p[1] for p in smooth_buf[i]]))
                )
                for i in range(33)
            ]

            # ── Compute joint angles ─────────────────────────────────────────
            #
            #   MediaPipe landmark indices (right side of body from camera POV):
            #     11 = left shoulder  |  12 = right shoulder
            #     13 = left elbow     |  14 = right elbow
            #     15 = left wrist     |  16 = right wrist
            #     23 = left hip       |  24 = right hip
            #     25 = left knee      |  26 = right knee
            #
            #   Pull-ups are a sagittal-plane, upper-body movement.
            #   We track the RIGHT side (landmarks 12, 14, 16, 24, 26).

            # Elbow angle: how bent the elbow is → primary classification cue
            elbow_a = compute_angle(
                smoothed[12],   # right shoulder (proximal)
                smoothed[14],   # right elbow    (vertex)
                smoothed[16]    # right wrist    (distal)
            )

            # Shoulder angle: upper arm relative to torso → secondary cue
            shoulder_a = compute_angle(
                smoothed[24],   # right hip      (proximal)
                smoothed[12],   # right shoulder (vertex)
                smoothed[14]    # right elbow    (distal)
            )

            # Hip angle: torso posture → monitors body kipping / swinging
            hip_a = compute_angle(
                smoothed[12],   # right shoulder (proximal)
                smoothed[24],   # right hip      (vertex)
                smoothed[26]    # right knee     (distal)
            )

            # ── Classify current frame ───────────────────────────────────────
            activity = classify_inline(elbow_a)

            # ── Count repetitions ────────────────────────────────────────────
            # A rep is completed when we transition from fully DOWN → fully UP.
            # We ignore Transition frames to avoid double-counting.
            if activity not in ("Transition", "Unknown"):
                if prev_activity == "Pull-Up Down" and activity == "Pull-Up Up":
                    reps += 1
                prev_activity = activity

            # ── Draw skeleton overlay ────────────────────────────────────────
            mp_drawing.draw_landmarks(
                annotated,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=mp_drawing.DrawingSpec(
                    color=(0, 255, 0), thickness=2, circle_radius=3
                ),
                connection_drawing_spec=mp_drawing.DrawingSpec(
                    color=(0, 200, 200), thickness=2
                )
            )

            # ── Annotate joint angles next to each joint ─────────────────────
            _ann = [
                (smoothed[14], elbow_a,    (0, 255, 255)),    # elbow  → cyan
                (smoothed[12], shoulder_a, (255, 165, 0)),    # shoulder → orange
                (smoothed[24], hip_a,      (0, 255, 0)),      # hip    → green
            ]
            for (px, py), angle, color in _ann:
                cv2.putText(
                    annotated, f"{angle:.0f}°",
                    (px + 12, py - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA
                )

        # ── HUD overlay ──────────────────────────────────────────────────────
        hud = [
            (f"Elbow   : {elbow_a:.0f} deg"    if not np.isnan(elbow_a)    else "Elbow   : --",  30,  (0, 255, 255)),
            (f"Shoulder: {shoulder_a:.0f} deg"  if not np.isnan(shoulder_a) else "Shoulder: --",  60,  (255, 165, 0)),
            (f"Hip     : {hip_a:.0f} deg"       if not np.isnan(hip_a)      else "Hip     : --",  90,  (0, 255, 0)),
            (f"Activity: {activity}",                                                              120, (0, 80, 255)),
            (f"Reps    : {reps}",                                                                  155, (0, 255, 255)),
            (f"Frame   : {frame_idx}",                                                             height - 20, (200, 200, 200)),
        ]
        for text, y, color in hud:
            cv2.putText(annotated, text, (12, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2, cv2.LINE_AA)

        # ── Store data & write frame ─────────────────────────────────────────
        frame_indices.append(frame_idx)
        elbow_angles.append(elbow_a)
        shoulder_angles.append(shoulder_a)
        hip_angles.append(hip_a)

        writer.write(annotated)
        frame_idx += 1

        if frame_idx % 30 == 0:
            print(f"  [{frame_idx:>4} frames] elbow={elbow_a:.1f}° | reps={reps}")

    # ── Cleanup ───────────────────────────────────────────────────────────────
    cap.release()
    writer.release()
    pose.close()

    print(f"\nFinished processing {frame_idx} frames.")
    print(f"Pull-Up reps counted : {reps}")
    print(f"Annotated video saved: {output_path}")

    return {
        "frames":   np.array(frame_indices),
        "elbow":    np.array(elbow_angles),
        "shoulder": np.array(shoulder_angles),
        "hip":      np.array(hip_angles),
        "fps":      fps,
        "total":    frame_idx,
        "reps":     reps,
    }
