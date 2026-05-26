#!/usr/bin/env python
# coding: utf-8

"""
Main Pipeline — Pull-Up Activity Classification
================================================
Computer Vision Assignment
Student : Hussain | DUET, Karachi

Video source : YouTube Shorts — pull-up demonstration clip
               (https://www.youtube.com/shorts/--wExUS485U)
               Download with:  yt-dlp <URL> -o pullup.mp4

Pipeline steps:
  1. Pose estimation       → extract & smooth keypoints, write skeleton video
  2. Activity classification → rule-based per-frame labels from joint angles
  3. Accuracy evaluation   → compare against manually labelled ground truth
  4. Visualisation         → angle time-series + activity timeline plots

Run:
    python main.py

Requirements:
    pip install opencv-python mediapipe numpy matplotlib
"""

import warnings
warnings.filterwarnings("ignore")

import cv2
import mediapipe as mp
import numpy as np

import config
import pose_estimation
import rule_engine


def main():

    # ── Startup banner ────────────────────────────────────────────────────────
    print("=" * 58)
    print("   PULL-UP ACTIVITY CLASSIFICATION PIPELINE")
    print("=" * 58)
    print(f"  OpenCV    : {cv2.__version__}")
    print(f"  MediaPipe : {mp.__version__}")
    print(f"  NumPy     : {np.__version__}")
    print("=" * 58)

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 1 — POSE ESTIMATION
    # ─────────────────────────────────────────────────────────────────────────
    print("\n[Step 1/5]  Running pose estimation & keypoint extraction...")

    data = pose_estimation.process_video(
        source=config.VIDEO_SOURCE,
        output_path=config.OUTPUT_VIDEO
    )

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 2 — ACTIVITY CLASSIFICATION
    # ─────────────────────────────────────────────────────────────────────────
    print("\n[Step 2/5]  Classifying activities using joint angle rules...")

    predicted_labels = rule_engine.classify_all_frames(data)
    transitions      = rule_engine.find_transitions(predicted_labels)

    up_count   = predicted_labels.count("Pull-Up Up")
    down_count = predicted_labels.count("Pull-Up Down")
    unk_count  = predicted_labels.count("Unknown")

    print(f"  Pull-Up Up   frames : {up_count}")
    print(f"  Pull-Up Down frames : {down_count}")
    print(f"  Unknown      frames : {unk_count}")
    print(f"  Transitions detected: {len(transitions)} at frames → {transitions}")

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 3 — GROUND TRUTH
    # ─────────────────────────────────────────────────────────────────────────
    print("\n[Step 3/5]  Building ground-truth from manual GT_SEGMENTS...")

    ground_truth = rule_engine.build_ground_truth(data["total"], config.GT_SEGMENTS)

    labelled_count = sum(1 for g in ground_truth if g != "Unknown")
    print(f"  Ground-truth labelled frames : {labelled_count} / {data['total']}")

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 4 — ACCURACY
    # ─────────────────────────────────────────────────────────────────────────
    print("\n[Step 4/5]  Computing classification accuracy...")

    accuracy, per_class = rule_engine.compute_accuracy(predicted_labels, ground_truth)
    rule_engine.print_accuracy_report(accuracy, per_class)

    # ─────────────────────────────────────────────────────────────────────────
    # STEP 5 — VISUALISATIONS
    # ─────────────────────────────────────────────────────────────────────────
    print("\n[Step 5/5]  Generating plots...")

    rule_engine.plot_angles(
        data, predicted_labels, transitions,
        save_path=config.OUTPUT_ANGLES
    )

    rule_engine.plot_activity_distribution(
        predicted_labels, ground_truth,
        data["total"], data["fps"],
        save_path=config.OUTPUT_ACTIVITY,
        accuracy=accuracy
    )

    # ── Final Summary ─────────────────────────────────────────────────────────
    print("\n" + "=" * 58)
    print("   PIPELINE SUMMARY")
    print("=" * 58)
    print(f"  Video source            : {config.VIDEO_SOURCE}")
    print(f"  Total frames processed  : {data['total']}")
    print(f"  Video FPS               : {data['fps']}")
    print(f"  Pull-Up reps counted    : {data['reps']}")
    print(f"  Activity transitions    : {len(transitions)}")
    if transitions:
        print(f"    Transition frames     : {transitions}")
    print(f"  Overall accuracy        : {accuracy:.2f}%")
    print(f"\n  Output files generated:")
    print(f"    ✓  {config.OUTPUT_VIDEO}     (skeleton overlay video)")
    print(f"    ✓  {config.OUTPUT_ANGLES}   (joint angle plots)")
    print(f"    ✓  {config.OUTPUT_ACTIVITY} (activity timeline)")
    print("=" * 58)
    print("\nAll tasks complete.")


if __name__ == "__main__":
    main()
