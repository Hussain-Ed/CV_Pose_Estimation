#!/usr/bin/env python
# coding: utf-8

"""
Rule Engine Module — Pull-Up Activity Classification
=====================================================
Responsibilities:
  1. Classify each frame as "Pull-Up Up", "Pull-Up Down", or "Unknown"
     using elbow and shoulder angle thresholds.
  2. Detect activity transition frames.
  3. Build manual ground-truth labels from GT_SEGMENTS defined in config.
  4. Compute overall accuracy + per-class precision & recall.
  5. Produce two plots:
       - joint_angles_plot.png   → elbow/shoulder/hip over time
       - activity_classification.png → predicted vs ground-truth timeline
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import config


# ─────────────────────────────────────────────────────────────────────────────
# PRE-PROCESSING HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def interpolate_nans(arr):
    """
    Fill NaN values in a 1-D array using linear interpolation.

    Frames where pose was not detected produce NaN angles.
    Interpolating across them allows smooth classification without gaps.
    """
    arr = arr.copy()
    valid = ~np.isnan(arr)

    if valid.sum() < 2:
        # not enough valid points to interpolate; return as-is
        return arr

    x = np.arange(len(arr))
    arr[~valid] = np.interp(x[~valid], x[valid], arr[valid])
    return arr


# ─────────────────────────────────────────────────────────────────────────────
# RULE-BASED CLASSIFIER
# ─────────────────────────────────────────────────────────────────────────────

def classify_activity(elbow_angle, shoulder_angle):
    """
    Classify a single frame using joint angle thresholds.

    Design rationale:
    ─────────────────
    During a pull-up the dominant angular change is at the elbow joint:
      • Elbow fully flexed (~45–70°): body is at the top (chin above bar)
      • Elbow fully extended (~145–175°): body hangs at the bottom

    The shoulder angle is used as a secondary constraint to reduce false
    positives — at the top of a pull-up the shoulder is also significantly
    flexed (upper arm pulled upward relative to torso).

    Thresholds are configurable in config.py; adjust after reviewing the
    joint_angles_plot.png output for your specific video.
    """
    if np.isnan(elbow_angle):
        return "Unknown"

    # Top position: both elbow and shoulder heavily flexed
    if elbow_angle <= config.THRESHOLD_UP and shoulder_angle <= 90:
        return "Pull-Up Up"

    # Relaxed condition: elbow alone is sufficient for clear top position
    if elbow_angle <= config.THRESHOLD_UP:
        return "Pull-Up Up"

    # Bottom position: elbow nearly straight
    if elbow_angle >= config.THRESHOLD_DOWN:
        return "Pull-Up Down"

    # Angle between thresholds → body is mid-movement (transition)
    return "Unknown"


def classify_all_frames(data):
    """
    Apply classify_activity() to every frame in the data dict.

    NaN values are interpolated before classification so that brief
    pose-detection failures do not create spurious "Unknown" labels.

    Returns a list of string labels, one per frame.
    """
    # Interpolate missing values in all three angle arrays
    elbow    = interpolate_nans(data["elbow"].copy())
    shoulder = interpolate_nans(data["shoulder"].copy())
    hip      = interpolate_nans(data["hip"].copy())   # stored but not used in classifier

    labels = [
        classify_activity(elbow[i], shoulder[i])
        for i in range(data["total"])
    ]
    return labels


# ─────────────────────────────────────────────────────────────────────────────
# TRANSITION DETECTION
# ─────────────────────────────────────────────────────────────────────────────

def find_transitions(labels):
    """
    Detect transitions by tracking the last *known* label.
    This handles Unknown frames between Up/Down phases correctly.
    """
    transitions = []
    last_known = None
    for i, label in enumerate(labels):
        if label == "Unknown":
            continue
        if last_known is not None and label != last_known:
            transitions.append(i)
        last_known = label
    return transitions


# ─────────────────────────────────────────────────────────────────────────────
# GROUND TRUTH BUILDER
# ─────────────────────────────────────────────────────────────────────────────

def build_ground_truth(total_frames, segments):
    """
    Construct a per-frame ground-truth list from manually defined segments.

    GT_SEGMENTS in config.py should be updated by watching the output
    video and noting which frames correspond to each activity phase.

    Frames not covered by any segment receive the label "Unknown" and are
    excluded from accuracy computation.
    """
    gt = ["Unknown"] * total_frames
    for (start, end, label) in segments:
        for i in range(start, min(end + 1, total_frames)):
            gt[i] = label
    return gt


# ─────────────────────────────────────────────────────────────────────────────
# ACCURACY COMPUTATION
# ─────────────────────────────────────────────────────────────────────────────

def compute_accuracy(predicted, ground_truth):
    """
    Compute overall accuracy and per-class precision & recall.

    Frames where either predicted or ground-truth is "Unknown" are excluded.

    Returns:
        overall  — float, percentage accuracy
        metrics  — dict { class_name: { precision, recall, TP, FP, FN } }
    """
    # Only compare frames where both labels are defined
    valid_pairs = [
        (p, g)
        for p, g in zip(predicted, ground_truth)
        if p != "Unknown" and g != "Unknown"
    ]

    if not valid_pairs:
        return 0.0, {}

    correct = sum(1 for p, g in valid_pairs if p == g)
    overall = correct / len(valid_pairs) * 100

    # Per-class metrics
    classes = sorted(set(g for _, g in valid_pairs))
    metrics = {}

    for cls in classes:
        tp = sum(1 for p, g in valid_pairs if p == cls and g == cls)
        fp = sum(1 for p, g in valid_pairs if p == cls and g != cls)
        fn = sum(1 for p, g in valid_pairs if p != cls and g == cls)

        precision = tp / (tp + fp + 1e-9) * 100
        recall    = tp / (tp + fn + 1e-9) * 100

        metrics[cls] = {
            "precision": precision,
            "recall":    recall,
            "TP": tp, "FP": fp, "FN": fn,
        }

    return overall, metrics


def print_accuracy_report(accuracy, per_class):
    """Pretty-print the classification accuracy report to console."""
    w = 58
    print("\n" + "=" * w)
    print("           CLASSIFICATION ACCURACY REPORT")
    print("=" * w)
    print(f"  Overall Accuracy : {accuracy:.2f}%")
    print("-" * w)
    for cls, m in per_class.items():
        print(
            f"  {cls:<18}  "
            f"Precision: {m['precision']:>5.1f}%   "
            f"Recall: {m['recall']:>5.1f}%"
        )
        print(
            f"  {'':18}  "
            f"TP={m['TP']:>4}   FP={m['FP']:>4}   FN={m['FN']:>4}"
        )
    print("=" * w)


# ─────────────────────────────────────────────────────────────────────────────
# VISUALISATION — JOINT ANGLE TIME-SERIES
# ─────────────────────────────────────────────────────────────────────────────

# Colour palette
_ACTIVITY_COLORS = {
    "Pull-Up Up":   "#4ADE80",   # green
    "Pull-Up Down": "#F472B6",   # pink
    "Unknown":      "#6B7280",   # grey
}

_ANGLE_COLORS = {
    "elbow":    "#00E5FF",   # cyan
    "shoulder": "#FF6B35",   # orange
    "hip":      "#7CFF6B",   # lime
}


def _shade_activity_regions(ax, frames, labels):
    """Helper — colour-shade background of an axes according to activity label."""
    start = 0
    for i in range(1, len(labels)):
        if labels[i] != labels[start] or i == len(labels) - 1:
            end = i if labels[i] != labels[start] else i + 1
            col = _ACTIVITY_COLORS.get(labels[start], "#6B7280")
            ax.axvspan(
                frames[start],
                frames[min(end, len(frames) - 1)],
                alpha=0.14, color=col, linewidth=0
            )
            start = i


def plot_angles(data, predicted_labels, transitions, save_path=None):
    """
    Three-panel plot of elbow / shoulder / hip angle over time.

    Background is shaded green for Pull-Up Up regions and pink for
    Pull-Up Down regions.  Vertical dashed white lines mark transitions.
    """
    save_path = save_path or config.OUTPUT_ANGLES
    frames = data["frames"]

    panels = [
        ("elbow",    "Right Elbow Angle (°)    [primary classifier input]"),
        ("shoulder", "Right Shoulder Angle (°) [secondary constraint]"),
        ("hip",      "Right Hip Angle (°)       [body swing / kip monitor]"),
    ]

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True)
    fig.patch.set_facecolor("#0F0F1A")

    for ax, (key, title) in zip(axes, panels):
        ax.set_facecolor("#1A1A2E")

        ax.plot(frames, data[key],
                color=_ANGLE_COLORS[key], linewidth=1.3,
                alpha=0.9, label=title)

        ax.set_ylabel("Angle (°)", color="white", fontsize=10)
        ax.set_title(title, color="white", fontsize=11, pad=6)
        ax.tick_params(colors="gray")
        for spine in ax.spines.values():
            spine.set_edgecolor("#333355")

        _shade_activity_regions(ax, frames, predicted_labels)

        for t in transitions:
            ax.axvline(x=frames[t], color="white",
                       linewidth=0.9, linestyle="--", alpha=0.55)

        ax.legend(loc="upper right", fontsize=9,
                  facecolor="#1A1A2E", labelcolor="white", framealpha=0.6)

    axes[-1].set_xlabel("Frame Index", color="white", fontsize=10)
    axes[-1].tick_params(axis="x", colors="gray")

    # Legend
    patches = [
        mpatches.Patch(color=c, label=a, alpha=0.75)
        for a, c in _ACTIVITY_COLORS.items()
        if a != "Unknown"
    ]
    fig.legend(handles=patches, loc="lower center", ncol=2,
               facecolor="#0F0F1A", labelcolor="white",
               framealpha=0.5, fontsize=10, bbox_to_anchor=(0.5, -0.02))

    fig.suptitle(
        "Pull-Up: Joint Angle Time-Series with Classified Activity Regions",
        color="white", fontsize=13, fontweight="bold", y=1.01
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"Angle plot saved: {save_path}")


# ─────────────────────────────────────────────────────────────────────────────
# VISUALISATION — ACTIVITY CLASSIFICATION TIMELINE
# ─────────────────────────────────────────────────────────────────────────────

def plot_activity_distribution(
        predicted_labels, ground_truth, total_frames,
        fps, save_path=None, accuracy=0.0):
    """
    Two-row timeline showing ground-truth and predicted labels side by side.

    Each vertical bar is coloured according to the activity at that frame.
    This makes it immediately obvious where the classifier agrees or disagrees
    with the manually labelled ground truth.
    """
    save_path = save_path or config.OUTPUT_ACTIVITY

    label_map = {"Pull-Up Up": 1, "Pull-Up Down": 0, "Unknown": -1}
    color_map = {1: "#4ADE80", 0: "#F472B6", -1: "#374151"}

    pred_numeric = [label_map.get(l, -1) for l in predicted_labels]
    gt_numeric   = [label_map.get(l, -1) for l in ground_truth]

    fig, axes = plt.subplots(2, 1, figsize=(14, 4.5), facecolor="#0F0F1A")

    for ax, numeric, title in zip(
            axes,
            [gt_numeric, pred_numeric],
            ["Ground Truth (manually labelled)", "Predicted (rule-based classifier)"]):

        ax.set_facecolor("#1A1A2E")
        ax.set_title(title, color="white", fontsize=11, pad=4)
        ax.set_yticks([])
        ax.tick_params(axis="x", colors="gray")
        for spine in ax.spines.values():
            spine.set_edgecolor("#333355")

        for i, val in enumerate(numeric):
            ax.axvline(i, color=color_map[val], linewidth=0.35, alpha=0.85)

    axes[-1].set_xlabel("Frame Index", color="white", fontsize=10)

    patches = [
        mpatches.Patch(color="#4ADE80", label="Pull-Up Up"),
        mpatches.Patch(color="#F472B6", label="Pull-Up Down"),
        mpatches.Patch(color="#374151", label="Unknown / unlabelled"),
    ]
    fig.legend(handles=patches, loc="lower center", ncol=3,
               facecolor="#0F0F1A", labelcolor="white",
               framealpha=0.5, fontsize=10, bbox_to_anchor=(0.5, -0.08))

    fig.suptitle(
        f"Pull-Up Activity Classification Timeline  —  Accuracy: {accuracy:.1f}%",
        color="white", fontsize=13, fontweight="bold"
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"Activity timeline saved: {save_path}")
