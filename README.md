# Pull-Up Activity Classification — Computer Vision Assignment

Human pose estimation and pull-up activity classification using MediaPipe and OpenCV.

**Student:** Hussain | DUET, Karachi  
**Subject:** Computer Vision (CCP)

---

## Video Source

YouTube Shorts — pull-up demonstration:  
`https://www.youtube.com/shorts/--wExUS485U`

Download before running:
```
pip install yt-dlp
yt-dlp https://www.youtube.com/shorts/--wExUS485U -o pullup.mp4
```

---

## Setup

```bash
pip install opencv-python mediapipe numpy matplotlib
```

---

## Project Structure

```
pullup.mp4                  ← input video (download separately)
config.py                   ← all thresholds, paths, GT segments
pose_estimation.py          ← MediaPipe keypoint extraction + smoothing
rule_engine.py              ← classification, accuracy, plots
main.py                     ← pipeline entry point
output_skeleton.mp4         ← generated: annotated video
joint_angles_plot.png       ← generated: angle time-series
activity_classification.png ← generated: predicted vs ground-truth
```

---

## How to Run

```bash
python main.py
```

---

## Calibrating Ground Truth

1. Run `python main.py` once.
2. Open `output_skeleton.mp4` and note the frame numbers for each pull-up phase.
3. Edit `GT_SEGMENTS` in `config.py` to match your observations.
4. Re-run to get accurate classification scores.

---

## Tasks Covered

| Task | Description |
|------|-------------|
| Pose Detection | MediaPipe Pose extracts 33 keypoints per frame |
| Smoothing | Temporal moving-average over `SMOOTHING_WINDOW` frames |
| Skeleton Overlay | Drawn on each frame and saved to output video |
| Angle Computation | Elbow, Shoulder, Hip angles via dot-product formula |
| Angle Tracking | Plotted over all frames with activity region shading |
| Transition Detection | Frames where activity label changes are marked |
| Rule-Based Classification | Elbow angle thresholds (≤70° Up, ≥145° Down) |
| Accuracy Evaluation | Compared against manually labelled GT segments |
| Rep Counting | Down→Up transitions increment the rep counter |
