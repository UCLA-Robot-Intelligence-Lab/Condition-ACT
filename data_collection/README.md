# Data Collection

Scripts for recording synchronized robot camera footage, joint states, and gaze annotations used to build the training dataset.

A full demo recording requires running three things in parallel:
1. **Robot cameras** — `realsense_double_record.py` captures `front.mp4` and `wrist.mp4` from two RealSense cameras
2. **Bird-view camera** — `bird_record.py` captures `bird.mp4` from the overhead webcam
3. **Joint states** — `store_joint.py` records `qpos.npy` and `actions.npy` via ROS

Gaze annotations (`bird_annotations.npy`) are recorded separately through the Aria glasses pipeline — see `perception/aria-gaze/`.

---

## Quick Start

`record_all.sh` launches all three scripts simultaneously and kills them together when any one stops (or on Ctrl+C):

```bash
./record_all.sh
```

> **Note:** Edit the paths inside `record_all.sh` to match your machine before running. It currently has hardcoded paths from the original setup (`/home/uril/Gaze-ALOHA/...`).

---

## Scripts

### `realsense_double_record.py`
Records synchronized video from **two RealSense cameras** (front + wrist) simultaneously.

- Auto-detects all connected RealSense cameras and uses the first two found
- Saves `aloha-data/<serial>/mp4/` and `aloha-data/<serial>/npy/` (video + timestamps)
- 640×480 @ 30fps

```bash
python realsense_double_record.py
```

Use `realsense_debug.py` first if you need to identify serial numbers or troubleshoot camera connections.

---

### `bird_record.py`
Records video from the **bird-view overhead webcam** (typically a USB webcam, not RealSense).

- Camera index defaults to `8` — change `--camera` if your setup differs
- Saves to `aloha-data/video_recording_bird#<timestamp>.mp4` + timestamps `.npy`

```bash
python bird_record.py
python bird_record.py --camera 4   # specify camera index
python bird_record.py --fps        # print live FPS
```

---

### `store_joint.py`
ROS node that subscribes to joint state feedback and saves it to an HDF5 file.

- Listens on the host left arm joint state topic
- Saves to `~/ros_data/host_left_joint_states_<timestamp>.hdf5`
- Requires ROS to be running and the robot to be connected

```bash
python store_joint.py
```

---

### `realsense_record.py`
Records from a **single RealSense camera**. Useful for testing or setups with one camera.

- Saves to `aloha-data/video_recording_realsense#<timestamp>.mp4` + timestamps `.npy`
- Use `--camera <serial>` to target a specific device

```bash
python realsense_record.py
python realsense_record.py --camera 123456789   # specific camera by serial
```

---

### `realsense_debug.py`
Diagnostic script for RealSense cameras. Run this if cameras aren't showing up or to identify serial numbers.

```bash
python realsense_debug.py
```

---

### `record_all.sh`
Launches `realsense_double_record.py`, `bird_record.py`, and `store_joint.py` in parallel. Kills all three if any one exits.

**Before running:** update the hardcoded paths at the top of the script to match your machine.

---

## Gaze Annotations

`bird_annotations.npy` — the gaze point coordinates on the bird-view camera — are recorded through the Aria glasses streaming pipeline, not from the scripts above. See `perception/aria-gaze/streaming/README.md` for setup and recording instructions.

The `perception/aria-gaze/streaming/record_data.py` script handles synchronized Aria + RealSense recording and projects the gaze point into bird-view pixel coordinates via `homography.py`.

---

## Output Format

After collecting and post-processing, each demo folder should contain:

| File | Shape | Description |
|------|-------|-------------|
| `bird.mp4` | `(T, H, W, 3)` | Bird-view camera |
| `front.mp4` | `(T, H, W, 3)` | Front RealSense camera |
| `wrist.mp4` | `(T, H, W, 3)` | Wrist RealSense camera |
| `qpos.npy` | `(T, 7)` | True robot joint positions |
| `actions.npy` | `(T, 7)` | Control targets |
| `bird_annotations.npy` | `(T, 2)` | Gaze pixel coordinates on bird-view, normalized to `[0, 1]` |

This is the format expected by `model/loader.py`.
