# Inference

Real-robot inference for the point-conditioned policy.

## How it works

Run `inference.py` and an OpenCV window showing the bird-view camera will open. **Click anywhere on the bird-view image to set the gaze point.** That pixel is normalized to `[0, 1]` and passed to the model as the 2D condition at every timestep. The policy outputs an action chunk, which is temporally aggregated and published to the robot via ROS.

## Setup

1. Make sure ROS is running and the robot is connected.
2. Connect 2 RealSense cameras (wrist + front) and the bird-view USB webcam.
3. Edit the `InferenceConfig` at the bottom of `inference.py`:
   - Set `policy_model_path` to your trained checkpoint (`.pth`)
   - Set `policy_norm_path` to the matching normalization stats (`.npz` from `model/normalization/`)
   - Set `bird_cam_index` to your webcam's OpenCV index
   - Optionally set `realsense_serials` to pin which camera is wrist vs front (run `data_collection/realsense_debug.py` to find serial numbers)

4. Run:

```bash
python inference.py
```

Press `q` in the bird-view window to stop.

## Notes

- Architecture args in `PolicyModelConfig` must match what was used during training.
- `num_queries` is the action chunk length (default 10, same as training default).
- If the robot isn't responding to the gaze condition, double-check that `realsense_serials` has wrist and front in the correct order — this must match the training camera order `["wrist", "bird", "front"]`.
