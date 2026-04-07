#!/usr/bin/env python
"""
Real-robot inference for the point-conditioned ACT policy.

The operator clicks on the bird-view camera window to set the gaze point,
which is normalized to [0, 1] and passed as the 2D condition to the model.

Hardware setup:
  - 2 Intel RealSense cameras (wrist + front)
  - 1 USB webcam for bird view
  - ROS running with the robot arm

Usage:
    python click_gaze_inference.py

Before running:
  - Set paths in InferenceConfig (model checkpoint + normalization stats)
  - Verify camera serial numbers / indices match your setup (see comments below)
  - Make sure ROS is running and the robot is connected
"""

import sys
import os

import rospy
from sensor_msgs.msg import JointState

# ROS control utilities (from control/)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'control'))
from ros_pub import init_publishers, publish_trajectory
from joint_lisener import joint_state_listener, get_current_slave_left_positions

# Policy model (from model/)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'model'))
from core import build as build_policy_model

import numpy as np
import time
import torch
import cv2
import pyrealsense2 as rs
from torchvision import transforms
import collections


# ---------------------------------------------------------------------------
# Image preprocessing — must match training (frame_size=128, ResNet normalize)
# ---------------------------------------------------------------------------
FRAME_SIZE = 128
NORMALIZE = transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                  std=[0.229, 0.224, 0.225])

def preprocess_frame(bgr_img):
    """Convert a BGR numpy frame to a normalized (3, H, W) tensor."""
    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (FRAME_SIZE, FRAME_SIZE), interpolation=cv2.INTER_AREA)
    t = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    return NORMALIZE(t)


# ---------------------------------------------------------------------------
# Main inference class
# ---------------------------------------------------------------------------
class GazePolicyInference:
    def __init__(self, config):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        self.load_normalization_stats()
        self.policy_model = self.load_policy_model()

        # Temporal aggregation buffer
        self.past_predictions = collections.deque(maxlen=config.k_aggregation_horizon)
        self.action_number = 0

        # Bird-view gaze point (pixel coords, updated by mouse click)
        # Normalized to [0, 1] before being passed to the model.
        self.bird_gaze_px = [320, 240]   # default: center of a 640x480 frame
        self.bird_frame_hw = [480, 640]  # updated on first frame

        self.window_name = 'Bird Camera — Click to Set Gaze Point'
        cv2.namedWindow(self.window_name)
        cv2.setMouseCallback(self.window_name, self._mouse_callback)
        print("Click on the bird-view window to set the gaze point.")

        self.setup_ros()
        self.pipelines, self.serial_numbers = self.setup_realsense_cameras()
        self.bird_cap = self.setup_bird_camera()

    # -----------------------------------------------------------------------

    def _mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.bird_gaze_px = [x, y]
            print(f"Gaze point set to pixel ({x}, {y})")

    def _normalized_gaze(self):
        """Return gaze as a (1, 2) float32 tensor normalized to [0, 1]."""
        h, w = self.bird_frame_hw
        gx = np.clip(self.bird_gaze_px[0] / w, 0.0, 1.0)
        gy = np.clip(self.bird_gaze_px[1] / h, 0.0, 1.0)
        return torch.tensor([[gx, gy]], dtype=torch.float32).to(self.device)

    # -----------------------------------------------------------------------

    def load_normalization_stats(self):
        try:
            stats = np.load(self.config.policy_norm_path)
            self.qpos_mean = stats['qpos_mean'].astype(np.float32)
            self.qpos_std  = stats['qpos_std'].astype(np.float32)
            self.action_mean = stats['action_mean'].astype(np.float32)
            self.action_std  = stats['action_std'].astype(np.float32)
            print(f"Loaded normalization stats from {self.config.policy_norm_path}")
        except Exception as e:
            print(f"FATAL: Could not load normalization stats: {e}")
            exit()

    def load_policy_model(self):
        print("Loading policy model...")
        model = build_policy_model(self.config.PolicyModelConfig)
        try:
            state_dict = torch.load(self.config.policy_model_path, map_location=self.device)
            if isinstance(state_dict, dict) and "state_dict" in state_dict:
                state_dict = state_dict["state_dict"]
            model.load_state_dict(state_dict)
            model.to(self.device)
            model.eval()
            print("Policy model loaded.")
            return model
        except Exception as e:
            print(f"FATAL: Could not load model checkpoint: {e}")
            exit()

    def setup_ros(self):
        try:
            rospy.init_node('gaze_policy_inference', anonymous=True)
            init_publishers(topic_arm='/arm_joint_target_position',
                            topic_gripper='/gripper_position_control_host')
            joint_state_listener()
            print("ROS initialized.")
        except rospy.ROSInitException as e:
            print(f"FATAL: ROS init failed: {e}")
            exit()

    def setup_realsense_cameras(self):
        """
        Connects to 2 RealSense cameras.

        IMPORTANT: The model was trained with cameras in the order
        [wrist, bird, front]. RealSense cameras are assigned by the order
        they are detected. Verify which serial number is which camera using
        data_collection/realsense_debug.py and set WRIST_SERIAL / FRONT_SERIAL
        in InferenceConfig if needed.
        """
        ctx = rs.context()
        devices = ctx.query_devices()
        if len(devices) < 2:
            print(f"FATAL: Need 2 RealSense cameras, found {len(devices)}.")
            exit()

        serials = self.config.realsense_serials
        if serials is None:
            serials = [devices[i].get_info(rs.camera_info.serial_number)
                       for i in range(2)]
            print(f"Auto-detected RealSense serials: {serials}")
            print("Set realsense_serials in InferenceConfig to pin wrist/front order.")

        pipelines = []
        for serial in serials:
            pipeline = rs.pipeline()
            cfg = rs.config()
            cfg.enable_device(serial)
            cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
            pipeline.start(cfg)
            pipelines.append(pipeline)
            print(f"RealSense {serial} started.")
        return pipelines, serials

    def setup_bird_camera(self):
        cap = cv2.VideoCapture(self.config.bird_cam_index)
        if not cap.isOpened():
            print(f"FATAL: Cannot open bird camera at index {self.config.bird_cam_index}.")
            self.cleanup()
            exit()
        print(f"Bird camera (index {self.config.bird_cam_index}) started.")
        return cap

    # -----------------------------------------------------------------------

    def capture_realsense_frames(self):
        """Returns [wrist_bgr, front_bgr] matching the training camera order."""
        frames = []
        for pipeline in self.pipelines:
            try:
                fs = pipeline.wait_for_frames(timeout_ms=1000)
                cf = fs.get_color_frame()
                frames.append(np.asanyarray(cf.get_data()) if cf else None)
            except RuntimeError as e:
                rospy.logerr(f"RealSense capture error: {e}")
                frames.append(None)
        return frames  # [wrist_bgr, front_bgr]

    def run(self):
        target_interval_s = 1.0 / self.config.inference_fps
        print(f"\nRunning at {self.config.inference_fps} Hz. Press 'q' to quit.")

        try:
            while not rospy.is_shutdown():
                t0 = time.perf_counter()

                # 1. Capture frames
                rs_frames = self.capture_realsense_frames()   # [wrist, front]
                ret_bird, bird_bgr = self.bird_cap.read()
                if rs_frames[0] is None or rs_frames[1] is None or not ret_bird:
                    rospy.logwarn("Frame capture error — skipping.")
                    continue

                wrist_bgr, front_bgr = rs_frames
                h, w = bird_bgr.shape[:2]
                self.bird_frame_hw = [h, w]

                # 2. Get joint state
                joint_pos_vel = get_current_slave_left_positions()
                if joint_pos_vel[0] is None:
                    rospy.logwarn("Waiting for joint state...")
                    time.sleep(0.01)
                    continue
                qpos_np = np.array(list(joint_pos_vel[0]), dtype=np.float32)

                # 3. Preprocess images → (1, 3, num_cam, H, W)
                # Order must match training: [wrist, bird, front]
                wrist_t = preprocess_frame(wrist_bgr)
                bird_t  = preprocess_frame(bird_bgr)
                front_t = preprocess_frame(front_bgr)
                image_input = torch.stack([wrist_t, bird_t, front_t], dim=0) \
                                   .unsqueeze(0).to(self.device)  # (1, 3, C, H, W)

                # 4. Normalize qpos
                qpos_norm = (qpos_np - self.qpos_mean) / self.qpos_std
                qpos_input = torch.from_numpy(qpos_norm).unsqueeze(0).to(self.device)

                # 5. Gaze condition — normalized pixel from click
                condition = self._normalized_gaze()  # (1, 2)

                # 6. Policy forward pass → GMM → sample action chunk
                with torch.no_grad():
                    gmm = self.policy_model(qpos_input, image_input, condition)
                    action_chunk = gmm.sample()           # (1, num_queries, 7)
                    action_chunk = action_chunk.squeeze(0).cpu().numpy()  # (num_queries, 7)

                # 7. Temporal aggregation
                self.past_predictions.append(action_chunk)
                action_norm = self._temporal_aggregate()

                # 8. Denormalize and publish
                action = action_norm * self.action_std + self.action_mean
                action = np.clip(action, -1.0, 1.0)
                publish_trajectory(action[np.newaxis])  # expects (T, 7)

                self.action_number += 1

                # 9. Visualize gaze point on bird view
                display = bird_bgr.copy()
                px, py = self.bird_gaze_px
                cv2.circle(display, (px, py), 10, (0, 255, 0), 2)
                cv2.circle(display, (px, py), 2, (0, 255, 0), -1)
                cv2.imshow(self.window_name, display)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

                elapsed = time.perf_counter() - t0
                sleep_s = target_interval_s - elapsed
                if sleep_s > 0:
                    time.sleep(sleep_s)
                print(f"Step {self.action_number} — {elapsed*1000:.1f} ms")

        except KeyboardInterrupt:
            print("\nStopped by user.")
        finally:
            self.cleanup()

    def _temporal_aggregate(self):
        """Weighted average across overlapping action chunks (exponential decay)."""
        m = self.config.chunking_decay_factor
        result = np.zeros(7, dtype=np.float32)
        w_sum = 0.0
        for i, chunk in enumerate(reversed(self.past_predictions)):
            if i < chunk.shape[0]:
                w = np.exp(-m * i)
                result += w * chunk[i]
                w_sum += w
        return result / w_sum if w_sum > 0 else result

    def cleanup(self):
        for p in self.pipelines:
            try: p.stop()
            except: pass
        self.bird_cap.release()
        cv2.destroyAllWindows()
        print("Cleanup done.")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
def main():
    class InferenceConfig:
        # Paths — update these to point to your trained checkpoint
        policy_model_path = "../model/weights/my_run/policy_best.pth"
        policy_norm_path  = "../model/normalization/encode_act_stats_my_run.npz"

        # Hardware
        bird_cam_index = 8   # USB webcam index for bird view

        # RealSense serial numbers — set these to pin wrist vs front order.
        # Run data_collection/realsense_debug.py to find your serials.
        # If None, cameras are assigned in detection order (may be unpredictable).
        # realsense_serials = ["<wrist_serial>", "<front_serial>"]
        realsense_serials = None

        # Inference
        inference_fps = 30
        k_aggregation_horizon = 100
        chunking_decay_factor = 0.055

        # Model architecture — must match training
        class PolicyModelConfig:
            num_queries    = 10
            camera_names   = ["wrist", "bird", "front"]
            condition_dim  = 2       # raw 2D gaze point
            hidden_dim     = 512
            dropout        = 0.1
            nheads         = 8
            dim_feedforward = 3200
            enc_layers     = 4
            dec_layers     = 7
            pre_norm       = False
            position_embedding = 'sine'
            backbone       = 'resnet18'
            lr_backbone    = 1e-5
            masks          = False
            dilation       = False
            state_dim      = 7
            num_modes      = 5

    inference = GazePolicyInference(InferenceConfig())
    inference.run()


if __name__ == '__main__':
    main()
