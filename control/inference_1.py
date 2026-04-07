from ros_pub import *
from joint_lisener import *
import numpy as np
import os
import time
import torch
import cv2
import pyrealsense2 as rs
import torch.nn.functional as F # For image resizing
import argparse
import warnings
import collections

DEBUG = True
CHUNKING = False #Change to true to do the real ACT. 
chunking_list = []
#Defined by ACT Paper CONSTANTs:
K = 80
m = 0.17 # I tried 
#Start Eval
model = torch.load("entire_act_aloha_model.pth") #Change PATH
model.eval()
print("Model Load Success")

INFERENCE_FPS = 30
#Read in camera data

#Read in Bird data

target_interval_ms = (1.0 / INFERENCE_FPS) * 1000
print(f"\nStarting inference loop at {INFERENCE_FPS} Hz. Press 'q' to quit.")

joint_state_listener()

resize_factor = 1.0
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    n_gpus = torch.cuda.device_count()
    print(f"Detected {n_gpus} GPU(s):")
    for i in range(n_gpus):
        print(f"  [{i}] {torch.cuda.get_device_name(i)}")
else:
    print("No GPUs detected, falling back to CPU.")

#start tthe REALSENSE
pipeline = rs.pipeline()
config = rs.config()

# Enable the color stream (RGB)
color_width = 640
color_height = 480
color_fps = 30

config.enable_stream(rs.stream.color, color_width, color_height, rs.format.bgr8, color_fps)

# Start streaming
try:
    profile = pipeline.start(config)
except RuntimeError as e:
    print(f"Error starting RealSense pipeline: {e}")
    print("Please ensure the camera is connected and not in use by another application.")
    exit()

action_number = 0

try:
    while True:
        loop_start_time = time.perf_counter()
        # REALSENSE PART:
        # Configure the RealSense pipeline
        

        # Get the actual stream profiles
        color_profile = profile.get_stream(rs.stream.color).as_video_stream_profile()

        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
            
        if not color_frame:
            continue

        color_image = np.asanyarray(color_frame.get_data())     # I think this is THE REALSENSE IMAGE
        '''
        #Prev
        # --- 1. Capture Frames Simultaneously ---
        # RealSense
        frames_rs = pipeline.wait_for_frames()
        color_frame_rs = frames_rs.get_color_frame()
        if not color_frame_rs:
            print("Skipping frame: No RealSense color frame.")
            continue
        realsense_image_np = np.asanyarray(color_frame_rs.get_data())
    '''
        # Bird Camera
        cap = cv2.VideoCapture(6) #Assume Bird Video is video6
        if not cap.isOpened():
            print(f"Error: Unable to open camera device {6}.")
            exit()
        ret, frame = cap.read() # frame is the bird data
        if not ret:
            print("Error: Failed to capture frame.")
            warnings.warn("No frame from bird")

        # --- 2. Get Current Joint Data ---
        current_joint_data_np = get_current_slave_left_positions() # Returns NumPy array or Tensor
        current_joint_data_tensor = current_joint_data_np.clone().detach().to(device) if isinstance(current_joint_data_np, torch.Tensor) else torch.from_numpy(current_joint_data_np).float().to(device)

        # --- 3. Preprocess and Stack Images ---
        # Preprocess RealSense frame (which was loaded at TARGET_FRAME_WIDTH x TARGET_FRAME_HEIGHT)


        if resize_factor != 1.0:
            h, w = frame.shape[:2]
            frame = cv2.resize(
                frame,
                (int(w * resize_factor), int(h * resize_factor)),
                interpolation=cv2.INTER_AREA
            )

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        left_arm_img = torch.from_numpy(color_image.transpose(2,0,1)).float().div_(255.0)
        bird_img = torch.from_numpy(frame_rgb.transpose(2,0,1)).float().div_(255.0)

        stacked_images = torch.stack([left_arm_img, bird_img], dim=0)
        # image_tensor = stacked_images.clone().detach().to(device) if isinstance(stacked_images, torch.Tensor) else torch.from_numpy(stacked_images).float().to(device)
        stacked_images = stacked_images.unsqueeze(0).to(device)
        current_joint_data_tensor = current_joint_data_tensor.unsqueeze(0)
        if DEBUG: 
            print('StackIMG SHAPE is ')
            print(stacked_images.shape)
            print('joint read data SHAPE is ')
            print(current_joint_data_tensor.shape)
        with torch.no_grad():
            predicted_trajectory = model(current_joint_data_tensor, stacked_images,None)
        
        # Remove batch dimension if processing a single sample
        # predicted_trajectory shape: (K_PREDICTION_STEPS, JOINT_DOF)
        predicted_trajectory = predicted_trajectory.squeeze(0) 
        predicted_trajectory_inf = predicted_trajectory[...,:7]
        # --- 5. Action Aggregation (Placeholder) ---

        chunking_list[action_number] = predicted_trajectory_inf.numpy() # 
        positions_to_publish = np.array([0,0,0,0,0,0,0])
        if CHUNKING:
            if action_number < K:
                for i in range(action_number+1):
                    positions_to_publish += chunking_list[i][action_number - i] * np.exp(-m*(action_number-i))
            else:
                for i in range(K):
                    positions_to_publish += chunking_list[action_number-K+i][K-i-1] * np.exp(-m*(K-i-1))
        else:
            positions_to_publish = predicted_trajectory_inf[0]
        positions_to_publish = positions_to_publish.cpu().numpy()

        # --- 6. Publish Trajectory ---
        publish_trajectory(positions_to_publish)

        # --- Display frames (Optional) ---
        cv2.imshow('RealSense Feed', color_image)
        cv2.imshow('Bird Camera Feed', frame)

        # --- Maintain Loop Frequency ---
        elapsed_time_ms = (time.perf_counter() - loop_start_time) * 1000
        sleep_time_ms = target_interval_ms - elapsed_time_ms

        if sleep_time_ms > 0:
            time.sleep(sleep_time_ms / 1000.0)
        else:
            print(f"Warning: Loop took too long ({elapsed_time_ms:.2f}ms), couldn't maintain {INFERENCE_FPS}Hz.")
        action_number += 1
        # Exit condition
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

except KeyboardInterrupt:
    print("Inference stopped by user.")
finally:
    # --- Clean Up ---
    pipeline.stop()
    cap.release()
    cv2.destroyAllWindows()
    print("Cameras released and windows closed.")