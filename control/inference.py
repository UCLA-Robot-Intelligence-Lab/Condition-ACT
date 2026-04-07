from ros_pub import *
import numpy as np
import os
import time
import torch
import cv2
import pyrealsense2 as rs
import torch.nn.functional as F # For image resizing
import argparse
import warnings
#Start Eval
model = torch.load("entire_act_aloha_model.pth") #Change PATH
model.eval()
print("Model Load Success")

INFERENCE_FPS = 30
#Read in camera data

#Read in Bird data

target_interval_ms = (1.0 / INFERENCE_FPS) * 1000
print(f"\nStarting inference loop at {INFERENCE_FPS} Hz. Press 'q' to quit.")

try:
    while True:
        loop_start_time = time.perf_counter()
        # REALSENSE PART:
        # Configure the RealSense pipeline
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
        current_joint_data_np = get_current_joint_data() # Returns NumPy array or Tensor
        current_joint_data_tensor = current_joint_data_np.clone().detach().to(device) if isinstance(current_joint_data_np, torch.Tensor) else torch.from_numpy(current_joint_data_np).float().to(device)

        # --- 3. Preprocess and Stack Images ---
        # Preprocess RealSense frame (which was loaded at TARGET_FRAME_WIDTH x TARGET_FRAME_HEIGHT)
        realsense_frame_tensor = preprocess_frame(realsense_image_np, TARGET_FRAME_HEIGHT, TARGET_FRAME_WIDTH)
        
        # Preprocess Bird camera frame
        bird_frame_tensor = preprocess_frame(bird_image_np, TARGET_FRAME_HEIGHT, TARGET_FRAME_WIDTH)
        
        # Stack them: (num_cameras, C, H, W) -> (2, 3, 460, 640)
        stacked_images = torch.stack([realsense_frame_tensor, bird_frame_tensor], dim=0)

        # Add batch dimension for the model: (1, num_cameras, C, H, W)
        stacked_images = stacked_images.unsqueeze(0).to(device)
        # Add batch dimension for joint data: (1, JOINT_DOF)
        current_joint_data_tensor = current_joint_data_tensor.unsqueeze(0)


        # --- 4. Model Inference ---
        with torch.no_grad():
            # Predicted trajectory: (1, K_PREDICTION_STEPS, JOINT_DOF)
            predicted_trajectory = model(current_joint_data_tensor, stacked_images)
        
        # Remove batch dimension if processing a single sample
        # predicted_trajectory shape: (K_PREDICTION_STEPS, JOINT_DOF)
        predicted_trajectory = predicted_trajectory.squeeze(0) 

        # --- 5. Action Aggregation (Placeholder) ---
        # This is where you decide how to use the predicted K steps to get a single action.
        # Common methods:
        # - Use the first predicted action: positions_to_publish = predicted_trajectory[0].cpu().numpy()
        # - Average the predicted chunk: positions_to_publish = predicted_trajectory.mean(dim=0).cpu().numpy()
        # - Temporal ensembling (more complex, involves weighted average of overlapping chunks)
        
        # For simplicity, let's use the first predicted action for now.
        positions_to_publish = predicted_trajectory[0].cpu().numpy()

        # --- 6. Publish Trajectory ---
        publish_trajectory(positions_to_publish)

        # --- Display frames (Optional) ---
        cv2.imshow('RealSense Feed', realsense_image_np)
        cv2.imshow('Bird Camera Feed', bird_image_np)

        # --- Maintain Loop Frequency ---
        elapsed_time_ms = (time.perf_counter() - loop_start_time) * 1000
        sleep_time_ms = target_interval_ms - elapsed_time_ms

        if sleep_time_ms > 0:
            time.sleep(sleep_time_ms / 1000.0)
        # else:
            # print(f"Warning: Loop took too long ({elapsed_time_ms:.2f}ms), couldn't maintain {INFERENCE_FPS}Hz.")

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