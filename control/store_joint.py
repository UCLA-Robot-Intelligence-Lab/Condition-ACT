#!/usr/bin/env python
# This line tells the OS to execute the script using the python interpreter

import rospy
# Import the JointState message type
from sensor_msgs.msg import JointState
import h5py # Import the h5py library for HDF5 file operations
import numpy as np # Import numpy for array handling
import os # Import os for path manipulation

# --- Global Variables ---
# HDF5 file handle
hdf5_file = None
# HDF5 dataset handles
positions_dset = None
velocities_dset = None
timestamps_dset = None
joint_names_dset = None

# Sampling parameters
sampling_frequency = 50.0 # Desired sampling frequency in Hz
sampling_interval = 1.0 / sampling_frequency # Time interval between samples in seconds
last_sampled_time = 0.0 # To keep track of the last time a message was sampled

# File path for the HDF5 file
# You can change this path and filename
# Using a timestamp in the filename is a good practice to avoid overwriting
# hdf5_file_path = os.path.join(os.path.expanduser("~"), "ros_data", f"slave_left_joint_states_{rospy.Time.now().secs}.hdf5")
hdf5_file_path = os.path.join(os.path.expanduser("~"), "ros_data", f"slave_left_joint_states_Try.hdf5")

# Flag to indicate if joint names have been stored
joint_names_stored = False
num_joints = 0 # To store the number of joints once known


# --- Callback Function ---
# This function is called every time a new message is received on the subscribed topic

def slave_left_joint_states_callback(msg):
    """
    Callback function for receiving robot arm joint state feedback for slave_left.
    Samples the data and stores it in an HDF5 file.
    """
    global hdf5_file, positions_dset, velocities_dset, timestamps_dset, \
           last_sampled_time, joint_names_stored, joint_names_dset, num_joints

    current_time = msg.header.stamp.to_sec() # Get the timestamp of the message in seconds

    # Check if enough time has passed since the last sampled message
    if current_time - last_sampled_time >= sampling_interval:
        last_sampled_time = current_time # Update the last sampled time

        # Ensure the HDF5 file and datasets are open
        if hdf5_file is None:
            rospy.logerr("HDF5 file is not open. Cannot save data.")
            return

        # Ensure consistent data length
        if len(msg.position) != len(msg.velocity) or (num_joints > 0 and len(msg.position) != num_joints):
             rospy.logwarn(f"Received JointState message with inconsistent data lengths ({len(msg.position)} pos, {len(msg.velocity)} vel). Skipping.")
             return

        # Store the number of joints if it's the first sampled message
        if num_joints == 0:
            num_joints = len(msg.position)
            rospy.loginfo(f"Detected {num_joints} joints. Initializing HDF5 datasets.")
            try:
                 # Create resizable datasets once the number of joints is known
                 # maxshape=(None, num_joints) allows appending rows (time steps)
                 positions_dset = hdf5_file.create_dataset('positions', shape=(0, num_joints), maxshape=(None, num_joints), dtype='float32', chunks=True)
                 velocities_dset = hdf5_file.create_dataset('velocities', shape=(0, num_joints), maxshape=(None, num_joints), dtype='float32', chunks=True)
                 timestamps_dset = hdf5_file.create_dataset('timestamps', shape=(0,), maxshape=(None,), dtype='float64', chunks=True)
                 # Store joint names once
                 joint_names_dset = hdf5_file.create_dataset('joint_names', data=np.array(msg.name, dtype='S')) # Store as fixed-length strings (bytes)
                 joint_names_stored = True
                 rospy.loginfo("HDF5 datasets created.")
            except Exception as e:
                 rospy.logerr(f"Error creating HDF5 datasets: {e}")
                 # Close the file if dataset creation failed
                 close_hdf5_file()
                 return


        # Append data to the datasets
        try:
            # Resize datasets to accommodate new data
            current_size = timestamps_dset.shape[0]
            positions_dset.resize((current_size + 1, num_joints))
            velocities_dset.resize((current_size + 1, num_joints))
            timestamps_dset.resize((current_size + 1,))

            # Write the new data
            positions_dset[current_size, :] = msg.position
            velocities_dset[current_size, :] = msg.velocity
            timestamps_dset[current_size] = current_time

            # rospy.loginfo(f"Sampled and stored data at time: {current_time:.4f}")

        except Exception as e:
            rospy.logerr(f"Error appending data to HDF5 datasets: {e}")
            # Attempt to close the file on error
            close_hdf5_file()


# --- HDF5 File Handling Functions ---

def open_hdf5_file():
    """
    Opens or creates the HDF5 file and prepares datasets.
    """
    global hdf5_file, positions_dset, velocities_dset, timestamps_dset, joint_names_dset

    # Create directory if it doesn't exist
    data_dir = os.path.dirname(hdf5_file_path)
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
        rospy.loginfo(f"Created data directory: {data_dir}")

    try:
        # Open the HDF5 file in write mode ('w').
        # Use 'a' mode if you want to append to an existing file instead of overwriting.
        hdf5_file = h5py.File(hdf5_file_path, 'w')
        rospy.loginfo(f"HDF5 file opened: {hdf5_file_path}")

        # Datasets will be created in the callback once the number of joints is known.

    except Exception as e:
        rospy.logerr(f"Error opening HDF5 file: {e}")
        # Set file handle to None if opening failed
        hdf5_file = None


def close_hdf5_file():
    """
    Closes the HDF5 file if it is open.
    This function is called when the node is shutting down.
    """
    global hdf5_file
    if hdf5_file is not None:
        try:
            hdf5_file.close()
            rospy.loginfo(f"HDF5 file closed: {hdf5_file_path}")
        except Exception as e:
            rospy.logerr(f"Error closing HDF5 file: {e}")
        finally:
            hdf5_file = None # Ensure the handle is None after trying to close


# --- Main Listener Function ---
def joint_state_listener():
    """
    Initializes the ROS node, sets up the subscriber, opens the HDF5 file,
    and keeps the node running to listen for messages.
    """
    # Initialize the ROS node.
    rospy.init_node('slave_left_joint_state_recorder', anonymous=True)
    rospy.loginfo("ROS Slave Left Joint State Recorder Node Initialized.")

    # --- Open HDF5 File ---
    open_hdf5_file()
    # If file opening failed, exit the node
    if hdf5_file is None:
        rospy.logerr("Failed to open HDF5 file. Exiting node.")
        return


    # --- Set up Shutdown Hook ---
    # Register the close_hdf5_file function to be called when the node is shutting down.
    rospy.on_shutdown(close_hdf5_file)
    rospy.loginfo("Shutdown hook registered for HDF5 file closure.")


    # --- Subscriber ---
    # Create a subscriber to the /joint_states_slave_left topic.
    rospy.Subscriber('/joint_states_slave_left', JointState, slave_left_joint_states_callback)
    rospy.loginfo("Subscriber created for topic: /joint_states_slave_left")

    # --- Keep Node Alive ---
    # rospy.spin() enters a loop that keeps the node alive and allows the
    # callback functions to be executed when messages are received.
    rospy.loginfo("Node is spinning and listening for messages...")
    rospy.spin()

    # This part is reached when rospy.spin() exits (e.g., node shutdown)
    rospy.loginfo("Node finished spinning.")


# --- Script Entry Point ---
if __name__ == '__main__':
    # This block is executed when the script is run directly.
    try:
        # Call the main listener function
        joint_state_listener()
    except rospy.ROSInterruptException:
        # Catch an exception that is raised when the node receives a shutdown signal (like Ctrl+C).
        rospy.loginfo("ROS Interrupt Exception caught. Node shutting down.")
    except Exception as e:
        # Catch any other unexpected exceptions.
        rospy.logerr(f"An unexpected error occurred: {e}")

    rospy.loginfo("Script finished.")
