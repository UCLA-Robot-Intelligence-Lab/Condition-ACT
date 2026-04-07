#!/usr/bin/env python
# This line tells the OS to execute the script using the python interpreter

import rospy
# Import the JointState message type
from sensor_msgs.msg import JointState
import numpy as np

sampling_interval = 30 # Currently at 30Hz

# Global variable to store the last received joint state message
last_joint_state_msg = None

def slave_left_joint_states_callback(msg):
    """
    Callback function for receiving robot arm joint state feedback for slave_left.
    Samples the data and stores it in an HDF5 file.
    """
    global last_joint_state_msg # Declare that we are using the global variable
    last_joint_state_msg = msg # Store the entire message

    current_time = msg.header.stamp.to_sec() # Get the timestamp of the message in seconds
    # You can process msg.position and msg.velocity here if needed
    # msg.position
    # msg.velocity


def get_current_slave_left_positions():
    """
    Returns the joint positions from the last received JointState message for slave_left.
    Returns None if no message has been received yet.
    """
    global last_joint_state_msg
    if last_joint_state_msg is not None:
        return (last_joint_state_msg.position,last_joint_state_msg.velocity)
    else:
        rospy.logwarn("No slave_left joint state message received yet.")
        return None

def joint_state_listener():
    """
    Initializes the ROS node, sets up the subscriber, opens the HDF5 file,
    and keeps the node running to listen for messages.
    """
    # Initialize the ROS node.
    rospy.init_node('slave_left_joint_state_recorder', anonymous=True)
    rospy.loginfo("ROS Slave Left Joint State Recorder Node Initialized.")

    rospy.Subscriber('/joint_states_slave_left', JointState, slave_left_joint_states_callback)
    rospy.loginfo("Subscriber created for topic: /joint_states_slave_left")

    # --- Keep Node Alive ---
    # rospy.spin() enters a loop that keeps the node alive and allows the
    # callback functions to be executed when messages are received.
    rospy.loginfo("Node is spinning and listening for messages...")

    # Example of how to call the new function to get positions
    # You would typically call this from another part of your code
    # that needs the current joint positions, or in a loop.
    # For demonstration, let's call it after a short delay.
    rospy.sleep(1.0) # Give some time for a message to arrive
    current_positions = get_current_slave_left_positions()
    if current_positions is not None:
        rospy.loginfo(f"Current slave_left joint positions: {current_positions}")
    else:
        rospy.loginfo("Still waiting for slave_left joint state messages...")


    # rospy.spin()

    # This part is reached when rospy.spin() exits (e.g., node shutdown)
    # rospy.loginfo("Node finished spinning.")

# If you run this script directly, the joint_state_listener function will be called.
if __name__ == '__main__':
    try:
        joint_state_listener()
    except rospy.ROSInterruptException:
        pass