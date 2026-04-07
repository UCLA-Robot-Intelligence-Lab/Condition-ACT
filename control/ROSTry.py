#!/usr/bin/env python
# This line tells the OS to execute the script using the python interpreter

import rospy
# Import necessary message types
from sensor_msgs.msg import JointState # For receiving joint state feedback
from signal_arm.msg import arm_control,control# For sending commands and receiving motor status

# --- Global Variables (Optional but can be useful for callbacks) ---
# Store the latest joint positions received from feedback
latest_joint_positions = []
joint_names = []

# --- Callback Functions for Subscribed Topics ---
# These functions are called automatically when a message is received on the subscribed topic

def joint_states_callback(msg):
    """
    Callback function for receiving robot arm joint state feedback.
    Processes the sensor_msgs/JointState message and stores the latest positions.
    """
    global latest_joint_positions, joint_names
    # Ensure the lists are of the same length before processing
    if len(msg.name) == len(msg.position):
        joint_names = msg.name # Store joint names
        latest_joint_positions = msg.position # Store the latest positions
        # rospy.loginfo("Received Joint States - Positions Updated.")
    else:
        rospy.logwarn("Received JointState message with inconsistent name/position lengths.")


def arm_status_callback(msg):
    """
    Callback function for receiving robot arm motor status feedback.
    Processes the signal_arm/status_stamped message.
    """
    # Example: Print status names and motor errors
    if len(msg.status.name) == len(msg.status.motor_errors):
        # rospy.loginfo("  Status Data:")
        # for name, error in zip(msg.status.name, msg.status.motor_errors):
            # rospy.loginfo(f"    Status Name: {name}, Motor Error: {error}")
        pass # Process the status data here (e.g., check for errors)
    else:
         rospy.logwarn("Received status_stamped message with inconsistent list lengths.")

def get_joint_states_slave_left(timeout=1.0):
    """
    Waits for and returns the latest JointState message from /joint_states_slave_left.

    Args:
        timeout (float): The maximum time to wait for a message in seconds.

    Returns:
        sensor_msgs.msg.JointState or None: The latest JointState message if received
                                             within the timeout, otherwise None.
    """
    rospy.loginfo(f"Waiting for JointState message from /joint_states_slave_left with timeout {timeout}s...")
    try:
        # rospy.wait_for_message is a blocking call that subscribes, waits,
        # returns the message, and then unsubscribes.
        msg = rospy.wait_for_message('/joint_states_slave_right', JointState, timeout=timeout)
        rospy.loginfo("Received JointState message from /joint_states_slave_left.")
        return msg
    except rospy.ROSException as e:
        rospy.logwarn(f"Timeout or error waiting for JointState message: {e}")
        return None

# --- Main Control Function ---
def control_arm(target_pos = None,target_vel = None):
    """
    Main function to initialize the ROS node, set up publishers/subscribers,
     and run the control loop to move the arm to a target position.
    """
    # Initialize the ROS node.
    rospy.init_node('arm_controller_to_target', anonymous=True)
    rospy.loginfo("ROS Arm Controller Node Initialized.")

    # --- Publishers ---
    # Create a publisher to send commands to the arm.
    # Topic name: '/arm_joint_command_host_left' (adjust if controlling a different arm)
    # Message type: arm_control from the signal_arm package
    command_publisher = rospy.Publisher('/arm_joint_command_slave_right', arm_control, queue_size=10)
    rospy.loginfo(f"Publisher created for topic: {command_publisher.name}")


    # --- Subscribers ---
    # Create a subscriber to receive joint state feedback.
    # This is important to get the arm's current position for incremental movement.
    rospy.Subscriber('/joint_states_slave_right', JointState, joint_states_callback)
    rospy.loginfo("Subscriber created for topic: /joint_states_slave_right")

    # Subscriber for arm status (optional, uncomment if needed)
    # rospy.Subscriber('/arm_status_host_left', status_stamped, arm_status_callback)
    # rospy.loginfo("Subscriber created for topic: /arm_status_host_left (commented out)")


    # --- Control Loop Rate ---
    rate = rospy.Rate(50) # Increased rate slightly for smoother movement (e.g., 50 Hz)


    # --- Wait for Connections and Initial Joint State ---
    rospy.loginfo("Waiting for publisher/subscriber connections and initial joint state...")
    # Wait for the publisher to connect AND for the first joint state message to be received
    # This ensures we have a starting position before calculating steps.
    timeout_sec = 5.0 # Timeout after 5 seconds
    start_time = rospy.Time.now()
    while (rospy.Time.now() - start_time).to_sec() < timeout_sec and not rospy.is_shutdown():
        if command_publisher.get_num_connections() > 0 and latest_joint_positions:
            rospy.loginfo("Connections established and initial joint state received.")
            break
        rospy.sleep(0.1) # Check every 0.1 seconds

    if not latest_joint_positions:
        rospy.logerr("Failed to receive initial joint state within timeout. Exiting.")
        return # Exit the function if initial state is not available


    # --- Define Target Position ---
    # The target position for each joint. Make sure the length matches the number of joints.
    # Based on your previous example, assuming 6 joints.
    if target_pos is None:
        target_position = [-0.11, 0.0, 0.0, 0.6, -0.33, 0.4,0.06] # Example target position
    else:
        target_position = target_pos

    if target_vel is None:
        target_velocity = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0,0.0] # Example target velocity
    else:
        target_position = target_vel


    # --- Calculate Movement Steps ---
    steps = 200 # Number of control cycles to reach the target position (adjust for speed)
    # Calculate the increment for each joint per step
    step_increment = [(target - current) / steps for target, current in zip(target_position, latest_joint_positions)]

    rospy.loginfo(f"Moving arm to target position: {target_position} over {steps} steps.")

    # --- Main Control Loop ---
    for step in range(steps):
        if rospy.is_shutdown():
            break # Exit loop if ROS is shutting down

        # Create an instance of the arm_control message
        command_msg = arm_control()

        # Populate the message header with the current timestamp
        command_msg.header.stamp = rospy.Time.now()
        # Optionally set frame_id if needed by the driver
        # command_msg.header.frame_id = 'base_link' # Or the arm's base frame

        # --- Populate Command Fields ---
        # Calculate the desired position for this step
        current_desired_position = [current + increment * (step + 1) for current, increment in zip(latest_joint_positions, step_increment)]

        command_msg.p_des = current_desired_position # Set desired positions
        command_msg.v_des = [0.0] * len(command_msg.p_des) # Example desired velocities (zeros or calculated)
        command_msg.t_ff = [0.2] * len(command_msg.p_des) # Example feedforward torques (zeros or calculated)

        # Example Gains (replace with tuned values)
        command_msg.kp = [5.0] * len(command_msg.p_des) # Assuming kp/kd are per-joint arrays
        command_msg.kd = [0.0] * len(command_msg.p_des)  # Check the arm_control message definition

        # Example Control Mode (CRITICAL: Refer to driver documentation for correct values)
        # mode = 1 is an example; it might mean position control.
        # command_msg.mode = 0

        # --- Publish the Command ---
        command_publisher.publish(command_msg)

        # Log the current step and desired position (optional, useful for debugging)
        # rospy.loginfo(f"Step {step+1}/{steps}: Publishing p_des={current_desired_position}")


        # --- Maintain Loop Rate ---
        rate.sleep() # Wait to maintain the desired loop rate

    # After the loop finishes, the arm should be at or near the target position.
    rospy.loginfo("Movement sequence finished.")

    # You might want to publish the final target position one more time
    # to ensure the arm holds that position.
    if not rospy.is_shutdown():
        final_command_msg = arm_control()
        final_command_msg.header.stamp = rospy.Time.now()
        final_command_msg.p_des = target_position
        final_command_msg.v_des = [0.0] * len(target_position)
        final_command_msg.t_ff = [0.5] * len(target_position)
        final_command_msg.kp = [5.0] * len(target_position)
        final_command_msg.kd = [0.0] * len(target_position)
        #final_command_msg.mode = 0 # Keep the same mode
        command_publisher.publish(final_command_msg)
        rospy.loginfo("Published final target position command.")
        rospy.sleep(1.0) # Give it a moment to send


    # --- Keep the node alive if needed (e.g., to process feedback) ---
    # If you want the node to continue running after sending the trajectory
    # to keep processing feedback or wait for further commands, you can add:
    # rospy.spin()
    # If the node's only purpose is to send this one trajectory and exit,
    # then the function will simply return after the loop.


    rospy.loginfo("Node finished execution.")


# --- Script Entry Point ---
if __name__ == '__main__':
    # This block is executed when the script is run directly.
    ##while(1):
    try:
            # Call the main control function
        control_arm() #uncomment it when you want to test control
            #print(get_joint_states_slave_left())
    except rospy.ROSInterruptException:
            # Catch an exception that is raised when the node receives a shutdown signal.
        rospy.loginfo("ROS Interrupt Exception caught.")
    except Exception as e:
            # Catch any other unexpected exceptions.
        rospy.logerr(f"An unexpected error occurred: {e}")

    rospy.loginfo("Script finished.")

