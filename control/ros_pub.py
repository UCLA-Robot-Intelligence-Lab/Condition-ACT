#!/usr/bin/env python3
import rospy
from sensor_msgs.msg import JointState

def publish_trajectory(trajectory,
                       vel_list,
                       joint_names=None,
                       frame_id='world',
                       rate_hz=50,           # 250 Hz ≈ 4 ms per msg
                       topic='/arm_joint_target_position',
                       queue_size=1000):
    """
    Publish a sequence of joint-position targets at high frequency.

    Parameters
    ----------
    trajectory : Iterable[N][6]
        A sequence whose i-th element is a 6-element list/array of joint angles
        (rad or deg—whatever your controller expects) for time step i.
    vel_list : Iterable[N][6]
        A sequence whose i-th element is a 6-element list/array of joint velocities
        (rad or deg—whatever your controller expects) for time step i.
    joint_names : list[str], optional
        Names of the six joints.  Defaults to ['joint1', …, 'joint6'].
    frame_id : str, optional
        TF frame for header; default 'world'.
    rate_hz : float, optional
        Publish frequency in Hertz.  Use the highest rate your controller and
        network can reliably handle.
    topic : str, optional
        ROS topic to publish to.
    queue_size : int, optional
        Publisher queue size.  Keep it large for bursty traffic.
    """
    if joint_names is None:
        joint_names = [f'joint{i}' for i in range(1, 7)]

    rospy.init_node('trajectory_publisher', anonymous=True)
    pub   = rospy.Publisher(topic, JointState, queue_size=queue_size)
    rate  = rospy.Rate(rate_hz)

    msg               = JointState()
    msg.name          = joint_names
    msg.velocity      = []          # NOTE From Yike: Currently set to 0. But there does exists paper saying velocity is something to reference
    msg.effort        = []
    msg.header.frame_id = frame_id

    seq = 0
    for positions in trajectory:
        if rospy.is_shutdown():
            break

        # ── populate message ────────────────────────────────────────────────
        msg.header.seq   = seq
        msg.header.stamp = rospy.Time.now()
        msg.position     = positions
        # ────────────────────────────────────────────────────────────────────
        pub.publish(msg)
        rate.sleep()
        seq += 1

    rospy.loginfo(f'Published {seq} JointState messages to {topic} at {rate_hz} Hz')

# ---------------------------------------------------------------------------#
# Example usage (uncomment to run directly):
#
# if __name__ == '__main__':
#     import numpy as np
#     # 1-second, 250-step trajectory that drives joint1 from 0 → 0.5 rad
#     steps = 250
#     traj = np.zeros((steps, 6))
#     traj[:, 0] = np.linspace(0.0, 0.5, steps)
#     try:
#         publish_trajectory(traj, rate_hz=250)
#     except rospy.ROSInterruptException:
#         pass
