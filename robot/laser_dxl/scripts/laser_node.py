import rospy
import numpy as np
from geometry_msgs.msg import PoseStamped
from visualization_msgs.msg import Marker
from laser_control import Laser, look_at  # Assuming your class is in laser_control.py
from meshcat_utils import viz_transform
from math_utils import compute_yaw_pitch
from tf.transformations import quaternion_from_matrix
# Global variables
USE_CAMERA_FRAME = True
USE_VIEWER = False
CAMERA_FRAME = "talos_head_camera_color_optical_frame"
# Control the laser, or calculate the pointing pose for tiago
USE_LASER = False

class LaserNode:
    def __init__(self):
        """Initialize the ROS node, Laser system, and subscribers."""
        rospy.init_node('laser_control_node', anonymous=True)
        self.laser_system = Laser(use_viewer=USE_VIEWER, control_laser=True)

        # Buffers to hold the latest messages
        self.latest_hand_msg = None
        self.latest_laser_msg = None

        # Subscribers for the two topics
        if not USE_CAMERA_FRAME:
            rospy.logwarn("Using robot")
            self.hand_pose_sub = rospy.Subscriber("/inria_controller/hand_pose_in_world", PoseStamped,  self.hand_pose_callback)
            self.laser_pose_sub = rospy.Subscriber("/inria_controller/laser_pose_in_world", PoseStamped,  self.laser_pose_callback)
        else:
            rospy.logwarn("Using camera frame")
            self.hand_pose_sub = rospy.Subscriber("/debug/marker/projected_target", Marker, self.hand_pose_callback)
            # self.hand_pose_sub = rospy.Subscriber("/words_to_contact/left_hand/pose", PoseStamped, self.hand_pose_callback)

            # self.laser_pose_sub = rospy.Subscriber("/inria_controller/laser_pose_in_world", PoseStamped, self.laser_pose_callback)
            self.laser_pose = np.eye(4)
            self.laser_pose[0, 3] = 0.14
            self.laser_pose[1, 3] = -0.04
            self.latest_laser_msg = PoseStamped()
            self.latest_laser_msg.header.frame_id = ""
            self.latest_laser_msg.pose.position.x = self.laser_pose[0, 3]
            self.latest_laser_msg.pose.position.y = self.laser_pose[1, 3]
            self.latest_laser_msg.pose.position.z = self.laser_pose[2, 3]
            self.latest_laser_msg.pose.orientation.x = 0.0
            self.latest_laser_msg.pose.orientation.y = 0.0
            self.latest_laser_msg.pose.orientation.z = 0.0
            self.latest_laser_msg.pose.orientation.w = 1.0

        self.hand_pose_pub = rospy.Publisher("/pointing_hand/pose", PoseStamped, queue_size=10)

    def hand_pose_callback(self, msg):
        """Callback to update the latest hand pose."""
        # rospy.loginfo("Hand pose callback")
        # Convert from marker to pose stamped
        # if isinstance(msg, Marker):
        # Extract position and orientation from the marker
        msg = PoseStamped()
        msg.header = msg.header
        msg.pose.position.x = msg.pose.position.x
        msg.pose.position.y = msg.pose.position.y
        msg.pose.position.z = msg.pose.position.z
        msg.pose.orientation.x = 0.0
        msg.pose.orientation.y = 0.0
        msg.pose.orientation.z = 0.0
        msg.pose.orientation.w = 1.0
        self.latest_hand_msg = msg

    def laser_pose_callback(self, msg):
        """Callback to update the latest laser pose."""
        # print("Laser pose callback")
        self.latest_laser_msg = msg

    def process_laser_and_hand(self):
        """Process the most recent hand and laser pose messages."""

        if self.latest_hand_msg is not None and self.latest_laser_msg is not None:
            if USE_LASER:
                # Update laser base pose
                pos = np.array([self.latest_laser_msg.pose.position.x+0.08, self.latest_laser_msg.pose.position.y, self.latest_laser_msg.pose.position.z])
                quat = np.array([self.latest_laser_msg.pose.orientation.x, self.latest_laser_msg.pose.orientation.y, self.latest_laser_msg.pose.orientation.z, self.latest_laser_msg.pose.orientation.w])
                self.laser_system.pin.set_base_pose_quat(quat, pos)

                # print("Pos: ", pos)
                # Update laser target point
                target = np.array([self.latest_hand_msg.pose.position.x, self.latest_hand_msg.pose.position.y, self.latest_hand_msg.pose.position.z])

                if USE_VIEWER:
                    self.laser_system.pin.viz_target(target)

                T = look_at(self.laser_system.pin.get_eef_pose()[:3, 3], target)
                if USE_VIEWER:
                    viz_transform(self.laser_system.pin.viz, T, name="look_at")

                yaw, pitch = self.laser_system.pin.ik(T)

                self.laser_system.pin.set_positions(np.array([yaw, pitch]))
                self.laser_system.move_to_angle(np.rad2deg(yaw), np.rad2deg(pitch))

                # rospy.loginfo("Laser angles: yaw: {}, pitch: {}".format(np.rad2deg(yaw), np.rad2deg(pitch)))
            else:
                # first things first, since our camera is our zero. we will first pick a point in the line connecting our camera with our point
                # let's pick the point in the 75% of the line (0.75*z axis)
                # and we will then use this for the look at transform
                hand_TF = np.eye(4)
                hand_TF[0, 3] = self.latest_hand_msg.pose.position.x
                hand_TF[1, 3] = self.latest_hand_msg.pose.position.y
                hand_TF[2, 3] = self.latest_hand_msg.pose.position.z * 0.75


                point_TF = hand_TF
                hand_TF[2, 3] *= 1.25
                
                rospy.logwarn(hand_TF[:3, 3])
                rospy.logwarn(point_TF[:3, 3])
                # now we need to get the look at transform
                T = look_at(hand_TF[:3, 3], point_TF[:3, 3])
                # now let's publish a pose stamped message with the updated hand pose
                # we need to convert the transform to a pose stamped message
                hand_pose = PoseStamped()
                hand_pose.header.frame_id = CAMERA_FRAME
                hand_pose.header.stamp = rospy.Time.now()
                hand_pose.pose.position.x = hand_TF[0, 3]
                hand_pose.pose.position.y = hand_TF[1, 3]
                hand_pose.pose.position.z = hand_TF[2, 3]
                # let's use the orientation from the T
                # convert rotation matrix to quaternion
                quat = quaternion_from_matrix(T)
                hand_pose.pose.orientation.x = quat[0]
                hand_pose.pose.orientation.y = quat[1]
                hand_pose.pose.orientation.z = quat[2]
                hand_pose.pose.orientation.w = quat[3]

                # publish the pose
                self.hand_pose_pub.publish(hand_pose)



    def run(self):
        """Keep the node running."""
        rate = rospy.Rate(30)  # 10 Hz, adjust as necessary

        while not rospy.is_shutdown():
            # print("Running")
            # Continuously process laser and hand messages in the main thread
            self.process_laser_and_hand()

        self.laser_system.close()

if __name__ == '__main__':
    try:
        node = LaserNode()
        node.run()
    except rospy.ROSInterruptException:
        pass
