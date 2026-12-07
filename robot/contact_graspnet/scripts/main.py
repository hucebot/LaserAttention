import ros_numpy
from sensor_msgs.msg import PointCloud2
from tf2_msgs.msg import TFMessage
from geometry_msgs.msg import PoseStamped
import message_filters
import logging
import rospy
from contact_grasp_estimator import GraspEstimator
import config_utils
import os
import sys
import argparse
import numpy as np
import time
import glob
import cv2
import tensorflow.compat.v1 as tf

import tf as tf_ros
from geometry_msgs.msg import TransformStamped
from tf2_msgs.msg import TFMessage



tf.disable_eager_execution()
physical_devices = tf.config.experimental.list_physical_devices('GPU')
tf.config.experimental.set_memory_growth(physical_devices[0], True)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(BASE_DIR))
# from data import regularize_pc_point_count, depth2pc, load_available_input_data


class GraspPredictor:
    def __init__(self):

        # Build the model
        ckpt_dir = "checkpoints/scene_test_2048_bs3_hor_sigma_001"
        forward_passes = 1
        local_regions = True
        filter_grasps = True
        skip_border_objects = False

        # print("Building model")
        global_config = config_utils.load_config(ckpt_dir, batch_size=1)
        self.grasp_estimator = GraspEstimator(global_config)
        self.grasp_estimator.build_network()

        # Add ops to save and restore all the variables.
        saver = tf.train.Saver(save_relative_paths=True)

        # Create a session
        config = tf.ConfigProto()
        config.gpu_options.allow_growth = True
        config.allow_soft_placement = True
        self.sess = tf.Session(config=config)

        # Load weights
        self.grasp_estimator.load_weights(
            self.sess, saver, ckpt_dir, mode='test')

        # ROS stuff
        self.init_subscribers()
        self.init_publishers()
        self.init_broadcasters()
        self.init_synchronizers()
        self.register_callbacks()

        print("="*10)
        print("Graspnet Initialized")
        print("="*10)

    def init_subscribers(self):
        self.points_sub = message_filters.Subscriber(
            '/talos_head_camera/depth_registered/points', PointCloud2)
        self.seg_sub = message_filters.Subscriber('/grasp/point_cloud/object', PointCloud2)

    def init_broadcasters(self):
        self.tf_br = tf_ros.TransformBroadcaster()


    def init_publishers(self):
        self.pose_pub = rospy.Publisher('/grasp_net/pose', PoseStamped, queue_size=10)

    def init_synchronizers(self):
        self.ts = message_filters.ApproximateTimeSynchronizer(
            [self.points_sub, self.seg_sub], queue_size=10, slop=0.1, allow_headerless=True)

    def register_callbacks(self):
        self.ts.registerCallback(self.sync_callback)


    def publish_grasp_tf(self, grasp_pose):
        print("Grasp  Pose:\n", grasp_pose)

        self.tf_br.sendTransform((grasp_pose[0, -1], grasp_pose[1, -1], grasp_pose[2, -1]),
                                 tf_ros.transformations.quaternion_from_matrix(grasp_pose),
                                 rospy.Time.now(),
                                 "grasp",
                                 "talos_head_camera_color_optical_frame")



    def sync_callback(self, points_msg, seg_msg):
        # rospy.loginfo("Received Point Cloud and seg")

        print("Received Point Cloud")

        points_np = self.point_cloud_to_numpy(points_msg)
        seg_np = self.point_cloud_to_numpy(seg_msg)

        pc_full = points_np.reshape(-1, 3)
        pc_segments = seg_np.reshape(-1, 3)

        # the segments need to be a {dict[int, np.ndarray]}
        seg_dict = {0: pc_segments}

        # Now based on the segmentation map and the point list, we can get the graspss
        print("Predicting Grasps")
        pred_grasps_cam, scores, contact_pts, _ = self.grasp_estimator.predict_scene_grasps(self.sess, pc_full, pc_segments=seg_dict,
                                                                                            local_regions=True, filter_grasps=True, forward_passes=1)

        # Since this supports multiple objects at once we will hust get the arrays for the value at key 0
        pred_grasps_cam = pred_grasps_cam[0]
        scores = scores[0]
        contact_pts = contact_pts[0]

        # for i in range(len(pred_grasps_cam)):
        #     print("Grasp: ", i)
        #     print("Score: ", scores[i])
        #     print("Contact Points: ", contact_pts[i])
        #     print(pred_grasps_cam[i])
        #     print("="*10)

        best_grasp_index = np.argmax(scores)
        best_grasp = pred_grasps_cam[best_grasp_index]
        best_score = scores[best_grasp_index]
        best_contact_points = contact_pts[best_grasp_index]

        print(best_grasp_index)
        print(pred_grasps_cam.shape)
        # get the index of the best grasp

        # publish the best grasp as a tf
        self.publish_grasp_tf(best_grasp)
        # Save results

        # let's transform the pose
        # first 90 degree rotation around the z axis
        # then 90 degree rotation around the x axis

        # R = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
        # T_z = np.array([[0, -1, 0,0],
        #                 [1, 0, 0,0],
        #                 [0, 0, 1,0],
        #                 [0, 0, 0,1]])

        # T_x = np.array([[1, 0, 0, 0],
        #                 [0, 0, 1, 0],
        #                 [0, -1, 0, 0]
        #                 [0, 0, 0, 1]])

        TF = np.zeros((4, 4))
        TF[:3, :3] = np.array([[0.0, 0.0,  1.0],
                               [-1.0,  0.0, 0.0],
                               [0.0,  -1.0,  0.0]])
        


        R_new =  TF[:3, :3] @ best_grasp[:3, :3]
        new_pos = TF[:3, :3] @ best_grasp[:3, -1] 
        best_grasp[:3, :3] = R_new
        best_grasp[:3, -1] = new_pos

        # best_grasp = TF @ best_grasp

        print(best_grasp[:3, -1])
        # Now publish a pose stamped msg
        pose_msg = PoseStamped()
        pose_msg.header.stamp = rospy.Time.now()
        pose_msg.header.frame_id = "talos_head_camera_color_optical_frame"
        pose_msg.pose.position.x = best_grasp[0, -1]
        pose_msg.pose.position.y = best_grasp[1, -1]
        pose_msg.pose.position.z = best_grasp[2, -1]


        quat = tf_ros.transformations.quaternion_from_matrix(best_grasp)
        pose_msg.pose.orientation.x = quat[0]
        pose_msg.pose.orientation.y = quat[1]
        pose_msg.pose.orientation.z = quat[2]
        pose_msg.pose.orientation.w = quat[3]
        self.pose_pub.publish(pose_msg)


    def point_cloud_to_numpy(self, point_cloud: PointCloud2) -> np.array:
        """
        TODO: move this to utils
        Convert a ROS PointCloud2 message to a numpy array. (img_height, img_width, 3)
        """
        point_cloud_np = ros_numpy.point_cloud2.pointcloud2_to_array(
            point_cloud)
        return np.stack([point_cloud_np['x'], point_cloud_np['y'], point_cloud_np['z']], axis=-1)

        # Process the synchronized messages here
if __name__ == '__main__':
    rospy.init_node('grasp_predictor', anonymous=True)
    grasp_predictor = GraspPredictor()
    try:
        rospy.spin()
    except KeyboardInterrupt:
        print("Shutting down")
