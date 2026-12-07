import re
import os
import json
import random
import datetime

# Third-party libraries
import cv2
import numpy as np
from cv_bridge import CvBridge, CvBridgeError

# ROS
import rospy
import message_filters
from std_srvs.srv import Trigger
from std_msgs.msg import String, Bool
from visualization_msgs.msg import Marker
from sensor_msgs.msg import Image, PointCloud2
from geometry_msgs.msg import Point, PoseStamped

# Typing and dataclasses
from typing import List, Dict, Any

# Local imports
from . import VQA
from .llm_utlis import LLM
from .math_pars import get_result
from .grounded_sam import GroundedSAM
from .geom_utils import RealPoint, get_dims_and_pos, plane_fitting, project_point_to_plane, get_normalized_normal_vector
from .point_cloud_utils import point_cloud_to_numpy, numpy_to_point_cloud, store_point_cloud, save_single_point_as_sphere, store_seg_point_cloud

# Constants
CAMERA_FRAME = "talos_head_camera_color_optical_frame"
IS_DEBUG = True


# global variable to emulate mutex
mutex_lock = False


class Conv2Contact:
    def __init__(self, use_gpt: bool = True, llm_path: str = "models/Meta-Llama-3.1-8B-Instruct-Q8_0.gguf") -> None:
        self.debug = IS_DEBUG
        self.previous_point = None
        self.template = "Llama-3"
        self.use_gpt = use_gpt
        self.llm_path = llm_path
        self.previous_contact_surface = None
        self.interaction_id = 0


        # Debugging stuff
        if self.debug:
            self.setup_debug_path()

        # Grasp pose variable (to avoid service)
        self.grasp_pose = None
        self.current_surface = None

        # Orbbec stuff
        self.cur_image_ros = None
        self.cur_image_cv = None
        self.cur_pc_ros = None
        self.cur_point_cloud_np = None

        # LLMs VLMs WhateverMs
        self.cur_prompt = None
        self.load_models()

        # ROS stuff
        self.init_subscribers()
        self.init_publishers()
        self.bridge = CvBridge()


    def setup_debug_path(self):
        # Set up the debug path and update it with the current interaction id
        if not os.path.exists("debug/"):
            os.makedirs("debug/")
        # Create a folder with the format YY-MM-DD-HH-MM inside debug
        folder_name = "debug/" + datetime.datetime.now().strftime("%Y-%m-%d-%H-%M")
        self.debug_path = folder_name

        if not os.path.exists(self.debug_path):
            os.makedirs(self.debug_path)

        # Update the debug path with the current interaction id
        self.debug_path += f"/{self.interaction_id}"

        if not os.path.exists(self.debug_path):
            os.makedirs(self.debug_path)

        self.interaction_id += 1

    def init_subscribers(self):
        # Orbecc's camera and point cloud
        self.image_sub = rospy.Subscriber(
            '/talos_head_camera/color/image_raw', Image, self.image_callback)
        self.pc_sub = rospy.Subscriber(
            '/talos_head_camera/depth_registered/points', PointCloud2, self.pc_callback)
        # Dummy subscriber to sync the messages (on demand speaking)
        self.prompt_sub = rospy.Subscriber(
            '/streamdeck/init_words_to_contact', String, self.predict_callback)
        # Grasp pose subscriber (avoiding the service)
        self.grasp_sub = rospy.Subscriber(
            '/grasp_net/pose', PoseStamped, self.grasp_callback)
        # Reachability subscriber (avoiding the service)
        self.reachability_sub = rospy.Subscriber(
            '/inria_controller/check_reach_result', Bool, self.reachability_callback)

        # Handle camera movement
        # self.actual_point_sub = rospy.Subscriber('/inria_controller/hand_pose_in_cam', PoseStamped, self.update_previous_point)

    def init_publishers(self):
        # Point Cloud of segmented object to be grasped (used by graspnet)
        self.pub_pc_obj_grasp = rospy.Publisher(
            '/grasp/point_cloud/object', PointCloud2, queue_size=10, latch=True)
        # User confirmed publisher (To activate the control module)
        self.pub_bool_user_confirmed = rospy.Publisher(
            '/words_to_contact/user_confirmed', Bool, queue_size=10, latch=True)
        # Pose publishers (Right and Left hand)
        self.pub_pose_right = rospy.Publisher(
            '/words_to_contact/right_hand/pose', PoseStamped, queue_size=10, latch=True)
        self.pub_pose_left = rospy.Publisher(
            '/words_to_contact/left_hand/pose', PoseStamped, queue_size=10, latch=True)
        # Speech generator publisher, to talk to the user
        self.pub_string_tts = rospy.Publisher(
            '/tts/text', String, queue_size=10, latch=True)
        # Reachability publisher (To check if the pose is reachable)
        self.pub_pose_left_reachability = rospy.Publisher(
            '/words_to_contact/check_reach_pose/left', PoseStamped, queue_size=10, latch=True)
        self.pub_pose_right_reachability = rospy.Publisher(
            '/words_to_contact/check_reach_pose/right', PoseStamped, queue_size=10, latch=True)
        # If the end effector is the right hand
        self.pub_bool_is_right = rospy.Publisher(
            '/words_to_contact/is_right', Bool, queue_size=10, latch=True)

        if self.debug:
            # All these are just for vizualization and debugging in Rviz
            self.pc_surface_pub = rospy.Publisher(
                '/debug/point_cloud/surface', PointCloud2, queue_size=10, latch=True)
            self.pc_plane_pub = rospy.Publisher(
                '/debug/point_cloud/plane', PointCloud2, queue_size=10, latch=True)
            self.marker_bc_pub = rospy.Publisher(
                '/debug/poin_cloud/bounding_cube', Marker, queue_size=10, latch=True)
            self.marker_target_pub = rospy.Publisher(
                '/debug/marker/target', Marker, queue_size=10, latch=True)
            self.marker_projected_target_pub = rospy.Publisher(
                '/debug/marker/projected_target', Marker, queue_size=10, latch=True)
            self.pc_obj_pub = rospy.Publisher(
                '/debug/point_cloud/object', PointCloud2, queue_size=10, latch=True)

    def load_models(self):
        self.vqa = VQA(use_gpt=True)
        self.sam = GroundedSAM(debug=self.debug, debug_path=self.debug_path)
        self.llm = LLM()
        # Segment Anything Model
        rospy.loginfo("Models loaded")

    def image_callback(self, image: Image):
        if not mutex_lock:
            self.cur_image_ros = image
            # Convert to cv2 image
            try:
                cv_image = self.bridge.imgmsg_to_cv2(image, "bgr8")
                # to rgb
                self.cur_image_cv = cv2.cvtColor(cv_image, cv2.COLOR_BGR2RGB)
            except CvBridgeError as e:
                print(e)

    def pc_callback(self, point_cloud: PointCloud2):
        if not mutex_lock:
            self.cur_pc_ros = point_cloud
            # Convert to numpy array
            self.cur_point_cloud_np = point_cloud_to_numpy(point_cloud)

    def grasp_callback(self, msg: PoseStamped):
        # This is a callback to avoid the service
        self.grasp_pose = msg

    def predict_callback(self, dummy_prompt: String):

        while self.cur_image_cv is None or self.cur_point_cloud_np is None:
            rospy.loginfo("Waiting for image and point cloud")
            pass

        # keep in mind that dummy prompt is only used to sync the messages on demand
        # Call the Whisper ASR serviceservice
        # Wait until the service is available
        # rospy.wait_for_service("whisper_asr")
        # try:
        #     whisper_service = rospy.ServiceProxy("whisper_asr", Trigger)
        #     response = whisper_service()
        #     if response.success:
        #         prompt = response.message
        #         rospy.loginfo(f"Transcription Result: {prompt}")
        #     else:
        #         rospy.logerr("Whisper ASR service call failed!")
        # except rospy.ServiceException as e:
        #     rospy.logerr(f"Service call failed: {e}")
        rospy.logwarn("USING PROMPT FROM TEXT")
        prompt = dummy_prompt.data
        self.thought_process = "Your though process so far was:"

        if self.debug:
            rospy.logwarn("Received Image, Point Cloud and Prompt")
        global mutex_lock
        mutex_lock = True
        # store the image
        cv2.imwrite(f"{self.debug_path}/image.png",
                    cv2.cvtColor(self.cur_image_cv, cv2.COLOR_RGB2BGR))
        ir = self.information_retrieval(f"{self.debug_path}/image.png", prompt)
        if self.debug:
            # store the json response
            with open(f"{self.debug_path}/ir.json", "w") as f:
                json.dump(ir, f)

        # First things first, we should let our talos client know about the end effector
        eef = ir["end_effector"].lower()
        self.pub_bool_is_right.publish(
            True) if eef == "right_hand" else self.pub_bool_is_right.publish(False)

        self.thought_process += " " + ir["chain_of_thought"]

        if self.debug:
            # store image as rgb
            cv2.imwrite(f"{self.debug_path}/image.png",
                        cv2.cvtColor(self.cur_image_cv, cv2.COLOR_RGB2BGR))
            # store the json response
            with open(f"{self.debug_path}/ir.json", "w") as f:
                json.dump(ir, f)

            # store the scene
            store_point_cloud(self.cur_point_cloud_np, self.cur_image_cv,
                              "scene", self.debug_path)

        if not ir["user_confirmed"]:
            # Don't activate the control module yet
            self.pub_bool_user_confirmed.publish(False)

            # No matter the task type we need to get the 3d segmentations of the object(s)
            if len(ir["objects_specified"]) >= 1:

                # get the 3d segmentation for the object
                object_3d_seg = self.sam.grounded_SAM_pc(
                    self.cur_image_cv, self.cur_point_cloud_np, ir["objects_specified"][-1])

                # get the dimensions and position of the object (To be fed on the LLM)
                obj_dims, obj_pos = get_dims_and_pos(object_3d_seg)

                # Convert the obj_dims and the object position to a string
                obj_dims_str = self.obj_str_description(
                    ir["objects_specified"][0], obj_dims, obj_pos)

                if self.debug:
                    self.publish_bounding_cube_marker_debug(obj_dims)
                    # Publish the 3d segmentation to visualize in rviz
                    self.pc_obj_pub.publish(
                        numpy_to_point_cloud(object_3d_seg))
                    # store the object point cloud to visualize in open3d
                    store_seg_point_cloud(object_3d_seg, "object", self.debug_path, [
                        0.784, 0.961, 0.929])

            elif len(ir["objects_specified"]) == 0:
                obj_dims_str = ""

            # check task type
            if ir["task_type"].lower() == "grasp":
                # Preliminaries needed: 3d segmentation of the object
                self.hand_pose = self.get_grasp_pose(object_3d_seg)
                # set this back to None to avoid the service
                self.grasp_pose = None
            elif ir["task_type"].lower() == "contact" and ir["toggle_keypoint_prediction"]:
                self.hand_pose = self.get_contact_pose(
                    ir, obj_dims_str, prompt, self.cur_image_cv, self.cur_point_cloud_np)

            reachable = "not specified end effector hence cannot check reachability"

            if eef == "right_hand":
                reachable = "ok" if self.get_reachability(
                    self.hand_pose, is_right=True) else "not ok"
                rospy.logwarn("Right hand")
                self.pub_pose_right.publish(self.hand_pose)
            elif eef == "left_hand":
                reachable = "ok" if self.get_reachability(
                    self.hand_pose, is_right=False) else "not ok"
                rospy.logwarn("Left hand")
                self.pub_pose_left.publish(self.hand_pose)
            else:
                rospy.logerr(
                    f"End effector not specified or does not exist got: {ir['end_effector']}")
            self.reachable = None

            eef = "not specified" if (ir["end_effector"].isspace() or len(
                ir["end_effector"]) == 0) else ir["end_effector"]
            summary_prompt = f"\nTask: {ir['task_type']}, Surface: {self.current_surface}, End Effector: {eef}, Reachability: {reachable}"
            summary_prompt = f"\nUser said: {prompt}, \nMetadata: {summary_prompt}"

        else:
            # if ir["user_confirmed"] activate control_module and construct the simple summary prompt
            if self.debug:
                rospy.logwarn("User confirmed")
            # Activate the control module
            self.pub_bool_user_confirmed.publish(True)
            # Clear the previous point (if any)
            self.previous_point = None

            # The summary prompt this time is simpler
            summary_prompt = "User said: " + prompt

        mutex_lock = False

        if self.debug:
            # store the instruction
            with open(f"{self.debug_path}/summary_prompt.json", "w") as f:
                json.dump({"instruction": summary_prompt}, f)

            rospy.logerr("Summary Prompt: " + summary_prompt)

        summary_prompt = self.thought_process + " " + summary_prompt

        # Make Talos talk :D
        self.robot_to_human(summary_prompt)
        # self.update_debug_path()
        self.setup_debug_path()

    def obj_str_description(self, obj_name: str, obj_dims: np.array, obj_pos: np.array) -> str:
        # remember that if the origin axis convention changed you need to change the get_dims_and_pos function
        return (f"{obj_name} has bounds "
                f"left_bound: {obj_dims[0]}, right_bound: {obj_dims[1]}, "
                f"upper_bound: {obj_dims[2]}, lower_bound: {obj_dims[3]}, "
                f"backwards_bound: {obj_dims[4]}, forwards_bound: {obj_dims[5]} "
                f"and is located at x: {obj_pos[0]:.2f}, y: {obj_pos[1]:.2f}, z: {obj_pos[2]:.2f}."
                )

    def get_contact_pose(self, ir: Dict[str, Any], obj_dims_str: str, prompt: str, cv_image: np.array, point_cloud_np: np.array) -> PoseStamped:

        self.current_surface = ir["contact_surface"]

        if self.previous_point is not None:
            instruction = f"Given that {obj_dims_str}, and that the target currently is at:  " + \
                f"x: {self.previous_point.x:.2f}, y: {self.previous_point.y:.2f}, z: {self.previous_point.z:.2f}, " + prompt
        else:
            instruction = f"Given that {obj_dims_str}, " + prompt

        if self.debug:
            # store the instruction
            with open(f"{self.debug_path}/instruction.json", "w") as f:
                json.dump({"instruction": instruction}, f)

        # Time for llm :D
        response = self.llm.predict_point(instruction)

        if self.debug:
            # store the response
            with open(f"{self.debug_path}/contact_prediction.json", "w") as f:
                json.dump(response, f)

        self.thought_process += " " + response["chain_of_thought"]

        # parse the math expressions
        # get the x, y, z values
        x = get_result(response["math_expression_x"])
        y = get_result(response["math_expression_y"])
        z = get_result(response["math_expression_z"])

        # get the 3d segmentation of the plane
        surface_3d_seg = self.sam.grounded_SAM_pc(
            cv_image, point_cloud_np, self.current_surface)

        if self.debug:
            self.pc_surface_pub.publish(
                numpy_to_point_cloud(surface_3d_seg))

        # Plane Fitting
        plane, best_eq = plane_fitting(surface_3d_seg)
        self.pc_plane_pub.publish(numpy_to_point_cloud(plane))
        projected_point = project_point_to_plane(
            RealPoint(x, y, z), best_eq)

        if self.debug:
            # store the plane point cloud
            store_seg_point_cloud(plane, "plane", self.debug_path, [
                0.784, 0.961, 0.929])
            self.publish_marker_target_debug(
                projected_point, is_projected=True)

        self.previous_point = RealPoint(
            projected_point.x, projected_point.y, projected_point.z)

        if self.debug:
            self.publish_marker_target_debug(
                RealPoint(x, y, z), is_projected=False)
            # store the predicted_point
            save_single_point_as_sphere(
                np.array([x, y, z]), "predicted_point", color=[0, 1, 0])

            # store the projected point
            save_single_point_as_sphere(np.array(
                [projected_point.x, projected_point.y, projected_point.z]), "projected_point", color=[1, 0, 0])

        return self.xyz_to_contact_pose(projected_point.x, projected_point.y, projected_point.z, best_eq)

    def xyz_to_contact_pose(self, x: float, y: float, z: float, best_eq: np.array) -> PoseStamped:
        hand_pose = PoseStamped()
        hand_pose.header.stamp = rospy.Time.now()
        hand_pose.pose.position = Point(x, y, z)
        hand_pose.header.frame_id = CAMERA_FRAME

        # IMPORTANT
        # Out convention is to give the xyz position and the normal in the xyz of the orientation
        normal = get_normalized_normal_vector(best_eq)

        # rotate the normal to the whole-body controller's frame
        R = np.array([[0.0, 0.0,  1.0],
                      [-1.0,  0.0, 0.0],
                      [0.0,  -1.0,  0.0]])
        normal = R @ normal

        # rotate the position to the whole-body controller's frame
        pos = np.array([x, y, z])
        pos = R @ pos

        # check if the dot product of the position and the normal is negative if not flip the normal
        if np.dot(pos, normal) > 0:
            normal = -normal

        hand_pose.pose.orientation.x = normal[0]
        hand_pose.pose.orientation.y = normal[1]
        hand_pose.pose.orientation.z = normal[2]
        hand_pose.pose.orientation.w = 0.0

        hand_pose.pose.position.x = pos[0]
        hand_pose.pose.position.y = pos[1]
        hand_pose.pose.position.z = pos[2]

        return hand_pose

    def get_grasp_pose(self, object_3d_seg: np.array) -> PoseStamped:
        # Dirty service avoidance TODO: replace this with a serivce (this is not debug, it's used by the graspnet node)
        self.pub_pc_obj_grasp.publish(numpy_to_point_cloud(object_3d_seg))
        # while loop to wait for the grasp pose
        while self.grasp_pose is None:
            rospy.sleep(0.1)
            if self.debug:
                rospy.logwarn("Waiting for grasp pose")

        # get the grasp pose
        return self.grasp_pose

    def update_previous_point(self, msg: PoseStamped):
        # extract the pose x, y, z from the msg
        point = np.array(
            [msg.pose.position.x, msg.pose.position.y, msg.pose.position.z])

        if self.previous_point is not None:
            # apply the rotation
            R = np.array([[0.0, 0.0,  1.0],
                          [-1.0,  0.0, 0.0],
                          [0.0,  -1.0,  0.0]])
            # go from the whole-body controller's frame to the camera frame
            point = R.transpose() @ point

            self.publish_marker_target_debug(
                RealPoint(point[0], point[1], point[2]), is_projected=False)
            rospy.sleep(5.)
        # visualize the point
        # self.previous_point = RealPoint(msg.pose.position.x, msg.pose.position.y, msg.pose.position.z)

        # apply the rotation

    def robot_to_human(self, prompt: str) -> None:
        # Function that is responsible for generating and communicating the robot's response to the user

        # Construst the user Response with the LLM
        response = self.llm.talk_to_human(prompt)
        if self.debug:
            with open(f"{self.debug_path}/robot_to_human.json", "w") as f:
                json.dump(response, f)
        string_msg = String()
        string_msg.data = response["response"]

        # Publish this that will be spoken by the TTS
        self.pub_string_tts.publish(string_msg)

    def information_retrieval(self, image_path, prompt) -> str:
        return self.vqa.predict(image_path, prompt)
        # return "table"

    def reachability_callback(self, msg):
        self.reachable = msg.data

    def get_reachability(self, pose: PoseStamped, is_right: bool = True) -> bool:
        # return True
        # if self.debug:
        rospy.logwarn(
            f"Checking reachability for {'right' if is_right else 'left'} hand")

        # # Once again avoiding the service
        self.reachable = None
        if is_right:
            self.pub_pose_right_reachability.publish(pose)
        else:
            self.pub_pose_left_reachability.publish(pose)

        # wait until the reachability is set
        counter = 0
        while self.reachable is None:
            # no op
            pass
            counter += 1
            if counter > 10:
                rospy.logerr("Reachability check timed out")
                return True

        return self.reachable

    def publish_bounding_cube_marker_debug(self, bounds):

        xmin, xmax, ymin, ymax, zmin, zmax = bounds
        marker = Marker()
        marker.header.frame_id = "map"  # Change to appropriate frame
        marker.header.stamp = rospy.Time.now()
        marker.ns = "basic_shapes"
        marker.header.frame_id = CAMERA_FRAME
        marker.id = 0
        marker.type = Marker.CUBE
        marker.action = Marker.ADD

        # Compute center of bounding box
        marker.pose.position = Point(
            (xmin + xmax) / 2.0,
            (ymin + ymax) / 2.0,
            (zmin + zmax) / 2.0
        )

        marker.pose.orientation.w = 1.0

        # Set scale (bounding box dimensions)
        marker.scale.x = xmax - xmin
        marker.scale.y = ymax - ymin
        marker.scale.z = zmax - zmin

        # Set color (RGBA)
        marker.color.r = 0.0
        marker.color.g = 1.0
        marker.color.b = 0.0
        marker.color.a = 0.5  # Semi-transparent

        marker.lifetime = rospy.Duration()

        rospy.logwarn("Publishing Bounding Cube at: center=({}, {}, {}), size=({}, {}, {})".format(
            marker.pose.position.x, marker.pose.position.y, marker.pose.position.z,
            marker.scale.x, marker.scale.y, marker.scale.z
        ))
        self.marker_bc_pub.publish(marker)

    def publish_marker_target_debug(self, point: RealPoint, is_projected: bool = False):

        marker = Marker()
        marker.header.frame_id = "map"
        marker.header.stamp = rospy.Time.now()
        marker.ns = "basic_shapes"
        marker.id = 1
        marker.type = Marker.SPHERE
        marker.header.frame_id = CAMERA_FRAME

        marker.action = Marker.ADD

        # Compute center of bounding box
        marker.pose.position = Point(
            point.x,
            point.y,
            point.z
        )
        marker.pose.orientation.w = 1.0

        # Set scale (bounding box dimensions)

        marker.scale.x = 0.05
        marker.scale.y = 0.05
        marker.scale.z = 0.05

        # Set color (RGBA)
        if is_projected:
            marker.color.r = 1.0
            marker.color.g = 0.0
            marker.color.b = 0.0
        else:
            marker.color.r = 1.0
            marker.color.g = 0.0
            marker.color.b = 1.0
        marker.color.a = 0.5  # Semi-transparent

        marker.lifetime = rospy.Duration()

        rospy.logwarn("Publishing Target at: center=({}, {}, {})".format(
            marker.pose.position.x, marker.pose.position.y, marker.pose.position.z
        ))
        if is_projected:
            self.marker_projected_target_pub.publish(marker)
        else:
            self.marker_target_pub.publish(marker)


if __name__ == "__main__":
    rospy.init_node('PointGenerator', anonymous=True)
    conv2contact = Conv2Contact(use_gpt=True)
    try:
        rospy.spin()
    except KeyboardInterrupt:
        print("Shutting down")
    cv2.destroyAllWindows()
