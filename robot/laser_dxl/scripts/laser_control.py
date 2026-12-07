import sys
import time
import numpy as np
import pinocchio as pin
import meshcat.geometry as g

from dynamixel_sdk import *  # Dynamixel SDK library
from pinocchio.visualize import MeshcatVisualizer

from configs import *
from meshcat_utils import viz_transform
from math_utils import compute_yaw_pitch, AdT, angle_wrap_multi, look_at


class DxlLaser:
    """
    A class to control a Dynamixel-based laser system.
    """

    def __init__(self):
        """
        Initialize the DxlLaser object, setting up motors and enabling torque.
        """
        self.is_torque_enabled = False
        self.init_motors()

    def init_motors(self):
        """
        Initialize the motors by setting up the communication port and enabling torque.
        """
        self.portHandler = PortHandler(DEVICENAME)
        self.packetHandler = PacketHandler(PROTOCOL_VERSION)

        if not self.portHandler.openPort():
            print("[dxl:log] Failed to open port")
            sys.exit()

        if not self.portHandler.setBaudRate(BAUDRATE):
            print("[dxl:log] Failed to change baudrate")
            sys.exit()

        self.enable_torque()

    def enable_torque(self):
        """
        Enable torque for the yaw and pitch motors.
        """
        for DXL_ID in [DXL_YAW_ID, DXL_PITCH_ID]:
            print("[dxl:log] Enabling torque for motor ID:", DXL_ID)
            dxl_comm_result, dxl_error = self.packetHandler.write1ByteTxRx(
                self.portHandler, DXL_ID, ADDR_TORQUE_ENABLE, TORQUE_ENABLE
            )
            if dxl_comm_result != COMM_SUCCESS:
                print(
                    f"[dxl:log] Failed to enable torque for motor ID {DXL_ID}")
            elif dxl_error != 0:
                print(f"[dxl:log] Error enabling torque for motor ID {DXL_ID}")

        self.is_torque_enabled = True

    def disable_torque(self):
        """
        Disable torque for the yaw and pitch motors.
        """
        for DXL_ID in [DXL_YAW_ID, DXL_PITCH_ID]:
            dxl_comm_result, dxl_error = self.packetHandler.write1ByteTxRx(
                self.portHandler, DXL_ID, ADDR_TORQUE_ENABLE, TORQUE_DISABLE
            )
            if dxl_comm_result != COMM_SUCCESS:
                print(
                    f"[dxl:log] Failed to disable torque for motor ID {DXL_ID}")
            elif dxl_error != 0:
                print(
                    f"[dxl:log] Error disabling torque for motor ID {DXL_ID}")

    def move_to_angle(self, yaw_deg, pitch_deg):
        """
        Move the laser to the specified yaw and pitch angles.

        :param yaw_deg: Target yaw angle in degrees.
        :param pitch_deg: Target pitch angle in degrees.
        """
        yaw_pos = int(((yaw_deg + 150) / 300) * (YAW_MAX - YAW_MIN) + YAW_MIN)
        pitch_pos = int(((pitch_deg + 90) / 180) *
                        (PITCH_MAX - PITCH_MIN) + PITCH_MIN)

        groupSyncWrite = GroupSyncWrite(
            self.portHandler, self.packetHandler, ADDR_GOAL_POSITION, LEN_GOAL_POSITION
        )

        param_yaw = [
            DXL_LOBYTE(DXL_LOWORD(yaw_pos)),
            DXL_HIBYTE(DXL_LOWORD(yaw_pos)),
            DXL_LOBYTE(DXL_HIWORD(yaw_pos)),
            DXL_HIBYTE(DXL_HIWORD(yaw_pos)),
        ]
        if not groupSyncWrite.addParam(DXL_YAW_ID, param_yaw):
            print(
                f"[dxl:log] Failed to add parameter for motor ID {DXL_YAW_ID}")
            return

        param_pitch = [
            DXL_LOBYTE(DXL_LOWORD(pitch_pos)),
            DXL_HIBYTE(DXL_LOWORD(pitch_pos)),
            DXL_LOBYTE(DXL_HIWORD(pitch_pos)),
            DXL_HIBYTE(DXL_HIWORD(pitch_pos)),
        ]
        if not groupSyncWrite.addParam(DXL_PITCH_ID, param_pitch):
            print(
                f"[dxl:log] Failed to add parameter for motor ID {DXL_PITCH_ID}")
            return

        dxl_comm_result = groupSyncWrite.txPacket()
        if dxl_comm_result != COMM_SUCCESS:
            print(f"[dxl:log] Failed to transmit packet")

        groupSyncWrite.clearParam()

    def reset(self):
        """
        Reset the laser to its default position (yaw=0, pitch=0).
        """
        if self.is_torque_enabled:
            self.move_to_angle(0.0, 0.0)
        else:
            print("[dxl:log] Torque is not enabled. Cannot reset.")
            sys.exit(0)

    def close(self):
        """
        Disable torque and close the communication port.
        """
        self.disable_torque()
        self.portHandler.closePort()


class PinLaser:
    """
    A class for simulating a laser system using Pinocchio and Meshcat.
    """

    def __init__(self, urdf_path="models/laser_description/laser.urdf", use_viewer=True):
        """
        Initialize the PinLaser simulation model.

        :param urdf_path: Path to the URDF file describing the laser system.
        :param use_viewer: Flag to enable visualization.
        """
        mesh_dir = "models/laser_description/"
        self.model, self.collision_model, self.visual_model = pin.buildModelsFromUrdf(
            urdf_path, mesh_dir, pin.JointModelFreeFlyer())
        self.data = self.model.createData()
        self.use_viewer = use_viewer
        self.laser_eef_id = self.model.getFrameId("laser_eef")

        # since we emulate a floating base to update the base pose
        # we need the base dof [pos, quat]
        R = np.eye(3)
        quat = pin.Quaternion(R)
        self.base_q = np.array([0.0, 0.0, 0.0, quat.x, quat.y, quat.z, quat.w])
        # and the controllable dof [yaw, pitch]
        self.current_q = np.array([0.0, 0.0])
        # these two are concatenated to form the full q
        self.full_q = np.concatenate([self.base_q, self.current_q])
        print(self.model.nq)

        if self.use_viewer:
            try:
                self.viz = MeshcatVisualizer(
                    self.model, self.collision_model, self.visual_model)
                self.viz.initViewer(open=True)
                self.viz.loadViewerModel(color=[0.2, 0.2, 0.2, 1.0])
            except ImportError:
                print("Error: Meshcat not installed.")
                sys.exit(0)

    def reset(self):
        """
        Reset the simulation to its initial configuration.
        """
        self.full_q = np.array(np.concatenate([self.base_q, np.zeros(2)]))
        self.current_q = self.full_q[-2:]
        print(self.full_q)
        pin.forwardKinematics(self.model, self.data, self.full_q)
        pin.updateFramePlacements(self.model, self.data)

        if self.use_viewer:
            self.viz.display(self.full_q)

    def get_eef_pose(self) -> np.ndarray:
        """
        Compute the end-effector pose.

        :return: 4x4 transformation matrix representing the end-effector pose.
        """
        pin.forwardKinematics(self.model, self.data, self.full_q)
        pin.updateFramePlacements(self.model, self.data)
        pose = np.eye(4)
        pose[:3, 3] = self.data.oMf[self.laser_eef_id].translation
        pose[:3, :3] = self.data.oMf[self.laser_eef_id].rotation
        return pose

    def set_positions(self, q: np.ndarray):
        """
        Set the joint positions of the laser system.

        :param q: Joint angles in radians.
        """

        self.full_q = np.concatenate([self.base_q, q])
        self.current_q = q

        pin.forwardKinematics(self.model, self.data, self.full_q)
        pin.updateFramePlacements(self.model, self.data)

        if self.use_viewer:
            self.viz.display(self.full_q)

    def viz_target(self, target_translation: np.ndarray, target_radius: float = 0.04):
        if self.use_viewer:
            self.viz.viewer["sphere"].set_object(
                g.Sphere(target_radius),
                g.MeshLambertMaterial(color=0xff22dd, reflectivity=0.8)
            )
            target_transform = np.eye(4)
            target_transform[:3, 3] = target_translation
            # print("Target transform: ", target_transform)
            self.viz.viewer["sphere"].set_transform(target_transform)
        else:
            print("Viewer not initialized. Cannot visualize target.")

    def ik(self, target_pose: np.ndarray, max_iter: int = 1000, min_error: float = 1e-6):
        cur_q = self.current_q
        for _ in range(max_iter):
            self.set_positions(cur_q)
            eef_pose = self.get_eef_pose()
            Ad_tf = AdT(eef_pose)
            error_in_body_frame = pin.log(
                np.linalg.inv(eef_pose) @ target_pose).vector

            error_in_world_frame = Ad_tf @ error_in_body_frame

            ferror = np.linalg.norm(error_in_world_frame)
            if ferror < min_error:
                break

            jac = pin.computeFrameJacobian(
                self.model, self.data, self.full_q, self.laser_eef_id, pin.LOCAL_WORLD_ALIGNED)
            # jet only the jac for the last two joints
            jac = jac[:, -2:]
            jac_pinv = np.linalg.pinv(jac)

            delta_pos = jac_pinv @ error_in_world_frame

            for i in range(delta_pos.shape[0]):
                if delta_pos[i] > np.pi / 4:
                    delta_pos[i] = np.pi / 4
                elif delta_pos[i] < -np.pi / 4:
                    delta_pos[i] = -np.pi / 4

            cur_q = cur_q + delta_pos

        cur_q = angle_wrap_multi(cur_q)
        self.set_positions(cur_q)

        return cur_q

    def set_base_pose(self, pose: np.ndarray):
        """
        Set the base pose of the laser system.

        :param pose: 4x4 transformation matrix representing the base pose.
        """

        # Convert the rotation matrix to quaternion + translation
        q = pin.Quaternion(pose[:3, :3])
        q = np.array([q.x, q.y, q.z, q.w])
        t = pose[:3, 3]

        self.base_q = np.concatenate([t, q])
        self.full_q = np.concatenate([self.base_q, self.current_q])
        self.set_positions(self.current_q)

    def set_base_pose_quat(self, quat: np.array, pos: np.array):
        """
        Set the base pose of the laser system.

        :param quat: Quaternion representing the base orientation.
        :param pos: Position of the base.
        """
        self.base_q = np.concatenate([pos, quat])
        self.full_q = np.concatenate([self.base_q, self.current_q])
        self.set_positions(self.current_q)

class Laser:
    """
    A high-level class integrating both Pinocchio-based simulation and Dynamixel-based hardware control.
    """

    def __init__(self, urdf_path="models/laser_description/laser.urdf", use_viewer=True, control_laser=True):
        """
        Initialize the Laser system.

        :param urdf_path: Path to the URDF file.
        :param use_viewer: Enable visualization.
        :param control_laser: Enable hardware control.
        """
        self.pin = PinLaser(urdf_path, use_viewer)
        self.dxl = DxlLaser() if control_laser else None
        self.reset()

    def reset(self):
        """Reset both the simulation and the physical laser system."""
        self.pin.reset()
        if self.dxl:
            self.dxl.reset()

    def move_to_angle(self, yaw_deg, pitch_deg):
        """Move the laser to the specified yaw and pitch angles."""
        self.pin.set_positions(np.deg2rad([yaw_deg, pitch_deg]))
        if self.dxl:
            self.dxl.move_to_angle(yaw_deg, pitch_deg)

    def close(self):
        """Shut down the laser system."""
        if self.dxl:
            self.dxl.close()
        self.pin.reset()


if __name__ == "__main__":

    # Initialize the Laser system (wrapper)
    laser_system = Laser(
        urdf_path="models/laser_description/laser.urdf", use_viewer=True, control_laser=True)

    # Reset the laser system to its initial state
    laser_system.reset()
    T = np.eye(4)

    # T[:3, :3] = [[0.7071068,  0.0000000, 0.7071068],
    #              [0.0000000,  1.0000000,  0.0000000],
    #              [-0.7071068,  0.0000000,  0.7071068]]
    
    T = np.array([[-0.06894322, -0.96655039, -0.24703678,  0.26727248],
                  [0.25981727, -0.25647678, 0.93097511, -0.07885084],
                  [-0.96319355,  0., 0.26880882,  1.67655416],
                  [0., 0.,        0.,          1.]])


    print(T)
    laser_system.pin.set_base_pose(T)

    # Get the initial end-effector pose
    pose = laser_system.pin.get_eef_pose()

    # Generate points (for example, a 2D heart trajectory)
    points = np.array([[0.0, 0.0, 0.0]])
    t_values = np.linspace(0, 2 * np.pi, 100)

    for t in t_values:
        z = 0.01 * (16 * np.sin(t) ** 3)
        y = 0.01 * (13 * np.cos(t) - 5 * np.cos(2 * t) -
                    2 * np.cos(3 * t) - np.cos(4 * t))
        x = 0.5
        points = np.vstack([points, [x, y, z]])

    points = points[1:]  # Remove the initial point (0, 0, 0)
    laser_system.pin.set_positions(np.array([1.1, 0.2]))
    
    # Visualize and control the laser to move along the points
    for target in points:
        # set random base pose
        target=  [0.17332809, 0.27518504, 0.36407371]
        laser_system.pin.viz_target(target)

        T = look_at(laser_system.pin.get_eef_pose()[:3, 3], target)
        
        viz_transform(laser_system.pin.viz, T, name="look_at")
        

        [yaw, pitch] = laser_system.pin.ik(T)
        laser_system.pin.set_positions(np.array([yaw, pitch]))
        laser_system.move_to_angle(np.rad2deg(yaw), np.rad2deg(pitch))
        print("yaw: ", yaw, "pitch: ", pitch)
        # input("Press Enter to close the system.")

    # Close the laser system11
    laser_system.close()
