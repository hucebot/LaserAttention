import os
import numpy as np
import rospy
import ros_numpy
import open3d as o3d
from sensor_msgs.msg import PointCloud2

def point_cloud_to_numpy(point_cloud: PointCloud2) -> np.array:
    """
    TODO: move this to utils
    Convert a ROS PointCloud2 message to a numpy array. (img_height, img_width, 3)
    """
    point_cloud_np = ros_numpy.point_cloud2.pointcloud2_to_array(
        point_cloud)
    
    return np.stack([point_cloud_np['x'], point_cloud_np['y'], point_cloud_np['z']], axis=-1)

def numpy_to_point_cloud(point_cloud_np: np.array, frame_id="tiago_right_camera_color_optical_frame") -> PointCloud2:
    # publish the point cloud of the object and the table
    point_cloud = np.zeros(point_cloud_np.shape[0], dtype=[
        ('x', np.float32),
        ('y', np.float32),
        ('z', np.float32)
    ])

    point_cloud['x'] = point_cloud_np[:, 0]
    point_cloud['y'] = point_cloud_np[:, 1]
    point_cloud['z'] = point_cloud_np[:, 2]

    return ros_numpy.point_cloud2.array_to_pointcloud2(point_cloud, stamp=rospy.Time.now(), frame_id=frame_id)


def store_point_cloud(point_cloud: np.array, image: np.array, filename: str, store_path: str):

    """
    Save a NxMx3 numpy array as a colored PLY file using a corresponding 2D image.

    Args:
        points: (N, M, 3) numpy array of 3D points
        image: (N, M, 3) numpy array (RGB) corresponding to the 3D points
        filename: output filename for the PLY file
    """
    assert point_cloud.shape[:2] == image.shape[:2], "Point cloud and image dimensions must match!"

    # Flatten (N, M, 3) to (N*M, 3)
    points_flat = point_cloud.reshape(-1, 3)
    colors_flat = image.reshape(-1, 3) / 255.0  # Normalize colors to [0,1]

    # Create Open3D point cloud
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points_flat)
    pcd.colors = o3d.utility.Vector3dVector(colors_flat)  # Assign RGB colors

    # Save to PLY
    filepath = os.path.join(store_path, f'{filename}.ply')
    o3d.io.write_point_cloud(filepath, pcd)

def store_seg_point_cloud(point_cloud: np.array, filename: str, store_path: str, color=[1, 0, 0]):

    """
    Save a NxMx3 numpy array as a colored PLY file using a corresponding 2D image.

    Args:
        points: (N, M, 3) numpy array of 3D points
        image: (N, M, 3) numpy array (RGB) corresponding to the 3D points
        filename: output filename for the PLY file
    """
    # Flatten (N, M, 3) to (N*M, 3)
    points_flat = point_cloud.reshape(-1, 3)
    colors_flat = np.array([color] * points_flat.shape[0])

    # Create Open3D point cloud
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points_flat)
    pcd.colors = o3d.utility.Vector3dVector(colors_flat)  # Assign RGB colors

    # Save to PLY
    filepath = os.path.join(store_path, f'{filename}.ply')
    o3d.io.write_point_cloud(filepath, pcd)

def save_single_point_as_sphere(point, filename="single_point.ply", store_path:str="debug/", radius:float=0.05, color:list=[1, 0, 0]):
    """
    Save a single 3D point as a sphere in a PLY file.
    """
    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
    sphere.paint_uniform_color(color)  # Red color
    sphere.translate(point)
    filepath = os.path.join(store_path, f'{filename}.ply')
    o3d.io.write_triangle_mesh(filepath, sphere)
    print(f"Saved {filepath}")

def store_3d_point():
    pass

def store_6d_point():
    pass
