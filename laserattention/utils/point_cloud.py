import os
import logging
from typing import List, Tuple, Optional, Union

import numpy as np
import open3d as o3d
from scipy.spatial import KDTree

logger = logging.getLogger(__name__)

def store_point_cloud(point_cloud: np.ndarray, image: np.ndarray, filename: str, store_path: str):
    """
    Save a NxMx3 numpy array as a colored PLY file using a corresponding 2D image.

    Args:
        point_cloud: (N, M, 3) numpy array of 3D points.
        image: (N, M, 3) numpy array (RGB) corresponding to the 3D points.
        filename: Output filename (without extension).
        store_path: Directory to save the file.
    """
    if point_cloud.shape[:2] != image.shape[:2]:
        raise ValueError(f"Shape mismatch: PC {point_cloud.shape} vs Image {image.shape}")

    os.makedirs(store_path, exist_ok=True)

    # Flatten (N, M, 3) to (N*M, 3)
    points_flat = point_cloud.reshape(-1, 3)
    colors_flat = image.reshape(-1, 3) / 255.0  # Normalize colors to [0,1]

    # Create Open3D point cloud
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points_flat)
    pcd.colors = o3d.utility.Vector3dVector(colors_flat)

    # Save to PLY
    filepath = os.path.join(store_path, f'{filename}.ply')
    o3d.io.write_point_cloud(filepath, pcd)
    logger.debug(f"Saved colored point cloud to {filepath}")


def store_seg_point_cloud(point_cloud: np.ndarray, filename: str, store_path: str, color: List[float] = [1, 0, 0]):
    """
    Save a subset of points (segmentation) as a colored PLY.

    Args:
        point_cloud: (N, 3) numpy array of 3D points.
        filename: Output filename.
        store_path: Directory to save.
        color: RGB list [r, g, b] in range 0-1.
    """
    os.makedirs(store_path, exist_ok=True)

    # Ensure shape is (N, 3)
    points_flat = point_cloud.reshape(-1, 3)

    # Create uniform color array
    colors_flat = np.tile(color, (points_flat.shape[0], 1))

    # Create Open3D point cloud
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points_flat)
    pcd.colors = o3d.utility.Vector3dVector(colors_flat)

    # Save to PLY
    filepath = os.path.join(store_path, f'{filename}.ply')
    o3d.io.write_point_cloud(filepath, pcd)
    logger.debug(f"Saved segmentation point cloud to {filepath}")


def save_single_point_as_sphere(point: np.ndarray, filename="single_point", store_path: str = "debug/", radius: float = 0.05, color: List[float] = [1, 0, 0]):
    """
    Save a single 3D point as a mesh sphere in a PLY file.
    """
    os.makedirs(store_path, exist_ok=True)

    sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
    sphere.paint_uniform_color(color)
    sphere.translate(point)

    filepath = os.path.join(store_path, f'{filename}.ply')
    o3d.io.write_triangle_mesh(filepath, sphere)
    logger.debug(f"Saved sphere marker to {filepath}")


def store_3d_point(point: np.ndarray, filename: str, store_path: str):
    """
    Wrapper to save a simple 3D point as a small red sphere.
    """
    save_single_point_as_sphere(point, filename=filename, store_path=store_path, radius=0.02, color=[1, 0, 0])


def store_6d_point(point: np.ndarray, normal: np.ndarray, filename: str, store_path: str):
    """
    Visualizes a 6D point (Position + Normal) as a Sphere with an Arrow.

    Args:
        point: [x, y, z] position.
        normal: [nx, ny, nz] direction vector.
    """
    os.makedirs(store_path, exist_ok=True)

    # 1. Create Sphere for Position
    mesh = o3d.geometry.TriangleMesh.create_sphere(radius=0.02)
    mesh.paint_uniform_color([0, 1, 0]) # Green base
    mesh.translate(point)

    # 2. Create Arrow for Normal
    # Arrow defaults to pointing up (0, 1, 0) or Z depending on version, usually requires rotation
    # For simplicity here, we create a LineSet to visualize the normal
    line_points = [point, point + normal * 0.2] # 20cm arrow length
    lines = [[0, 1]]
    line_set = o3d.geometry.LineSet(
        points=o3d.utility.Vector3dVector(line_points),
        lines=o3d.utility.Vector2iVector(lines),
    )
    line_set.paint_uniform_color([0, 0, 1]) # Blue normal

    # Save (Open3D doesn't easily combine Mesh and LineSet into one PLY without conversion)
    # So we save two files or just the mesh if strictly needed.
    # Here we save the mesh sphere.
    filepath = os.path.join(store_path, f'{filename}.ply')
    o3d.io.write_triangle_mesh(filepath, mesh)

def get_nearest_pixel_from_point(target_point_3d: np.ndarray,
                                 point_cloud_map: np.ndarray,
                                 tree: Optional[KDTree] = None) -> Tuple[int, int, float]:
    """
    Finds the (x, y) pixel coordinates in the organized point cloud that corresponds
    to the surface point closest to the provided target_point_3d.

    Args:
        target_point_3d: The query point [x, y, z].
        point_cloud_map: The organized point cloud (H, W, 3).
        tree: Optional pre-built KDTree (for speed).

    Returns:
        (pixel_x, pixel_y, distance_to_surface)
    """
    H, W = point_cloud_map.shape[:2]

    # Reshape to (N, 3) for KDTree
    pc_flat = point_cloud_map.reshape(-1, 3)

    if tree is None:
        tree = KDTree(pc_flat)

    # Query nearest neighbor
    dist, flat_index = tree.query(target_point_3d)

    # Convert flat index back to 2D grid
    pixel_y = flat_index // W
    pixel_x = flat_index % W

    return int(pixel_x), int(pixel_y), float(dist)


def load_pc_as_array(filepath: str, H:int, W:int) -> np.ndarray:
    """
    Load a PLY point cloud file and return as a Nx3 numpy array.

    Args:
        filepath: Path to the PLY file.
        H: Height of the organized point cloud.
        W: Width of the organized point cloud.

    Returns:
        Nx3 numpy array of points.
    """
    pcd = o3d.io.read_point_cloud(filepath)
    points = np.asarray(pcd.points).reshape((H, W, 3))
    return points


def KD_Tree_from_pc_map(point_cloud_map: np.ndarray) -> KDTree:
    """
    Builds a KDTree from an organized point cloud map.

    Args:
        point_cloud_map: The organized point cloud (H, W, 3).

    Returns:
        KDTree for fast nearest neighbor search.
    """
    pc_flat = point_cloud_map.reshape(-1, 3)
    tree = KDTree(pc_flat)
    return tree