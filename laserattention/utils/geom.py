import logging
from dataclasses import dataclass
from typing import List, Tuple, Optional, Union

import numpy as np
import matplotlib.pyplot as plt

# Optional dependency
try:
    import pyransac3d as pyrsc
except ImportError:
    pyrsc = None

logger = logging.getLogger(__name__)

@dataclass
class Point:
    x: float
    y: float

    def __str__(self):
        return f"Point({self.x}, {self.y})"

    def scale(self, scale_factor_width: float, scale_factor_height: float):
        """Scale the point by given factors."""
        self.x *= scale_factor_width
        self.y *= scale_factor_height

    def __add__(self, other):
        """Add a Point or a tuple/list to this Point."""
        if isinstance(other, (tuple, list)):
            return Point(self.x + other[0], self.y + other[1])
        elif isinstance(other, Point):
            return Point(self.x + other.x, self.y + other.y)
        else:
            raise TypeError(
                f"Cannot add Point with type {type(other)}. Supported types are Point, tuple, and list."
            )

    def sys_prompt(self):
        """Return the system representation of the point."""
        return f"({self.x}, {self.y})"


@dataclass
class RealPoint:
    """Represents a 3D point in metric space."""
    x: float
    y: float
    z: float

    def __str__(self):
        return f"x = {str(round(self.x, 2))}, y = {str(round(self.y, 2))}, z = {str(round(self.z, 2))}"


class BoundingBox:
    def __init__(self, x: float, y: float, width: float, height: float, class_name: str = None):
        """
        Initialize a bounding box.

        Args:
            x: X-coordinate of the bottom-left corner.
            y: Y-coordinate of the bottom-left corner.
            width: Width of the bounding box.
            height: Height of the bounding box.
            class_name: Optional class name for the bounding box.
        """
        self.anchor = Point(float(x), float(y))
        self.x = float(x)  # Bottom-left corner X
        self.y = float(y)  # Bottom-left corner Y
        self.w = float(width)  # Width
        self.h = float(height)  # Height
        self.class_name = class_name

    def scale(self, scale_factor_x: float, scale_factor_y: float):
        """Scale the bounding box dimensions and position."""
        self.x *= scale_factor_x
        self.y *= scale_factor_y
        self.w *= scale_factor_x
        self.h *= scale_factor_y

    def __str__(self):
        return (f"BoundingBox(anchor={self.anchor}, width={self.w}, "
                f"height={self.h}, class_name={self.class_name})")

    def plot_bb(self, ax, color='white'):
        """
        Plot the bounding box on the given matplotlib Axes.
        """
        ax.add_patch(plt.Rectangle((self.x, self.y), self.w, self.h,
                                   edgecolor=color, facecolor='none', alpha=0.5))

    def to_int(self):
        """Convert bounding box attributes to integers."""
        self.x = int(self.x)
        self.y = int(self.y)
        self.w = int(self.w)
        self.h = int(self.h)

    def get_sys_prompt(self):
        """
        Return a system-friendly representation of the bounding box.
        Includes the class name, midpoint, and dimensions.
        """
        mid_x = int(self.x + self.w / 2)
        mid_y = int(self.y + self.h / 2)
        name = self.class_name if self.class_name else "Object"
        return (f"{name} is at ({mid_x}, {mid_y}), "
                f"with dimensions: {int(self.w)}x{int(self.h)}")

    def get_sam_representation(self) -> List[float]:
        """
        Return a SAM representation of the bounding box.
        Format: [x_min, y_min, x_max, y_max]
        """
        return [self.x, self.y, self.x + self.w, self.y + self.h]


def get_dims_and_pos(obj_3d_seg: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Calculates the spatial limits (min/max) and centroid of a 3D segment.
    """
    # Get 0th and 100th percentile (min and max) for each axis
    x_min, x_max = np.percentile(obj_3d_seg[:, 0], [0, 100])
    y_min, y_max = np.percentile(obj_3d_seg[:, 1], [0, 100])
    z_min, z_max = np.percentile(obj_3d_seg[:, 2], [0, 100])

    # Round to 2 decimal places
    dims = np.array([
        round(x_min, 2), round(x_max, 2),
        round(y_min, 2), round(y_max, 2),
        round(z_min, 2), round(z_max, 2)
    ])

    # Get median position
    x, y, z = np.median(obj_3d_seg, axis=0)
    pos = np.array([round(x, 2), round(y, 2), round(z, 2)])

    return dims, pos


def project_point_to_plane(point: RealPoint, plane: np.ndarray) -> RealPoint:
    """
    Projects a 3D point onto a plane defined by [A, B, C, D].
    """
    normal = np.array([plane[0], plane[1], plane[2]])
    d = plane[3]

    # Sample a random point on the plane to establish a vector
    # (Note: Analytical projection is also possible without random sampling)
    x = np.random.uniform(0, 1)
    y = np.random.uniform(0, 1)
    if normal[2] != 0:
        z = (-normal[0] * x - normal[1] * y - d) / normal[2]
    else:
        # Handle case where normal is perpendicular to Z
        z = 0.0 # simplified fallback

    random_point_on_plane = np.array([x, y, z])

    pt_vec = np.array([point.x, point.y, point.z])

    # Projection logic: P_proj = P - dot(P - P_plane, n) * n
    # Assuming normal is normalized, otherwise divide by norm squared
    point_proj = pt_vec - np.dot(pt_vec - random_point_on_plane, normal) * normal

    return RealPoint(point_proj[0], point_proj[1], point_proj[2])


def get_normalized_normal_vector(plane: np.ndarray) -> np.ndarray:
    try:
        norm = np.linalg.norm(plane[:3])
        if norm == 0:
            return plane[:3]
        return plane[:3] / norm
    except Exception as e:
        logger.error(f"Error normalizing vector: {e}")
        return plane[:3]


def plane_fitting(point_cloud: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Fits a plane to a point cloud using RANSAC.
    Returns:
        plane_points: Grid points representing the plane (for visualization).
        best_eq: The plane equation [A, B, C, D].
    """
    if pyrsc is None:
        raise ImportError("pyransac3d is not installed. Please install it to use plane_fitting.")

    plane1 = pyrsc.Plane()
    best_eq, _ = plane1.fit(point_cloud, 0.01)

    # Equation: Ax + By + Cz + D = 0
    # Z = (-A * x - B * y - D) / C
    A, B, C, D = best_eq

    # Create a grid for visualization based on PC extent
    min_x, max_x = np.percentile(point_cloud[:, 0], [0, 100])
    min_y, max_y = np.percentile(point_cloud[:, 1], [0, 100])

    xx, yy = np.meshgrid(
        np.linspace(min_x, max_x, 100),
        np.linspace(min_y, max_y, 100)
    )

    if C != 0:
        z = (-A * xx - B * yy - D) / C
    else:
        z = np.zeros_like(xx) # Vertical plane, fallback for visualization grid

    plane_points = np.array([xx.flatten(), yy.flatten(), z.flatten()]).T

    return plane_points, best_eq