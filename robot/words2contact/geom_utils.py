import matplotlib.pyplot as plt
from dataclasses import dataclass
import numpy as np
import pyransac3d as pyrsc
import rospy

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
            w: Width of the bounding box.
            h: Height of the bounding box.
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

        Args:
            ax: Matplotlib Axes object.
            color: Color of the bounding box and text.
        """
        ax.add_patch(plt.Rectangle((self.x, self.y), self.w, self.h,
                                   edgecolor=color, facecolor='none', alpha=0.5))
        # Plot class name at the center of the bounding box if provided
        # if self.class_name:
        #     ax.text(self.x + self.w / 2, self.y + self.h / 2, self.class_name,
        #             fontsize=8, color=color, ha='center', va='center')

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
        return (f"{self.class_name} is at ({mid_x}, {mid_y}), "
                f"with dimensions: {int(self.w)}x{int(self.h)}")

    def get_sam_representation(self) -> list[float]:
        """
        Return a SAM representation of the bounding box.

        we want x top left, y top left, x bottom right, y bottom right
        """

        return [self.x, self.y, self.x + self.w, self.y + self.h]

        return (f"{self.class_name} is at ({mid_x}, {mid_y}), "
                f"with dimensions: {int(self.w)}x{int(self.h)}")


def get_dims_and_pos(obj_3d_seg: np.array) -> tuple[np.array, np.array]:

    # TODO: move this to utils
    # now for the 3 first axis we need to get the 95th percentile and the 5th percentile
    # for each axis
    x_min, x_max = np.percentile(obj_3d_seg[:, 0], [0, 100])
    y_min, y_max = np.percentile(obj_3d_seg[:, 1], [0, 100])
    z_min, z_max = np.percentile(obj_3d_seg[:, 2], [0, 100])

    # round to 2 decimal places
    x_min, x_max = round(x_min, 2), round(x_max, 2)
    y_min, y_max = round(y_min, 2), round(y_max, 2)
    z_min, z_max = round(z_min, 2), round(z_max, 2)

    # also get the position of the object
    x, y, z = np.median(obj_3d_seg, axis=0)
    x, y, z = round(x, 2), round(y, 2), round(z, 2)

    print("Object is at: ", x, y, z)
    print("with dimensions: ", x_min, x_max, y_min, y_max, z_min, z_max)
    return np.array([x_min, x_max, y_min, y_max, z_min, z_max]), np.array([x, y, z])


def project_point_to_plane(point: RealPoint, plane: np.array) -> RealPoint:
        normal = np.array([plane[0], plane[1], plane[2]])
        d = plane[3]

        # sample a random point on the plane
        x = np.random.uniform(0, 1)
        y = np.random.uniform(0, 1)
        z = (-normal[0] * x - normal[1] * y - d) / normal[2]

        random_point = np.array([x, y, z])

        point = np.array([point.x, point.y, point.z])

        point_proj = point - np.dot(point - random_point, normal) * normal

        return RealPoint(point_proj[0], point_proj[1], point_proj[2])

def get_normalized_normal_vector(plane: np.array) -> np.array:
    try:
        return plane[:3] / np.linalg.norm(plane[:3])
    except ZeroDivisionError:
        rospy.logerr("Zero division error in get_normalized_normal_vector")
        return plane[:3]



def plane_fitting(point_cloud: np.array) -> np.array:
    plane1 = pyrsc.Plane()
    best_eq, _ = plane1.fit(point_cloud, 0.01)
    # Ax+By+Cz+D
    # z = (-A * x - B * y - D) / C
    A, B, C, D = best_eq

    # from equation to normal vector form
    #
    # let's get the min and max of the table points (25 percentiles and 75 percentiles)
    min_x, max_x = np.percentile(point_cloud[:, 0], [0, 100])
    min_y, max_y = np.percentile(point_cloud[:, 1], [0, 100])

    # let's create a grid of points
    xx, yy = np.meshgrid(np.linspace(min_x, max_x, 100),
                        np.linspace(min_y, max_y, 100))

    z = (-A * xx - B * yy - D) / C

    # reerturn also a vector [A, B, C, D]

    plane_points = np.array([xx.flatten(), yy.flatten(), z.flatten()]).T

    return plane_points, best_eq


