import numpy as np
import meshcat.geometry as g
import meshcat.transformations as tf


def __attach_axes(handle, length=0.05, thickness=0.002, opacity=1.0):
    """
    Attach three axes (X in red, Y in green, Z in blue) to a MeshCat handle.
    """
    direction_names = ["x", "y", "z"]
    colors = [0xFF0000, 0x00FF00, 0x0000FF]
    # This array will position each cylinder along its own axis.
    position_cylinder_in_frame = 0.5 * length * np.eye(3)
    # For each axis, create a cylinder and orient it appropriately.
    for i in range(3):
        dir_name = direction_names[i]
        material = g.MeshLambertMaterial(color=colors[i], opacity=opacity)
        # Rotate cylinder to align with the current axis.
        transform_cylinder_to_frame = tf.rotation_matrix(np.pi / 2,
                                                         [0, 0, 1] if i == 0 else ([0, 1, 0] if i == 1 else [1, 0, 0]))
        # Shift cylinder so that its center is in the middle of the axis.
        transform_cylinder_to_frame[0:3, 3] = position_cylinder_in_frame[i]
        cylinder = g.Cylinder(length, thickness)
        handle[dir_name].set_object(cylinder, material)
        handle[dir_name].set_transform(transform_cylinder_to_frame)


def frame(handle, axis_length=0.1, axis_thickness=0.005, opacity=1.0,
          origin_color=0x000000, origin_radius=0.01):
    """
    Attach a coordinate frame (origin sphere plus three axes) to a MeshCat handle.
    """
    material = g.MeshLambertMaterial(color=origin_color, opacity=opacity)
    sphere = g.Sphere(origin_radius)
    handle.set_object(sphere, material)
    __attach_axes(handle, length=axis_length,
                  thickness=axis_thickness, opacity=opacity)


def viz_transform(viz, transform, name="transform", scale=0.1):
    """
    Visualize a 4x4 transformation matrix using MeshCat.

    Args:
        viz: The MeshCat Visualizer instance.
        transform: A 4x4 numpy array representing the homogeneous transformation.
        name: The name (or key) of the node in the MeshCat scene graph.
        scale: Scaling factor for the axes (default coordinate frame has a length of 0.1 m).
    """
    # Set the transform for the node.

    viz.viewer[name].set_transform(transform)
    # Display the coordinate frame at that node.
    # We scale the default sizes with the provided 'scale' parameter.
    frame(viz.viewer[name], axis_length=100*scale, axis_thickness=scale * 0.05,
          origin_radius=scale * 0.1)
