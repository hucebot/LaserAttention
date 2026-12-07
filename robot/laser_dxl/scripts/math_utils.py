import math
import numpy as np


def angle_wrap(theta):
    while theta < -np.pi:
        theta += 2 * np.pi
        # print(theta)
    while theta > np.pi:
        theta -= 2 * np.pi
        # print(theta)

    return theta


def angle_wrap_multi(theta):
    if isinstance(theta, list):
        th = theta
        for i in range(len(th)):
            th[i] = angle_wrap(th[i])
        return th
    elif type(theta) is np.ndarray:
        th = theta
        for i in range(theta.shape[0]):
            th[i] = angle_wrap(th[i])
        return th
    return angle_wrap(theta)


def damped_pseudoinverse(jac, l=0.1):
    m, n = jac.shape
    if n >= m:
        return jac.T @ np.linalg.inv(jac @ jac.T + l*l*np.eye(m))
    return np.linalg.inv(jac.T @ jac + l*l*np.eye(n)) @ jac.T


def skew_symmetric(v):
    mat = np.zeros((3, 3))
    mat[0, 1] = -v[2]
    mat[1, 0] = v[2]
    mat[0, 2] = v[1]
    mat[2, 0] = -v[1]
    mat[1, 2] = -v[0]
    mat[2, 1] = v[0]

    return mat


def AdT(tf):
    R = tf[:3, :3]
    T = tf[3, :3]
    tr = np.zeros((6, 6))
    tr[0:3, 0:3] = R
    tr[3:6, 0:3] = skew_symmetric(T) @ R
    tr[3:6, 3:6] = R

    return tr


def error(tf, tf_desired):
    return log_map(np.linalg.inv(tf)@(tf_desired))


def log_map(T):
    theta = np.arccos(np.maximum(np.minimum(
        0.5 * (T[0, 0] + T[1, 1] + T[2, 2] - 1.0), 1.0), -1.0))
    beta = 0.0
    gamma = 0.0
    ret = np.zeros(6)

    if theta > np.pi - np.finfo(float).eps:
        c1 = 0.10132118364234  # 1 / pi^2
        c2 = 0.01507440267955  # 1 / 4 / pi - 2 / pi^3
        c3 = 0.00546765085347  # 3 / pi^4 - 1 / 4 / pi^2

        phi = np.pi - theta
        delta = 0.5 + 0.125 * phi * phi

        w = np.zeros(3)
        w[0] = theta * np.sqrt(1.0 + (T[0, 0] - 1.0) * delta) if T[2,
                                                                   1] > T[1, 2] else -theta * np.sqrt(1.0 + (T[0, 0] - 1.0) * delta)
        w[1] = theta * np.sqrt(1.0 + (T[1, 1] - 1.0) * delta) if T[0,
                                                                   2] > T[2, 0] else -theta * np.sqrt(1.0 + (T[1, 1] - 1.0) * delta)
        w[2] = theta * np.sqrt(1.0 + (T[2, 2] - 1.0) * delta) if T[1,
                                                                   0] > T[0, 1] else -theta * np.sqrt(1.0 + (T[2, 2] - 1.0) * delta)

        beta = 0.25 * theta * (np.pi - theta)
        gamma = (w[0] * T[0, 3] + w[1] * T[1, 3] + w[2] *
                 T[2, 3]) * (c1 - c2 * phi + c3 * phi * phi)

        ret[0] = w[0]
        ret[1] = w[1]
        ret[2] = w[2]
        ret[3] = beta * T[0, 3] - 0.5 * \
            (w[1] * T[2, 3] - w[2] * T[1, 3]) + gamma * w[0]
        ret[4] = beta * T[1, 3] - 0.5 * \
            (w[2] * T[0, 3] - w[0] * T[2, 3]) + gamma * w[1]
        ret[5] = beta * T[2, 3] - 0.5 * \
            (w[0] * T[1, 3] - w[1] * T[0, 3]) + gamma * w[2]
    else:
        alpha = 0.0
        if theta > np.finfo(float).eps:
            alpha = 0.5 * theta / np.sin(theta)
            beta = (1.0 + np.cos(theta)) * alpha
            gamma = (1.0 - beta) / (theta * theta)
        else:
            alpha = 0.5 + 1.0 / 12.0 * theta * theta
            beta = 1.0 - 1.0 / 12.0 * theta * theta
            gamma = 1.0 / 12.0 + 1.0 / 720.0 * theta * theta

        w = np.zeros(3)
        w[0] = alpha * (T[2, 1] - T[1, 2])
        w[1] = alpha * (T[0, 2] - T[2, 0])
        w[2] = alpha * (T[1, 0] - T[0, 1])
        gamma *= w[0] * T[0, 3] + w[1] * T[1, 3] + w[2] * T[2, 3]

        ret[0] = w[0]
        ret[1] = w[1]
        ret[2] = w[2]
        ret[3] = beta * T[0, 3] + 0.5 * \
            (w[2] * T[1, 3] - w[1] * T[2, 3]) + gamma * w[0]
        ret[4] = beta * T[1, 3] + 0.5 * \
            (w[0] * T[2, 3] - w[2] * T[0, 3]) + gamma * w[1]
        ret[5] = beta * T[2, 3] + 0.5 * \
            (w[1] * T[0, 3] - w[0] * T[1, 3]) + gamma * w[2]

    return ret


# === Compute Yaw and Pitch Directly from the Target ===
def compute_yaw_pitch(origin: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    """
    Given an origin and a target point, computes the yaw and pitch (in radians)
    needed for a frame at the origin (with x-axis as forward) to point toward the target.
    Flips the pitch sign to correct the up/down inversion.
    """
    direction = target - origin
    norm = np.linalg.norm(direction)
    if norm < 1e-6:
        return 0.0, 0.0  # Avoid division by zero if target is too close.
    direction /= norm
    yaw = math.atan2(direction[1], direction[0])
    # Flip the pitch sign to correct inversion.
    pitch = -math.atan2(direction[2],
                        math.sqrt(direction[0]**2 + direction[1]**2))
    return yaw, pitch


def look_at(camera_pos, target_pos, world_up=np.array([0, 0, 1])):
    """
    Computes a transformation matrix so that the camera (with forward along x)
    points toward the target. The world up is assumed to be along the z-axis.
    """
    camera_pos = np.asarray(camera_pos, dtype=np.float64)
    target_pos = np.asarray(target_pos, dtype=np.float64)
    world_up = np.asarray(world_up, dtype=np.float64)

    # 1. Compute the forward vector (camera's x-axis)
    forward = target_pos - camera_pos
    forward /= np.linalg.norm(forward)

    # 2. Compute the right vector (camera's y-axis)
    right = np.cross(world_up, forward)
    right /= np.linalg.norm(right)

    # 3. Compute the true up vector (camera's z-axis)
    up = np.cross(forward, right)

    # 4. Assemble the transformation matrix (camera-to-world)
    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = forward    # x-axis (forward)
    T[:3, 1] = right      # y-axis (right)
    T[:3, 2] = up         # z-axis (up)
    T[:3, 3] = camera_pos  # camera position

    return T
