"""IMU + AprilTag orientation fusion and gun-angle extraction.

The IMU gyro is integrated at high rate; AprilTag pose detections
(torch tag orientation in the reference/joint frame) correct the
drift with a complementary filter. Work/travel angles come from the
fused rotation: the gun axis against the joint frame axes.

Frames: joint/reference frame x across seam, y along seam, z up.
Tag frame +x points handle->tip. Angles follow trajectory.py:
work angle tilts the rod from vertical toward +x, travel angle
toward -y (drag). The IMU is assumed rigidly mounted in the tag
frame (calibration rotation identity; a real bracket needs that
rotation measured once).
"""
import math
import numpy as np


def exp_map(rotvec):
    """Rotation matrix from rotation vector (Rodrigues)."""
    theta = np.linalg.norm(rotvec)
    if theta < 1e-12:
        return np.eye(3)
    k = rotvec / theta
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(theta) * K + (1 - math.cos(theta)) * K @ K


def log_map(R):
    """Rotation vector from rotation matrix."""
    cos_a = min(max((np.trace(R) - 1.0) / 2.0, -1.0), 1.0)
    angle = math.acos(cos_a)
    if angle < 1e-12:
        return np.zeros(3)
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0],
                     R[1, 0] - R[0, 1]]) / (2.0 * math.sin(angle))
    return axis * angle


def angles_from_R(R):
    """(work_angle_rad, travel_angle_rad) from tag rotation in joint
    frame. Inverse of trajectory.tag_rotation."""
    d = -(R @ np.array([1.0, 0.0, 0.0]))  # tip->handle direction
    d = d / np.linalg.norm(d)
    # tag_rotation normalises [sin w, -sin t, cos w cos t], so invert
    # with the fixed point k = sqrt(1 + sin^2 w sin^2 t).
    sw, st = d[0], -d[1]
    for _ in range(10):
        k = math.sqrt(1.0 + sw * sw * st * st)
        sw, st = d[0] * k, -d[1] * k
    return math.asin(min(max(sw, -1.0), 1.0)), math.asin(
        min(max(st, -1.0), 1.0))


class AngleFusion:
    """Complementary filter: gyro integration + tag correction.

    gain: fraction of the tag-vs-estimate rotation error applied per
    correction (0..1). At 60 fps detections, gain 0.1 gives roughly a
    0.16 s correction time constant.
    """

    def __init__(self, gain=0.1):
        if not 0.0 < gain <= 1.0:
            raise ValueError("gain must be in (0, 1]")
        self.gain = gain
        self.R = None  # tag orientation in joint frame
        self.corrections = 0

    def update_imu(self, gyro_rad_s, dt_s):
        """Integrate one gyro sample (tag frame). No-op before the
        first tag correction initialises orientation."""
        if self.R is None or dt_s <= 0:
            return
        self.R = self.R @ exp_map(np.asarray(gyro_rad_s, float) * dt_s)

    def update_tag(self, R_tag):
        """Correct toward a detected tag orientation in joint frame."""
        R_tag = np.asarray(R_tag, float)
        if self.R is None:
            self.R = R_tag.copy()
        else:
            err = log_map(self.R.T @ R_tag)
            self.R = self.R @ exp_map(self.gain * err)
        self.corrections += 1

    def angles(self):
        """(work, travel) rad, or None before first tag detection."""
        if self.R is None:
            return None
        return angles_from_R(self.R)
