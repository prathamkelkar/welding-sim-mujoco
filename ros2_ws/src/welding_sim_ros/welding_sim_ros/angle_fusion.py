"""ROS 2 angle-fusion node: IMU gyro + AprilTag pose -> gun angles.

Subscribes:
  imu/data          sensor_msgs/Imu (gyro only; orientation ignored,
                    a real IMU does not provide it)
  torch_tip_pose    geometry_msgs/PoseStamped from the AprilTag
                    detector (orientation = torch tag in reference
                    frame)
Publishes:
  gun_angles        geometry_msgs/Vector3Stamped, frame reference_tag
                    x = work angle rad, y = travel angle rad,
                    z = tag corrections applied so far

Run alongside the sim node and the detector in subscribe mode.
"""
import math

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Vector3Stamped
from rclpy.node import Node
from sensor_msgs.msg import Imu

from welding_sim.fusion import AngleFusion


def R_from_quat(x, y, z, w):
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n == 0:
        return None
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


class AngleFusionNode(Node):
    def __init__(self):
        super().__init__("angle_fusion")
        self.declare_parameter("gain", 0.2)
        self.fusion = AngleFusion(
            gain=float(self.get_parameter("gain").value))
        self._last_imu_t = None
        self.pub = self.create_publisher(Vector3Stamped, "gun_angles", 10)
        self.create_subscription(Imu, "imu/data", self._on_imu, 50)
        self.create_subscription(
            PoseStamped, "torch_tip_pose", self._on_pose, 10)
        self.get_logger().info(
            "angle fusion: waiting for imu/data and torch_tip_pose")

    def _on_imu(self, msg):
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self._last_imu_t is not None:
            dt = t - self._last_imu_t
            if 0 < dt < 0.5:
                g = msg.angular_velocity
                self.fusion.update_imu(
                    np.array([g.x, g.y, g.z]), dt)
        self._last_imu_t = t
        self._publish(msg.header.stamp)

    def _on_pose(self, msg):
        q = msg.pose.orientation
        R = R_from_quat(q.x, q.y, q.z, q.w)
        if R is not None:
            self.fusion.update_tag(R)
        self._publish(msg.header.stamp)

    def _publish(self, stamp):
        angles = self.fusion.angles()
        if angles is None:
            return
        work, travel = angles
        out = Vector3Stamped()
        out.header.stamp = stamp
        out.header.frame_id = "reference_tag"
        out.vector.x = float(work)
        out.vector.y = float(travel)
        out.vector.z = float(self.fusion.corrections)
        self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = AngleFusionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
