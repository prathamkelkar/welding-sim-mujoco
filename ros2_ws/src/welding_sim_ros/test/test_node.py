"""Single-process test: stub Sim -> node publishes all four topics.

The stub stands in for welding_sim.sim.Sim only inside this test; it is
never shipped in node code. Cross-process DDS is not required: messages
are captured from publish_frame's return value and publisher calls.
Run: python -m pytest test/ (with ROS 2 Jazzy sourced).
"""
import math
from dataclasses import dataclass, field

import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")

from welding_sim_ros.node import (  # noqa: E402
    WeldingSimNode, camera_spec, intrinsics_from_fovy, quat_from_R)


@dataclass
class StubFrame:
    t: float
    tip_pos: np.ndarray
    R: np.ndarray
    imu_gyro: np.ndarray
    imu_accel: np.ndarray
    images: dict = field(default_factory=dict)


class StubSim:
    """Clearly-marked stub implementing the SPEC Sim interface."""

    def __init__(self):
        self.t = 0.0

    def step(self):
        self.t += 1.0 / 30.0
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        img[:, :, 0] = 255
        return StubFrame(
            t=self.t,
            tip_pos=np.array([0.001, 0.05, 0.002]),
            R=np.eye(3),
            imu_gyro=np.array([0.01, 0.0, 0.0]),
            imu_accel=np.array([0.0, 0.0, 9.81]),
            images={"wide": img})


class StubConfig:
    cameras = {"wide": {"width": 640, "height": 480, "fovy_deg": 45.0}}


@pytest.fixture(scope="module")
def node():
    rclpy.init(args=["--ros-args", "-p", "duration:=0.0"])
    n = WeldingSimNode(sim=StubSim(), config=StubConfig())
    n.timer.cancel()
    yield n
    n.destroy_node()
    rclpy.shutdown()


def test_publishes_all_topics(node):
    msgs = node.publish_frame(node.sim.step())
    assert set(msgs) == {"image", "camera_info", "ground_truth", "imu"}
    img = msgs["image"]
    assert (img.width, img.height, img.encoding) == (640, 480, "rgb8")
    assert img.header.frame_id == "camera_optical_frame"
    assert len(img.data) == 640 * 480 * 3
    gt = msgs["ground_truth"]
    assert gt.header.frame_id == "reference_tag"
    assert gt.pose.position.y == pytest.approx(0.05)
    assert gt.pose.orientation.w == pytest.approx(1.0)
    imu = msgs["imu"]
    assert imu.header.frame_id == "imu_link"
    assert imu.linear_acceleration.z == pytest.approx(9.81)
    ci = msgs["camera_info"]
    K = intrinsics_from_fovy(640, 480, 45.0)
    assert list(ci.k) == pytest.approx(K.reshape(-1).tolist())
    assert ci.d == [0.0] * 5


def test_intrinsics_projection():
    K = intrinsics_from_fovy(640, 480, 45.0)
    # Point at top edge of the frustum, 1 m ahead, projects to v=0.
    y = math.tan(math.radians(22.5))
    v = K[1, 1] * y + K[1, 2]
    assert v == pytest.approx(480.0)  # image y down: +y_cam is bottom
    assert K[0, 0] == K[1, 1] and K[0, 2] == 320.0


def test_quat_and_camera_spec():
    assert quat_from_R(np.eye(3)) == pytest.approx((0, 0, 0, 1))
    assert camera_spec(StubConfig(), "wide") == (640, 480, 45.0)
    assert camera_spec(StubConfig(), "missing") is None
