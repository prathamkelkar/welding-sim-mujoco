"""ROS 2 node wrapping the MuJoCo welding simulation (welding_sim.Sim).

Publishes, at the configured rate:
  camera/image_raw       sensor_msgs/Image       (rgb8, frame camera_optical_frame)
  camera/camera_info     sensor_msgs/CameraInfo  (true rendered intrinsics)
  ground_truth/tip_pose  geometry_msgs/PoseStamped (frame reference_tag)
  imu/data               sensor_msgs/Imu         (frame imu_link)

Topic names and the camera frame match the AprilTag home-test node
(apriltag_home_test), so that pipeline can consume simulated images
unchanged. Coordinates follow the home test: reference tag centre is
the origin, x across the seam, y along the seam, z up. SI units
throughout (m, rad, s), ROS REP-103.

Headless: with render=false no images are requested from the sim and
only ground truth + IMU are published; no display is ever required by
this node itself.

Interface contract (SPEC.md): welding_sim.config provides the config
dataclasses/YAML loading; welding_sim.sim.Sim(config).step() returns a
Frame with fields t, tip_pos, R, imu_gyro, imu_accel, images
(dict camera name -> uint8 HxWx3 array, or None when not rendering).
"""
import math
import os
import sys

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image, Imu


# ---------------------------------------------------------------- helpers

def quat_from_R(R):
    """Rotation matrix -> (x, y, z, w) quaternion. Same convention as the
    AprilTag home-test node."""
    R = np.asarray(R, dtype=float)
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        return ((R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s,
                (R[1, 0] - R[0, 1]) / s, 0.25 * s)
    i = int(np.argmax(np.diag(R)))
    if i == 0:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        return (0.25 * s, (R[0, 1] + R[1, 0]) / s,
                (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s)
    if i == 1:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        return ((R[0, 1] + R[1, 0]) / s, 0.25 * s,
                (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s)
    s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
    return ((R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s,
            0.25 * s, (R[1, 0] - R[0, 1]) / s)


def intrinsics_from_fovy(width, height, fovy_deg):
    """Pinhole K for a MuJoCo camera: vertical fov given, square pixels,
    principal point at the image centre. fx = fy = (h/2)/tan(fovy/2)."""
    fy = (height / 2.0) / math.tan(math.radians(float(fovy_deg)) / 2.0)
    return np.array([[fy, 0.0, width / 2.0],
                     [0.0, fy, height / 2.0],
                     [0.0, 0.0, 1.0]])


def _get(obj, *names, default=None):
    """First present attribute/key among names, else default."""
    for name in names:
        if isinstance(obj, dict) and name in obj:
            return obj[name]
        if obj is not None and hasattr(obj, name):
            return getattr(obj, name)
    return default


def camera_spec(config, camera_name):
    """(width, height, fovy_deg) for a named camera from the sim config.

    Accepts config.cameras as a dict name->spec or a list of specs with a
    name field; each spec may use width/height and fovy_deg (or fovy).
    Returns None when the config carries no usable camera spec, in which
    case the node falls back to its fovy_deg parameter and the rendered
    image size."""
    # welding_sim SceneConfig layout: scene.image_width/height and
    # scene.<camera>_camera_fovy_rad (radians).
    scene = _get(config, "scene")
    if scene is not None:
        w = _get(scene, "image_width"); h = _get(scene, "image_height")
        fovy_rad = _get(scene, f"{camera_name}_camera_fovy_rad")
        if w is not None and h is not None and fovy_rad is not None:
            return int(w), int(h), math.degrees(float(fovy_rad))
    cameras = _get(config, "cameras")
    spec = None
    if isinstance(cameras, dict):
        spec = cameras.get(camera_name)
    elif isinstance(cameras, (list, tuple)):
        for entry in cameras:
            if _get(entry, "name") == camera_name:
                spec = entry
                break
    if spec is None:
        return None
    width = _get(spec, "width")
    height = _get(spec, "height")
    fovy = _get(spec, "fovy_deg", "fovy")
    if width is None or height is None or fovy is None:
        return None
    return int(width), int(height), float(fovy)


def _set_if_present(obj, names, value):
    for name in names:
        if isinstance(obj, dict) and name in obj:
            obj[name] = value
            return True
        if obj is not None and hasattr(obj, name):
            setattr(obj, name, value)
            return True
    return False


def load_sim_config(config_path, overrides):
    """Build a welding_sim config, applying node-parameter overrides to
    whichever fields the config dataclass actually has."""
    from welding_sim import config as sim_config

    cfg = None
    if config_path:
        for fn_name in ("load_config", "from_yaml", "load"):
            fn = getattr(sim_config, fn_name, None)
            if callable(fn):
                cfg = fn(config_path)
                break
        if cfg is None:
            raise RuntimeError(
                "config_path was given but welding_sim.config has no "
                "load_config/from_yaml/load function to read it")
    else:
        fn = getattr(sim_config, "load_config", None)
        if callable(fn):
            cfg = fn(None)
        for fn_name in ("default_config", "default"):
            fn = getattr(sim_config, fn_name, None)
            if cfg is None and callable(fn):
                cfg = fn()
                break
        if cfg is None:
            for cls_name in ("SimConfig", "Config"):
                cls = getattr(sim_config, cls_name, None)
                if cls is not None:
                    cfg = cls()
                    break
    if cfg is None:
        raise RuntimeError(
            "could not build a welding_sim config: expected "
            "welding_sim.config.default_config() or SimConfig()/Config()")

    seed, profile, render, rate, duration = overrides[:5]
    fault_magnitude = overrides[5] if len(overrides) > 5 else 0.0
    if not _set_if_present(cfg, ("seed",), int(seed)):
        _set_if_present(_get(cfg, "imu"), ("seed",), int(seed))
    if profile:
        # welding_sim calls the trajectory profile a fault profile.
        if not _set_if_present(cfg, ("profile", "trajectory_profile"), profile):
            traj = _get(cfg, "trajectory")
            if not _set_if_present(traj, ("profile", "name"), profile):
                _set_if_present(traj, ("fault",), profile)
    if not _set_if_present(cfg, ("render", "rendering", "render_images"),
                           bool(render)):
        cam = _get(cfg, "camera", "cameras")
        if isinstance(cam, dict):
            _set_if_present(cam, ("render", "enabled"), bool(render))
    if not _set_if_present(cfg, ("rate_hz", "rate", "fps"), float(rate)):
        _set_if_present(_get(cfg, "trajectory"), ("dt_s",), 1.0 / float(rate))
    if duration and duration > 0:
        if not _set_if_present(cfg, ("duration", "duration_s"), float(duration)):
            _set_if_present(_get(cfg, "trajectory"), ("duration_s",),
                            float(duration))
    if fault_magnitude:
        _set_if_present(_get(cfg, "trajectory"), ("fault_magnitude",),
                        float(fault_magnitude))
    validate = getattr(cfg, "validate", None)
    if callable(validate):
        validate()
    return cfg


# ---------------------------------------------------------------- node

class WeldingSimNode(Node):
    def __init__(self, sim=None, config=None):
        """sim/config injectable for single-process tests; normally both
        are built from parameters and the welding_sim package."""
        super().__init__("welding_sim")
        self.declare_parameter("duration", 10.0)       # s, 0 = until stopped
        self.declare_parameter("rate", 30.0)           # Hz
        self.declare_parameter("render", True)
        self.declare_parameter("seed", 20261224)
        self.declare_parameter("profile", "")
        self.declare_parameter("fault_magnitude", 0.0)
        self.declare_parameter("camera_name", "wide")
        self.declare_parameter("config_path", "")
        self.declare_parameter("fovy_deg", 45.0)       # fallback only
        self.declare_parameter("shutdown_on_complete", False)
        self.declare_parameter("viewer", True)  # MuJoCo window; false=headless

        self.duration = float(self.get_parameter("duration").value)
        self.rate = float(self.get_parameter("rate").value)
        if self.rate <= 0:
            raise RuntimeError(f"rate must be positive, got {self.rate}")
        self.render = bool(self.get_parameter("render").value)
        self.camera_name = str(self.get_parameter("camera_name").value)
        if self.camera_name not in ("wide", "close", "end"):
            raise RuntimeError(
                f"camera_name must be wide/close/end, got '{self.camera_name}'")
        self.fovy_deg = float(self.get_parameter("fovy_deg").value)

        if sim is None:
            sim, config = self._build_sim(config)
        self.sim = sim
        self.config = config
        self._spec = camera_spec(config, self.camera_name)
        if self.render and self._spec is None:
            self.get_logger().warn(
                f"no camera spec for '{self.camera_name}' in sim config; "
                f"CameraInfo will use fovy_deg={self.fovy_deg} and the "
                "rendered image size. Set the config camera fovy for "
                "exact intrinsics.")

        self.img_pub = self.create_publisher(Image, "camera/image_raw", 10)
        self.ci_pub = self.create_publisher(CameraInfo, "camera/camera_info", 10)
        self.gt_pub = self.create_publisher(PoseStamped,
                                            "ground_truth/tip_pose", 10)
        self.imu_pub = self.create_publisher(Imu, "imu/data", 10)
        self._elapsed = 0.0
        self.viewer_lock = None  # set by _spin_with_viewer
        self._done = False
        self.timer = self.create_timer(1.0 / self.rate, self.tick)
        self.get_logger().info(
            f"welding sim publishing at {self.rate:.0f} Hz, "
            f"render={'on' if self.render else 'off'}, "
            f"camera='{self.camera_name}', duration={self.duration} s")

    def _build_sim(self, config):
        # welding_sim lives at the repo root, outside this ament package.
        # The launch file puts the repo root on PYTHONPATH; also try the
        # WELDING_SIM_REPO env var and the current directory.
        for candidate in (os.environ.get("WELDING_SIM_REPO"), os.getcwd()):
            if candidate and os.path.isdir(os.path.join(candidate,
                                                         "welding_sim")):
                if candidate not in sys.path:
                    sys.path.insert(0, candidate)
                break
        try:
            from welding_sim.sim import Sim
        except ImportError as exc:
            raise RuntimeError(
                "cannot import welding_sim. Run via the launch file from "
                "the welding-sim-mujoco repo root, or set WELDING_SIM_REPO "
                f"to the repo root. Original error: {exc}") from exc
        if config is None:
            config = load_sim_config(
                str(self.get_parameter("config_path").value),
                (self.get_parameter("seed").value,
                 str(self.get_parameter("profile").value),
                 self.render, self.rate, self.duration,
                 float(self.get_parameter("fault_magnitude").value)))
        return Sim(config), config

    # ------------------------------------------------------------ publish

    def publish_frame(self, frame, stamp=None):
        """Publish one sim Frame; returns the messages dict (for tests)."""
        if stamp is None:
            stamp = self.get_clock().now().to_msg()
        msgs = {}

        gt = PoseStamped()
        gt.header.stamp = stamp
        gt.header.frame_id = "reference_tag"
        tip = np.asarray(frame.tip_pos, dtype=float).reshape(3)
        gt.pose.position.x = float(tip[0])
        gt.pose.position.y = float(tip[1])
        gt.pose.position.z = float(tip[2])
        q = quat_from_R(frame.R)
        (gt.pose.orientation.x, gt.pose.orientation.y,
         gt.pose.orientation.z, gt.pose.orientation.w) = [float(v) for v in q]
        self.gt_pub.publish(gt)
        msgs["ground_truth"] = gt

        imu = Imu()
        imu.header.stamp = stamp
        imu.header.frame_id = "imu_link"
        (imu.orientation.x, imu.orientation.y,
         imu.orientation.z, imu.orientation.w) = [float(v) for v in q]
        gyro = np.asarray(frame.imu_gyro, dtype=float).reshape(3)
        accel = np.asarray(frame.imu_accel, dtype=float).reshape(3)
        imu.angular_velocity.x = float(gyro[0])
        imu.angular_velocity.y = float(gyro[1])
        imu.angular_velocity.z = float(gyro[2])
        imu.linear_acceleration.x = float(accel[0])
        imu.linear_acceleration.y = float(accel[1])
        imu.linear_acceleration.z = float(accel[2])
        self.imu_pub.publish(imu)
        msgs["imu"] = imu

        images = getattr(frame, "images", None) or {}
        img_arr = images.get(self.camera_name) if self.render else None
        if img_arr is not None:
            arr = np.ascontiguousarray(img_arr, dtype=np.uint8)
            if arr.ndim != 3 or arr.shape[2] != 3:
                raise RuntimeError(
                    f"camera '{self.camera_name}' image must be HxWx3 uint8, "
                    f"got shape {arr.shape}")
            h, w = arr.shape[:2]
            img = Image()
            img.header.stamp = stamp
            img.header.frame_id = "camera_optical_frame"
            img.height, img.width, img.encoding = h, w, "rgb8"
            img.step = w * 3
            img.data = arr.tobytes()
            self.img_pub.publish(img)
            msgs["image"] = img

            if self._spec is not None:
                spec_w, spec_h, fovy = self._spec
                if (spec_w, spec_h) != (w, h):
                    self.get_logger().warn(
                        f"rendered image {w}x{h} != config camera "
                        f"{spec_w}x{spec_h}; intrinsics computed from the "
                        "rendered size and config fovy")
            else:
                fovy = self.fovy_deg
            K = intrinsics_from_fovy(w, h, fovy)
            ci = CameraInfo()
            ci.header = img.header
            ci.height, ci.width = h, w
            ci.k = K.reshape(-1).tolist()
            ci.d = [0.0] * 5
            ci.r = np.eye(3).reshape(-1).tolist()
            ci.p = np.hstack([K, np.zeros((3, 1))]).reshape(-1).tolist()
            ci.distortion_model = "plumb_bob"
            self.ci_pub.publish(ci)
            msgs["camera_info"] = ci
        return msgs

    def tick(self):
        if self._done:
            return
        if self.viewer_lock is not None:
            with self.viewer_lock:
                self._tick_locked()
        else:
            self._tick_locked()

    def _tick_locked(self):
        frame = self.sim.step()
        if self.render and not (getattr(frame, "images", None) or {}):
            # Sim.step() does not render; rendering is explicit/lazy.
            try:
                frame.images = {self.camera_name: self.sim.render(self.camera_name)}
            except (RuntimeError, ValueError) as exc:
                self.get_logger().error(f"render failed: {exc}")
                self._done = True
                self.timer.cancel()
                return
        self.publish_frame(frame)
        self._elapsed = float(getattr(frame, "t", self._elapsed + 1.0 / self.rate))
        if self.duration > 0 and self._elapsed >= self.duration:
            self._done = True
            self.timer.cancel()
            self.get_logger().info(
                f"simulation duration {self.duration} s reached; "
                "stopping publication")
            if bool(self.get_parameter("shutdown_on_complete").value):
                rclpy.shutdown()


def _spin_with_viewer(node):
    """MuJoCo viewer on main thread, ROS spinning in a thread.
    Closing the window or reaching duration stops the node."""
    import threading, time
    from rclpy.executors import SingleThreadedExecutor
    try:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(node.sim.model, node.sim.data)
    except Exception as exc:
        raise RuntimeError(
            "could not open MuJoCo viewer (needs a desktop display; "
            f"pass viewer:=false for headless). Original error: {exc}")
    node.viewer_lock = viewer.lock()
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    try:
        with viewer:
            while viewer.is_running() and rclpy.ok() and not node._done:
                viewer.sync()
                time.sleep(0.02)
    finally:
        executor.shutdown(timeout_sec=5.0)
        thread.join(timeout=5.0)


def main(args=None):
    rclpy.init(args=args)
    try:
        node = WeldingSimNode()
    except (RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        rclpy.shutdown()
        return 1
    try:
        if bool(node.get_parameter("viewer").value):
            _spin_with_viewer(node)
        else:
            rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except (RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
