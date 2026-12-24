"""Simulation driver: trajectory -> MuJoCo mocap torch -> Frame.

Rendering is lazy/optional: no renderer is created until render() is
called, so headless stepping and ROS publishing work without a display.
IMU synthesis: gyro from orientation change, accel as specific force
R^T (a_world - g_world), seeded noise + bias. Deterministic per seed.
"""
from dataclasses import dataclass, field
import numpy as np

from .scene import build_model
from .trajectory import Trajectory

_GRAVITY = np.array([0.0, 0.0, -9.81])


@dataclass
class Frame:
    t: float
    tip_pos: np.ndarray
    R: np.ndarray                 # tag frame axes in world (columns)
    tag_pos: np.ndarray
    imu_gyro: np.ndarray          # rad/s, tag frame
    imu_accel: np.ndarray         # m/s^2 specific force, tag frame
    meta: dict = field(default_factory=dict)
    images: dict = field(default_factory=dict)  # cam -> uint8 array or None


def _log_map(R):
    """Rotation vector of R (axis * angle)."""
    cos_a = min(max((np.trace(R) - 1.0) / 2.0, -1.0), 1.0)
    angle = np.arccos(cos_a)
    if angle < 1e-9:
        return np.zeros(3)
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0],
                     R[1, 0] - R[0, 1]]) / (2.0 * np.sin(angle))
    return axis * angle


class Sim:
    def __init__(self, config):
        self.config = config.validate()
        self.model, self.ids = build_model(config)
        import mujoco
        self._mj = mujoco
        self.data = mujoco.MjData(self.model)
        self.trajectory = Trajectory(config)
        self.t = 0.0
        self._renderer = None
        self._rng = np.random.default_rng(config.imu.seed)
        self._prev = None  # (t, tip_pos, R, velocity)
        self.ground_truth_rows = []
        self.imu_rows = []

    def _set_torch(self, tip_pos, R):
        offset = np.asarray(self.config.scene.tip_offset_m, float)
        tag_pos = tip_pos - R @ offset
        quat = np.zeros(4)
        self._mj.mju_mat2Quat(quat, R.reshape(-1))
        mocap_id = self.model.body_mocapid[self.ids["torch_body"]]
        self.data.mocap_pos[mocap_id] = tag_pos
        self.data.mocap_quat[mocap_id] = quat
        self._mj.mj_forward(self.model, self.data)
        return tag_pos

    def step(self, dt=None):
        if dt is not None and not (dt > 0):
            raise ValueError("dt must be positive")
        """Advance one step; returns Frame. First call returns t=0 frame."""
        dt = self.config.trajectory.dt_s if dt is None else dt
        t = self.t
        tip, R, meta = self.trajectory.pose_at(t)
        tag_pos = self._set_torch(tip, R)

        # IMU from finite differences of the analytic trajectory.
        imu_cfg = self.config.imu
        if self._prev is None:
            gyro = np.zeros(3)
            accel_world = np.zeros(3)
            velocity = np.zeros(3)
        else:
            pt, ptip, pR, pvel = self._prev
            h = max(t - pt, 1e-9)
            gyro = _log_map(pR.T @ R) / h          # body-frame angular vel
            velocity = (tip - ptip) / h
            accel_world = (velocity - pvel) / h
        accel = R.T @ (accel_world - _GRAVITY)
        gyro = gyro + np.asarray(imu_cfg.gyro_bias_rad_s) + self._rng.normal(
            0.0, imu_cfg.gyro_noise_std_rad_s, 3)
        accel = accel + np.asarray(imu_cfg.accel_bias_m_s2) + self._rng.normal(
            0.0, imu_cfg.accel_noise_std_m_s2, 3)
        self._prev = (t, tip.copy(), R.copy(), velocity)

        frame = Frame(t=t, tip_pos=tip, R=R, tag_pos=tag_pos,
                      imu_gyro=gyro, imu_accel=accel, meta=meta)
        self.ground_truth_rows.append({
            "t_s": t, "tip_x_m": tip[0], "tip_y_m": tip[1], "tip_z_m": tip[2],
            "tag_x_m": tag_pos[0], "tag_y_m": tag_pos[1], "tag_z_m": tag_pos[2],
            "speed_m_s": meta["speed_m_s"],
            "work_angle_rad": meta["work_angle_rad"],
            "travel_angle_rad": meta["travel_angle_rad"],
            "lateral_offset_m": meta["lateral_offset_m"],
            "stickout_m": meta["stickout_m"],
        })
        self.imu_rows.append({
            "t_s": t, "gyro_x_rad_s": gyro[0], "gyro_y_rad_s": gyro[1],
            "gyro_z_rad_s": gyro[2], "accel_x_m_s2": accel[0],
            "accel_y_m_s2": accel[1], "accel_z_m_s2": accel[2],
        })
        self.t = round(t + dt, 12)
        return frame

    def render(self, camera="wide"):
        """Render current scene from a camera. Plain error if no GL."""
        if self._renderer is None:
            try:
                self._renderer = self._mj.Renderer(
                    self.model, height=self.config.scene.image_height,
                    width=self.config.scene.image_width)
            except Exception as e:
                raise RuntimeError(
                    "could not create MuJoCo renderer (no OpenGL context?). "
                    "On a headless machine set MUJOCO_GL=egl or run under "
                    f"xvfb-run. Original error: {e}") from e
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render()

    def run(self, duration_s=None, render_cameras=(), render_every=10):
        """Run to duration; returns list of Frames (images only where
        rendered, else empty dict)."""
        duration = (self.config.trajectory.duration_s
                    if duration_s is None else duration_s)
        if not (duration > 0) or duration > self.config.trajectory.duration_s + 1e-9:
            raise ValueError("run duration must be in (0, trajectory duration]")
        frames = []
        i = 0
        while self.t <= duration + 1e-12:
            frame = self.step()
            if render_cameras and i % render_every == 0:
                frame.images = {cam: self.render(cam)
                                for cam in render_cameras}
            frames.append(frame)
            i += 1
        return frames


def _write_csv(path, rows):
    import csv
    if not rows:
        raise RuntimeError(f"no rows to write to {path}")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_with_viewer(sim):
    """Step in real time with the MuJoCo viewer open; returns Frames.
    Closing the window stops early. Needs a display."""
    import time
    try:
        import mujoco.viewer
        viewer = mujoco.viewer.launch_passive(sim.model, sim.data)
    except Exception as e:
        raise RuntimeError(
            "could not open MuJoCo viewer (needs a desktop display). "
            f"Original error: {e}")
    frames = []
    duration = sim.config.trajectory.duration_s
    start = time.time()
    with viewer:
        while viewer.is_running() and sim.t <= duration + 1e-12:
            frames.append(sim.step())
            viewer.sync()
            delay = start + sim.t - time.time()
            if delay > 0:
                time.sleep(min(delay, 0.05))
    if not frames:
        raise RuntimeError("viewer closed before any frame")
    return frames


def main(argv=None):
    """CLI: run headless sim, write GT + IMU CSVs and summary."""
    import argparse, json, os, sys
    from .config import load_config
    ap = argparse.ArgumentParser(prog="run_sim")
    ap.add_argument("--duration", type=float, default=None,
                    help="seconds (default from config, 10)")
    ap.add_argument("--config", default=None, help="YAML config path")
    ap.add_argument("--output-dir", default="results")
    ap.add_argument("--fault", default=None,
                    choices=["none", "angle_drift", "lateral_offset",
                             "speed_change", "stickout_change"])
    ap.add_argument("--fault-magnitude", type=float, default=None)
    ap.add_argument("--evaluate", action="store_true",
                    help="render wide-camera frames and run AprilTag eval "
                         "(needs OpenGL; on headless use xvfb-run)")
    ap.add_argument("--viewer", action="store_true",
                    help="open MuJoCo viewer window, run in real time "
                         "(drag to orbit, scroll to zoom, close to stop)")
    ap.add_argument("--selftest", action="store_true",
                    help="quick checks, no rendering")
    args = ap.parse_args(argv)
    try:
        config = load_config(args.config)
        if args.duration is not None:
            config.trajectory.duration_s = args.duration
        if args.fault is not None:
            config.trajectory.fault = args.fault
        if args.fault_magnitude is not None:
            config.trajectory.fault_magnitude = args.fault_magnitude
        config.validate()
    except ValueError as e:
        print(f"ERROR: {e}")
        return 1

    if args.selftest:
        config.trajectory.duration_s = 10.0
        sim = Sim(config)
        frames = sim.run()
        tip0, tip1 = frames[0].tip_pos, frames[-1].tip_pos
        travelled = tip1[1] - tip0[1]
        expected = config.trajectory.speed_m_s * 10.0
        ok = abs(travelled - expected) / expected < 0.01
        print(f"SELFTEST travel {travelled*1000:.2f} mm vs expected "
              f"{expected*1000:.2f} mm; frames {len(frames)}")
        print("SELFTEST PASS" if ok else "SELFTEST FAIL")
        return 0 if ok else 1

    if args.viewer and args.evaluate:
        print("ERROR: --viewer and --evaluate cannot be combined")
        return 1
    render = ("wide", "close", "end") if args.evaluate else ()
    try:
        sim = Sim(config)
        if args.viewer:
            frames = run_with_viewer(sim)
        else:
            frames = sim.run(render_cameras=render, render_every=50)
    except (RuntimeError, ValueError) as e:
        print(f"ERROR: {e}")
        return 1
    os.makedirs(args.output_dir, exist_ok=True)
    gt_path = os.path.join(args.output_dir, "ground_truth.csv")
    imu_path = os.path.join(args.output_dir, "imu.csv")
    _write_csv(gt_path, sim.ground_truth_rows)
    _write_csv(imu_path, sim.imu_rows)

    tip0, tip1 = frames[0].tip_pos, frames[-1].tip_pos
    travelled = float(tip1[1] - tip0[1])
    nominal = config.trajectory.speed_m_s * config.trajectory.duration_s
    xs = [f.tip_pos[0] for f in frames]
    weave_amp = (max(xs) - min(xs)) / 2.0
    summary = {
        "duration_s": frames[-1].t,
        "frames": len(frames),
        "travelled_m": travelled,
        "nominal_travel_m": nominal,
        "travel_error_pct": (abs(travelled - nominal) / nominal * 100.0
                             if nominal else None),
        "weave_amplitude_m": weave_amp,
        "weave_configured_m": config.trajectory.weave_amplitude_m,
        "fault": config.trajectory.fault,
    }
    if args.evaluate:
        from .evaluate import evaluate_multicam
        summary["apriltag_eval"] = evaluate_multicam(frames, config)
    summary_path = os.path.join(args.output_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Ran {summary['duration_s']} s, {len(frames)} frames")
    print(f"Tip travelled {travelled*1000:.1f} mm "
          f"(nominal {nominal*1000:.1f} mm)")
    print(f"Weave amplitude {weave_amp*1000:.2f} mm "
          f"(configured {config.trajectory.weave_amplitude_m*1000:.2f} mm)")
    if args.evaluate:
        for cam, ev in summary["apriltag_eval"].items():
            med = ev["tip_error_median_m"]
            print(f"AprilTag eval [{cam}]: detection "
                  f"{ev['detection_rate']*100:.1f}% "
                  f"({ev['detected']}/{ev['frames']}), median tip error "
                  f"{med*1000:.2f} mm" if med is not None else
                  f"AprilTag eval [{cam}]: no detections")
        ev = summary["apriltag_eval"]["fused"]
        med = ev["tip_error_median_m"]
        print(f"AprilTag eval: detection {ev['detection_rate']*100:.1f}% "
              f"({ev['detected']}/{ev['frames']}), median tip error "
              f"{med*1000:.2f} mm" if med is not None else
              "AprilTag eval: no detections")
    print(f"Wrote {gt_path}, {imu_path}, {summary_path}")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
