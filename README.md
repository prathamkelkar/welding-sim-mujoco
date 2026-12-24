# Welding motion simulation (MuJoCo)

Simulates welding torch motion, camera views, ground-truth pose and
synthetic IMU data for testing AprilTag/IMU torch tracking. No arc or
defect physics: motion and pipeline validation only.

Coordinates match the AprilTag home test: reference tag centre at
origin, x across seam, y along seam, z up. SI units (m, rad, s)
everywhere; mm appears only in labelled summary output.

## Setup (once, Ubuntu 24.04)

```bash
./setup.sh
```

Creates `.venv`, installs pinned dependencies (MuJoCo, NumPy, OpenCV,
pupil-apriltags, PyYAML, pytest) and runs a self-test. No system
packages or GPU required for headless runs; rendering uses OpenGL.

## Run

```bash
./run_sim --duration 10
```

Headless. Writes `results/ground_truth.csv`, `results/imu.csv` and
`results/summary.json`, and prints travel distance and weave amplitude
against configured values. Default motion: 5 mm/s along the seam,
2 mm weave at 1 Hz, 10° work angle, 15° travel angle, 10 mm stickout.

Fault profiles:

```bash
./run_sim --duration 10 --fault angle_drift --fault-magnitude 0.15
./run_sim --duration 10 --fault lateral_offset --fault-magnitude 0.003
./run_sim --duration 10 --fault speed_change --fault-magnitude 0.5
./run_sim --duration 10 --fault stickout_change --fault-magnitude 0.004
```

Custom config (YAML, nested `trajectory:` / `scene:` / `imu:` keys,
field names as in `welding_sim/config.py`):

```bash
./run_sim --duration 10 --config my_config.yaml
```

## Gun angle fusion (IMU + tags)

`welding_sim/fusion.py` integrates the IMU gyro and corrects drift
with AprilTag pose detections (complementary filter), then extracts
work and travel angle of the gun against the joint frame. The ROS
node `angle_fusion_node` subscribes to `imu/data` and the detector's
`torch_tip_pose` and publishes `gun_angles` (Vector3Stamped: work
rad, travel rad, corrections count). Launch it with the sim via
`angle_fusion:=true`, or standalone from the repo root:
`PYTHONPATH=$PWD ros2 run welding_sim_ros angle_fusion_node`. Verified offline against the
angle_drift fault (0.15 rad drift): fused work angle tracked ground
truth with 0.05 deg median, 0.11 deg max error.

## AprilTag evaluation on rendered frames

```bash
./run_sim --duration 10 --evaluate
```

Renders all three cameras (wide and close/opposite ~0.65 m from the
seam, end/diagonal ~0.75 m, 3840×2160 (4K, 60 fps in ROS)), detects the 25 mm torch tags
(front id 0, back id 3, side id 4) and 50 mm reference tag id 1,
recovers tip position per camera and fused (mean), and compares with
ground truth. Needs an OpenGL context: on a desktop this just works; on a
headless machine use `xvfb-run -a ./run_sim --duration 10 --evaluate`
with `MUJOCO_GL=glfw`, or set `MUJOCO_GL=egl` if EGL is installed.

Default scene result: 100% detection, fused median tip error about 1.95 mm (single cameras 1.7-5.7 mm).

## ROS 2 (Jazzy, Ubuntu 24.04)

Publishes simulated `camera/image_raw` + `camera/camera_info` (same
topics/frames as the AprilTag home-test pipeline, so that node consumes
sim images unchanged), `ground_truth/tip_pose` and `imu/data`.

```bash
./setup.sh
source /opt/ros/jazzy/setup.bash
cd ros2_ws && colcon build --symlink-install && source install/setup.bash && cd ..
ros2 launch welding_sim_ros welding_sim.launch.py duration:=10.0
```

A MuJoCo viewer window opens by default (drag to orbit, scroll to
zoom, close to stop). Headless: add `viewer:=false`. The standalone
sim has the same window via `./run_sim --duration 30 --viewer`.

Detector config matching the sim scene (25 mm torch tag) is
`detector_sim_config.yaml` in this repo. AprilTag node in subscribe
mode must use it (not the home-test config.yaml, which has the old
50 mm values):

```bash
ros2 launch apriltag_home_test home_test.launch.py \
  subscribe:=true \
  config_path:=$HOME/welding-sim-mujoco/detector_sim_config.yaml
```

The detector tracks one torch id (0): use the wide or end camera
stream with it. The close (opposite) camera sees back tag id 3, so
set `torch_tag_id: 3` in a copy of the config for that stream.
Multi-camera fusion is in the offline `--evaluate` path.

Parameters: `duration` (0 = until stopped), `rate`, `render`
(true/false; false = ground truth + IMU only, fully headless), `seed`,
`profile`, `camera_name` (wide/close/end), `config_path`,
`shutdown_on_complete`, `viewer` (default true; window closes
itself when duration elapses). Example headless:
`ros2 launch welding_sim_ros welding_sim.launch.py render:=false viewer:=false duration:=10.0`

The node imports `welding_sim` from this repo root (launch file puts the
repo root and `.venv` site-packages on PYTHONPATH; override the root
with `WELDING_SIM_REPO`). Run `./setup.sh` first so `.venv` exists.

## Tests

```bash
MUJOCO_GL=glfw xvfb-run -a .venv/bin/python -m pytest tests -q
```

On a desktop with a display, plain `.venv/bin/python -m pytest tests -q`
also works. The render test skips itself if no GL context is available.

## Layout

- `welding_sim/config.py` — dataclasses + YAML load, home-test defaults
- `welding_sim/trajectory.py` — scripted motion, weave, angles, faults
- `welding_sim/scene.py` — MuJoCo scene, tag textures, cameras, intrinsics
- `welding_sim/sim.py` — sim driver, synthetic IMU, CLI (`run_sim`)
- `welding_sim/evaluate.py` — AprilTag detection vs ground truth
- `ros2_ws/` — ROS 2 package publishing sim images/GT/IMU

## Limits

Crude geometry, no arc, smoke, weld pool or defect appearance.
AprilTag detection on rendered tags validates geometry, placement and
pipeline, not real-world glare. Expert reasoning data still comes from
real welding.
