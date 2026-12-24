# Welding motion simulation (MuJoCo + ROS 2) — spec

## User request (verbatim, 24 Dec 2026)
"Start writing all the code for this so that I can run it on my machine with mujoco. Make a GitHub repo. Commit frequently but not as frequently if you know what i mean. When you're done, I should be directly able to run the Sim with the code with no debugging needed whatsoever. So carefully write the code and make sure it integrates with the ros2 pipeline asw. If needed make changes in the ros2 pipeline also - up to you. Deploy an agent to deal with the mujoco stuff and another with the ros2 modifications if needed. Then the review and everything process. First create a deep detailed prompt for yourself prompting the agent to use the soft eng skills that you have, then deploy them with the prompts. Until then, also give me the steps to set up mujoco on my Ubuntu 24.04"

## Ground truth
- Target: Pratham's Dell Pro Max 16 MC16250, Ubuntu 24.04.5, Python 3.12.3, ROS 2 Jazzy, GPU 8 GB VRAM.
- Existing pipeline: prathamkelkar/apriltag-welding-home-test, ROS 2 node publishes camera/image_raw, camera/camera_info, torch_tip_pose; detection via pupil-apriltags.
- Muse VM: Ubuntu 24.04, Python 3.12.3, mujoco 4.2.0 pip-installed in repo venv; rendering works via MUJOCO_GL=glfw under xvfb-run (no EGL/OSMesa libs). ROS 2 Jazzy installed in VM earlier; cross-process DDS discovery does not work in VM (single-process tests only).
- No arc/defect physics. Motion, cameras, ground truth, synthetic IMU only.

## Deliverable
New repo `welding-sim-mujoco`:
1. MuJoCo scene: table, two plates with seam, torch (neck, nozzle, tip), tag bracket with AprilTag textures (ids 0 torch, 1 reference), reference tag at seam start, cameras (wide + close).
2. Scripted trajectories: travel along seam, weave, work/travel angles, fault profiles (angle drift, lateral offset, speed change, stickout change), starts/stops. Deterministic, seeded.
3. Ground-truth tip pose log (CSV, SI units) every step.
4. Synthetic IMU: gyro + accel with configurable noise/bias, timestamped, CSV + ROS topic.
5. AprilTag evaluation: render camera frames, run pupil-apriltags detection, compare recovered tip pose vs ground truth, report error stats. Must work headless.
6. ROS 2 package: node publishing camera/image_raw, camera/camera_info (matching existing pipeline topics), ground_truth/tip_pose, imu/data; launch file. Existing apriltag node must consume sim images unchanged (topic names + CameraInfo correct).
7. setup.sh (venv, pinned deps, self-test), one-command run scripts, README with exact commands, tests.

## Acceptance criteria
- `./setup.sh` on clean copy succeeds; self-test passes.
- `./run_sim --duration 10` (headless) completes, writes GT CSV + IMU CSV + summary; tip travels seam distance within 1% of speed*duration; weave amplitude within 5% of configured.
- AprilTag eval on rendered frames: detection rate >= 95% on wide camera in default scene; recovered tip position error median < 5 mm vs GT.
- ROS 2 package builds with colcon (Jazzy) in VM; single-process test: sim node publishes image+camera_info+GT+IMU, apriltag detection function recovers pose from published image.
- Tests pass; no bare tracebacks for expected failures (plain message + non-zero exit).
- Commits authored only Pratham Kelkar <133006257+prathamkelkar@users.noreply.github.com>, no AI attribution; pushed via ~/workspace/bin/gh-git.
- Max 2 eval rounds; Pratham runs one command, no debugging.

## Interface contract between MuJoCo agent and ROS 2 agent
- Python package `welding_sim/` with:
  - `scene.py`: build_model(config) -> (MjModel, dict of ids); tag texture generation.
  - `trajectory.py`: Trajectory(config).pose_at(t) -> (tip_pos_m (3,), R_torch (3,3), meta dict with speed, angles, lateral offset, stickout).
  - `sim.py`: Sim(config); step() -> Frame dataclass {t, tip_pos, R, imu_gyro, imu_accel, images dict cam->uint8 array or None}; ground_truth rows.
  - `config.py`: dataclasses + YAML load, defaults matching home test geometry (tag 50mm, tip offset, seam along +y, reference at origin).
  - `evaluate.py`: detection + error stats from rendered frames.
- ROS 2 package `ros2_ws/src/welding_sim_ros/` imports welding_sim, publishes topics above. No MuJoCo code in ROS package beyond Sim usage.
- Coordinates: reference tag centre origin, x across seam, y along seam, z up (match home test). SI units everywhere; mm/deg only labelled display.
