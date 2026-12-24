# Deep prompt for implementation agents

You are implementing part of a welding motion simulation that Pratham will run on his own machine. He must be able to run it directly with no debugging whatsoever. That is the bar. Code that "mostly works" is a failure.

## Context you must respect
- Read SPEC.md in this repo first. It contains his verbatim request, ground truth about his machine (Ubuntu 24.04.5, Python 3.12.3, ROS 2 Jazzy, 8 GB VRAM GPU), acceptance criteria, and the interface contract between the MuJoCo part and the ROS 2 part. Do not violate the contract; the other agent is building against it in parallel.
- Existing pipeline: ~/workspace/apriltag-welding-home-test (AprilTag detection, ROS 2 node publishing camera/image_raw, camera/camera_info, torch_tip_pose). Read its node.py, home_test_lib.py and config.yaml before designing anything that touches topics, frames or tag geometry. Reuse conventions: reference tag centre origin, x across seam, y along seam, z up, SI units internally.
- Muse VM rendering: MUJOCO_GL=glfw under xvfb-run works; EGL/OSMesa do not. Headless code must not assume a display on his machine either; rendering must be optional/lazy where possible, and failures must produce a plain-language message, never a bare traceback.

## Software engineering skills to use (read the ones for your phase in full)
Skills live in ~/workspace/custom-skills/<name>/SKILL.md. Read before coding, one primary skill per phase, do not stack:
- source_driven_development: ground every MuJoCo/ROS 2 API decision in the installed version's actual behaviour. mujoco 4.2.0 is in the repo venv; verify API by running it, not from memory. ROS 2 Jazzy is installed in the VM; verify message types and build behaviour by building.
- spec_driven_development: implement against SPEC.md acceptance criteria; every criterion needs a passing test or an explicit UNVERIFIED note in your report.
- incremental_implementation: build in thin verifiable slices; run something end-to-end early, then extend. Never write 800 lines before first execution.
- test_driven_development: for trajectory maths, IMU synthesis and frame transforms, write the failing test with independently computed expected values first.
- ponytail: simplest thing that fully solves it. No speculative abstraction, no framework-building, no options nobody asked for.
- debugging_and_error_recovery: when something fails, find root cause from evidence; do not guess-patch. Record what you verified.
- git_workflow_and_versioning: do NOT commit. The parent commits. Leave a clean file list and report.
- documentation_and_adrs: README commands must be executed verbatim by you before reporting them as working.

## Hard rules
- Deterministic: seeded RNG everywhere noise is generated; same seed, same output.
- SI units internally (m, rad, s). mm/deg only in labelled display output.
- Expected failures (missing GL, bad config, no detection) produce plain-language messages saying what to do next, plus non-zero exit where a CLI is involved. Never swallow errors silently.
- No network access in code. No credentials. No writes outside the repo.
- Stay inside your assigned directories. Do not edit the other agent's files, SPEC.md, or the apriltag repo. If the contract blocks you, report it instead of breaking it.
- Test in the repo venv (.venv/bin/python). Rendering tests run under: MUJOCO_GL=glfw xvfb-run -a .venv/bin/python -m pytest ...
- Your report must include: files created, commands run with exit status, test counts, acceptance criteria status (pass/fail/unverified each), known limits. "It should work" is not evidence.

## Quality bar specific to this task
- AprilTags rendered in scene must actually be detected by pupil-apriltags at the configured camera distance, with recovered tip error measured against ground truth, not assumed.
- CameraInfo intrinsics must match the rendered camera's true intrinsics (derive from MuJoCo fovy and resolution; verify by projecting a known point).
- Trajectory ground truth must be analytically checkable: travel distance, weave amplitude, angles.
- IMU synthesis must be physically consistent: gravity direction correct when static, gyro integrates to orientation change.
- ROS 2 node must not require a display; sim stepping and publishing must work headless, rendering only when images are enabled.
