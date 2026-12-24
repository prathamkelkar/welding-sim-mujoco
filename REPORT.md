# Welding motion simulation: how we got to this tracking error

24 December 2026. Repo: prathamkelkar/welding-sim-mujoco.

## What was built

A MuJoCo simulation of the welding cell for validating the AprilTag
torch-tracking pipeline before real filming. It contains a table, two
plates with a seam, a scripted torch (travel along the seam, weave,
work/travel angles, start/stop ramps, and fault profiles for angle
drift, lateral offset, speed change and stickout change), a synthetic
IMU, exact ground-truth tip pose logging, and three rendered cameras.
A ROS 2 node publishes the simulated camera stream, CameraInfo, ground
truth and IMU on the same topics as the AprilTag home-test pipeline,
and that pipeline's detector node gained a subscribe mode so it
consumes the simulated stream unchanged. The point of the simulation
is narrow: it validates geometry, conventions and pipeline plumbing,
and measures the tracking error floor of the method. It does not
simulate the arc, weld pool, smoke, spatter or defects, and expert
reasoning data still has to come from real welding.

## How the error number was reached

The evaluation renders frames from each camera, detects the torch and
reference AprilTags with pupil-apriltags, solves each tag pose with
solvePnP, expresses the torch in the reference-tag frame, applies the
known tag-to-tip offset, and compares the recovered tip position
against the trajectory ground truth. The reported figure is the median
3D tip error over 21 sampled frames of a 10 second run.

The configuration was tightened step by step under realistic
constraints, and each step moved the number:

| Configuration | Detection | Median tip error |
|---|---|---|
| 50 mm tag on a flag, 1 camera 1080p at 0.65 m | 100% | 1.87 mm |
| 30 mm tag flush on handle, 1 camera | 100% | 3.09 mm |
| 25 mm tag flush, 1 camera | 100% | 5.20 mm |
| 25 mm tags (front/back/side), 3 cameras 1080p, fused | 100% | 2.73 mm |
| Same, 4K cameras, fused | 100% | 1.95 mm |
| Same, 1080p with 35° lens instead of 50°, fused | 100% | 1.22 mm |

Final configuration in the repo: 25 mm torch tags flush on the handle
(front, back and side faces of the bracket), 50 mm reference tag on
the fixture, three 4K 60 fps cameras at roughly 0.65–0.75 m (wide,
opposite side, diagonal), fused by averaging the per-camera tip
estimates. Per-camera median errors are 1.68 mm (wide), 2.71 mm
(opposite) and 5.67 mm (diagonal); fused is 1.95 mm at 100%
detection.

## What the error is made of

The error is systematic, not noise. Rendered frames have no sensor
noise, blur or glare, and the detector is given the exact tag size,
tip offset and camera intrinsics. What remains is pixel quantisation
and anti-aliasing of the tag edges, solvePnP pose error amplified by
the 141 mm lever arm from tag centre to tip, and small modelling
offsets such as the reference tag plane sitting 1 mm above the
ground-truth origin. The controlling variable is pixels on the tag: a
25 mm tag at 0.65 m spans about 45 pixels at 1080p with a 50° lens,
about 90 pixels at 4K, and about 65 pixels at 1080p with a 35° lens,
which is why the narrower lens beat the resolution increase. Fusion
helps less than independent noise would suggest because each camera's
error is mostly systematic and does not cancel in the average; proper
multi-view bundle adjustment or weighting by tag size in frame would
do better than the plain mean.

Travel, weave and fault-profile outputs are not evidence of tracking
quality: the trajectory is an analytic function and those numbers only
confirm it reproduces itself. The detection and tip-error figures are
the real measurement, and they mainly prove the geometry chain is
self-consistent — tag placement, intrinsics, corner ordering, frame
conventions and tip offset all agree between renderer and detector,
with no sign flips. That class of bug is the usual failure here, and
the home test hit exactly it.

## How this combination is likely to hold up in actual takes

The simulation number is a floor, not a prediction. In real takes,
several effects that are absent here will add error or dropouts:

- **Arc glare** is the main risk and is completely untested by this
  simulation. Saturation, bloom and auto-exposure hunting can wash
  out tag contrast entirely. The home test proved 100% detection,
  0.21 mm jitter and millimetre-level relative tracking with no arc;
  nothing yet proves detection survives the arc, and FCAW smoke and
  spatter will be worse than GMAW.
- **Bracket geometry** dominated the home test: about 7 mm absolute
  bias from the tag-to-tip vector, against sub-millimetre scatter.
  The simulation assumes that vector is exact. In real takes,
  absolute accuracy will be set by extrinsic calibration of a rigid
  bracket, not by the cameras, until that calibration is done well.
- **Camera reality**: calibration error, lens distortion, rolling
  shutter, motion blur, focus and exposure choices, and tag damage or
  spatter on the tag face all degrade corner localisation below the
  rendered ideal. A 4K 60 fps industrial global-shutter camera with
  manual exposure and a lens chosen for 80+ pixels on the tag is the
  realistic equivalent of the simulated camera; a consumer camera
  with stabilisation and auto-everything is not, because its effective
  intrinsics move.
- **Occlusion and coverage**: three cameras with tags on three faces
  should keep at least one tag visible through most torch angles,
  and the simulation confirms each camera detects in the default
  motion. Real hand, cable and workpiece occlusion will still cause
  dropouts that the IMU has to bridge; that fusion is designed but
  not yet built or tested.
- **Relative versus absolute**: expect relative motion — weave,
  lateral drift, speed change, angle drift — to be measured much more
  precisely than absolute tip position, as in the home test. For VLM
  context (angles, lateral offset, speed, fault onset) that is the
  quantity that matters. For closed-loop seam correction it would not
  be enough, and that was never the claim.

Realistic expectation for actual takes, if the live-arc test passes:
detection in the high nineties percent with brief dropouts, relative
tracking at sub-millimetre to millimetre level, absolute tip position
at a few millimetres after extrinsic calibration. If the live-arc
test fails, no camera upgrade fixes it and the fallback is IMU plus
laser seam tracking or robot TCP where available.

## Next measurements that would add information

1. Fault profiles with `--evaluate`, comparing detected versus
   ground-truth trajectories per axis, especially angle drift: that
   tests whether the detector recovers the fault, which is the actual
   use case.
2. The live-arc test, GMAW and FCAW separately: detection rate,
   dropout duration and jitter with the arc on. This is the only
   measurement that changes the AprilTag decision.
3. Weighted or bundle-adjusted multi-camera fusion, if absolute
   accuracy needs to go below the current fused floor.
