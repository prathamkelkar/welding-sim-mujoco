import numpy as np
import pytest
from welding_sim.config import SimConfig
from welding_sim.sim import Sim
from welding_sim.scene import build_model, camera_intrinsics

def test_scene_builds_and_ids():
    model, ids = build_model(SimConfig())
    assert all(v >= 0 for v in ids.values())

def test_camera_intrinsics_projection():
    cfg = SimConfig()
    fx, fy, cx, cy = camera_intrinsics(cfg, "wide")
    assert fx == fy and cx == cfg.scene.image_width / 2
    # point on optical axis projects to centre; fovy check at edge
    import math
    assert fy == pytest.approx((cfg.scene.image_height / 2) /
                               math.tan(cfg.scene.wide_camera_fovy_rad / 2))

def test_sim_steps_and_gt_rows():
    cfg = SimConfig(); cfg.trajectory.duration_s = 1.0
    sim = Sim(cfg); frames = sim.run()
    assert len(frames) == 101
    assert len(sim.ground_truth_rows) == 101
    assert len(sim.imu_rows) == 101
    # tip site in MuJoCo matches trajectory tip
    site = sim.data.site_xpos[sim.ids["tip_site"]]
    assert np.allclose(site, frames[-1].tip_pos, atol=1e-6)

def test_imu_static_gravity_and_determinism():
    cfg = SimConfig(); cfg.trajectory.duration_s = 0.5
    cfg.trajectory.speed_m_s = 0.0; cfg.trajectory.weave_amplitude_m = 0.0
    cfg.imu.gyro_noise_std_rad_s = 0.0; cfg.imu.accel_noise_std_m_s2 = 0.0
    a = Sim(cfg).run(); b = Sim(cfg).run()
    # static: accel = R^T [0,0,9.81], magnitude 9.81; gyro ~0
    assert np.linalg.norm(a[-1].imu_accel) == pytest.approx(9.81, abs=0.05)
    assert np.linalg.norm(a[-1].imu_gyro) < 1e-6
    assert np.allclose(a[-1].imu_accel, b[-1].imu_accel)

def test_imu_gyro_integrates_angle_drift():
    cfg = SimConfig(); cfg.trajectory.duration_s = 6.0
    cfg.trajectory.fault = "angle_drift"; cfg.trajectory.fault_magnitude = 0.2
    cfg.imu.gyro_noise_std_rad_s = 0.0; cfg.imu.accel_noise_std_m_s2 = 0.0
    frames = Sim(cfg).run()
    total = sum(np.linalg.norm(f.imu_gyro) * cfg.trajectory.dt_s
                for f in frames[1:])
    assert total == pytest.approx(0.2, rel=0.1)

def test_render_apriltag_eval():
    cfg = SimConfig()
    sim = Sim(cfg)
    try:
        frames = sim.run(duration_s=10.0, render_cameras=("wide", "close", "end"),
                         render_every=50)
    except RuntimeError as e:
        pytest.skip(f"no GL context: {e}")
    from welding_sim.evaluate import evaluate_multicam
    stats = evaluate_multicam(frames, cfg)["fused"]
    assert stats["detection_rate"] >= 0.95
    assert stats["tip_error_median_m"] < 0.005

def test_bad_config_values_rejected():
    import pytest
    from welding_sim.config import SimConfig, load_config
    cfg = SimConfig(); cfg.trajectory.duration_s = float("nan")
    with pytest.raises(ValueError):
        cfg.validate()
    cfg = SimConfig(); cfg.scene.wide_camera_fovy_rad = 0.0
    with pytest.raises(ValueError):
        cfg.validate()

def test_unknown_camera_rejected():
    import pytest
    from welding_sim.config import SimConfig
    from welding_sim.scene import camera_intrinsics
    with pytest.raises(ValueError):
        camera_intrinsics(SimConfig(), "bogus")
