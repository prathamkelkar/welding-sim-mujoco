import math
import numpy as np
import pytest
from welding_sim.config import SimConfig, load_config
from welding_sim.trajectory import Trajectory, tag_rotation

def test_travel_distance_within_1pct():
    cfg = SimConfig(); cfg.trajectory.weave_amplitude_m = 0.0
    tr = Trajectory(cfg)
    tip0, _, _ = tr.pose_at(0.0); tip1, _, _ = tr.pose_at(10.0)
    expected = cfg.trajectory.speed_m_s * 10.0
    assert abs((tip1[1] - tip0[1]) - expected) / expected < 0.01

def test_weave_amplitude_within_5pct():
    cfg = SimConfig(); tr = Trajectory(cfg)
    xs = [tr.pose_at(t)[0][0] for t in np.linspace(0, 10, 2001)]
    amp = (max(xs) - min(xs)) / 2
    assert abs(amp - cfg.trajectory.weave_amplitude_m) / cfg.trajectory.weave_amplitude_m < 0.05

def test_rotation_orthonormal_and_angles():
    R = tag_rotation(math.radians(10), math.radians(15))
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-12)
    assert abs(np.linalg.det(R) - 1) < 1e-12
    # tag +x points down-ish toward tip; face normal toward +x world
    assert R[2, 0] < -0.9 and R[0, 2] > 0.9

def test_fault_profiles():
    for fault, mag, key in [("angle_drift", 0.1, "work_angle_rad"),
                            ("lateral_offset", 0.003, "lateral_offset_m"),
                            ("stickout_change", 0.004, "stickout_m")]:
        cfg = SimConfig(); cfg.trajectory.fault = fault
        cfg.trajectory.fault_magnitude = mag; cfg.trajectory.weave_amplitude_m = 0
        tr = Trajectory(cfg)
        before = tr.pose_at(1.0)[2][key]; after = tr.pose_at(9.0)[2][key]
        assert after - before == pytest.approx(mag, abs=1e-9)
    cfg = SimConfig(); cfg.trajectory.fault = "speed_change"
    cfg.trajectory.fault_magnitude = 0.5
    tr = Trajectory(cfg)
    assert tr.pose_at(9.0)[2]["speed_m_s"] == pytest.approx(
        cfg.trajectory.speed_m_s * 1.5 * 1.0, rel=0.05)

def test_config_validation_and_yaml(tmp_path):
    cfg = SimConfig(); cfg.trajectory.fault = "bogus"
    with pytest.raises(ValueError):
        cfg.validate()
    p = tmp_path / "c.yaml"; p.write_text("trajectory:\n  speed_m_s: 0.008\n")
    assert load_config(str(p)).trajectory.speed_m_s == 0.008
    p.write_text("trajectory:\n  nope: 1\n")
    with pytest.raises(ValueError):
        load_config(str(p))
    with pytest.raises(ValueError):
        load_config(str(tmp_path / "missing.yaml"))
