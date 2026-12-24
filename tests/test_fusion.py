import math
import numpy as np
from welding_sim.fusion import AngleFusion, angles_from_R
from welding_sim.trajectory import tag_rotation


def test_angles_round_trip():
    for work, travel in [(0.0, 0.0), (0.26, 0.17), (-0.1, 0.3), (0.4, -0.2)]:
        w, t = angles_from_R(tag_rotation(work, travel))
        assert abs(w - work) < 1e-9
        assert abs(t - travel) < 1e-9


def test_gyro_integration_tracks_rotation():
    f = AngleFusion(gain=0.1)
    f.update_tag(tag_rotation(0.0, 0.0))
    # Rotate about tag y axis at 0.1 rad/s for 1 s in 100 steps.
    for _ in range(100):
        f.update_imu(np.array([0.0, 0.1, 0.0]), 0.01)
    work, _ = f.angles()
    assert abs(abs(work) - 0.1) < 0.01


def test_tag_correction_pulls_drift_back():
    f = AngleFusion(gain=0.2)
    f.update_tag(tag_rotation(0.2, 0.1))
    for _ in range(50):  # biased gyro drifts estimate away
        f.update_imu(np.array([0.0, 0.05, 0.0]), 0.01)
    for _ in range(50):  # tag corrections restore it
        f.update_tag(tag_rotation(0.2, 0.1))
    work, travel = f.angles()
    assert abs(work - 0.2) < 0.01
    assert abs(travel - 0.1) < 0.01


def test_no_angles_before_first_tag():
    assert AngleFusion().angles() is None
