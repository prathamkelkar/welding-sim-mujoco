"""Scripted torch trajectories with analytic ground truth.

Coordinates: reference tag centre origin, x across seam, y along seam,
z up. The torch-tag frame matches the home test: tag +x points from tag
centre toward the tip along the rod, tag +z out of the tag face toward
the camera side (+x world), tip offset [141, 0, -21] mm in tag frame.
"""
import math
import numpy as np


def _smoothstep(u):
    u = min(max(u, 0.0), 1.0)
    return u * u * (3.0 - 2.0 * u)


def tag_rotation(work_angle_rad, travel_angle_rad):
    """Tag frame axes (columns) in world for given torch angles.

    Rod direction tip->handle tilts from vertical by work angle toward
    +x (across seam) and travel angle toward -y (drag angle, handle
    behind direction of travel). Tag +x is handle->tip direction.
    """
    d = np.array([math.sin(work_angle_rad),
                  -math.sin(travel_angle_rad),
                  math.cos(work_angle_rad) * math.cos(travel_angle_rad)])
    d = d / np.linalg.norm(d)
    tag_x = -d
    # Tag face normal: world +x projected perpendicular to tag_x.
    z = np.array([1.0, 0.0, 0.0]) - np.dot([1.0, 0.0, 0.0], tag_x) * tag_x
    tag_z = z / np.linalg.norm(z)
    tag_y = np.cross(tag_z, tag_x)
    return np.column_stack([tag_x, tag_y, tag_z])


class Trajectory:
    def __init__(self, config):
        self.cfg = config.trajectory if hasattr(config, "trajectory") else config
        # Precompute cumulative travel distance on a 1 ms grid once;
        # pose_at then interpolates (deterministic, fast).
        n = max(2, int(math.ceil(self.cfg.duration_s / 0.001)) + 1)
        self._grid_t = np.linspace(0.0, self.cfg.duration_s, n)
        speeds = np.array([self._speed_at(x) for x in self._grid_t])
        self._grid_d = np.concatenate(
            [[0.0], np.cumsum(0.5 * (speeds[1:] + speeds[:-1])
                              * np.diff(self._grid_t))])

    def _fault_factor(self, t):
        c = self.cfg
        if c.fault == "none" or t <= c.fault_start_s:
            return 0.0
        return _smoothstep((t - c.fault_start_s) / max(c.fault_ramp_s, 1e-9))

    def _speed_at(self, t):
        """Travel speed with start/stop ramps and optional fault."""
        c = self.cfg
        ramp = min(_smoothstep(t / max(c.ramp_s, 1e-9)),
                   _smoothstep((c.duration_s - t) / max(c.ramp_s, 1e-9)))
        speed = c.speed_m_s * ramp
        if c.fault == "speed_change":
            speed *= 1.0 + c.fault_magnitude * self._fault_factor(t)
        return speed

    def _travel_distance(self, t):
        return float(np.interp(t, self._grid_t, self._grid_d))

    def pose_at(self, t):
        """Return (tip_pos_m (3,), R_tag (3,3), meta dict) at time t."""
        c = self.cfg
        t = min(max(float(t), 0.0), c.duration_s)
        f = self._fault_factor(t)
        work = c.work_angle_rad
        lateral = 0.0
        stickout = c.stickout_m
        if c.fault == "angle_drift":
            work += c.fault_magnitude * f
        elif c.fault == "lateral_offset":
            lateral = c.fault_magnitude * f
        elif c.fault == "stickout_change":
            stickout += c.fault_magnitude * f
        weave = c.weave_amplitude_m * math.sin(
            2.0 * math.pi * c.weave_frequency_hz * t)
        y = c.start_y_m + self._travel_distance(t)
        tip = np.array([weave + lateral, y, stickout])
        R = tag_rotation(work, c.travel_angle_rad)
        meta = {
            "t_s": t,
            "speed_m_s": self._speed_at(t),
            "work_angle_rad": work,
            "travel_angle_rad": c.travel_angle_rad,
            "lateral_offset_m": weave + lateral,
            "weave_offset_m": weave,
            "stickout_m": stickout,
            "fault_factor": f,
        }
        return tip, R, meta
