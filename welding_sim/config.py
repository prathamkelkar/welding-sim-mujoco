"""Configuration for the welding motion simulation.

SI units everywhere (m, rad, s). Defaults match the AprilTag home test
geometry: 25 mm torch tag, tip offset [141, 0, -15] mm in torch-tag frame,
seam along +y, reference tag centre at origin, x across seam, z up.
"""
from dataclasses import dataclass, field, asdict
import math


@dataclass
class TrajectoryConfig:
    duration_s: float = 10.0
    dt_s: float = 0.01
    speed_m_s: float = 0.005          # travel speed along seam
    start_y_m: float = 0.06           # seam position at t=0
    weave_amplitude_m: float = 0.002
    weave_frequency_hz: float = 1.0
    work_angle_rad: float = math.radians(10.0)    # tilt across seam
    travel_angle_rad: float = math.radians(15.0)  # tilt along seam
    stickout_m: float = 0.010         # tip height above plate surface
    ramp_s: float = 0.05               # start/stop speed ramp duration
    fault: str = "none"               # none|angle_drift|lateral_offset|
                                      # speed_change|stickout_change
    fault_magnitude: float = 0.0      # rad, m, fraction, m respectively
    fault_start_s: float = 2.0
    fault_ramp_s: float = 2.0


@dataclass
class SceneConfig:
    tag_size_m: float = 0.025  # 25mm torch tag, flush on neck bracket
    reference_tag_size_m: float = 0.050
    tip_offset_m: tuple = (0.141, 0.0, -0.015)  # tag centre -> tip; face ~flush with handle (r=14mm)
    seam_length_m: float = 0.30
    plate_width_m: float = 0.10
    plate_thickness_m: float = 0.006
    wide_camera_pos_m: tuple = (0.42, 0.15, 0.50)  # ~0.65m from seam
    wide_camera_look_m: tuple = (0.0, 0.15, 0.0)
    wide_camera_fovy_rad: float = math.radians(50.0)
    close_camera_pos_m: tuple = (-0.42, 0.15, 0.50)  # opposite side, ~0.65m
    close_camera_look_m: tuple = (0.0, 0.15, 0.0)
    close_camera_fovy_rad: float = math.radians(50.0)
    end_camera_pos_m: tuple = (0.38, -0.38, 0.42)  # diagonal front-side, ~0.72m
    end_camera_look_m: tuple = (0.0, 0.10, 0.0)
    end_camera_fovy_rad: float = math.radians(50.0)
    image_width: int = 3840  # 4K camera
    image_height: int = 2160


@dataclass
class ImuConfig:
    gyro_noise_std_rad_s: float = 0.001
    accel_noise_std_m_s2: float = 0.02
    gyro_bias_rad_s: tuple = (0.0, 0.0, 0.0)
    accel_bias_m_s2: tuple = (0.0, 0.0, 0.0)
    seed: int = 20261224


@dataclass
class SimConfig:
    trajectory: TrajectoryConfig = field(default_factory=TrajectoryConfig)
    scene: SceneConfig = field(default_factory=SceneConfig)
    imu: ImuConfig = field(default_factory=ImuConfig)

    def validate(self):
        import math
        for section in (self.trajectory, self.scene, self.imu):
            for k, v in vars(section).items():
                vals = v if isinstance(v, tuple) else (v,)
                for x in vals:
                    if k == "fault":
                        if not isinstance(x, str):
                            raise ValueError("fault must be a string")
                        continue
                    if isinstance(x, bool) or not isinstance(x, (int, float)):
                        raise ValueError(
                            f"{k} must be a number, got {type(x).__name__}")
                    if isinstance(x, float) and not math.isfinite(x):
                        raise ValueError(f"{k} must be finite, got {x}")
        t, s = self.trajectory, self.scene
        for k in ("image_width", "image_height"):
            if not isinstance(getattr(s, k), int):
                raise ValueError(f"{k} must be an integer")
        if not isinstance(self.imu.seed, int):
            raise ValueError("imu.seed must be an integer")
        if t.stickout_m < 0 or t.fault_ramp_s < 0:
            raise ValueError("stickout_m and fault_ramp_s must be >= 0")
        if not all(0 < f < 3.0 for f in (s.wide_camera_fovy_rad, s.close_camera_fovy_rad, s.end_camera_fovy_rad)):
            raise ValueError("camera fovy must be in (0, 3) rad")
        if s.plate_width_m <= 0 or s.seam_length_m <= 0:
            raise ValueError("plate dimensions must be positive")
        if t.duration_s <= 0 or t.dt_s <= 0 or t.dt_s > t.duration_s:
            raise ValueError("duration_s and dt_s must be positive, dt <= duration")
        if t.speed_m_s < 0 or t.weave_amplitude_m < 0 or t.weave_frequency_hz < 0:
            raise ValueError("speed, weave amplitude and frequency must be >= 0")
        if t.fault not in ("none", "angle_drift", "lateral_offset",
                           "speed_change", "stickout_change"):
            raise ValueError(f"unknown fault '{t.fault}'")
        if s.tag_size_m <= 0 or s.reference_tag_size_m <= 0:
            raise ValueError("tag sizes must be positive")
        if len(s.tip_offset_m) != 3:
            raise ValueError("tip_offset_m must have 3 components")
        if s.image_width < 64 or s.image_height < 64:
            raise ValueError("image size too small")
        return self

    def to_dict(self):
        return asdict(self)


def load_config(path=None):
    """Load YAML config (nested trajectory/scene/imu) or return defaults."""
    cfg = SimConfig()
    if path is None:
        return cfg.validate()
    import yaml
    try:
        with open(path) as f:
            data = yaml.safe_load(f) or {}
    except FileNotFoundError:
        raise ValueError(f"config file not found: {path}")
    except yaml.YAMLError as e:
        raise ValueError(f"config file is not valid YAML: {path} ({e})")
    if not isinstance(data, dict):
        raise ValueError("config must be a mapping with trajectory/scene/imu keys")
    for section, cls in (("trajectory", TrajectoryConfig),
                         ("scene", SceneConfig), ("imu", ImuConfig)):
        values = data.get(section) or {}
        if not isinstance(values, dict):
            raise ValueError(f"config section '{section}' must be a mapping")
        known = set(cls.__dataclass_fields__)
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"unknown {section} keys: {sorted(unknown)}")
        obj = getattr(cfg, section)
        for k, v in values.items():
            if isinstance(getattr(obj, k), tuple):
                if not isinstance(v, (list, tuple)):
                    raise ValueError(f"{section}.{k} must be a list of numbers")
                v = tuple(v)
            setattr(obj, k, v)
    unknown = set(data) - {"trajectory", "scene", "imu"}
    if unknown:
        raise ValueError(f"unknown config sections: {sorted(unknown)}")
    return cfg.validate()
