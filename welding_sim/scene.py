"""MuJoCo scene: table, plates with seam, torch with AprilTag bracket,
reference tag, wide + close cameras.

World frame = reference tag frame: origin at reference tag centre,
x across seam, y along seam, z up. Torch body frame = torch-tag frame
(origin at tag centre, +x toward tip, +z out of tag face); the body is
mocap-driven from the trajectory each step.
"""
import os
import numpy as np

_ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
# Tag plane total size / black-square size: white quiet zone around marker.
_PLANE_RATIO = 1.4


def generate_tag_texture(tag_id, path):
    """Write a tag36h11 texture PNG: marker centred with white quiet zone.

    The black square occupies 1/_PLANE_RATIO of the texture width, so a
    plane of size tag_size*_PLANE_RATIO shows a tag_size black square.
    """
    import cv2
    total = 980
    marker_px = int(round(total / _PLANE_RATIO))
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    marker = cv2.aruco.generateImageMarker(d, int(tag_id), marker_px,
                                           borderBits=1)
    img = np.full((total, total), 255, np.uint8)
    off = (total - marker_px) // 2
    img[off:off + marker_px, off:off + marker_px] = marker
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not cv2.imwrite(path, img):
        raise RuntimeError(f"could not write tag texture to {path}")
    return path


def _lookat_quat(pos, look):
    """MuJoCo camera quat (wxyz): camera looks along -z, x right, y up."""
    import mujoco
    pos = np.asarray(pos, float); look = np.asarray(look, float)
    forward = look - pos
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, [0.0, 0.0, 1.0])
    if np.linalg.norm(right) < 1e-9:
        right = np.array([1.0, 0.0, 0.0])
    right = right / np.linalg.norm(right)
    up = np.cross(right, forward)
    R = np.column_stack([right, up, -forward])
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, R.reshape(-1))
    return quat


def camera_intrinsics(config, camera="wide"):
    """Pinhole intrinsics (fx, fy, cx, cy) for a rendered camera."""
    s = config.scene
    fovys = {"wide": s.wide_camera_fovy_rad, "close": s.close_camera_fovy_rad,
             "end": s.end_camera_fovy_rad}
    if camera not in fovys:
        raise ValueError(f"unknown camera '{camera}' (wide, close or end)")
    fovy = fovys[camera]
    fy = (s.image_height / 2.0) / np.tan(fovy / 2.0)
    return float(fy), float(fy), s.image_width / 2.0, s.image_height / 2.0


def build_model(config):
    """Return (MjModel, ids dict). Generates tag textures if needed."""
    import mujoco
    s = config.scene
    tex0 = generate_tag_texture(0, os.path.join(_ASSETS, "tag0.png"))
    tex1 = generate_tag_texture(1, os.path.join(_ASSETS, "tag1.png"))
    tex3 = generate_tag_texture(3, os.path.join(_ASSETS, "tag3.png"))
    tex4 = generate_tag_texture(4, os.path.join(_ASSETS, "tag4.png"))
    tag_half = s.tag_size_m * _PLANE_RATIO / 2.0
    ref_half = s.reference_tag_size_m * _PLANE_RATIO / 2.0
    tip = np.asarray(s.tip_offset_m, float)
    gap = 0.002
    plate_x = s.plate_width_m / 2.0 + gap / 2.0
    wide_q = _lookat_quat(s.wide_camera_pos_m, s.wide_camera_look_m)
    close_q = _lookat_quat(s.close_camera_pos_m, s.close_camera_look_m)
    end_q = _lookat_quat(s.end_camera_pos_m, s.end_camera_look_m)
    fovy_w = np.degrees(s.wide_camera_fovy_rad)
    fovy_c = np.degrees(s.close_camera_fovy_rad)
    fovy_e = np.degrees(s.end_camera_fovy_rad)

    def v(a):
        return " ".join(f"{x:.6g}" for x in a)

    xml = f"""
<mujoco model="welding_sim">
  <compiler angle="degree"/>
  <option gravity="0 0 -9.81"/>
  <visual><global offwidth="{s.image_width}" offheight="{s.image_height}"/></visual>
  <asset>
    <texture name="tag0" type="2d" file="{tex0}"/>
    <texture name="tag1" type="2d" file="{tex1}"/>
    <texture name="tag3" type="2d" file="{tex3}"/>
    <texture name="tag4" type="2d" file="{tex4}"/>
    <material name="tag0_mat" texture="tag0" texrepeat="1 1"/>
    <material name="tag1_mat" texture="tag1" texrepeat="1 1"/>
    <material name="tag3_mat" texture="tag3" texrepeat="1 1"/>
    <material name="tag4_mat" texture="tag4" texrepeat="1 1"/>
    <material name="plate" rgba="0.55 0.58 0.62 1"/>
    <material name="table" rgba="0.35 0.30 0.26 1"/>
    <material name="torch" rgba="0.15 0.15 0.18 1"/>
    <material name="bracket" rgba="0.75 0.35 0.15 1"/>
  </asset>
  <worldbody>
    <light name="key" pos="0.4 0.1 0.8" dir="-0.4 -0.1 -1" diffuse="0.9 0.9 0.9"/>
    <light name="fill" pos="-0.4 0.3 0.6" dir="0.4 -0.3 -1" diffuse="0.5 0.5 0.5"/>
    <geom name="table" type="box" pos="0 {s.seam_length_m/2} {-s.plate_thickness_m-0.02}"
          size="0.25 {s.seam_length_m/2+0.1} 0.02" material="table"/>
    <geom name="plate_left" type="box" pos="{-plate_x} {s.seam_length_m/2} {-s.plate_thickness_m/2}"
          size="{s.plate_width_m/2} {s.seam_length_m/2} {s.plate_thickness_m/2}" material="plate"/>
    <geom name="plate_right" type="box" pos="{plate_x} {s.seam_length_m/2} {-s.plate_thickness_m/2}"
          size="{s.plate_width_m/2} {s.seam_length_m/2} {s.plate_thickness_m/2}" material="plate"/>
    <geom name="reference_tag" type="plane" pos="0 0 0.001"
          size="{ref_half} {ref_half} 0.001" material="tag1_mat"/>
    <body name="torch" mocap="true" pos="0 0 0.15">
      <geom name="torch_tag" type="plane" pos="0 0 0" size="{tag_half} {tag_half} 0.001"
            material="tag0_mat"/>
      <geom name="bracket" type="box" pos="0 0 -0.0015" size="{tag_half} {tag_half} 0.0012"
            material="bracket"/>
      <geom name="torch_tag_back" type="plane" pos="0 0 -0.030" euler="180 0 0"
            size="{tag_half} {tag_half} 0.001" material="tag3_mat"/>
      <geom name="bracket_back" type="box" pos="0 0 -0.0285" size="{tag_half} {tag_half} 0.0012"
            material="bracket"/>
      <geom name="torch_tag_side" type="plane" pos="0 -0.015 -0.015" euler="90 0 0"
            size="{tag_half} {tag_half} 0.001" material="tag4_mat"/>
      <geom name="nozzle" type="cylinder" pos="{tip[0]-0.045} 0 {tip[2]}"
            size="0.008 0.045" euler="0 90 0" material="torch"/>
      <geom name="neck" type="cylinder" pos="{tip[0]-0.10} 0 {tip[2]}"
            size="0.006 0.02" euler="0 90 0" material="torch"/>
      <geom name="handle" type="cylinder" pos="-0.03 0 {tip[2]}"
            size="0.014 0.07" euler="0 90 0" material="torch"/>
      <site name="tip" pos="{v(tip)}" size="0.002" rgba="1 0 0 1"/>
    </body>
    <camera name="wide" pos="{v(s.wide_camera_pos_m)}" quat="{v(wide_q)}" fovy="{fovy_w:.6g}"/>
    <camera name="close" pos="{v(s.close_camera_pos_m)}" quat="{v(close_q)}" fovy="{fovy_c:.6g}"/>
    <camera name="end" pos="{v(s.end_camera_pos_m)}" quat="{v(end_q)}" fovy="{fovy_e:.6g}"/>
  </worldbody>
</mujoco>
"""
    model = mujoco.MjModel.from_xml_string(xml)
    ids = {
        "torch_body": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torch"),
        "tip_site": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "tip"),
        "wide_camera": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "wide"),
        "close_camera": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "close"),
        "end_camera": mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "end"),
    }
    return model, ids
