"""AprilTag evaluation on rendered frames vs ground truth.

Detects torch tag id 0 and reference tag id 1 with pupil-apriltags,
solves each pose with solvePnP (IPPE), expresses the torch in the
reference-tag frame, applies the known tip offset, and compares the
recovered tip position with trajectory ground truth.
"""
import numpy as np

from .scene import camera_intrinsics

_detector = None


def _get_detector():
    global _detector
    if _detector is None:
        from pupil_apriltags import Detector
        import os
        _detector = Detector(families="tag36h11",
                             nthreads=os.cpu_count() or 1,
                             quad_decimate=1.0)
    return _detector


def detect_tags(gray):
    return {t.tag_id: np.asarray(t.corners, float)
            for t in _get_detector().detect(gray)}


def _tag_object_points(size_m):
    h = size_m / 2.0
    # pupil-apriltags corner order: top-right, top-left, bottom-left,
    # bottom-right; tag frame x right, y toward top edge, z out of face
    # (same convention as apriltag-welding-home-test).
    return np.array([[h, h, 0], [-h, h, 0], [-h, -h, 0], [h, -h, 0]],
                    dtype=np.float64)


def solve_tag_pose(corners_px, size_m, K):
    import cv2
    ok, rvec, tvec = cv2.solvePnP(
        _tag_object_points(size_m), np.asarray(corners_px, np.float64),
        np.asarray(K, np.float64), np.zeros(5), flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        return None
    R, _ = cv2.Rodrigues(rvec)
    return R, tvec.reshape(3)


def evaluate_frame(image_rgb, config, camera="wide"):
    """Return dict with detected ids and recovered tip in reference
    frame (or None tip if either tag missing)."""
    import cv2
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    tags = detect_tags(gray)
    result = {"detected_ids": sorted(tags), "tip_pos_m": None}
    if 0 not in tags or 1 not in tags:
        return result
    fx, fy, cx, cy = camera_intrinsics(config, camera)
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    p_ref = solve_tag_pose(tags[1], config.scene.reference_tag_size_m, K)
    p_tor = solve_tag_pose(tags[0], config.scene.tag_size_m, K)
    if p_ref is None or p_tor is None:
        return result
    R_ref, t_ref = p_ref
    R_tor, t_tor = p_tor
    R_rel = R_ref.T @ R_tor
    t_rel = R_ref.T @ (t_tor - t_ref)
    offset = np.asarray(config.scene.tip_offset_m, float)
    result["tip_pos_m"] = t_rel + R_rel @ offset
    result["R_rel"] = R_rel
    return result


def evaluate_frames(frames, config, camera="wide"):
    """frames: iterable of Frame with images[camera] set.
    Returns stats dict: detection rate, tip error median/mean/max (m)."""
    errors = []
    n = 0
    detected = 0
    for frame in frames:
        image = frame.images.get(camera)
        if image is None:
            continue
        n += 1
        res = evaluate_frame(image, config, camera)
        if res["tip_pos_m"] is not None:
            detected += 1
            errors.append(float(np.linalg.norm(
                res["tip_pos_m"] - frame.tip_pos)))
    stats = {
        "frames": n,
        "detected": detected,
        "detection_rate": (detected / n) if n else 0.0,
        "tip_error_median_m": float(np.median(errors)) if errors else None,
        "tip_error_mean_m": float(np.mean(errors)) if errors else None,
        "tip_error_max_m": float(np.max(errors)) if errors else None,
    }
    return stats
