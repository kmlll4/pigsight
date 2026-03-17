"""
estimate_poses_from_db.py

DBからカメラキャリブレーション情報を取得し、
defish座標からpose推定を行い結果をJSONに保存する。

Usage:
  .venv/bin/python3 estimate_poses_from_db.py

出力:
  output/poses/camera_poses_{farm}.json
"""

import cv2
import json
import math
import numpy as np
import os

from pigsight.db import FARMS, fetch_cameras
from pigsight.calibration import load_calibration
from pigsight.defish import recover_raw_coords
from pigsight.pose import fisheye_project, estimate_pose, compute_oc_offset

# ============================================================
# Config
# ============================================================

SSH_HOST = '100.98.180.73'
FARM_NAME = FARMS[SSH_HOST]

CALIB_XML = "fisheye_params.xml"


# ============================================================
# Main
# ============================================================

def main():
    K, D, cal_w, cal_h = load_calibration(CALIB_XML)
    print(f"[INFO] Calibration: {cal_w}x{cal_h}")

    print(f"[INFO] Fetching camera data from DB ({FARM_NAME})...")
    cameras = fetch_cameras(SSH_HOST)
    print(f"[INFO] {len(cameras)} cameras found")

    results = {}

    for cam in cameras:
        cam_id = cam["camera_id"]
        cam_name = cam["camera_name"]
        pen_w = cam["top_edge_distance_mm"] / 1000.0
        pen_d = cam["left_edge_distance_mm"] / 1000.0
        hw, hd = pen_w / 2, pen_d / 2

        WORLD_POINTS = np.array([
            [-hw, -hd, 0.0],
            [+hw, -hd, 0.0],
            [-hw, +hd, 0.0],
            [+hw, +hd, 0.0],
        ], dtype=np.float64)

        print(f"\n  Camera {cam_id} ({cam_name}) pen={pen_w}x{pen_d}m rotation={cam['rotation_degree']}°")

        # 1. Recover raw fisheye coordinates
        raw_pts, defish_pts = recover_raw_coords(cam, cal_w, cal_h)

        # 2. Estimate pose
        rvec, tvec = estimate_pose(WORLD_POINTS, raw_pts, K, D)

        # 3. Extract camera position and orientation
        R, _ = cv2.Rodrigues(rvec.reshape(3, 1))
        camera_pos = (-R.T @ tvec.reshape(3, 1)).flatten()
        camera_pos[2] = abs(camera_pos[2])

        sy = math.sqrt(R[0, 0]**2 + R[1, 0]**2)
        if sy > 1e-6:
            roll = math.degrees(math.atan2(R[2, 1], R[2, 2]))
            pitch = math.degrees(math.atan2(-R[2, 0], sy))
            yaw = math.degrees(math.atan2(R[1, 0], R[0, 0]))
        else:
            roll = math.degrees(math.atan2(-R[1, 2], R[1, 1]))
            pitch = math.degrees(math.atan2(-R[2, 0], sy))
            yaw = 0.0

        optical_axis = R.T @ np.array([0, 0, 1], dtype=np.float64)
        tilt = math.degrees(
            math.acos(abs(optical_axis[2]) / np.linalg.norm(optical_axis)))

        # 4. Reprojection error
        projected = fisheye_project(WORLD_POINTS, rvec, tvec, K, D)
        errors = np.linalg.norm(raw_pts - projected, axis=1)
        mean_error = float(np.mean(errors))

        # 5. Optical center offset
        oc_offset_x, oc_offset_y = compute_oc_offset(
            defish_pts, cal_w, cal_h, pen_w, pen_d)

        print(f"    pos=({camera_pos[0]:+.2f}, {camera_pos[1]:+.2f}, {camera_pos[2]:.2f})m "
              f"tilt={tilt:.1f}° error={mean_error:.1f}px")

        results[cam_name] = {
            "camera_id": cam_id,
            "pen_w_m": pen_w,
            "pen_d_m": pen_d,
            "cam_x": round(camera_pos[0], 2),
            "cam_y": round(camera_pos[1], 2),
            "cam_h": round(camera_pos[2], 2),
            "cam_roll": round(roll, 1),
            "cam_pitch": round(pitch, 1),
            "cam_yaw": round(yaw, 1),
            "cam_tilt": round(tilt, 1),
            "oc_x": round(oc_offset_x, 2),
            "oc_y": round(oc_offset_y, 2),
            "reprojection_error_px": round(mean_error, 1),
        }

    out_dir = "output/poses"
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, f"camera_poses_{FARM_NAME}.json")
    with open(json_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[INFO] Saved: {json_path} ({len(results)} cameras)")


if __name__ == "__main__":
    main()
