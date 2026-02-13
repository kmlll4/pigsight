"""
pose_estimate.py

Estimate camera pose from 4 pen corner points on a raw fisheye image.

1. Load fisheye calibration (K, D) and raw image
2. solvePnP (pinhole) for initial guess
3. scipy.least_squares with fisheye equidistant model to refine rvec/tvec
4. Output: raw image with points, u/Users/katsuhiro/Desktop/Screenshot 2026-02-13 at 15.38.23.pngndistorted image with points, 3D visualization

Usage:
  python pose_estimate.py
  python pose_estimate.py -c corners.json
"""

import argparse
import cv2
import json
import math
import numpy as np
import os
import sys
from scipy.optimize import least_squares

# ============================================================
# Config
# ============================================================

CALIB_XML = "/Users/katsuhiro/Workspace/sandbox/pigsight/fisheye_params.xml"
CORNERS_JSON = "corners.json"
OUTPUT_DIR = "output_pose"

# Pen: 3m x 4m
# World coords: TL = origin, X = TL->TR (3m), Y = TL->BL (4m)
WORLD_POINTS = np.array([
    [0.0, 0.0, 0.0],   # TL
    [3.0, 0.0, 0.0],   # TR
    [0.0, 4.0, 0.0],   # BL
    [3.0, 4.0, 0.0],   # BR
], dtype=np.float64)

PEN_W, PEN_D = 3.0, 4.0
LABELS = ["TL", "TR", "BL", "BR"]


# ============================================================
# Calibration
# ============================================================

def load_calibration(xml_path):
    fs = cv2.FileStorage(xml_path, cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        print(f"[ERROR] Cannot open: {xml_path}", file=sys.stderr)
        sys.exit(1)
    K = fs.getNode("K").mat()
    D = fs.getNode("D").mat()
    w = int(fs.getNode("image_width").real())
    h = int(fs.getNode("image_height").real())
    fs.release()
    return K, D, w, h


def load_corners(json_path):
    """Load corner points from JSON file saved by select_corners.py"""
    with open(json_path, "r") as f:
        data = json.load(f)

    # Extract raw_points_array in order: TL, TR, BL, BR
    raw_points = np.array(data["raw_points_array"], dtype=np.float64)
    image_path = data.get("image", None)

    return raw_points, image_path


# ============================================================
# Fisheye equidistant projection (world -> raw fisheye pixel)
# ============================================================

def fisheye_project(world_pts, rvec, tvec, K, D):
    R, _ = cv2.Rodrigues(rvec.reshape(3, 1))
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    d = D.flatten()
    k1, k2, k3, k4 = (d[i] if i < len(d) else 0.0 for i in range(4))

    projected = []
    for pt in world_pts:
        pc = R @ pt + tvec.flatten()
        if abs(pc[2]) < 1e-10:
            projected.append([1e6, 1e6])
            continue
        xp, yp = pc[0] / pc[2], pc[1] / pc[2]
        r = math.sqrt(xp * xp + yp * yp)
        if r < 1e-10:
            projected.append([cx, cy])
            continue
        theta = math.atan(r)
        t2 = theta * theta
        theta_d = theta * (1.0 + k1*t2 + k2*t2**2 + k3*t2**3 + k4*t2**4)
        s = theta_d / r
        projected.append([fx * s * xp + cx, fy * s * yp + cy])
    return np.array(projected, dtype=np.float64)


# ============================================================
# Pose estimation
# ============================================================

def residuals(params, world_pts, image_pts, K, D):
    rvec, tvec = params[:3], params[3:6]
    proj = fisheye_project(world_pts, rvec, tvec, K, D)
    return (proj - image_pts).flatten()


def estimate_pose(world_pts, image_pts, K, D):
    ok, rvec0, tvec0 = cv2.solvePnP(
        world_pts, image_pts, K, np.zeros(4),
        flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        rvec0 = np.zeros(3)
        tvec0 = np.array([-1.5, -2.0, 2.5])
    else:
        rvec0, tvec0 = rvec0.flatten(), tvec0.flatten()

    print(f"\n[INFO] Initial (solvePnP):")
    print(f"  rvec = [{rvec0[0]:.4f}, {rvec0[1]:.4f}, {rvec0[2]:.4f}]")
    print(f"  tvec = [{tvec0[0]:.4f}, {tvec0[1]:.4f}, {tvec0[2]:.4f}]")

    result = least_squares(
        residuals, np.concatenate([rvec0, tvec0]),
        args=(world_pts, image_pts, K, D),
        method='lm', ftol=1e-12, xtol=1e-12, max_nfev=10000)

    rvec, tvec = result.x[:3], result.x[3:6]
    print(f"\n[INFO] Optimized:")
    print(f"  rvec = [{rvec[0]:.6f}, {rvec[1]:.6f}, {rvec[2]:.6f}]")
    print(f"  tvec = [{tvec[0]:.6f}, {tvec[1]:.6f}, {tvec[2]:.6f}]")
    print(f"  cost = {result.cost:.6f}, nfev = {result.nfev}")
    return rvec, tvec


# ============================================================
# Image output
# ============================================================

def draw_points(img, detected, reprojected, labels):
    """Draw detected (colored circle) and reprojected (red cross) points."""
    colors = [(0, 255, 255), (0, 100, 255), (255, 150, 0), (255, 0, 255)]
    for i, label in enumerate(labels):
        dx, dy = int(detected[i][0]), int(detected[i][1])
        px, py = int(reprojected[i][0]), int(reprojected[i][1])
        cv2.circle(img, (dx, dy), 12, colors[i], 3)
        cv2.putText(img, label, (dx + 16, dy - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, colors[i], 2)
        cv2.drawMarker(img, (px, py), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
        cv2.line(img, (dx, dy), (px, py), (0, 0, 255), 1)


def save_images(raw_img, K, D, cal_w, cal_h, raw_pts, projected, output_dir):
    """Save raw image and undistorted image, both with overlay points."""
    # --- Raw image with points ---
    vis_raw = raw_img.copy()
    draw_points(vis_raw, raw_pts, projected, LABELS)
    cv2.imwrite(os.path.join(output_dir, "raw_with_points.png"), vis_raw)
    print(f"[INFO] Saved: {output_dir}/raw_with_points.png")

    # --- Undistorted image with points ---
    img_undist = cv2.fisheye.undistortImage(
        raw_img, K, D, Knew=K, new_size=(cal_w, cal_h))

    pts_undist = cv2.fisheye.undistortPoints(
        raw_pts.reshape(-1, 1, 2).astype(np.float64), K, D, P=K
    ).reshape(-1, 2)

    proj_undist = cv2.fisheye.undistortPoints(
        projected.reshape(-1, 1, 2).astype(np.float64), K, D, P=K
    ).reshape(-1, 2)

    vis_undist = img_undist.copy()
    draw_points(vis_undist, pts_undist, proj_undist, LABELS)
    cv2.imwrite(os.path.join(output_dir, "undistorted_with_points.png"), vis_undist)
    print(f"[INFO] Saved: {output_dir}/undistorted_with_points.png")


# ============================================================
# 3D visualization with matplotlib
# ============================================================

def visualize_3d(camera_pos, roll, pitch, yaw, tilt, optical_axis, output_dir):
    """3D visualization using matplotlib with text labels"""
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

    cam_x, cam_y, cam_z = camera_pos

    fig = plt.figure(figsize=(16, 12))
    ax = fig.add_subplot(111, projection='3d')

    # 1. Pen floor (filled polygon) - SWAP X and Y for correct display
    pen_y = [0, PEN_W, PEN_W, 0, 0]  # Y-axis: left-right (3m)
    pen_x = [0, 0, PEN_D, PEN_D, 0]  # X-axis: front-back (4m)
    pen_z = [0, 0, 0, 0, 0]
    ax.plot(pen_x, pen_y, pen_z, 'g-', linewidth=3, label='Pen floor')

    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    verts = [[(0, 0, 0), (0, PEN_W, 0), (PEN_D, PEN_W, 0), (PEN_D, 0, 0)]]
    poly = Poly3DCollection(verts, alpha=0.2, facecolor='green', edgecolor='green')
    ax.add_collection3d(poly)

    # 2. Grid on floor - SWAPPED
    for x in np.arange(0, PEN_D + 0.5, 0.5):
        ax.plot([x, x], [0, PEN_W], [0, 0], 'gray', linewidth=0.5, alpha=0.3)
    for y in np.arange(0, PEN_W + 0.5, 0.5):
        ax.plot([0, PEN_D], [y, y], [0, 0], 'gray', linewidth=0.5, alpha=0.3)

    # 3. Corner points with LARGE TEXT LABELS - SWAPPED X and Y
    # Original: TL(0,0) TR(3,0) BL(0,4) BR(3,4) where X=left-right, Y=front-back
    # Display: TL(0,0) TR(0,3) BL(4,0) BR(4,3) where X=front-back, Y=left-right
    corners = [(0, 0, 0), (0, PEN_W, 0), (PEN_D, 0, 0), (PEN_D, PEN_W, 0)]
    colors = ['yellow', 'red', 'blue', 'magenta']
    labels = ['TL', 'TR', 'BL', 'BR']

    for (x, y, z), col, lbl in zip(corners, colors, labels):
        # Large marker
        ax.scatter(x, y, z, c=col, s=500, marker='o', edgecolors='black',
                   linewidths=3, zorder=10)
        # LARGE TEXT LABEL
        ax.text(x, y, z + 0.25, lbl, fontsize=18, fontweight='bold',
                ha='center', va='bottom', color=col,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                         edgecolor=col, linewidth=2))

    # 4. Camera position - SWAPPED
    ax.scatter(cam_y, cam_x, cam_z, c='orangered', s=600, marker='D',
               edgecolors='black', linewidths=3, label='Camera', zorder=10)
    ax.text(cam_y, cam_x, cam_z + 0.3, 'CAMERA', fontsize=16, fontweight='bold',
            ha='center', va='bottom', color='orangered',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white',
                     edgecolor='orangered', linewidth=2))

    # 5. Camera orientation axes (RGB = XYZ) - Show Roll/Pitch/Yaw
    # Build rotation matrix from Roll, Pitch, Yaw
    roll_rad = np.radians(roll)
    pitch_rad = np.radians(pitch)
    yaw_rad = np.radians(yaw)

    # Rotation matrices
    Rx = np.array([[1, 0, 0],
                   [0, np.cos(roll_rad), -np.sin(roll_rad)],
                   [0, np.sin(roll_rad), np.cos(roll_rad)]])
    Ry = np.array([[np.cos(pitch_rad), 0, np.sin(pitch_rad)],
                   [0, 1, 0],
                   [-np.sin(pitch_rad), 0, np.cos(pitch_rad)]])
    Rz = np.array([[np.cos(yaw_rad), -np.sin(yaw_rad), 0],
                   [np.sin(yaw_rad), np.cos(yaw_rad), 0],
                   [0, 0, 1]])

    # Combined rotation: R = Rz * Ry * Rx
    R = Rz @ Ry @ Rx

    # Camera axes in world coordinates (columns of R)
    cam_x_axis = R[:, 0]  # Red axis
    cam_y_axis = R[:, 1]  # Green axis
    cam_z_axis = R[:, 2]  # Blue axis (optical axis direction)

    # Draw camera orientation axes - SWAPPED for display
    axis_length = 1.0  # 1 meter arrows

    # X-axis (Red)
    x_end = np.array([cam_x, cam_y, cam_z]) + cam_x_axis * axis_length
    ax.plot([cam_y, x_end[1]], [cam_x, x_end[0]], [cam_z, x_end[2]],
            'red', linewidth=4, label='Cam X-axis')

    # Y-axis (Green)
    y_end = np.array([cam_x, cam_y, cam_z]) + cam_y_axis * axis_length
    ax.plot([cam_y, y_end[1]], [cam_x, y_end[0]], [cam_z, y_end[2]],
            'lime', linewidth=4, label='Cam Y-axis')

    # Z-axis (Blue) - should align with optical axis
    z_end = np.array([cam_x, cam_y, cam_z]) + cam_z_axis * axis_length
    ax.plot([cam_y, z_end[1]], [cam_x, z_end[0]], [cam_z, z_end[2]],
            'blue', linewidth=4, label='Cam Z-axis (optical)')

    # 6. Optical axis reference (lighter) - SWAPPED
    opt_dir = optical_axis / np.linalg.norm(optical_axis)
    opt_end = np.array([cam_x, cam_y, cam_z]) + opt_dir * min(cam_z * 0.8, 2.0)
    ax.plot([cam_y, opt_end[1]], [cam_x, opt_end[0]], [cam_z, opt_end[2]],
            'orange', linewidth=2, linestyle='--', alpha=0.5)

    # 7. Vertical line - SWAPPED
    ax.plot([cam_y, cam_y], [cam_x, cam_x], [0, cam_z],
            'gray', linewidth=2, linestyle=':', alpha=0.6, label='Vertical')

    # 8. Ground projection - SWAPPED
    ax.scatter(cam_y, cam_x, 0, c='orangered', s=200, marker='o',
               edgecolors='black', linewidths=2, alpha=0.4)

    # 9. Axes labels and limits
    ax.set_xlabel('X (m)', fontsize=14, fontweight='bold')
    ax.set_ylabel('Y (m)', fontsize=14, fontweight='bold')
    ax.set_zlabel('Z (m)', fontsize=14, fontweight='bold')

    ax.set_xlim(-PEN_D*0.3, PEN_D*1.3)
    ax.set_ylim(-PEN_W*0.3, PEN_W*1.3)
    ax.set_zlim(0, cam_z*1.5)

    # 10. Title with all info
    title = (f'Camera Pose 3D Visualization\n'
             f'Position: ({cam_x:+.2f}, {cam_y:+.2f}, {cam_z:.2f})m | '
             f'Roll: {roll:+.1f}° Pitch: {pitch:+.1f}° Yaw: {yaw:+.1f}° | '
             f'Tilt: {tilt:.1f}°')
    ax.set_title(title, fontsize=14, fontweight='bold', pad=20)

    # 11. View angle (looking from above-right-front)
    # elev=30 (30° above horizon), azim=225 (viewing from -X,-Y direction)
    ax.view_init(elev=30, azim=225)
    ax.legend(loc='upper right', fontsize=11)
    ax.grid(True, alpha=0.3)

    # Add coordinate system info
    info_text = (f"Pen Floor (X-Y plane, Z=up):\n"
                 f"TL (Yellow) = (0,0,0)\n"
                 f"TR (Red) = (0,{PEN_W:.0f},0) +Y\n"
                 f"BL (Blue) = ({PEN_D:.0f},0,0) +X\n"
                 f"BR (Magenta) = ({PEN_D:.0f},{PEN_W:.0f},0)")
    ax.text2D(0.02, 0.98, info_text, transform=ax.transAxes,
              fontsize=11, verticalalignment='top', fontweight='bold',
              bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.9))

    plt.tight_layout()

    # Print info
    print(f"\n{'='*70}")
    print("3D VISUALIZATION (matplotlib)")
    print(f"{'='*70}")
    print(f"\nCorner Positions:")
    print(f"  TL (0, 0) = Yellow (origin)")
    print(f"  TR ({PEN_W:.1f}, 0) = Red")
    print(f"  BL (0, {PEN_D:.1f}) = Blue")
    print(f"  BR ({PEN_W:.1f}, {PEN_D:.1f}) = Magenta")
    print(f"\nCamera Position: ({cam_x:+.3f}, {cam_y:+.3f}, {cam_z:.3f})m")
    print(f"Orientation: Roll={roll:+.1f}° Pitch={pitch:+.1f}° Yaw={yaw:+.1f}° Tilt={tilt:.1f}°")
    print(f"{'='*70}\n")

    # Save the figure
    output_path = os.path.join(output_dir, "camera_pose_3d.png")
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"[INFO] Saved: {output_path}")

    plt.show()


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Estimate camera pose from corner points")
    parser.add_argument("-c", "--corners", default=CORNERS_JSON, help="Corner points JSON file")
    parser.add_argument("--calib", default=CALIB_XML, help="Calibration XML file")
    parser.add_argument("-o", "--output", default=OUTPUT_DIR, help="Output directory")
    args = parser.parse_args()

    output_dir = args.output
    os.makedirs(output_dir, exist_ok=True)

    # 1. Load calibration
    K, D, cal_w, cal_h = load_calibration(args.calib)
    print("=" * 60)
    print("Camera Calibration")
    print("=" * 60)
    print(f"  Image: {cal_w}x{cal_h}")
    print(f"  fx={K[0,0]:.4f}  fy={K[1,1]:.4f}  cx={K[0,2]:.4f}  cy={K[1,2]:.4f}")
    print(f"  D={D.flatten()}")

    # 2. Load corner points from JSON
    if not os.path.exists(args.corners):
        print(f"[ERROR] Cannot find: {args.corners}", file=sys.stderr)
        print(f"[INFO] Run select_corners.py first to generate the corners file.", file=sys.stderr)
        sys.exit(1)

    raw_points, image_path = load_corners(args.corners)
    print(f"\n[INFO] Loaded corners from: {args.corners}")

    # 3. Load image
    if image_path and os.path.exists(image_path):
        img_raw = cv2.imread(image_path)
    else:
        print(f"[WARN] Image path from JSON not found, trying default...")
        img_raw = None

    if img_raw is None:
        print(f"[ERROR] Cannot read image", file=sys.stderr)
        sys.exit(1)

    print(f"\n[INFO] Raw fisheye points:")
    for i, lb in enumerate(LABELS):
        print(f"  {lb}: ({raw_points[i,0]:.0f}, {raw_points[i,1]:.0f})")

    # 4. Estimate pose
    rvec, tvec = estimate_pose(WORLD_POINTS, raw_points, K, D)

    # 4. Extract camera position and orientation
    R, _ = cv2.Rodrigues(rvec.reshape(3, 1))
    camera_pos = (-R.T @ tvec.reshape(3, 1)).flatten()
    camera_pos[2] = abs(camera_pos[2])

    sy = math.sqrt(R[0, 0]**2 + R[1, 0]**2)
    if sy > 1e-6:
        roll  = math.degrees(math.atan2(R[2, 1], R[2, 2]))
        pitch = math.degrees(math.atan2(-R[2, 0], sy))
        yaw   = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    else:
        roll  = math.degrees(math.atan2(-R[1, 2], R[1, 1]))
        pitch = math.degrees(math.atan2(-R[2, 0], sy))
        yaw   = 0.0

    optical_axis = R.T @ np.array([0, 0, 1], dtype=np.float64)
    tilt = math.degrees(
        math.acos(abs(optical_axis[2]) / np.linalg.norm(optical_axis)))

    # 5. Reprojection error
    projected = fisheye_project(WORLD_POINTS, rvec, tvec, K, D)
    errors = np.linalg.norm(raw_points - projected, axis=1)

    # 6. Print results
    print(f"\n{'='*60}")
    print("RESULTS")
    print(f"{'='*60}")
    print(f"\nCamera Position (TL=origin, pen={PEN_W}m x {PEN_D}m)")
    print(f"  X      : {camera_pos[0]:+.3f} m  ({camera_pos[0]/PEN_W*100:.1f}%)")
    print(f"  Y      : {camera_pos[1]:+.3f} m  ({camera_pos[1]/PEN_D*100:.1f}%)")
    print(f"  Height : {camera_pos[2]:.3f} m")
    print(f"\nOrientation")
    print(f"  Roll  : {roll:+.2f} deg")
    print(f"  Pitch : {pitch:+.2f} deg")
    print(f"  Yaw   : {yaw:+.2f} deg")
    print(f"  Tilt  : {tilt:.2f} deg (from vertical)")
    print(f"\nReprojection Error (raw fisheye px)")
    for i, lb in enumerate(LABELS):
        print(f"  {lb}: {errors[i]:.2f} px  "
              f"(raw: {raw_points[i,0]:.0f},{raw_points[i,1]:.0f}"
              f" -> proj: {projected[i,0]:.1f},{projected[i,1]:.1f})")
    print(f"  Mean: {np.mean(errors):.2f} px")

    # 7. Save images (raw + undistorted with overlay)
    save_images(img_raw, K, D, cal_w, cal_h, raw_points, projected, output_dir)

    # 8. 3D visualization
    visualize_3d(camera_pos, roll, pitch, yaw, tilt, optical_axis, output_dir)


if __name__ == "__main__":
    main()