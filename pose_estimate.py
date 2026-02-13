"""
pose_estimate.py

Estimate camera pose from 4 pen corner points on a raw fisheye image.

1. Load fisheye calibration (K, D) and raw image
2. solvePnP (pinhole) for initial guess
3. scipy.least_squares with fisheye equidistant model to refine rvec/tvec
4. Output: raw image with points, undistorted image with points, 3D HTML

Usage:
  python pose_estimate.py
"""

import cv2
import math
import numpy as np
import os
import sys
from scipy.optimize import least_squares

# ============================================================
# Config
# ============================================================

CALIB_XML = "/Users/katsuhiro/Workspace/sandbox/pigsight/fisheye_params.xml"
RAW_IMAGE = "/Users/katsuhiro/Workspace/sandbox/pigsight/raw_frame.png"
OUTPUT_DIR = "output_pose"

# Raw fisheye image coordinates [TL, TR, BL, BR]
RAW_POINTS = np.array([
    [938,  1548],   # TL
    [928,   770],   # TR
    [1906,  1420],   # BL
    [1864,   770],   # BR
], dtype=np.float64)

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


def save_images(raw_img, K, D, cal_w, cal_h, raw_pts, projected):
    """Save raw image and undistorted image, both with overlay points."""
    # --- Raw image with points ---
    vis_raw = raw_img.copy()
    draw_points(vis_raw, raw_pts, projected, LABELS)
    cv2.imwrite(os.path.join(OUTPUT_DIR, "raw_with_points.png"), vis_raw)
    print(f"[INFO] Saved: {OUTPUT_DIR}/raw_with_points.png")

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
    cv2.imwrite(os.path.join(OUTPUT_DIR, "undistorted_with_points.png"), vis_undist)
    print(f"[INFO] Saved: {OUTPUT_DIR}/undistorted_with_points.png")


# ============================================================
# 3D visualization (Plotly HTML)
# ============================================================

def save_3d_html(camera_pos, roll, pitch, yaw, tilt, optical_axis):
    cam_x, cam_y, cam_z = camera_pos
    opt_dir = optical_axis / np.linalg.norm(optical_axis)
    opt_plot = np.array([opt_dir[0], opt_dir[1], -abs(opt_dir[2])])
    end = np.array([cam_x, cam_y, cam_z]) + opt_plot * cam_z * 0.8

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8">
<title>Camera Pose 3D</title>
<script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
<style>
  body {{ margin:0; background:#0a0a0f; color:#ccc; font-family:monospace; }}
  #plot {{ width:100vw; height:100vh; }}
  #info {{ position:absolute; top:16px; left:16px; background:rgba(10,10,15,0.9);
           border:1px solid #ff6b35; border-radius:8px; padding:12px 16px;
           font-size:13px; line-height:1.6; z-index:10; }}
  #info b {{ color:#ff6b35; }}
</style>
</head><body>
<div id="info">
  <b>Camera Pose</b><br>
  X: {cam_x:+.3f} m &nbsp; Y: {cam_y:+.3f} m &nbsp; H: {cam_z:.3f} m<br>
  Roll: {roll:+.2f}&deg; &nbsp; Pitch: {pitch:+.2f}&deg; &nbsp; Yaw: {yaw:+.2f}&deg;<br>
  Tilt: {tilt:.2f}&deg; from vertical
</div>
<div id="plot"></div>
<script>
const W={PEN_W}, D={PEN_D};
const cam=[{cam_x},{cam_y},{cam_z}];
const optEnd=[{end[0]:.4f},{end[1]:.4f},{end[2]:.4f}];
const data = [
  {{type:'mesh3d', x:[0,W,W,0], y:[0,0,D,D], z:[0,0,0,0],
    i:[0,0], j:[1,2], k:[2,3], color:'#2a5a3a', opacity:0.4,
    hoverinfo:'skip', name:'Pen floor'}},
  {{type:'scatter3d', mode:'lines',
    x:[0,W,W,0,0], y:[0,0,D,D,0], z:[0,0,0,0,0],
    line:{{color:'#55cc77',width:5}}, hoverinfo:'skip', showlegend:false}},
  {{type:'scatter3d', mode:'lines', x:[0,W], y:[0,0], z:[0.01,0.01],
    line:{{color:'#ff6666',width:8}}, name:'TL-TR ('+W+'m)', hoverinfo:'skip'}},
  {{type:'scatter3d', mode:'lines', x:[0,W], y:[D,D], z:[0.01,0.01],
    line:{{color:'#6688ff',width:8}}, name:'BL-BR ('+W+'m)', hoverinfo:'skip'}},
  {{type:'scatter3d', mode:'markers+text',
    x:[0,W,0,W], y:[0,0,D,D], z:[0,0,0,0],
    marker:{{size:8, color:['#ffcc00','#ff6666','#6688ff','#cc66ff']}},
    text:['TL','TR','BL','BR'], textposition:'top center',
    textfont:{{size:13, color:['#ffcc00','#ff6666','#6688ff','#cc66ff'], family:'monospace'}},
    hovertemplate:'%{{text}}<br>(X:%{{x}}m, Y:%{{y}}m)<extra></extra>',
    showlegend:false}},
  {{type:'scatter3d', mode:'text',
    x:[W/2, W/2, -0.3, W+0.3], y:[-0.35, D+0.35, D/2, D/2], z:[0,0,0,0],
    text:[W+'m', W+'m', D+'m', D+'m'], textfont:{{size:11, color:'#888'}},
    hoverinfo:'skip', showlegend:false}},
  {{type:'scatter3d', mode:'markers+text',
    x:[cam[0]], y:[cam[1]], z:[cam[2]],
    marker:{{size:10, color:'#ff4422', symbol:'diamond'}},
    text:['Camera (h={cam_z:.2f}m)'], textposition:'top center',
    textfont:{{size:13, color:'#ff6b35', family:'monospace'}},
    hovertemplate:'Camera<br>X:%{{x:.3f}}m Y:%{{y:.3f}}m H:%{{z:.3f}}m<extra></extra>',
    name:'Camera'}},
  {{type:'scatter3d', mode:'lines',
    x:[cam[0],optEnd[0]], y:[cam[1],optEnd[1]], z:[cam[2],optEnd[2]],
    line:{{color:'#ff6b35', width:4, dash:'dash'}}, name:'Optical axis', hoverinfo:'skip'}},
  {{type:'scatter3d', mode:'lines',
    x:[cam[0],cam[0]], y:[cam[1],cam[1]], z:[0,cam[2]],
    line:{{color:'#666688', width:2, dash:'dot'}}, name:'Vertical', hoverinfo:'skip'}},
  {{type:'scatter3d', mode:'markers',
    x:[cam[0]], y:[cam[1]], z:[0],
    marker:{{size:8, color:'rgba(0,0,0,0)', line:{{color:'#ff6b35',width:2}}}},
    hovertemplate:'Ground proj<br>X:%{{x:.3f}}m Y:%{{y:.3f}}m<extra></extra>',
    showlegend:false}}
];
const layout = {{
  scene: {{
    xaxis: {{title:'X (m)', color:'#ff4444', gridcolor:'#222',
             range:[{-PEN_W*0.3:.1f},{PEN_W*1.3:.1f}]}},
    yaxis: {{title:'Y (m)', color:'#4488ff', gridcolor:'#222',
             range:[{PEN_D*1.3:.1f},{-PEN_D*0.3:.1f}], autorange:false}},
    zaxis: {{title:'Z (m)', color:'#44ff44', gridcolor:'#222',
             range:[0,{cam_z*1.4:.1f}]}},
    bgcolor:'#0a0a0f',
    camera: {{eye:{{x:1.5,y:-1.8,z:1.2}}, up:{{x:0,y:0,z:1}}}},
    aspectmode:'data'
  }},
  paper_bgcolor:'#0a0a0f', font:{{color:'#aaa'}},
  legend:{{x:1,y:0.95, bgcolor:'rgba(10,10,15,0.8)', bordercolor:'#333', font:{{size:11}}}},
  margin:{{l:0,r:0,t:0,b:0}}
}};
Plotly.newPlot('plot', data, layout, {{responsive:true}});
</script></body></html>"""

    path = os.path.join(OUTPUT_DIR, "camera_pose_3d.html")
    with open(path, "w") as f:
        f.write(html)
    print(f"[INFO] Saved: {path}")


# ============================================================
# Main
# ============================================================

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 1. Load calibration
    K, D, cal_w, cal_h = load_calibration(CALIB_XML)
    print("=" * 60)
    print("Camera Calibration")
    print("=" * 60)
    print(f"  Image: {cal_w}x{cal_h}")
    print(f"  fx={K[0,0]:.4f}  fy={K[1,1]:.4f}  cx={K[0,2]:.4f}  cy={K[1,2]:.4f}")
    print(f"  D={D.flatten()}")

    # 2. Load image
    img_raw = cv2.imread(RAW_IMAGE)
    if img_raw is None:
        print(f"[ERROR] Cannot read: {RAW_IMAGE}", file=sys.stderr)
        sys.exit(1)

    print(f"\n[INFO] Raw fisheye points:")
    for i, lb in enumerate(LABELS):
        print(f"  {lb}: ({RAW_POINTS[i,0]:.0f}, {RAW_POINTS[i,1]:.0f})")

    # 3. Estimate pose
    rvec, tvec = estimate_pose(WORLD_POINTS, RAW_POINTS, K, D)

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
    errors = np.linalg.norm(RAW_POINTS - projected, axis=1)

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
              f"(raw: {RAW_POINTS[i,0]:.0f},{RAW_POINTS[i,1]:.0f}"
              f" -> proj: {projected[i,0]:.1f},{projected[i,1]:.1f})")
    print(f"  Mean: {np.mean(errors):.2f} px")

    # 7. Save images (raw + undistorted with overlay)
    save_images(img_raw, K, D, cal_w, cal_h, RAW_POINTS, projected)

    # 8. Save 3D visualization
    save_3d_html(camera_pos, roll, pitch, yaw, tilt, optical_axis)


if __name__ == "__main__":
    main()