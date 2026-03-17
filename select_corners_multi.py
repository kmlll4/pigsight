"""
select_corners_multi.py

Select 4 pen corner points, one from each of 4 different camera images.
Maps selected points back to raw fisheye coordinates and saves combined results.

Workflow:
  1. Specify a directory containing tl.png, tr.png, bl.png, br.png
  2. For each corner image:
     - Load raw fisheye image + calibration (K, D)
     - Undistort the image
     - User selects 1 corner point on the undistorted image
     - Compute corresponding raw fisheye coordinates
  3. Save combined results (JSON)

Usage:
  python select_corners_multi.py \
    --dir arc/nvr001/arc_ch5 \
    --calibs fisheye_params.xml

  python select_corners_multi.py \
    --dir sond/nvr001/sond_ch27 \
    --calibs fisheye_params.xml \
    -o corners_sond_ch27.json

Controls (per image):
  Click / drag  : Place / adjust point
  r             : Reset to center
  z             : Toggle zoom window
  ENTER / s     : Confirm point, next image
  q / ESC       : Quit without saving
"""

import argparse
import cv2
import json
import math
import numpy as np
import os
import sys

# ============================================================
# Config
# ============================================================

CALIB_XML = "/Users/katsuhiro/Workspace/sandbox/pigsight/fisheye_params.xml"
ZOOM_SIZE = 200
ZOOM_FACTOR = 4

CORNER_COLORS = {
    "TL": (0, 255, 255),   # cyan
    "TR": (0, 100, 255),   # orange
    "BL": (255, 150, 0),   # blue-ish
    "BR": (255, 0, 255),   # magenta
}
EDGES = [(0, 1), (1, 3), (3, 2), (2, 0)]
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
# Fisheye coordinate mapping: undistorted pixel -> raw fisheye pixel
# ============================================================

def undistorted_to_raw(undist_pts, K, D, Knew=None):
    """Map points from undistorted image coords to raw fisheye coords."""
    if Knew is None:
        Knew = K

    fx_new, fy_new = Knew[0, 0], Knew[1, 1]
    cx_new, cy_new = Knew[0, 2], Knew[1, 2]

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    d = D.flatten()
    k1, k2, k3, k4 = (d[i] if i < len(d) else 0.0 for i in range(4))

    raw_pts = []
    for pt in undist_pts:
        x = (pt[0] - cx_new) / fx_new
        y = (pt[1] - cy_new) / fy_new

        r = math.sqrt(x * x + y * y)
        if r < 1e-10:
            raw_pts.append([cx, cy])
            continue

        theta = math.atan(r)
        t2 = theta * theta
        theta_d = theta * (1.0 + k1 * t2 + k2 * t2**2 + k3 * t2**3 + k4 * t2**4)
        s = theta_d / r

        u_raw = fx * s * x + cx
        v_raw = fy * s * y + cy
        raw_pts.append([u_raw, v_raw])

    return np.array(raw_pts, dtype=np.float64)


# ============================================================
# Single-point selector (one point per image)
# ============================================================

GRAB_RADIUS = 20

class SinglePointSelector:
    def __init__(self, image, corner_label, image_name):
        self.img_full = image
        self.corner_label = corner_label
        self.image_name = image_name
        self.color = CORNER_COLORS.get(corner_label, (0, 255, 0))
        self.mouse_pos = (0, 0)
        self.show_zoom = True
        self.dragging = False

        h, w = image.shape[:2]
        self.full_w, self.full_h = w, h

        # Initial point: center of image
        self.point = (w // 2, h // 2)
        self.window = f"Select {corner_label} on {image_name}"

    def _near_point(self, x, y):
        px, py = self.point
        d2 = (px - x) ** 2 + (py - y) ** 2
        return d2 < GRAB_RADIUS ** 2

    def draw(self):
        disp = self.img_full.copy()

        # Point handle
        px, py = self.point
        thick = -1 if self.dragging else 2
        cv2.circle(disp, (px, py), 12, self.color, thick)
        cv2.circle(disp, (px, py), 14, (255, 255, 255), 1)
        # Crosshair on point
        cv2.line(disp, (px - 20, py), (px + 20, py), self.color, 1)
        cv2.line(disp, (px, py - 20), (px, py + 20), self.color, 1)
        txt = f"{self.corner_label} ({px},{py})"
        cv2.putText(disp, txt, (px + 16, py - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.color, 2)

        # Mouse crosshair
        mx, my = self.mouse_pos
        cv2.line(disp, (mx, 0), (mx, self.full_h), (100, 100, 100), 1)
        cv2.line(disp, (0, my), (self.full_w, my), (100, 100, 100), 1)

        if self.show_zoom:
            self._draw_zoom(disp, mx, my)

        # Status bar
        if self.dragging:
            status = f"Dragging {self.corner_label} | release to place"
        else:
            status = f"Select {self.corner_label} | click/drag to place | r=reset | z=zoom | ENTER/s=confirm | q=quit"
        cv2.rectangle(disp, (0, self.full_h - 30), (self.full_w, self.full_h),
                      (0, 0, 0), -1)
        cv2.putText(disp, status, (8, self.full_h - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        coord_txt = f"({mx}, {my})"
        cv2.putText(disp, coord_txt, (self.full_w - 180, self.full_h - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

        return disp

    def _draw_zoom(self, disp, mx, my):
        half = ZOOM_SIZE // (2 * ZOOM_FACTOR)

        x1 = max(0, mx - half)
        y1 = max(0, my - half)
        x2 = min(self.full_w, mx + half)
        y2 = min(self.full_h, my + half)
        crop = self.img_full[y1:y2, x1:x2]

        if crop.size == 0:
            return

        zoomed = cv2.resize(crop, (ZOOM_SIZE, ZOOM_SIZE),
                            interpolation=cv2.INTER_NEAREST)

        cx, cy = ZOOM_SIZE // 2, ZOOM_SIZE // 2
        cv2.line(zoomed, (cx, 0), (cx, ZOOM_SIZE), (0, 255, 0), 1)
        cv2.line(zoomed, (0, cy), (ZOOM_SIZE, cy), (0, 255, 0), 1)
        cv2.rectangle(zoomed, (0, 0), (ZOOM_SIZE - 1, ZOOM_SIZE - 1),
                      (255, 255, 255), 1)

        zx = self.full_w - ZOOM_SIZE - 10
        zy = 10
        zh, zw = zoomed.shape[:2]
        if zx >= 0 and zy >= 0:
            disp[zy:zy + zh, zx:zx + zw] = zoomed

    def on_mouse(self, event, x, y, flags, param):
        self.mouse_pos = (x, y)

        if event == cv2.EVENT_LBUTTONDOWN:
            px = max(0, min(x, self.full_w - 1))
            py = max(0, min(y, self.full_h - 1))
            self.point = (px, py)
            self.dragging = True

        elif event == cv2.EVENT_MOUSEMOVE and self.dragging:
            px = max(0, min(x, self.full_w - 1))
            py = max(0, min(y, self.full_h - 1))
            self.point = (px, py)

        elif event == cv2.EVENT_LBUTTONUP:
            if self.dragging:
                print(f"  {self.corner_label}: ({self.point[0]}, {self.point[1]})")
                self.dragging = False

        cv2.imshow(self.window, self.draw())

    def run(self):
        cv2.namedWindow(self.window, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.window, self.on_mouse)
        cv2.imshow(self.window, self.draw())

        print(f"\n[INFO] Select {self.corner_label} on {self.image_name}")
        print(f"[INFO] Click to place, drag to adjust | r=reset | z=zoom | ENTER/s=confirm | q=quit")

        while True:
            key = cv2.waitKey(30) & 0xFF

            if key == ord('q') or key == 27:
                print(f"[INFO] Quit without saving.")
                cv2.destroyAllWindows()
                return None

            elif key == ord('r'):
                self.point = (self.full_w // 2, self.full_h // 2)
                print(f"[INFO] Reset to center.")
                cv2.imshow(self.window, self.draw())

            elif key == ord('z'):
                self.show_zoom = not self.show_zoom
                cv2.imshow(self.window, self.draw())

            elif key in (13, ord('s')):
                cv2.destroyAllWindows()
                return self.point


# ============================================================
# Visualization
# ============================================================

def draw_point_on_image(img, point, label, color, title=""):
    """Draw a labeled point on an image."""
    vis = img.copy()
    px, py = int(point[0]), int(point[1])
    cv2.circle(vis, (px, py), 12, color, 3)
    cv2.circle(vis, (px, py), 14, (255, 255, 255), 1)
    cv2.line(vis, (px - 20, py), (px + 20, py), color, 1)
    cv2.line(vis, (px, py - 20), (px, py + 20), color, 1)
    txt = f"{label} ({px},{py})"
    cv2.putText(vis, txt, (px + 16, py - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    if title:
        cv2.rectangle(vis, (0, 0), (len(title) * 16, 40), (0, 0, 0), -1)
        cv2.putText(vis, title, (8, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    return vis


def visualize_results(cameras, output_dir):
    """Draw all corner points on the first (TL) image and display."""
    os.makedirs(output_dir, exist_ok=True)

    # Use the first camera's raw image as the base
    base_img = cameras[0]["raw_img"].copy()

    for cam in cameras:
        label = cam["corner"]
        color = CORNER_COLORS[label]
        px, py = int(cam["raw_point"][0]), int(cam["raw_point"][1])
        cv2.circle(base_img, (px, py), 12, color, 3)
        cv2.circle(base_img, (px, py), 14, (255, 255, 255), 1)
        cv2.line(base_img, (px - 20, py), (px + 20, py), color, 1)
        cv2.line(base_img, (px, py - 20), (px, py + 20), color, 1)
        txt = f"{label} ({px},{py})"
        cv2.putText(base_img, txt, (px + 16, py - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    # Draw edges between corners
    corner_map = {cam["corner"]: cam["raw_point"] for cam in cameras}
    for i0, i1 in EDGES:
        p0 = corner_map[LABELS[i0]]
        p1 = corner_map[LABELS[i1]]
        cv2.line(base_img, (int(p0[0]), int(p0[1])), (int(p1[0]), int(p1[1])),
                 (0, 255, 0), 2)

    path_overview = os.path.join(output_dir, "multi_overview.png")
    cv2.imwrite(path_overview, base_img)
    print(f"[INFO] Saved overview: {path_overview}")

    cv2.namedWindow("Overview: All corners on TL image", cv2.WINDOW_NORMAL)
    cv2.imshow("Overview: All corners on TL image", base_img)
    print("\n[INFO] Press any key to close visualization...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Select 1 corner point from each of 4 camera images")
    parser.add_argument("--dir", required=True,
                        help="Directory containing tl.png, tr.png, bl.png, br.png")
    parser.add_argument("--calibs", nargs="+", required=True,
                        help="Calibration XMLs: 4 (one per camera) or 1 (shared)")
    parser.add_argument("-o", "--output", default="output/corners/corners_multi.json",
                        help="Output JSON path")
    parser.add_argument("--fov-scale", type=float, default=0.4,
                        help="FOV scale for undistortion (default: 0.4)")
    parser.add_argument("--output-dir", default="output/corners",
                        help="Output directory for visualization images")
    args = parser.parse_args()

    # Resolve corner images from directory
    corner_files = {}
    for label in LABELS:
        img_path = os.path.join(args.dir, f"{label.lower()}.png")
        if not os.path.exists(img_path):
            print(f"[ERROR] Missing: {img_path}", file=sys.stderr)
            sys.exit(1)
        corner_files[label] = img_path

    # Resolve calibration files: 1 shared or 4 individual
    if len(args.calibs) == 1:
        calib_paths = [args.calibs[0]] * 4
    elif len(args.calibs) == 4:
        calib_paths = args.calibs
    else:
        print("[ERROR] --calibs must be 1 (shared) or 4 (per-camera)", file=sys.stderr)
        sys.exit(1)

    dir_name = os.path.basename(os.path.normpath(args.dir))
    cameras = []

    for i, label in enumerate(LABELS):
        image_path = corner_files[label]
        calib_path = calib_paths[i]
        corner = label
        image_name = f"{dir_name}_{label.lower()}"

        print(f"\n{'='*60}")
        print(f"Camera {i+1}/4: {image_name} -> corner {corner}")
        print(f"{'='*60}")

        # Load calibration
        K, D, cal_w, cal_h = load_calibration(calib_path)
        print(f"  Calib: {calib_path}")
        print(f"  Image: {cal_w}x{cal_h}")
        print(f"  fx={K[0,0]:.2f} fy={K[1,1]:.2f} cx={K[0,2]:.2f} cy={K[1,2]:.2f}")

        # Load raw image
        raw_img = cv2.imread(image_path)
        if raw_img is None:
            print(f"[ERROR] Cannot read: {image_path}", file=sys.stderr)
            sys.exit(1)
        h, w = raw_img.shape[:2]
        print(f"  Raw image: {w} x {h}")

        # Compute Knew
        Knew = K.copy()
        Knew[0, 0] *= args.fov_scale
        Knew[1, 1] *= args.fov_scale

        # Undistort
        undist_img = cv2.fisheye.undistortImage(
            raw_img, K, D, Knew=Knew, new_size=(cal_w, cal_h))

        # Select point
        selector = SinglePointSelector(undist_img, corner, image_name)
        point = selector.run()

        if point is None:
            sys.exit(0)

        undist_pt = np.array([point], dtype=np.float64)
        raw_pt = undistorted_to_raw(undist_pt, K, D, Knew=Knew)

        cameras.append({
            "image_path": image_path,
            "image_name": image_name,
            "calib_path": calib_path,
            "corner": corner,
            "image_size": [w, h],
            "undist_point": list(point),
            "raw_point": raw_pt[0].tolist(),
            "raw_img": raw_img,
            "undist_img": undist_img,
            "K": K,
            "D": D,
            "Knew": Knew,
        })

        ux, uy = point
        rx, ry = raw_pt[0]
        print(f"  -> {corner}: undist=({ux}, {uy}) -> raw=({rx:.1f}, {ry:.1f})")

    # ---- All 4 points selected ----
    print(f"\n{'='*60}")
    print("Combined Results")
    print(f"{'='*60}")

    # Build combined result sorted by TL, TR, BL, BR
    corner_map = {cam["corner"]: cam for cam in cameras}
    ordered = [corner_map[label] for label in LABELS]

    for cam in ordered:
        ux, uy = cam["undist_point"]
        rx, ry = cam["raw_point"]
        print(f"  {cam['corner']} ({cam['image_name']}): "
              f"undist=({ux}, {uy}) -> raw=({rx:.1f}, {ry:.1f})")

    # Save JSON
    result = {
        "cameras": [
            {
                "image": cam["image_path"],
                "calibration": cam["calib_path"],
                "corner": cam["corner"],
                "image_size": cam["image_size"],
                "undistorted_point": cam["undist_point"],
                "raw_point": cam["raw_point"],
            }
            for cam in ordered
        ],
        "combined_raw_points": {
            cam["corner"]: cam["raw_point"] for cam in ordered
        },
        "combined_raw_points_array": [cam["raw_point"] for cam in ordered],
    }

    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n[INFO] Saved: {args.output}")

    # Print for copy-paste into pose_estimate.py
    print(f"\n# ---- Copy into pose_estimate.py (raw fisheye coords) ----")
    print(f"RAW_POINTS = np.array([")
    for cam in ordered:
        rx, ry = cam["raw_point"]
        print(f"    [{rx:>9.2f}, {ry:>9.2f}],   # {cam['corner']} ({cam['image_name']})")
    print(f"], dtype=np.float64)")

    # Visualize
    visualize_results(ordered, args.output_dir)


if __name__ == "__main__":
    main()
