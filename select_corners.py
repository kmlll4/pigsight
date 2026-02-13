"""
select_corners.py

Interactive GUI to select 4 pen corner points on a raw fisheye image.
Outputs coordinates for use in pose_estimate.py.

Usage:
  python select_corners.py
  python select_corners.py -i /path/to/raw_frame.png
  python select_corners.py -i /path/to/raw_frame.png -o corners.json

Controls:
  Left click   : Add point (TL -> TR -> BL -> BR)
  Right click  : Undo last point
  r            : Reset all points
  z            : Toggle zoom window
  ENTER / s    : Save and quit
  q / ESC      : Quit without saving
"""

import argparse
import cv2
import json
import numpy as np
import os
import sys

# ============================================================
# Config
# ============================================================

DEFAULT_IMAGE = "/Users/katsuhiro/Workspace/sandbox/pigsight/raw_frame.png"
DEFAULT_OUTPUT = "corners.json"
DISPLAY_SCALE = 0.5       # shrink for display (coords saved in full res)
ZOOM_SIZE = 200           # zoom window size (px)
ZOOM_FACTOR = 4           # magnification

LABELS = ["TL", "TR", "BL", "BR"]
COLORS = [
    (0, 255, 255),   # TL: cyan
    (0, 100, 255),   # TR: orange
    (255, 150, 0),   # BL: blue-ish
    (255, 0, 255),   # BR: magenta
]
# Rectangle edges: TL(0)-TR(1), TR(1)-BR(3), BR(3)-BL(2), BL(2)-TL(0)
EDGES = [(0, 1), (1, 3), (3, 2), (2, 0)]
WINDOW = "Select corners: TL -> TR -> BL -> BR"


# ============================================================
# Point selector
# ============================================================

class CornerSelector:
    def __init__(self, image, scale):
        self.img_full = image
        self.scale = scale
        self.points = []          # full-res coords
        self.mouse_pos = (0, 0)   # display coords
        self.show_zoom = True

        h, w = image.shape[:2]
        self.full_w, self.full_h = w, h
        self.disp_w = int(w * scale)
        self.disp_h = int(h * scale)

    # coordinate conversion
    def _to_full(self, dx, dy):
        return int(dx / self.scale), int(dy / self.scale)

    def _to_disp(self, fx, fy):
        return int(fx * self.scale), int(fy * self.scale)

    def draw(self):
        disp = cv2.resize(self.img_full, (self.disp_w, self.disp_h))
        n = len(self.points)

        # Draw edges only when BOTH endpoints exist
        for a, b in EDGES:
            if a < n and b < n:
                pa = self._to_disp(*self.points[a])
                pb = self._to_disp(*self.points[b])
                cv2.line(disp, pa, pb, (0, 150, 255), 2)

        # Draw points with labels
        for i in range(n):
            pd = self._to_disp(*self.points[i])
            cv2.circle(disp, pd, 8, COLORS[i], -1)
            cv2.circle(disp, pd, 10, (255, 255, 255), 1)
            txt = f"{LABELS[i]} ({self.points[i][0]},{self.points[i][1]})"
            cv2.putText(disp, txt, (pd[0] + 14, pd[1] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLORS[i], 2)

        # Crosshair at mouse position
        mx, my = self.mouse_pos
        cv2.line(disp, (mx, 0), (mx, self.disp_h), (100, 100, 100), 1)
        cv2.line(disp, (0, my), (self.disp_w, my), (100, 100, 100), 1)

        # Zoom inset
        if self.show_zoom:
            self._draw_zoom(disp, mx, my)

        # Status bar
        if n < 4:
            status = f"Click {LABELS[n]} ({n}/4) | right=undo | r=reset | z=zoom | q=quit"
        else:
            status = "4/4 done | ENTER/s=save | r=reset | q=quit"
        cv2.rectangle(disp, (0, self.disp_h - 30), (self.disp_w, self.disp_h),
                      (0, 0, 0), -1)
        cv2.putText(disp, status, (8, self.disp_h - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

        # Full-res coord under cursor
        fx, fy = self._to_full(mx, my)
        coord_txt = f"({fx}, {fy})"
        cv2.putText(disp, coord_txt, (self.disp_w - 180, self.disp_h - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

        return disp

    def _draw_zoom(self, disp, mx, my):
        """Draw a magnified zoom window at top-right corner."""
        fx, fy = self._to_full(mx, my)
        half = ZOOM_SIZE // (2 * ZOOM_FACTOR)

        # Crop from full-res image
        x1 = max(0, fx - half)
        y1 = max(0, fy - half)
        x2 = min(self.full_w, fx + half)
        y2 = min(self.full_h, fy + half)
        crop = self.img_full[y1:y2, x1:x2]

        if crop.size == 0:
            return

        zoomed = cv2.resize(crop, (ZOOM_SIZE, ZOOM_SIZE),
                            interpolation=cv2.INTER_NEAREST)

        # Crosshair on zoom window center
        cx, cy = ZOOM_SIZE // 2, ZOOM_SIZE // 2
        cv2.line(zoomed, (cx, 0), (cx, ZOOM_SIZE), (0, 255, 0), 1)
        cv2.line(zoomed, (0, cy), (ZOOM_SIZE, cy), (0, 255, 0), 1)

        # Border
        cv2.rectangle(zoomed, (0, 0), (ZOOM_SIZE - 1, ZOOM_SIZE - 1),
                      (255, 255, 255), 1)

        # Paste at top-right
        zx = self.disp_w - ZOOM_SIZE - 10
        zy = 10
        zh, zw = zoomed.shape[:2]
        if zx >= 0 and zy >= 0:
            disp[zy:zy + zh, zx:zx + zw] = zoomed

    def on_mouse(self, event, x, y, flags, param):
        self.mouse_pos = (x, y)

        if event == cv2.EVENT_LBUTTONDOWN:
            if len(self.points) < 4:
                fx, fy = self._to_full(x, y)
                self.points.append((fx, fy))
                idx = len(self.points) - 1
                print(f"  {LABELS[idx]}: ({fx}, {fy})")

        elif event == cv2.EVENT_RBUTTONDOWN:
            if self.points:
                removed = self.points.pop()
                print(f"  Undo: ({removed[0]}, {removed[1]})")

        # Refresh on mouse move for crosshair/zoom
        if event in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONDOWN,
                     cv2.EVENT_RBUTTONDOWN):
            cv2.imshow(WINDOW, self.draw())

    def run(self):
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, self.disp_w, self.disp_h)
        cv2.setMouseCallback(WINDOW, self.on_mouse)
        cv2.imshow(WINDOW, self.draw())

        print(f"\n[INFO] Click 4 corners: TL -> TR -> BL -> BR")
        print(f"[INFO] right-click=undo, r=reset, z=zoom, ENTER/s=save, q/ESC=quit\n")

        while True:
            key = cv2.waitKey(30) & 0xFF

            if key == ord('q') or key == 27:
                print("[INFO] Quit without saving.")
                cv2.destroyAllWindows()
                return None

            elif key == ord('r'):
                self.points = []
                print("[INFO] Reset.")
                cv2.imshow(WINDOW, self.draw())

            elif key == ord('z'):
                self.show_zoom = not self.show_zoom
                cv2.imshow(WINDOW, self.draw())

            elif key in (13, ord('s')):
                if len(self.points) == 4:
                    cv2.destroyAllWindows()
                    return self.points
                else:
                    print(f"[WARN] Need 4 points, have {len(self.points)}")


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Select 4 corner points on raw fisheye image")
    parser.add_argument("-i", "--image", default=DEFAULT_IMAGE, help="Input image path")
    parser.add_argument("-o", "--output", default=DEFAULT_OUTPUT, help="Output JSON path")
    parser.add_argument("--scale", type=float, default=DISPLAY_SCALE, help="Display scale")
    args = parser.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        print(f"[ERROR] Cannot read: {args.image}", file=sys.stderr)
        sys.exit(1)

    h, w = img.shape[:2]
    print(f"[INFO] Image: {w} x {h}")

    selector = CornerSelector(img, args.scale)
    points = selector.run()

    if points is None:
        sys.exit(0)

    # Build output
    raw_points = [list(p) for p in points]
    result = {
        "image": args.image,
        "image_size": [w, h],
        "points": {LABELS[i]: raw_points[i] for i in range(4)},
        "raw_points_array": raw_points,
    }

    # Save JSON
    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)

    # Print for copy-paste into pose_estimate.py
    print(f"\n[INFO] Saved: {args.output}")
    print(f"\n# ---- Copy into pose_estimate.py ----")
    print(f"RAW_POINTS = np.array([")
    for i in range(4):
        px, py = raw_points[i]
        print(f"    [{px:>5d}, {py:>5d}],   # {LABELS[i]}")
    print(f"], dtype=np.float64)")


if __name__ == "__main__":
    main()