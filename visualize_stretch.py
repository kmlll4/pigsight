"""
visualize_stretch.py

defish+回転+透視変換による引き伸ばし率をBEV（鳥瞰図）上で可視化する。
実画像のBEVにヒートマップをオーバーレイして出力する。

Usage:
    # RTSPスナップショット取得 + オーバーレイ
    .venv/bin/python3 visualize_stretch.py --camera-id 2 --rtsp rtsp://admin:pass@172.21.1.x:554/stream1

    # 既存の魚眼画像を使用
    .venv/bin/python3 visualize_stretch.py --camera-id 2 --image snapshot.png

    # ヒートマップのみ（画像なし）
    .venv/bin/python3 visualize_stretch.py --camera-id 2

Output:
    output/stretch/stretch_{camera_name}.png
"""

import argparse
import cv2
import numpy as np
import os
import time

from pigsight.db import FARMS, fetch_calibrations
from pigsight.calibration import load_calibration
from pigsight.defish import build_custom_maps

SSH_HOST = '100.98.180.73'
CALIB_XML = "fisheye_params.xml"


def capture_rtsp(url, skip_frames=5, retries=3):
    """RTSPストリームからスナップショットを取得する。"""
    for attempt in range(1, retries + 1):
        safe_url = url.split("@")[-1] if "@" in url else url
        print(f"    RTSP {safe_url} (attempt {attempt}/{retries})...", end="", flush=True)
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            print(" failed")
            cap.release()
            if attempt < retries:
                time.sleep(2)
            continue
        for _ in range(skip_frames):
            cap.grab()
        ret, frame = cap.read()
        cap.release()
        if ret and frame is not None:
            print(f" {frame.shape[1]}x{frame.shape[0]}")
            return frame
        print(" no frame")
        if attempt < retries:
            time.sleep(2)
    return None


def _bev_geometry(cam, bev_w=800):
    """マージン込みのBEVジオメトリを計算する。

    Returns:
        bev_w, bev_h: BEV全体のピクセルサイズ
        total_w_m, total_h_m: BEV全体の実寸 (m)
        pen_w_m, pen_d_m: 豚房の実寸 (m)
        l_m, t_m: 豚房左上のBEV内オフセット (m)
        l_px, t_px, pen_w_px, pen_h_px: 豚房領域のピクセル位置
    """
    pen_w_m = cam["top_edge_distance_mm"] / 1000.0
    pen_d_m = cam["left_edge_distance_mm"] / 1000.0
    l_m = cam.get("l_margin_mm", 0) / 1000.0
    r_m = cam.get("r_margin_mm", 0) / 1000.0
    t_m = cam.get("t_margin_mm", 0) / 1000.0
    b_m = cam.get("b_margin_mm", 0) / 1000.0

    total_w_m = l_m + pen_w_m + r_m
    total_h_m = t_m + pen_d_m + b_m
    bev_h = int(bev_w * total_h_m / total_w_m)

    px_per_m = bev_w / total_w_m
    l_px = l_m * px_per_m
    t_px = t_m * px_per_m
    pen_w_px = pen_w_m * px_per_m
    pen_h_px = pen_d_m * px_per_m

    return (bev_w, bev_h, total_w_m, total_h_m, pen_w_m, pen_d_m,
            l_m, t_m, l_px, t_px, pen_w_px, pen_h_px)


def fisheye_to_bev(fisheye_img, cam, map_x, map_y, cal_w, cal_h, bev_w=800):
    """魚眼画像 → マージン込みBEV画像に変換する。

    raw fisheye → CW rotate(rotation_degree) → remap(map_x, map_y) → defish
    → perspectiveTransform → BEV (pen + margin)
    """
    (bev_w, bev_h, total_w_m, total_h_m, pen_w_m, pen_d_m,
     l_m, t_m, l_px, t_px, pen_w_px, pen_h_px) = _bev_geometry(cam, bev_w)

    # raw fisheye → 時計回りにrotation_degree回転
    center = (cal_w / 2.0, cal_h / 2.0)
    M_rot = cv2.getRotationMatrix2D(center, -cam["rotation_degree"], 1.0)
    rotated = cv2.warpAffine(fisheye_img, M_rot, (cal_w, cal_h))

    # rotated fisheye → defish
    defish_img = cv2.remap(rotated, map_x, map_y, cv2.INTER_LINEAR)

    # defish → BEV (4点はマージンオフセット位置にマッピング)
    defish_pts = np.array([
        [cam["top_left_x"], cam["top_left_y"]],
        [cam["top_right_x"], cam["top_right_y"]],
        [cam["bottom_left_x"], cam["bottom_left_y"]],
        [cam["bottom_right_x"], cam["bottom_right_y"]],
    ], dtype=np.float32)
    bev_pts = np.array([
        [l_px, t_px],
        [l_px + pen_w_px, t_px],
        [l_px, t_px + pen_h_px],
        [l_px + pen_w_px, t_px + pen_h_px],
    ], dtype=np.float32)
    M_persp = cv2.getPerspectiveTransform(defish_pts, bev_pts)
    bev_img = cv2.warpPerspective(defish_img, M_persp, (bev_w, bev_h))
    return bev_img


def compute_bev_stretch(cam, map_x, map_y, cal_w, cal_h, bev_w=800):
    """マージン込みBEV座標系での引き伸ばし率マップを計算する。"""
    (bev_w, bev_h, total_w_m, total_h_m, pen_w_m, pen_d_m,
     l_m, t_m, l_px, t_px, pen_w_px, pen_h_px) = _bev_geometry(cam, bev_w)

    defish_pts = np.array([
        [cam["top_left_x"], cam["top_left_y"]],
        [cam["top_right_x"], cam["top_right_y"]],
        [cam["bottom_left_x"], cam["bottom_left_y"]],
        [cam["bottom_right_x"], cam["bottom_right_y"]],
    ], dtype=np.float32)
    bev_pts = np.array([
        [l_px, t_px],
        [l_px + pen_w_px, t_px],
        [l_px, t_px + pen_h_px],
        [l_px + pen_w_px, t_px + pen_h_px],
    ], dtype=np.float32)

    M_bev2defish = cv2.getPerspectiveTransform(bev_pts, defish_pts)

    bx = np.arange(bev_w, dtype=np.float64)
    by = np.arange(bev_h, dtype=np.float64)
    bxx, byy = np.meshgrid(bx, by)

    ones = np.ones_like(bxx)
    bev_hom = np.stack([bxx, byy, ones], axis=-1)
    defish_hom = np.einsum('ij,...j->...i', M_bev2defish, bev_hom)
    defish_u = (defish_hom[..., 0] / defish_hom[..., 2]).astype(np.float32)
    defish_v = (defish_hom[..., 1] / defish_hom[..., 2]).astype(np.float32)

    rot_fish_x = cv2.remap(map_x, defish_u, defish_v, cv2.INTER_LINEAR)
    rot_fish_y = cv2.remap(map_y, defish_u, defish_v, cv2.INTER_LINEAR)

    center = (cal_w / 2.0, cal_h / 2.0)
    M_rot = cv2.getRotationMatrix2D(center, cam["rotation_degree"], 1.0)
    raw_x = M_rot[0, 0] * rot_fish_x + M_rot[0, 1] * rot_fish_y + M_rot[0, 2]
    raw_y = M_rot[1, 0] * rot_fish_x + M_rot[1, 1] * rot_fish_y + M_rot[1, 2]

    raw_x64 = raw_x.astype(np.float64)
    raw_y64 = raw_y.astype(np.float64)
    dfx_du = np.gradient(raw_x64, axis=1)
    dfx_dv = np.gradient(raw_x64, axis=0)
    dfy_du = np.gradient(raw_y64, axis=1)
    dfy_dv = np.gradient(raw_y64, axis=0)
    det_J = np.abs(dfx_du * dfy_dv - dfx_dv * dfy_du)

    # 豚房中心のdet_Jを基準にする
    pen_cy = int(t_px + pen_h_px / 2)
    pen_cx = int(l_px + pen_w_px / 2)
    center_det = det_J[pen_cy, pen_cx]
    if center_det < 1e-10:
        center_det = np.median(det_J[det_J > 0])

    stretch = center_det / np.clip(det_J, 1e-10, None)
    return stretch, bev_w, bev_h, total_w_m, total_h_m, l_px, t_px, pen_w_px, pen_h_px


def create_overlay(stretch, bev_w, bev_h, total_w_m, total_h_m,
                   l_px, t_px, pen_w_px, pen_h_px, cam_name,
                   bev_img=None, alpha=0.5):
    """引き伸ばし率のヒートマップ画像を作成する。

    bev_imgが指定されていれば実画像にオーバーレイする。
    豚房境界を白枠で描画し、マージン領域も含める。
    """
    grid_cols = 3
    grid_rows = max(3, round(total_h_m / total_w_m * grid_cols))

    s_min, s_max = 0.5, 3.0
    s_norm = np.clip((stretch - s_min) / (s_max - s_min), 0, 1)
    s_uint8 = (s_norm * 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(s_uint8, cv2.COLORMAP_JET)

    # 実画像とブレンド
    if bev_img is not None:
        base = cv2.resize(bev_img, (bev_w, bev_h))
        output = cv2.addWeighted(base, 1 - alpha, heatmap, alpha, 0)
    else:
        output = heatmap

    # 豚房境界を白枠で描画
    px0, py0 = int(l_px), int(t_px)
    px1, py1 = int(l_px + pen_w_px), int(t_px + pen_h_px)
    cv2.rectangle(output, (px0, py0), (px1, py1), (255, 255, 255), 2)

    # グリッド描画＋数値 (BEV全体にグリッド)
    cell_h = bev_h // grid_rows
    cell_w = bev_w // grid_cols

    for r in range(grid_rows):
        for c in range(grid_cols):
            y0, y1 = r * cell_h, (r + 1) * cell_h
            x0, x1 = c * cell_w, (c + 1) * cell_w
            avg = np.mean(stretch[y0:y1, x0:x1])

            cv2.rectangle(output, (x0, y0), (x1, y1), (255, 255, 255), 1)

            text = f"{avg:.2f}x"
            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = 0.55
            thick = 2
            (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
            tx = x0 + (cell_w - tw) // 2
            ty = y0 + (cell_h + th) // 2
            cv2.rectangle(output, (tx - 3, ty - th - 3), (tx + tw + 3, ty + 3),
                          (0, 0, 0), -1)
            cv2.putText(output, text, (tx, ty), font, scale, (255, 255, 255), thick)

    # タイトル
    label = "overlay" if bev_img is not None else "heatmap"
    title = f"{cam_name}  {total_w_m:.1f}x{total_h_m:.1f}m(+margin)  ({label}, center=1.00x)"
    cv2.rectangle(output, (0, 0), (bev_w, 35), (0, 0, 0), -1)
    cv2.putText(output, title, (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # カラーバー
    bar_h = 20
    bar_top = bev_h - bar_h - 30
    cv2.rectangle(output, (0, bar_top - 2), (bev_w, bev_h), (0, 0, 0), -1)
    for x in range(bev_w):
        v = int((x / bev_w) * 255)
        color = cv2.applyColorMap(np.array([[v]], dtype=np.uint8), cv2.COLORMAP_JET)
        cv2.line(output, (x, bar_top), (x, bar_top + bar_h),
                 color[0, 0].tolist(), 1)

    label_y = bar_top + bar_h + 15
    cv2.putText(output, f"{s_min:.1f}x", (5, label_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    cv2.putText(output, f"{(s_min+s_max)/2:.1f}x", (bev_w // 2 - 15, label_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    cv2.putText(output, f"{s_max:.1f}x", (bev_w - 40, label_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

    return output


def main():
    parser = argparse.ArgumentParser(description="引き伸ばし率の可視化")
    parser.add_argument("--camera-id", type=int, default=None,
                        help="特定カメラのみ処理")
    parser.add_argument("--ssh-host", default=SSH_HOST)
    parser.add_argument("--image", default=None,
                        help="魚眼画像パス（BEV変換してオーバーレイ）")
    parser.add_argument("--rtsp", default=None,
                        help="RTSP URL（スナップショット取得してオーバーレイ）")
    parser.add_argument("--alpha", type=float, default=0.5,
                        help="ヒートマップの透明度 (0.0-1.0, default: 0.5)")
    args = parser.parse_args()

    K, D, cal_w, cal_h = load_calibration(CALIB_XML)
    farm = FARMS[args.ssh_host]
    print(f"[INFO] Fetching cameras from {farm} (with margins)...")
    cameras = fetch_calibrations(args.ssh_host)

    if args.camera_id is not None:
        cameras = [c for c in cameras if c["camera_id"] == args.camera_id]
        if not cameras:
            print(f"Error: camera_id={args.camera_id} not found")
            return

    # 魚眼画像の取得
    fisheye_img = None
    if args.rtsp:
        fisheye_img = capture_rtsp(args.rtsp)
        if fisheye_img is None:
            print("[WARN] RTSP capture failed. Generating heatmap only.")
    elif args.image:
        fisheye_img = cv2.imread(args.image)
        if fisheye_img is None:
            print(f"[WARN] Cannot read {args.image}. Generating heatmap only.")

    out_dir = "output/stretch"
    os.makedirs(out_dir, exist_ok=True)

    for cam in cameras:
        name = cam["camera_name"]
        print(f"  {name}...", end="", flush=True)

        map_x, map_y = build_custom_maps(cal_w, cal_h, cam)
        (stretch, bev_w, bev_h, total_w_m, total_h_m,
         l_px, t_px, pen_w_px, pen_h_px) = compute_bev_stretch(
            cam, map_x, map_y, cal_w, cal_h)

        # BEV画像を生成
        bev_img = None
        if fisheye_img is not None:
            bev_img = fisheye_to_bev(
                fisheye_img, cam, map_x, map_y, cal_w, cal_h, bev_w)

        overlay = create_overlay(
            stretch, bev_w, bev_h, total_w_m, total_h_m,
            l_px, t_px, pen_w_px, pen_h_px, name,
            bev_img=bev_img, alpha=args.alpha)
        path = os.path.join(out_dir, f"stretch_{name}.png")
        cv2.imwrite(path, overlay)

        # 豚房中心のstretch値
        pen_cy = int(t_px + pen_h_px / 2)
        pen_cx = int(l_px + pen_w_px / 2)
        # 豚房角のstretch値
        margin = 5
        corners = [
            stretch[int(t_px):int(t_px)+margin, int(l_px):int(l_px)+margin].mean(),
            stretch[int(t_px):int(t_px)+margin, int(l_px+pen_w_px)-margin:int(l_px+pen_w_px)].mean(),
            stretch[int(t_px+pen_h_px)-margin:int(t_px+pen_h_px), int(l_px):int(l_px)+margin].mean(),
            stretch[int(t_px+pen_h_px)-margin:int(t_px+pen_h_px), int(l_px+pen_w_px)-margin:int(l_px+pen_w_px)].mean(),
        ]
        print(f" pen_corner={max(corners):.2f}x center={stretch[pen_cy, pen_cx]:.2f}x → {path}")

    print(f"\n[INFO] Saved to {out_dir}/ ({len(cameras)} cameras)")


if __name__ == "__main__":
    main()
