"""Defish map構築とdefish座標からraw fisheye座標への復元。"""

import cv2
import math
import numpy as np



def build_custom_maps(img_w, img_h, cam):
    """ep-typeb-appと同じカスタムdefishモデルのmap_x, map_yを生成する。"""
    fov_rad = math.radians(cam["target_fov_deg"])
    f_rect = (img_w / 2.0) / math.tan(fov_rad / 2.0)
    zoom = cam["zoom"]
    r_scale = cam["radius_scale"]
    fisheye_fov = cam["fisheye_fov_deg"]
    k1 = cam["k1"]
    k2 = cam["k2"]

    Rmax = min(img_w, img_h) * 0.5 * r_scale
    f_fish = Rmax / (math.radians(fisheye_fov) / 2.0)

    cx_out = (img_w - 1) / 2.0
    cy_out = (img_h - 1) / 2.0
    cx_in = (img_w - 1) / 2.0 + cam["center_shift_x"]
    cy_in = (img_h - 1) / 2.0 + cam["center_shift_y"]

    u = np.arange(img_w, dtype=np.float32)
    v = np.arange(img_h, dtype=np.float32)
    uu, vv = np.meshgrid(u, v)
    x = (uu - cx_out) / (f_rect * zoom)
    y = (vv - cy_out) / (f_rect * zoom)
    rho = np.sqrt(x * x + y * y)
    phi = np.arctan2(y, x)

    theta = np.arctan2(rho, 1.0)
    theta_mod = theta * cam["edge_alpha"]
    theta_mod = theta_mod + k1 * theta_mod**3 + k2 * theta_mod**5

    r = f_fish * np.tan(theta_mod)
    map_x = (cx_in + r * np.cos(phi)).astype(np.float32)
    map_y = (cy_in + r * np.sin(phi)).astype(np.float32)
    return map_x, map_y


def defish_to_fisheye(defish_pts, map_x, map_y):
    """defish座標をmap_x/map_yのbilinear補間で魚眼座標に変換する。"""
    h, w = map_x.shape
    result = []
    for pt in defish_pts:
        u, v = pt[0], pt[1]
        ui = int(math.floor(u))
        vi = int(math.floor(v))
        ui = max(0, min(w - 2, ui))
        vi = max(0, min(h - 2, vi))
        du = u - ui
        dv = v - vi

        fx = (map_x[vi, ui] * (1 - du) * (1 - dv) +
              map_x[vi, ui + 1] * du * (1 - dv) +
              map_x[vi + 1, ui] * (1 - du) * dv +
              map_x[vi + 1, ui + 1] * du * dv)
        fy = (map_y[vi, ui] * (1 - du) * (1 - dv) +
              map_y[vi, ui + 1] * du * (1 - dv) +
              map_y[vi + 1, ui] * (1 - du) * dv +
              map_y[vi + 1, ui + 1] * du * dv)
        result.append([float(fx), float(fy)])
    return np.array(result, dtype=np.float64)


def recover_raw_coords(cam, img_w, img_h):
    """DBのdefish座標からraw fisheye座標を復元する。

    Returns:
        raw_pts: raw fisheye座標 (4x2)
        defish_pts: 元のdefish座標 (4x2)
    """
    center = (img_w / 2.0, img_h / 2.0)
    defish_pts = np.array([
        [cam["top_left_x"], cam["top_left_y"]],
        [cam["top_right_x"], cam["top_right_y"]],
        [cam["bottom_left_x"], cam["bottom_left_y"]],
        [cam["bottom_right_x"], cam["bottom_right_y"]],
    ], dtype=np.float64)

    map_x, map_y = build_custom_maps(img_w, img_h, cam)
    rotated_pts = defish_to_fisheye(defish_pts, map_x, map_y)

    angle = cam["rotation_degree"]
    M_inv = cv2.getRotationMatrix2D(center, angle, 1.0)
    raw_pts = []
    for pt in rotated_pts:
        v = np.array([pt[0], pt[1], 1.0])
        rp = M_inv @ v
        raw_pts.append([rp[0], rp[1]])
    return np.array(raw_pts, dtype=np.float64), defish_pts
