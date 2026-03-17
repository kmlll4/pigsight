"""Fisheye投影モデルによるpose推定と光学中心オフセット計算。"""

import cv2
import math
import numpy as np
from scipy.optimize import least_squares


def fisheye_project(world_pts, rvec, tvec, K, D):
    """ワールド座標をfisheye equidistantモデルで画像座標に投影する。"""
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


def _residuals(params, world_pts, image_pts, K, D):
    rvec, tvec = params[:3], params[3:6]
    proj = fisheye_project(world_pts, rvec, tvec, K, D)
    return (proj - image_pts).flatten()


def estimate_pose(world_pts, image_pts, K, D):
    """solvePnP + scipy最適化でrvec, tvecを推定する。"""
    ok, rvec0, tvec0 = cv2.solvePnP(
        world_pts, image_pts, K, np.zeros(4),
        flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        rvec0 = np.zeros(3)
        tvec0 = np.array([-1.5, -2.0, 2.5])
    else:
        rvec0, tvec0 = rvec0.flatten(), tvec0.flatten()

    result = least_squares(
        _residuals, np.concatenate([rvec0, tvec0]),
        args=(world_pts, image_pts, K, D),
        method='lm', ftol=1e-12, xtol=1e-12, max_nfev=10000)

    rvec, tvec = result.x[:3], result.x[3:6]
    return rvec, tvec


def compute_oc_offset(defish_pts, img_w, img_h, pen_w, pen_d):
    """defish画像の光学中心が鳥瞰図上でペン中心からどれだけずれるか計算する。"""
    oc_x = (img_w - 1) / 2.0
    oc_y = (img_h - 1) / 2.0

    crop_w, crop_h = 800.0, 800.0 * pen_d / pen_w
    tl, tr, bl, br = defish_pts[0], defish_pts[1], defish_pts[2], defish_pts[3]
    src_pts = np.array([tl, tr, bl, br], dtype=np.float32)
    dst_pts = np.array([[0, 0], [crop_w, 0],
                        [0, crop_h], [crop_w, crop_h]], dtype=np.float32)
    M_persp = cv2.getPerspectiveTransform(src_pts, dst_pts)

    oc_hom = np.array([oc_x, oc_y, 1.0])
    oc_bev = M_persp @ oc_hom
    oc_bev = oc_bev[:2] / oc_bev[2]

    oc_offset_x = (oc_bev[0] / crop_w - 0.5) * pen_w
    oc_offset_y = (oc_bev[1] / crop_h - 0.5) * pen_d
    return oc_offset_x, oc_offset_y
