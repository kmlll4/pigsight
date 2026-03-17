"""Fisheye calibration XMLの読み込み。"""

import sys
import cv2


def load_calibration(xml_path):
    """fisheye_params.xml からK, D, image_width, image_heightを読み込む。"""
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
