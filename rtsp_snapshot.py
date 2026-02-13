"""
rtsp_snapshot.py

Capture a single still frame from an RTSP stream and save as PNG.

Usage:
  python rtsp_snapshot.py
  python rtsp_snapshot.py -o my_frame.png
  python rtsp_snapshot.py --url rtsp://user:pass@host:554/stream1
"""

import argparse
import cv2
import json
import os
import sys
import time
from datetime import datetime

# ============================================================
# Default settings
# ============================================================

RTSP_URL = "rtsp://admin:Butabuta-1129@172.21.2.101:554/stream1"
OUTPUT_PATH = "raw_frame.png"
MAX_RETRIES = 3
RETRY_DELAY = 2
SKIP_FRAMES = 5  # discard buffered frames to get the latest


# ============================================================
# Capture
# ============================================================

def capture(rtsp_url, max_retries, retry_delay, skip_frames):
    safe_url = rtsp_url.split("@")[-1] if "@" in rtsp_url else rtsp_url

    for attempt in range(1, max_retries + 1):
        print(f"[INFO] Connecting to {safe_url} ... (attempt {attempt}/{max_retries})")

        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
        cap = cv2.VideoCapture(rtsp_url, cv2.CAP_FFMPEG)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not cap.isOpened():
            print(f"[WARN] Failed to open stream (attempt {attempt})")
            cap.release()
            if attempt < max_retries:
                time.sleep(retry_delay)
            continue

        # Discard buffered frames
        for _ in range(skip_frames):
            cap.grab()

        ret, frame = cap.read()
        cap.release()

        if ret and frame is not None:
            h, w = frame.shape[:2]
            print(f"[INFO] Captured: {w} x {h}")
            return frame

        print(f"[WARN] Failed to read frame (attempt {attempt})")
        if attempt < max_retries:
            time.sleep(retry_delay)

    return None


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Capture a single frame from RTSP")
    parser.add_argument("--url", default=RTSP_URL, help="RTSP URL")
    parser.add_argument("-o", "--output", default=OUTPUT_PATH, help="Output file path")
    parser.add_argument("--retries", type=int, default=MAX_RETRIES, help="Max retries")
    args = parser.parse_args()

    # Ensure output directory exists
    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    frame = capture(args.url, args.retries, RETRY_DELAY, SKIP_FRAMES)

    if frame is None:
        print("[ERROR] All capture attempts failed.", file=sys.stderr)
        sys.exit(1)

    # Save image
    h, w = frame.shape[:2]
    cv2.imwrite(args.output, frame)
    print(f"[INFO] Saved: {args.output}")

    # Save metadata JSON
    safe_url = args.url.split("@")[-1] if "@" in args.url else args.url
    json_path = os.path.splitext(args.output)[0] + ".json"

    metadata = {
        "image": args.output,
        "image_size": [w, h],
        "timestamp": datetime.now().isoformat(),
        "rtsp_url": safe_url
    }

    with open(json_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"[INFO] Saved metadata: {json_path}")


if __name__ == "__main__":
    main()