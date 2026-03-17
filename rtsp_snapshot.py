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

RTSP_URL = "rtsp://admin:Butabuta-1129@172.21.1.135:554/stream1"
OUTPUT_DIR = "output/snapshots"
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
    parser.add_argument("-o", "--output", default=None, help="Output file path (default: auto-generated with timestamp)")
    parser.add_argument("--retries", type=int, default=MAX_RETRIES, help="Max retries")
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    frame = capture(args.url, args.retries, RETRY_DELAY, SKIP_FRAMES)

    if frame is None:
        print("[ERROR] All capture attempts failed.", file=sys.stderr)
        sys.exit(1)

    # Save image
    h, w = frame.shape[:2]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = args.output or os.path.join(OUTPUT_DIR, f"snapshot_{timestamp}.png")
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    cv2.imwrite(output_path, frame)
    print(f"[INFO] Saved: {output_path}")

    # Save metadata JSON
    safe_url = args.url.split("@")[-1] if "@" in args.url else args.url
    json_path = os.path.splitext(output_path)[0] + ".json"

    metadata = {
        "image": output_path,
        "image_size": [w, h],
        "timestamp": datetime.now().isoformat(),
        "rtsp_url": safe_url
    }

    with open(json_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"[INFO] Saved: {json_path}")


if __name__ == "__main__":
    main()