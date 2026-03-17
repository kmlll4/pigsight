"""
fetch_calibrations.py

DBからカメラキャリブレーション情報を取得しJSONファイルに保存する。

Usage:
  python fetch_calibrations.py

出力:
  output/calibrations/camera_calibrations_{farm}.json
"""

import json
import os

from pigsight.db import FARMS, fetch_calibrations

SSH_HOST = '100.98.180.73'
FARM_NAME = FARMS[SSH_HOST]


def main():
    data = fetch_calibrations(SSH_HOST)

    out_dir = "output/calibrations"
    os.makedirs(out_dir, exist_ok=True)
    json_path = os.path.join(out_dir, f"camera_calibrations_{FARM_NAME}.json")
    with open(json_path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"[INFO] Saved: {json_path} ({len(data)} rows)")


if __name__ == "__main__":
    main()
