# RTSP Decode Benchmark for Jetson Orin Nano

GStreamer + nvv4l2decoder (NVDEC HW decode) via OpenCV VideoCapture.

## Build (on Jetson)

```bash
cd bench
mkdir -p build && cd build
cmake .. && make
```

## Run

```bash
# Default URL, 60 sec
./rtsp_decode_bench

# Custom URL, 120 sec
./rtsp_decode_bench "rtsp://admin:Butabuta-1129@192.168.3.150:554/stream1" 120
```

## Output

| File | Content |
|---|---|
| `frame_log.csv` | Per-frame: frame_id, timestamp, decode time (ms), resolution |
| `system_log.csv` | Periodic tegrastats: RAM, CPU%, GPU%, temperatures |

## Prerequisites

- JetPack with GStreamer + nvv4l2decoder
- OpenCV built with GStreamer backend (`cv::CAP_GSTREAMER`)
- `tegrastats` available in PATH (pre-installed on JetPack)
