/**
 * rtsp_decode_bench.cpp
 *
 * RTSP HW-decode benchmark for Jetson Orin Nano.
 * Uses GStreamer + nvv4l2decoder via OpenCV VideoCapture.
 * Logs per-frame timing and periodic tegrastats snapshots to CSV.
 *
 * Build:
 *   mkdir -p build && cd build
 *   cmake ../bench && make
 *
 * Run:
 *   ./rtsp_decode_bench                         # use default URL
 *   ./rtsp_decode_bench <rtsp_url>               # custom URL
 *   ./rtsp_decode_bench <rtsp_url> <duration_sec> # custom URL + duration
 */

#include <opencv2/videoio.hpp>
#include <opencv2/core.hpp>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <atomic>
#include <mutex>
#include <vector>

// ============================================================
// Config
// ============================================================

static const char* DEFAULT_RTSP_URL =
    "rtsp://admin:Butabuta-1129@192.168.3.150:554/stream1";

static const int    DEFAULT_DURATION_SEC   = 60;
static const int    TEGRASTATS_INTERVAL_MS = 1000;
static const char*  FRAME_LOG_FILE         = "frame_log.csv";
static const char*  SYSTEM_LOG_FILE        = "system_log.csv";

// ============================================================
// GStreamer pipeline builder
// ============================================================

std::string build_gst_pipeline(const std::string& rtsp_url)
{
    std::ostringstream ss;
    ss << "rtspsrc location=" << rtsp_url << " latency=200 "
       << "! rtph264depay "
       << "! h264parse "
       << "! nvv4l2decoder enable-max-performance=1 disable-dpb=1 "
       << "! nvvidconv "
       << "! video/x-raw, format=(string)BGRx "
       << "! videoconvert "
       << "! video/x-raw, format=(string)BGR "
       << "! appsink drop=1 max-buffers=1 sync=0";
    return ss.str();
}

// ============================================================
// tegrastats reader (background thread)
// ============================================================

struct SystemSample {
    double  timestamp_sec;
    std::string raw_line;
};

static std::atomic<bool> g_running{true};
static std::mutex        g_sys_mutex;
static std::vector<SystemSample> g_sys_samples;

static void tegrastats_thread(double t0_epoch)
{
    // Launch tegrastats as a child process
    FILE* pipe = popen("tegrastats --interval 1000", "r");
    if (!pipe) {
        std::cerr << "[WARN] Failed to launch tegrastats. "
                     "System metrics will not be recorded." << std::endl;
        return;
    }

    char buf[2048];
    while (g_running.load() && fgets(buf, sizeof(buf), pipe)) {
        // Strip trailing newline
        size_t len = std::strlen(buf);
        if (len > 0 && buf[len - 1] == '\n') buf[len - 1] = '\0';

        auto now = std::chrono::steady_clock::now();
        double ts = std::chrono::duration<double>(
            now.time_since_epoch()).count() - t0_epoch;

        std::lock_guard<std::mutex> lk(g_sys_mutex);
        g_sys_samples.push_back({ts, std::string(buf)});
    }

    pclose(pipe);
}

// ============================================================
// Main
// ============================================================

int main(int argc, char** argv)
{
    // --- Parse arguments ---
    std::string rtsp_url = DEFAULT_RTSP_URL;
    int duration_sec     = DEFAULT_DURATION_SEC;

    if (argc >= 2) rtsp_url     = argv[1];
    if (argc >= 3) duration_sec = std::atoi(argv[2]);

    std::string pipeline = build_gst_pipeline(rtsp_url);
    std::cout << "[INFO] Pipeline:\n  " << pipeline << std::endl;
    std::cout << "[INFO] Duration: " << duration_sec << " sec" << std::endl;

    // --- Open frame log ---
    std::ofstream frame_log(FRAME_LOG_FILE);
    if (!frame_log.is_open()) {
        std::cerr << "[ERROR] Cannot open " << FRAME_LOG_FILE << std::endl;
        return 1;
    }
    frame_log << "frame_id,timestamp_sec,decode_ms,width,height" << std::endl;

    // --- Start tegrastats background thread ---
    auto t0 = std::chrono::steady_clock::now();
    double t0_epoch = std::chrono::duration<double>(
        t0.time_since_epoch()).count();

    std::thread sys_thread(tegrastats_thread, t0_epoch);

    // --- Open RTSP via GStreamer HW decode ---
    std::cout << "[INFO] Opening RTSP stream ..." << std::endl;
    cv::VideoCapture cap(pipeline, cv::CAP_GSTREAMER);

    if (!cap.isOpened()) {
        std::cerr << "[ERROR] Failed to open stream. "
                     "Check GStreamer support in OpenCV build." << std::endl;
        g_running.store(false);
        sys_thread.join();
        return 1;
    }
    std::cout << "[INFO] Stream opened." << std::endl;

    // --- Decode loop ---
    cv::Mat frame;
    int frame_id = 0;
    int decode_fail_count = 0;
    double fps_sum = 0.0;
    auto deadline = t0 + std::chrono::seconds(duration_sec);

    while (std::chrono::steady_clock::now() < deadline) {
        auto t_grab = std::chrono::steady_clock::now();

        bool ok = cap.read(frame);

        auto t_done = std::chrono::steady_clock::now();
        double decode_ms = std::chrono::duration<double, std::milli>(
            t_done - t_grab).count();
        double elapsed_sec = std::chrono::duration<double>(
            t_done - t0).count();

        if (!ok || frame.empty()) {
            ++decode_fail_count;
            if (decode_fail_count > 30) {
                std::cerr << "[ERROR] Too many consecutive failures. "
                             "Aborting." << std::endl;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            continue;
        }
        decode_fail_count = 0;

        frame_log << frame_id << ","
                  << elapsed_sec << ","
                  << decode_ms << ","
                  << frame.cols << ","
                  << frame.rows << std::endl;

        ++frame_id;

        // Print periodic summary
        if (frame_id % 100 == 0) {
            double avg_fps = frame_id / elapsed_sec;
            std::printf("[INFO] frame=%d  elapsed=%.1fs  avg_fps=%.1f  "
                        "last_decode=%.1fms  size=%dx%d\n",
                        frame_id, elapsed_sec, avg_fps,
                        decode_ms, frame.cols, frame.rows);
        }
    }

    // --- Cleanup ---
    cap.release();
    g_running.store(false);
    // Send SIGTERM to tegrastats child via pclose in thread
    sys_thread.join();

    // --- Write system log ---
    {
        std::ofstream sys_log(SYSTEM_LOG_FILE);
        sys_log << "timestamp_sec,tegrastats_raw" << std::endl;
        std::lock_guard<std::mutex> lk(g_sys_mutex);
        for (auto& s : g_sys_samples) {
            // Escape commas inside raw tegrastats by quoting
            sys_log << s.timestamp_sec << ",\""
                    << s.raw_line << "\"" << std::endl;
        }
    }

    // --- Summary ---
    auto t_end = std::chrono::steady_clock::now();
    double total_sec = std::chrono::duration<double>(t_end - t0).count();
    double avg_fps   = (total_sec > 0) ? frame_id / total_sec : 0;

    std::cout << "\n============================" << std::endl;
    std::cout << "  Total frames : " << frame_id << std::endl;
    std::cout << "  Total time   : " << total_sec << " sec" << std::endl;
    std::cout << "  Average FPS  : " << avg_fps << std::endl;
    std::cout << "  Frame log    : " << FRAME_LOG_FILE << std::endl;
    std::cout << "  System log   : " << SYSTEM_LOG_FILE << std::endl;
    std::cout << "============================" << std::endl;

    return 0;
}
