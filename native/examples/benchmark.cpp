#include "vdm_edge.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void fill_synthetic_bgr(std::vector<uint8_t>& bgr, int width, int height) {
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const size_t i = (static_cast<size_t>(y) * width + x) * 3;
            const int person =
                ((x - width / 2) * (x - width / 2) * 9 + (y - height / 2) * (y - height / 2) * 4) <
                (width * height / 7);
            const uint8_t base = static_cast<uint8_t>((x * 17 + y * 11) & 63);
            const uint8_t value = static_cast<uint8_t>(person ? 170 + (base >> 2) : 70 + base);
            bgr[i + 0] = value;
            bgr[i + 1] = value;
            bgr[i + 2] = value;
        }
    }
}

int main(int argc, char** argv) {
    const int width = argc > 1 ? std::atoi(argv[1]) : 1280;
    const int height = argc > 2 ? std::atoi(argv[2]) : 720;
    const int frames = argc > 3 ? std::atoi(argv[3]) : 240;

    std::vector<uint8_t> bgr(static_cast<size_t>(width) * height * 3);
    std::vector<uint8_t> confidence(static_cast<size_t>(width) * height);
    std::vector<uint8_t> contour(static_cast<size_t>(width) * height);
    std::vector<uint8_t> overlay(static_cast<size_t>(width) * height * 3);
    fill_synthetic_bgr(bgr, width, height);

    VdmEdgeParams params = vdm_default_params();
    vdm_process_bgr_u8(
        bgr.data(), width, height, width * 3, 1,
        params, confidence.data(), contour.data(), overlay.data()
    );

    const auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < frames; ++i) {
        vdm_process_bgr_u8(
            bgr.data(), width, height, width * 3, 1,
            params, confidence.data(), contour.data(), overlay.data()
        );
    }
    const auto t1 = std::chrono::high_resolution_clock::now();

    const double total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double ms = total_ms / frames;
    std::printf("%dx%d %d frames: %.3f ms/frame (%.1f FPS equivalent)\n",
        width, height, frames, ms, 1000.0 / ms);
    return 0;
}
