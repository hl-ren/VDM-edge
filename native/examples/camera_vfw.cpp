#include "vdm_edge.h"

#include <windows.h>
#include <vfw.h>
#include <gdiplus.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using Gdiplus::Bitmap;
using Gdiplus::BitmapData;
using Gdiplus::GdiplusShutdown;
using Gdiplus::GdiplusStartup;
using Gdiplus::GdiplusStartupInput;
using Gdiplus::ImageLockModeRead;
using Gdiplus::Ok;
using Gdiplus::Rect;

struct FrameState {
    int width = 0;
    int height = 0;
    int bit_count = 0;
    bool top_down = false;
    int frames_seen = 0;
    int frames_processed = 0;
    double decode_ms = 0.0;
    double processing_ms = 0.0;
    VdmEdgeParams params;
    std::vector<uint8_t> confidence;
    std::vector<uint8_t> contour;
    std::vector<uint8_t> overlay_bgr;
};

static FrameState g_state;
static ULONG_PTR g_gdiplus_token = 0;

static int row_stride(int width, int bits) {
    return ((width * bits + 31) / 32) * 4;
}

static void ensure_buffers(int width, int height) {
    const size_t n = static_cast<size_t>(width) * height;
    g_state.confidence.assign(n, 0);
    g_state.contour.assign(n, 0);
    g_state.overlay_bgr.assign(n * 3, 0);
}

static bool save_bmp24(const char* path, int width, int height, const std::vector<uint8_t>& bgr) {
    if (width <= 0 || height <= 0 || bgr.size() < static_cast<size_t>(width * height * 3)) {
        return false;
    }

    FILE* f = std::fopen(path, "wb");
    if (!f) {
        return false;
    }

    const int stride = row_stride(width, 24);
    const int image_bytes = stride * height;
    const int file_bytes = 14 + 40 + image_bytes;

    uint8_t file_header[14] = {'B', 'M'};
    file_header[2] = static_cast<uint8_t>(file_bytes);
    file_header[3] = static_cast<uint8_t>(file_bytes >> 8);
    file_header[4] = static_cast<uint8_t>(file_bytes >> 16);
    file_header[5] = static_cast<uint8_t>(file_bytes >> 24);
    file_header[10] = 54;

    uint8_t info_header[40] = {};
    info_header[0] = 40;
    info_header[4] = static_cast<uint8_t>(width);
    info_header[5] = static_cast<uint8_t>(width >> 8);
    info_header[6] = static_cast<uint8_t>(width >> 16);
    info_header[7] = static_cast<uint8_t>(width >> 24);
    info_header[8] = static_cast<uint8_t>(height);
    info_header[9] = static_cast<uint8_t>(height >> 8);
    info_header[10] = static_cast<uint8_t>(height >> 16);
    info_header[11] = static_cast<uint8_t>(height >> 24);
    info_header[12] = 1;
    info_header[14] = 24;
    info_header[20] = static_cast<uint8_t>(image_bytes);
    info_header[21] = static_cast<uint8_t>(image_bytes >> 8);
    info_header[22] = static_cast<uint8_t>(image_bytes >> 16);
    info_header[23] = static_cast<uint8_t>(image_bytes >> 24);

    std::fwrite(file_header, 1, sizeof(file_header), f);
    std::fwrite(info_header, 1, sizeof(info_header), f);

    std::vector<uint8_t> row(stride, 0);
    for (int y = height - 1; y >= 0; --y) {
        const uint8_t* src = &bgr[static_cast<size_t>(y) * width * 3];
        std::copy(src, src + width * 3, row.begin());
        std::fwrite(row.data(), 1, stride, f);
    }

    std::fclose(f);
    return true;
}

static bool process_bgr_rows(const uint8_t* data, int width, int height, int stride, bool top_down) {
    const auto t0 = std::chrono::high_resolution_clock::now();
    if (g_state.confidence.size() != static_cast<size_t>(width) * height) {
        ensure_buffers(width, height);
    }
    const int ok = vdm_process_bgr_u8(
        data,
        width,
        height,
        stride,
        top_down ? 1 : 0,
        g_state.params,
        g_state.confidence.data(),
        g_state.contour.data(),
        g_state.overlay_bgr.data()
    );
    const auto t1 = std::chrono::high_resolution_clock::now();
    if (ok) {
        g_state.processing_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        g_state.frames_processed++;
    }
    return ok != 0;
}

static bool process_mjpg_frame(const uint8_t* bytes, size_t byte_count) {
    const auto t0 = std::chrono::high_resolution_clock::now();
    HGLOBAL hglobal = GlobalAlloc(GMEM_MOVEABLE, byte_count);
    if (!hglobal) {
        return false;
    }

    void* target = GlobalLock(hglobal);
    if (!target) {
        GlobalFree(hglobal);
        return false;
    }
    std::memcpy(target, bytes, byte_count);
    GlobalUnlock(hglobal);

    IStream* stream = nullptr;
    if (CreateStreamOnHGlobal(hglobal, TRUE, &stream) != S_OK || !stream) {
        GlobalFree(hglobal);
        return false;
    }

    Bitmap bitmap(stream, FALSE);
    if (bitmap.GetLastStatus() != Ok) {
        stream->Release();
        return false;
    }

    Rect rect(0, 0, static_cast<INT>(bitmap.GetWidth()), static_cast<INT>(bitmap.GetHeight()));
    BitmapData bitmap_data;
    if (bitmap.LockBits(&rect, ImageLockModeRead, PixelFormat24bppRGB, &bitmap_data) != Ok) {
        stream->Release();
        return false;
    }

    const auto t1 = std::chrono::high_resolution_clock::now();
    g_state.decode_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

    const bool ok = process_bgr_rows(
        reinterpret_cast<const uint8_t*>(bitmap_data.Scan0),
        rect.Width,
        rect.Height,
        std::abs(bitmap_data.Stride),
        bitmap_data.Stride > 0
    );

    bitmap.UnlockBits(&bitmap_data);
    stream->Release();
    return ok;
}

static LRESULT CALLBACK frame_callback(HWND, LPVIDEOHDR hdr) {
    g_state.frames_seen++;
    if (!hdr || !hdr->lpData) {
        return 0;
    }

    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(hdr->lpData);
    if (hdr->dwBytesUsed > 2 && bytes[0] == 0xFF && bytes[1] == 0xD8) {
        process_mjpg_frame(bytes, hdr->dwBytesUsed);
        return 0;
    }

    if (g_state.bit_count == 24) {
        process_bgr_rows(
            bytes,
            g_state.width,
            g_state.height,
            row_stride(g_state.width, 24),
            g_state.top_down
        );
    }
    return 0;
}

int main(int argc, char** argv) {
    const int device = argc > 1 ? std::atoi(argv[1]) : 0;
    const int frames = argc > 2 ? std::atoi(argv[2]) : 120;
    const int width = argc > 3 ? std::atoi(argv[3]) : 640;
    const int height = argc > 4 ? std::atoi(argv[4]) : 480;
    const char* out_path = argc > 5 ? argv[5] : "outputs\\camera_vdm_overlay.bmp";

    std::printf("This example opens a local camera only after you run this executable.\n");
    std::printf("It processes frames locally and saves one overlay BMP to: %s\n", out_path);

    g_state.params = vdm_default_params();

    GdiplusStartupInput gdiplus_input;
    if (GdiplusStartup(&g_gdiplus_token, &gdiplus_input, nullptr) != Ok) {
        std::fprintf(stderr, "Failed to initialize GDI+.\n");
        return 1;
    }

    char name[128] = {};
    char version[128] = {};
    std::printf("Available VFW capture drivers:\n");
    for (int i = 0; i < 10; ++i) {
        if (capGetDriverDescriptionA(i, name, sizeof(name), version, sizeof(version))) {
            std::printf("  [%d] %s (%s)\n", i, name, version);
        }
    }

    HWND hwnd = capCreateCaptureWindowA(
        "vdm_camera_capture",
        WS_POPUP,
        0,
        0,
        width,
        height,
        GetDesktopWindow(),
        0
    );
    if (!hwnd) {
        std::fprintf(stderr, "Failed to create capture window.\n");
        GdiplusShutdown(g_gdiplus_token);
        return 2;
    }

    if (!capDriverConnect(hwnd, device)) {
        std::fprintf(stderr, "Failed to connect VFW capture device %d.\n", device);
        DestroyWindow(hwnd);
        GdiplusShutdown(g_gdiplus_token);
        return 3;
    }

    BITMAPINFO bmi = {};
    bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bmi.bmiHeader.biWidth = width;
    bmi.bmiHeader.biHeight = height;
    bmi.bmiHeader.biPlanes = 1;
    bmi.bmiHeader.biBitCount = 24;
    bmi.bmiHeader.biCompression = BI_RGB;
    bmi.bmiHeader.biSizeImage = row_stride(width, 24) * height;
    capSetVideoFormat(hwnd, &bmi, sizeof(BITMAPINFO));

    BITMAPINFO actual = {};
    capGetVideoFormat(hwnd, &actual, sizeof(BITMAPINFO));
    g_state.width = actual.bmiHeader.biWidth;
    g_state.height = std::abs(actual.bmiHeader.biHeight);
    g_state.top_down = actual.bmiHeader.biHeight < 0;
    g_state.bit_count = actual.bmiHeader.biBitCount;
    ensure_buffers(g_state.width, g_state.height);

    std::printf(
        "Capture format: %dx%d, %d bpp, compression=0x%08lx\n",
        g_state.width,
        g_state.height,
        g_state.bit_count,
        static_cast<unsigned long>(actual.bmiHeader.biCompression)
    );

    capPreview(hwnd, FALSE);
    capSetCallbackOnFrame(hwnd, frame_callback);

    const auto all0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < frames; ++i) {
        if (!capGrabFrameNoStop(hwnd)) {
            std::fprintf(stderr, "capGrabFrameNoStop failed at frame %d.\n", i);
            break;
        }
    }
    const auto all1 = std::chrono::high_resolution_clock::now();

    capSetCallbackOnFrame(hwnd, nullptr);
    capDriverDisconnect(hwnd);
    DestroyWindow(hwnd);

    const double wall_ms = std::chrono::duration<double, std::milli>(all1 - all0).count();
    const double avg_wall = g_state.frames_seen ? wall_ms / g_state.frames_seen : 0.0;
    const double avg_decode = g_state.frames_processed ? g_state.decode_ms / g_state.frames_processed : 0.0;
    const double avg_process = g_state.frames_processed ? g_state.processing_ms / g_state.frames_processed : 0.0;

    std::printf("Frames seen: %d\n", g_state.frames_seen);
    std::printf("Frames processed: %d\n", g_state.frames_processed);
    std::printf("Average capture+callback wall time: %.3f ms/frame (%.1f FPS eq)\n",
        avg_wall, 1000.0 / std::max(avg_wall, 1e-9));
    std::printf("Average MJPG decode: %.3f ms/frame\n", avg_decode);
    std::printf("Average VDM overlay processing: %.3f ms/frame (%.1f FPS eq)\n",
        avg_process, 1000.0 / std::max(avg_process, 1e-9));

    if (save_bmp24(out_path, g_state.width, g_state.height, g_state.overlay_bgr)) {
        std::printf("Saved overlay BMP: %s\n", out_path);
    }

    GdiplusShutdown(g_gdiplus_token);
    return g_state.frames_processed > 0 ? 0 : 5;
}
