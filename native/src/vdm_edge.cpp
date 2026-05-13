#include "vdm_edge.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>

VdmEdgeParams vdm_default_params(void) {
    VdmEdgeParams params;
    params.alpha = 0.70f;
    params.threshold = 178;
    params.overlay_b = 0;
    params.overlay_g = 255;
    params.overlay_r = 40;
    params.overlay_alpha = 0.85f;
    return params;
}

static int valid_shape(int width, int height) {
    return width >= 3 && height >= 3;
}

int vdm_confidence_u8(
    const uint8_t* gray,
    int width,
    int height,
    float alpha,
    uint8_t* confidence
) {
    if (!gray || !confidence || !valid_shape(width, height)) {
        return 0;
    }

    const size_t n = static_cast<size_t>(width) * height;
    std::memset(confidence, 0, n);

    int hist[256] = {};
    for (int y = 1; y < height - 1; ++y) {
        for (int x = 1; x < width - 1; ++x) {
            const size_t i = static_cast<size_t>(y) * width + x;
            const int a00 = gray[i - width - 1];
            const int a01 = gray[i - width];
            const int a02 = gray[i - width + 1];
            const int a10 = gray[i - 1];
            const int a12 = gray[i + 1];
            const int a20 = gray[i + width - 1];
            const int a21 = gray[i + width];
            const int a22 = gray[i + width + 1];

            const int gx = 3 * a00 + 10 * a10 + 3 * a20 - 3 * a02 - 10 * a12 - 3 * a22;
            const int gy = 3 * a00 + 10 * a01 + 3 * a02 - 3 * a20 - 10 * a21 - 3 * a22;
            int mag = (std::abs(gx) + std::abs(gy)) >> 4;
            if (mag > 255) {
                mag = 255;
            }
            confidence[i] = static_cast<uint8_t>(mag);
            hist[mag]++;
        }
    }

    const int target = static_cast<int>(n * 0.95);
    int cumulative = 0;
    int p95 = 1;
    for (int i = 0; i < 256; ++i) {
        cumulative += hist[i];
        if (cumulative >= target) {
            p95 = std::max(i, 1);
            break;
        }
    }

    const float tau = std::max(1.0f, alpha * static_cast<float>(p95));
    uint8_t lut[256];
    for (int i = 0; i < 256; ++i) {
        const float s = static_cast<float>(i) / (static_cast<float>(i) + tau);
        lut[i] = static_cast<uint8_t>(std::min(255.0f, std::max(0.0f, 255.0f * s)));
    }

    for (size_t i = 0; i < n; ++i) {
        confidence[i] = lut[confidence[i]];
    }
    return 1;
}

int vdm_contour_mask_u8(
    const uint8_t* confidence,
    int width,
    int height,
    uint8_t threshold,
    uint8_t* contour
) {
    if (!confidence || !contour || !valid_shape(width, height)) {
        return 0;
    }

    const size_t n = static_cast<size_t>(width) * height;
    std::memset(contour, 0, n);
    for (int y = 1; y < height - 1; ++y) {
        for (int x = 1; x < width - 1; ++x) {
            const size_t i = static_cast<size_t>(y) * width + x;
            if (confidence[i] < threshold) {
                continue;
            }
            const bool boundary =
                confidence[i - 1] < threshold ||
                confidence[i + 1] < threshold ||
                confidence[i - width] < threshold ||
                confidence[i + width] < threshold;
            contour[i] = boundary ? 1 : 0;
        }
    }
    return 1;
}

int vdm_overlay_bgr_u8(
    const uint8_t* bgr,
    int width,
    int height,
    int bgr_stride,
    const uint8_t* contour,
    VdmEdgeParams params,
    uint8_t* overlay_bgr
) {
    if (!bgr || !contour || !overlay_bgr || !valid_shape(width, height) || bgr_stride < width * 3) {
        return 0;
    }

    const float a = std::min(1.0f, std::max(0.0f, params.overlay_alpha));
    for (int y = 0; y < height; ++y) {
        const uint8_t* src = bgr + static_cast<size_t>(y) * bgr_stride;
        uint8_t* dst = overlay_bgr + static_cast<size_t>(y) * width * 3;
        std::memcpy(dst, src, static_cast<size_t>(width) * 3);
        for (int x = 0; x < width; ++x) {
            const size_t i = static_cast<size_t>(y) * width + x;
            if (!contour[i]) {
                continue;
            }
            uint8_t* px = dst + x * 3;
            px[0] = static_cast<uint8_t>((1.0f - a) * px[0] + a * params.overlay_b);
            px[1] = static_cast<uint8_t>((1.0f - a) * px[1] + a * params.overlay_g);
            px[2] = static_cast<uint8_t>((1.0f - a) * px[2] + a * params.overlay_r);
        }
    }
    return 1;
}

int vdm_process_bgr_u8(
    const uint8_t* bgr,
    int width,
    int height,
    int bgr_stride,
    int top_down,
    VdmEdgeParams params,
    uint8_t* confidence,
    uint8_t* contour,
    uint8_t* overlay_bgr
) {
    if (!bgr || !confidence || !contour || !overlay_bgr || !valid_shape(width, height) || bgr_stride < width * 3) {
        return 0;
    }

    const size_t n = static_cast<size_t>(width) * height;
    uint8_t* gray = new uint8_t[n];
    uint8_t* normalized_bgr = new uint8_t[n * 3];

    for (int y = 0; y < height; ++y) {
        const int sy = top_down ? y : (height - 1 - y);
        const uint8_t* src = bgr + static_cast<size_t>(sy) * bgr_stride;
        uint8_t* dst = normalized_bgr + static_cast<size_t>(y) * width * 3;
        for (int x = 0; x < width; ++x) {
            const uint8_t* px = src + x * 3;
            const int b = px[0];
            const int g = px[1];
            const int r = px[2];
            gray[static_cast<size_t>(y) * width + x] =
                static_cast<uint8_t>((77 * r + 150 * g + 29 * b) >> 8);
            dst[x * 3 + 0] = static_cast<uint8_t>(b);
            dst[x * 3 + 1] = static_cast<uint8_t>(g);
            dst[x * 3 + 2] = static_cast<uint8_t>(r);
        }
    }

    const int ok =
        vdm_confidence_u8(gray, width, height, params.alpha, confidence) &&
        vdm_contour_mask_u8(confidence, width, height, params.threshold, contour) &&
        vdm_overlay_bgr_u8(normalized_bgr, width, height, width * 3, contour, params, overlay_bgr);

    delete[] gray;
    delete[] normalized_bgr;
    return ok;
}
