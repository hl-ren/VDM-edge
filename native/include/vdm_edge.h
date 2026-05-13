#ifndef VDM_EDGE_H
#define VDM_EDGE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct VdmEdgeParams {
    float alpha;
    uint8_t threshold;
    uint8_t overlay_b;
    uint8_t overlay_g;
    uint8_t overlay_r;
    float overlay_alpha;
} VdmEdgeParams;

VdmEdgeParams vdm_default_params(void);

int vdm_confidence_u8(
    const uint8_t* gray,
    int width,
    int height,
    float alpha,
    uint8_t* confidence
);

int vdm_contour_mask_u8(
    const uint8_t* confidence,
    int width,
    int height,
    uint8_t threshold,
    uint8_t* contour
);

int vdm_overlay_bgr_u8(
    const uint8_t* bgr,
    int width,
    int height,
    int bgr_stride,
    const uint8_t* contour,
    VdmEdgeParams params,
    uint8_t* overlay_bgr
);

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
);

#ifdef __cplusplus
}
#endif

#endif
