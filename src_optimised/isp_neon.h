#ifndef ISP_NEON_H
#define ISP_NEON_H

#include <stdint.h>

/* Green9 ISP pipeline for one Cortex-A53 core with NEON.
 *
 * Input  (src): 640 x 480 raw Bayer frame, one uint16_t per pixel, row by
 *               row, pattern Gb B / R Gr (row 0 starts Gb B, row 1 R Gr),
 *               10-bit samples, black level 64.
 * Output (dst): three full-resolution planes R, G and B, 640 x 480
 *               uint16_t each, values 0..959.
 *
 * Stages: AWB statistics, black level, green guide, bilateral noise filter
 * (13 taps red/blue, 9 taps green) with white balance, demosaic.
 *
 * Returns 0 on success, or -1 if no usable pixels were found for white
 * balance (for example an all-black or fully saturated frame); dst is not
 * written then.
 *
 * The function uses internal static line buffers, so call it from one
 * thread at a time. src and dst must not overlap. No alignment is
 * required; 64-byte alignment is recommended. */

#define ISP_WIDTH  640
#define ISP_HEIGHT 480
#define ISP_PIXELS (ISP_WIDTH * ISP_HEIGHT)

typedef struct {
    uint16_t r[ISP_PIXELS];
    uint16_t g[ISP_PIXELS];
    uint16_t b[ISP_PIXELS];
} isp_rgb_t;

int isp_neon(const uint16_t *src, isp_rgb_t *dst);

#endif
