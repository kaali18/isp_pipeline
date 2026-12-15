#include <stddef.h>
#include "isp_neon.h"

void blc_scalar(const uint16_t *src, uint16_t *dst, int height, int width,
                const uint16_t black[4])
{
    for (int y = 0; y < height; y++) {
        const uint16_t *s = src + (size_t)y * (size_t)width;
        uint16_t *d = dst + (size_t)y * (size_t)width;
        uint16_t b0 = black[(y & 1) * 2 + 0];
        uint16_t b1 = black[(y & 1) * 2 + 1];

        for (int x = 0; x < width; x++) {
            uint16_t blk = (x & 1) ? b1 : b0;
            d[x] = s[x] > blk ? (uint16_t)(s[x] - blk) : 0;
        }
    }
}

void dg_scalar(const uint16_t *src, uint16_t *dst, int count, uint16_t gain_q)
{
    const uint32_t round_bias = 1u << (GAIN_FRAC - 1);

    for (int i = 0; i < count; i++) {
        uint32_t prod = (uint32_t)src[i] * (uint32_t)gain_q;
        uint32_t val = (prod + round_bias) >> GAIN_FRAC;
        dst[i] = val > SAT ? (uint16_t)SAT : (uint16_t)val;
    }
}
