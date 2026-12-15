#include <stddef.h>
#include <arm_neon.h>
#include "isp_neon.h"

void blc_neon(const uint16_t *src, uint16_t *dst, int height, int width,
              const uint16_t black[4])
{
    for (int y = 0; y < height; y++) {
        const uint16_t *s = src + (size_t)y * (size_t)width;
        uint16_t *d = dst + (size_t)y * (size_t)width;
        uint16_t b0 = black[(y & 1) * 2 + 0];
        uint16_t b1 = black[(y & 1) * 2 + 1];
        uint16x8_t v_b0 = vdupq_n_u16(b0);
        uint16x8_t v_b1 = vdupq_n_u16(b1);

        int x = 0;
        for (; x + 16 <= width; x += 16) {
            uint16x8x2_t px = vld2q_u16(s + x);
            px.val[0] = vqsubq_u16(px.val[0], v_b0);
            px.val[1] = vqsubq_u16(px.val[1], v_b1);
            vst2q_u16(d + x, px);
        }

        for (; x < width; x++) {
            uint16_t blk = (x & 1) ? b1 : b0;
            d[x] = s[x] > blk ? (uint16_t)(s[x] - blk) : 0;
        }
    }
}

void dg_neon(const uint16_t *src, uint16_t *dst, int count, uint16_t gain_q)
{
    uint16x4_t v_gain = vdup_n_u16(gain_q);
    uint16x8_t v_sat = vdupq_n_u16(SAT);
    const uint32_t round_bias = 1u << (GAIN_FRAC - 1);

    int i = 0;
    for (; i + 8 <= count; i += 8) {
        uint16x8_t v_in = vld1q_u16(src + i);
        uint32x4_t lo = vmull_u16(vget_low_u16(v_in), vget_low_u16(v_gain));
        uint32x4_t hi = vmull_u16(vget_high_u16(v_in), vget_high_u16(v_gain));
        uint16x4_t r_lo = vqrshrn_n_u32(lo, GAIN_FRAC);
        uint16x4_t r_hi = vqrshrn_n_u32(hi, GAIN_FRAC);
        uint16x8_t res = vminq_u16(vcombine_u16(r_lo, r_hi), v_sat);
        vst1q_u16(dst + i, res);
    }

    for (; i < count; i++) {
        uint32_t prod = (uint32_t)src[i] * (uint32_t)gain_q;
        uint32_t val = (prod + round_bias) >> GAIN_FRAC;
        dst[i] = val > SAT ? (uint16_t)SAT : (uint16_t)val;
    }
}
