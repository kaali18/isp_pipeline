#ifdef __aarch64__
#pragma GCC target ("cpu=cortex-a53")
#endif
#include <stddef.h>
#include <arm_neon.h>
#include "isp_stages.h"
#include "isp_fmt.h"
#define LEFT_OFF 16
#define R 2


void blc_neon(const uint16_t * restrict src, uint16_t * restrict dst,
              int height, int width, const uint16_t black[4])
{
    const uint32_t pair0 = (uint32_t)black[0] | ((uint32_t)black[1] << 16);
    const uint32_t pair1 = (uint32_t)black[2] | ((uint32_t)black[3] << 16);
    const uint16x8_t vb_even = vreinterpretq_u16_u32(vdupq_n_u32(pair0));
    const uint16x8_t vb_odd  = vreinterpretq_u16_u32(vdupq_n_u32(pair1));

    for (int y = 0; y < height; y++) {
        const uint16_t * restrict s = src + (size_t)y * (size_t)width;
        uint16_t * restrict d = dst + (size_t)y * (size_t)width;
        const uint16x8_t vb = (y & 1) ? vb_odd : vb_even;

        int x = 0;
        for (; x + 16 <= width; x += 16) {
            uint16x8_t px0 = vld1q_u16(s + x);
            uint16x8_t px1 = vld1q_u16(s + x + 8);
            vst1q_u16(d + x,     vqsubq_u16(px0, vb));
            vst1q_u16(d + x + 8, vqsubq_u16(px1, vb));
        }
        if (x + 8 <= width) {
            vst1q_u16(d + x, vqsubq_u16(vld1q_u16(s + x), vb));
            x += 8;
        }
        if (x < width) {
            const uint16_t b0 = black[(y & 1) * 2 + 0];
            const uint16_t b1 = black[(y & 1) * 2 + 1];
            for (; x < width; x++) {
                uint16_t blk = (x & 1) ? b1 : b0;
                d[x] = s[x] > blk ? (uint16_t)(s[x] - blk) : 0;
            }
        }
    }
}

void dg_neon(const uint16_t * restrict src, uint16_t * restrict dst,
             int count, uint16_t gain_q)
{
    const uint16x8_t vsat  = vdupq_n_u16(SAT);
    const uint16x8_t vgain = vdupq_n_u16(gain_q);

    int i = 0;
    for (; i + 16 <= count; i += 16) {
        uint16x8_t in0 = vld1q_u16(src + i);
        uint16x8_t in1 = vld1q_u16(src + i + 8);
        uint32x4_t lo0 = vmull_u16(vget_low_u16(in0), vget_low_u16(vgain));
        uint32x4_t hi0 = vmull_high_u16(in0, vgain);
        uint32x4_t lo1 = vmull_u16(vget_low_u16(in1), vget_low_u16(vgain));
        uint32x4_t hi1 = vmull_high_u16(in1, vgain);
        uint16x8_t out0 = vminq_u16(vqmovn_high_u32(vqmovn_u32(lo0), hi0), vsat);
        uint16x8_t out1 = vminq_u16(vqmovn_high_u32(vqmovn_u32(lo1), hi1), vsat);
        vst1q_u16(dst + i,     out0);
        vst1q_u16(dst + i + 8, out1);
    }
    if (i + 8 <= count) {
        uint16x8_t v_in = vld1q_u16(src + i);
        uint32x4_t v_lo = vmull_u16(vget_low_u16(v_in), vget_low_u16(vgain));
        uint32x4_t v_hi = vmull_high_u16(v_in, vgain);
        uint16x8_t vout = vminq_u16(vqmovn_high_u32(vqmovn_u32(v_lo), v_hi), vsat);
        vst1q_u16(dst + i, vout);
        i += 8;
    }
    for (; i < count; i++) {
        uint32_t val = (uint32_t)src[i] * gain_q;
        dst[i] = (val > SAT) ? SAT : (uint16_t)val;
    }
}


