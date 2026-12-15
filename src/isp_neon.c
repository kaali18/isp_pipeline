#include <stddef.h>
#include <arm_neon.h>
#include "isp_stages.h"
#include "isp_fmt.h"
#define LEFT_OFF 16
#define R 2


void blc_neon(const uint16_t *src, uint16_t *dst, int height, int width,
              const uint16_t black[4])
{
    for (int y = 0; y < height; y++) {
        const uint16_t *s = src + (size_t)y * (size_t)width;
        uint16_t *d = dst + (size_t)y * (size_t)width;
        uint16_t b0 = black[(y & 1) * 2 + 0];
        uint16_t b1 = black[(y & 1) * 2 + 1];
        uint16_t pat[8] = {b0, b1, b0, b1, b0, b1, b0, b1};
        uint16x8_t vb = vld1q_u16(pat);

        int x = 0;
        for (; x + 8 <= width; x += 8) {
            uint16x8_t px = vld1q_u16(s + x);
            vst1q_u16(d+x, vqsubq_u16(px, vb));
            
        }

        for (; x < width; x++) {
            uint16_t blk = (x & 1) ? b1 : b0;
            d[x] = s[x] > blk ? (uint16_t)(s[x] - blk) : 0;
        }
    }
}

void dg_neon(const uint16_t *src, uint16_t *dst, int count, uint16_t gain_q)
{
    uint16x8_t vsat = vdupq_n_u16(SAT); 
    uint16x8_t vgain = vdupq_n_u16(gain_q);

    int i = 0;
    for (; i + 8 <= count; i += 8) {
        uint16x8_t v_in = vld1q_u16(src + i);
        uint32x4_t v_lo = vmull_u16(vget_low_u16(v_in), vget_low_u16(vgain));
        uint32x4_t v_hi = vmull_u16(vget_high_u16(v_in), vget_high_u16(vgain));
        uint16x8_t vout = vcombine_u16(vqmovn_u32(v_lo), vqmovn_u32(v_hi));
        vout = vminq_u16(vout, vsat);
        vst1q_u16(dst + i, vout);
    }
    for(; i < count; i++) {
        uint32_t val = (uint32_t)src[i] * gain_q;
        dst[i] = (val > SAT) ? SAT : (uint16_t)val;
    }
}

void jbf_neon(const uint16_t *src, uint16_t *guide, int win, int sigma_s, int sigma_r, int sat,int height, int width){
    int r = win / 2;
    

}