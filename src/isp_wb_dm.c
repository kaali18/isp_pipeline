#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <arm_neon.h>
#include "isp_fmt.h"
#include "isp_stages.h"

#define G_BINS (2 * SAT + 1)
static uint32_t h_cnt[G_BINS];
static uint64_t h_r[G_BINS], h_b[G_BINS];

static double pct(double q, uint32_t n) 
{
    double pos = q / 100.0 * (double)(n - 1);
    uint32_t k0 = (uint32_t)pos, k1 = (k0 + 1 < n) ? k0 + 1 : k0;
    int v0 = -1, v1 = -1;
    uint32_t seen = 0;
    for (int s = 0; s < G_BINS; s++) {
        seen += h_cnt[s];
        if (v0 < 0 && seen > k0) v0 = s;
        if (seen > k1) { v1 = s; break; }
    }
    if (v1 < 0) v1 = v0;
    return v0 + (v1 - v0) * (pos - k0);
}

static uint16_t ratio_q(uint64_t num, uint64_t den)
{
    if (!den) return 1u << GAIN_FRAC;
    uint64_t q = (num + den / 2) / den;
    return q > 65535 ? 65535 : (uint16_t)q;
}


int awb_grey(const uint16_t *dg, int height, int width, uint16_t *r_gain, uint16_t *b_gain)
{
    memset(h_cnt, 0, sizeof(h_cnt));
    memset(h_r, 0, sizeof(h_r));
    memset(h_b, 0, sizeof(h_b));
    uint32_t under = 0, over = 0, n = 0;

    for (int y = 0; y < height; y+= 2) {
        const uint16_t *r0 = dg + (size_t)y * width;
        const uint16_t *r1 = r0 + width;
        for (int x = 0; x < width; x += 2) {
            uint16_t gb = r0[x], b = r0[x+1], r = r1[x], gr = r1[x+1];
            under += (gb < 1) + (b < 1) + (r < 1) + (gr < 1);
            over  += (gb > SAT) + (b > SAT) + (r > SAT) + (gr > SAT);
            unsigned s = (uint32_t)gb + (uint32_t)gr;
            if (r<SAT && b<SAT && s>0 && s<=2*SAT) {
                h_cnt[s]++;
                h_r[s] += r;
                h_b[s] += b;
                n++;
            }
        }
    }
    if (!n) return -1;
    double total = (double)(height * width);
    double lo = pct((under / total) * 100.0, n);
    double hi = pct(100.0 - (over / total) * 100.0, n);
    uint64_t sr = 0, sg2 = 0, sb = 0;
    for (int s = 0; s < G_BINS; s++) {
        if (s < lo || s > hi) continue;
        sr += h_r[s];
        sg2 += (uint64_t)s * h_cnt[s];
        sb += h_b[s];
    }
    *r_gain = ratio_q((sg2<<(GAIN_FRAC-1)), sr);
    *b_gain = ratio_q((sg2<<(GAIN_FRAC-1)), sb);
    return 0;
}

void wb_neon(const uint16_t *src, uint16_t *dst, int height, int width,
             uint16_t r_gain_q, uint16_t b_gain_q)
{
    const uint16_t one = 1u << GAIN_FRAC;
    /* lane order is low half first: even column, odd column */
    const uint16x8_t g_even = vreinterpretq_u16_u32(vdupq_n_u32(one | ((uint32_t)b_gain_q << 16)));
    const uint16x8_t g_odd  = vreinterpretq_u16_u32(vdupq_n_u32(r_gain_q | ((uint32_t)one << 16)));
    const uint16x8_t vsat = vdupq_n_u16(SAT);

    for (int y = 0; y < height; y++) {
        const uint16_t *s = src + (size_t)y * width;
        uint16_t *d = dst + (size_t)y * width;
        const uint16x8_t g = (y & 1) ? g_odd : g_even;
        int x = 0;
        for (; x + 8 <= width; x += 8) {
            uint16x8_t px = vld1q_u16(s + x);
            uint32x4_t lo = vmull_u16(vget_low_u16(px), vget_low_u16(g));
            uint32x4_t hi = vmull_high_u16(px, g);
            uint16x8_t o = vqrshrn_high_n_u32(vqrshrn_n_u32(lo, GAIN_FRAC), hi, GAIN_FRAC);
            vst1q_u16(d + x, vminq_u16(o, vsat));
        }
        for (; x < width; x++) {
            uint32_t gq = (y & 1) ? ((x & 1) ? one : r_gain_q) : ((x & 1) ? b_gain_q : one);
            uint32_t v = ((uint32_t)s[x] * gq + (one >> 1)) >> GAIN_FRAC;
            d[x] = v > SAT ? SAT : (uint16_t)v;
        }
    }
}


/* reflect-101: -1 -> 1, n -> n-2. Keeps Bayer parity. */
static inline int mirror101(int i, int n)
{
    if (i < 0) return -i;
    if (i >= n) return 2 * n - 2 - i;
    return i;
}

static void load_row(uint16_t *p, const uint16_t *src, int width)
{
    memcpy(p, src, (size_t)width * sizeof *p);
    p[-1] = src[1];         p[-2] = src[2];
    p[width] = src[width - 2]; p[width + 1] = src[width - 3];
}

/* (pos - neg + 8) / 16, clipped to [0, SAT] */
static inline uint16x8_t dm_finish(uint16x8_t pos, uint16x8_t neg)
{
    uint16x8_t v = vrshrq_n_u16(vqsubq_u16(pos, neg), DEMOSAIC_SHIFT);
    return vminq_u16(v, vdupq_n_u16(SAT));
}
int demosaic_neon(const uint16_t *src, uint16_t *r_out, uint16_t *g_out,
                  uint16_t *b_out, int height, int width)
{
    if (height < 4 || width < 8 || (height & 1) || (width & 1)) return -1;

    const int stride = width + 4;
    uint16_t *ring = malloc(5u * (size_t)stride * sizeof *ring);
    if (!ring) return -1;
#define ROW(i) (ring + (size_t)(((i) + 5) % 5) * stride + 2)

    for (int i = -2; i < 2; i++)
        load_row(ROW(i), src + (size_t)mirror101(i, height) * width, width);

    const uint16x8_t even = vreinterpretq_u16_u32(vdupq_n_u32(0x0000FFFFu));
    for (int y = 0; y< height; y++) {
        load_row(ROW(y + 2), src + (size_t)mirror101(y + 2, height) * width, width);

        uint16_t *r0 = ROW(y - 2), *r1 = ROW(y - 1), *r2 = ROW(y), *r3 = ROW(y + 1), *r4 = ROW(y + 2);
        const size_t off = (size_t)y * (size_t)width;
        for(int x = 0; x< height; x += 8){
            if(x>width-8) x= width-8;

            uint16x8_t c  = vld1q_u16(r2 + x);
            uint16x8_t ns = vaddq_u16(vld1q_u16(r1 + x), vld1q_u16(r3 + x));
            uint16x8_t ew = vaddq_u16(vld1q_u16(r2 + x - 1), vld1q_u16(r2 + x + 1));
            uint16x8_t v2 = vaddq_u16(vld1q_u16(r0 + x), vld1q_u16(r4 + x));      /* NN+SS */
            uint16x8_t h2 = vaddq_u16(vld1q_u16(r2 + x - 2), vld1q_u16(r2 + x + 2)); /* WW+EE */
            uint16x8_t dg = vaddq_u16(
                vaddq_u16(vld1q_u16(r1 + x - 1), vld1q_u16(r1 + x + 1)),
                vaddq_u16(vld1q_u16(r3 + x - 1), vld1q_u16(r3 + x + 1)));
            uint16x8_t far = vaddq_u16(v2, h2);
                        /* green at R/B */
            uint16x8_t kg = dm_finish(
                vaddq_u16(vshlq_n_u16(c, 3), vshlq_n_u16(vaddq_u16(ns, ew), 2)),
                vshlq_n_u16(far, 1));
            /* R/B at green, wanted colour left and right */
            uint16x8_t c10 = vmulq_n_u16(c, 10);
            uint16x8_t ka = dm_finish(
                vaddq_u16(vaddq_u16(c10, vshlq_n_u16(ew, 3)), v2),
                vshlq_n_u16(vaddq_u16(h2, dg), 1));
            /* R/B at green, wanted colour above and below */
            uint16x8_t kb = dm_finish(
                vaddq_u16(vaddq_u16(c10, vshlq_n_u16(ns, 3)), h2),
                vshlq_n_u16(vaddq_u16(v2, dg), 1));
            /* R at B, B at R */
            uint16x8_t kc = dm_finish(
                vaddq_u16(vmulq_n_u16(c, 12), vshlq_n_u16(dg, 2)),
                vmulq_n_u16(far, 3));
            uint16x8_t r, g, b;
            if (y & 1) {                       /* R  Gr */
                r = vbslq_u16(even, c, ka);
                g = vbslq_u16(even, kg, c);
                b = vbslq_u16(even, kc, kb);
            } else {                           /* Gb B  */
                r = vbslq_u16(even, kb, kc);
                g = vbslq_u16(even, c, kg);
                b = vbslq_u16(even, ka, c);
            }
            vst1q_u16(r_out + off + x, r);
            vst1q_u16(g_out + off + x, g);
            vst1q_u16(b_out + off + x, b);
        }

     
    }
    #undef ROW
    free(ring);
    return 0;
}
