#ifdef __aarch64__
#pragma GCC target ("cpu=cortex-a53")
#endif
#include <arm_neon.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define R         2     /* window radius, 5x5 */
#define LUT_N     128   /* range table size, weight is 0 beyond ~90 for sigma_r = 25 */
#define K_G_SHIFT 3


static uint8_t      range_lut[LUT_N];
static uint8_t      spatial_w[2 * R + 1][2 * R + 1];   /* [dy+R][dx+R] */
static void build_weights(void);
static int          lut_hi_mode   = 2;                 /* 1: 64..95 via vqtbl2q, 2: 64..127 via vqtbl4q */
static int          lut_init_done = 0;
static int          last_sigma_r  = -1;
static int          last_sigma_s  = -1;

void bnr_lut(int sigma_r, int sigma_s)
{
    if (lut_init_done && sigma_r == last_sigma_r && sigma_s == last_sigma_s) {
        return;
    }

    int max_nz = -1;
    /* range LUT */
    for (int i = 0; i < LUT_N; i++) {
        float x = (float)i / (float)sigma_r;
        uint8_t v = (uint8_t)(expf(-0.5f * x * x) * 255.0f + 0.5f);
        range_lut[i] = v;
        if (v != 0) max_nz = i;
    }

    /* spatial weights */
    for (int dy = -R; dy <= R; dy++) {
        for (int dx = -R; dx <= R; dx++) {
            int d2 = dx * dx + dy * dy;
            if (d2 == 0) {
                spatial_w[dy + R][dx + R] = 255;
            } else {
                float x = sqrtf((float)d2) / (float)sigma_s;
                spatial_w[dy + R][dx + R] = (uint8_t)(expf(-0.5f * x * x) * 255.0f + 0.5f);
            }
        }
    }

    lut_hi_mode   = (max_nz < 96) ? 1 : 2;
    if (lut_hi_mode == 1) build_weights();
    last_sigma_r  = sigma_r;
    last_sigma_s  = sigma_s;
    lut_init_done = 1;
}

static inline int mirror(int i, int n)
{
    if (n <= 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0)  i = -i;
        if (i >= n) i = 2 * n - i - 2;
    }
    return i;
}

/* Exact truncated unsigned integer division via pipelined reciprocal estimate + remainder fixup */
static inline uint32x4_t div_u32_by_u16_exact(uint32x4_t num, uint32x4_t den)
{
    float32x4_t fn = vcvtq_f32_u32(num);
    float32x4_t fd = vcvtq_f32_u32(den);
    float32x4_t r  = vrecpeq_f32(fd);
    r = vmulq_f32(r, vrecpsq_f32(fd, r));
    r = vmulq_f32(r, vrecpsq_f32(fd, r));
    uint32x4_t q   = vcvtq_u32_f32(vsubq_f32(vmulq_f32(fn, r), vdupq_n_f32(0.05f)));
    uint32x4_t rem = vsubq_u32(num, vmulq_u32(q, den));
    return vsubq_u32(q, vcgeq_u32(rem, den));
}

static inline uint16x8_t divide_u16(uint32x4_t num_lo, uint32x4_t num_hi, uint16x8_t den)
{
    uint32x4_t lo = div_u32_by_u16_exact(num_lo, vmovl_u16(vget_low_u16(den)));
    uint32x4_t hi = div_u32_by_u16_exact(num_hi, vmovl_high_u16(den));
    return vqmovn_high_u32(vqmovn_u32(lo), hi);
}

static void pad_row(uint16_t * restrict dst, const uint16_t * restrict src, int width, int stride)
{
    uint16_t *d = dst + R;                                                /* pixels start after R left-pad cells */
    memcpy(d, src, (size_t)width * sizeof(uint16_t));
    for (int k = 1; k <= R; k++) d[-k] = src[mirror(-k, width)];          /* left pad */
    for (int x = width; x < stride - R; x++) d[x] = src[mirror(x, width)];/* right pad + round-up columns */
}

static void pad_image(uint16_t * restrict dst, const uint16_t * restrict src, int height, int width, int stride)
{
    for (int y = 0; y < height; y++)
        pad_row(dst + (size_t)(y + R) * (size_t)stride, src + (size_t)y * (size_t)width, width, stride);
    for (int k = 1; k <= R; k++) {
        memcpy(dst + (size_t)(R - k) * (size_t)stride,
               dst + (size_t)(R + mirror(-k, height)) * (size_t)stride, (size_t)stride * sizeof(uint16_t));
        memcpy(dst + (size_t)(R + height - 1 + k) * (size_t)stride,
               dst + (size_t)(R + mirror(height - 1 + k, height)) * (size_t)stride, (size_t)stride * sizeof(uint16_t));
    }
}

/* Specialized 5x5 green interpolation kernel k_g using a 5-row ring buffer and vextq sliding window */
static __attribute__((noinline)) int convolve_kg(const uint16_t * restrict src, uint16_t * restrict dst, int height, int width)
{
    const int stride = width + 2 * R;
    uint16_t *ring = malloc(5u * (size_t)stride * sizeof(uint16_t));
    if (!ring) return -1;

    for (int ry = -R; ry < R; ry++) {
        pad_row(ring + (size_t)(ry + R) * (size_t)stride,
                src + (size_t)mirror(ry, height) * (size_t)width, width, stride);
    }

    for (int y = 0; y < height; y++) {
        pad_row(ring + (size_t)((y + 4) % 5) * (size_t)stride,
                src + (size_t)mirror(y + R, height) * (size_t)width, width, stride);

        const uint16_t * restrict r0 = ring + (size_t)((y + 0) % 5) * (size_t)stride + R;
        const uint16_t * restrict r1 = ring + (size_t)((y + 1) % 5) * (size_t)stride + R;
        const uint16_t * restrict r2 = ring + (size_t)((y + 2) % 5) * (size_t)stride + R;
        const uint16_t * restrict r3 = ring + (size_t)((y + 3) % 5) * (size_t)stride + R;
        const uint16_t * restrict r4 = ring + (size_t)((y + 4) % 5) * (size_t)stride + R;
        uint16_t * restrict out = dst + (size_t)y * (size_t)width;

        int x = 0;
        for (; x + 8 <= width; x += 8) {
            uint16x8_t r2a = vld1q_u16(r2 + x - 2);
            uint16x8_t r2b = vcombine_u16(vld1_u16(r2 + x + 6), vdup_n_u16(0));
            uint16x8_t ww  = r2a;
            uint16x8_t w   = vextq_u16(r2a, r2b, 1);
            uint16x8_t c   = vextq_u16(r2a, r2b, 2);
            uint16x8_t e   = vextq_u16(r2a, r2b, 3);
            uint16x8_t ee  = vextq_u16(r2a, r2b, 4);

            uint16x8_t nn  = vld1q_u16(r0 + x);
            uint16x8_t n   = vld1q_u16(r1 + x);
            uint16x8_t s   = vld1q_u16(r3 + x);
            uint16x8_t ss  = vld1q_u16(r4 + x);

            uint32x4_t sum2_lo = vaddq_u32(vaddl_u16(vget_low_u16(n), vget_low_u16(s)),
                                           vaddl_u16(vget_low_u16(e), vget_low_u16(w)));
            uint32x4_t sum2_hi = vaddq_u32(vaddl_high_u16(n, s), vaddl_high_u16(e, w));

            uint32x4_t neg_lo  = vaddq_u32(vaddl_u16(vget_low_u16(nn), vget_low_u16(ss)),
                                           vaddl_u16(vget_low_u16(ee), vget_low_u16(ww)));
            uint32x4_t neg_hi  = vaddq_u32(vaddl_high_u16(nn, ss), vaddl_high_u16(ee, ww));

            uint32x4_t pos_lo  = vaddq_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(c)), 2),
                                           vshlq_n_u32(sum2_lo, 1));
            uint32x4_t pos_hi  = vaddq_u32(vshlq_n_u32(vmovl_high_u16(c), 2),
                                           vshlq_n_u32(sum2_hi, 1));

            int32x4_t acc_lo   = vsubq_s32(vreinterpretq_s32_u32(pos_lo), vreinterpretq_s32_u32(neg_lo));
            int32x4_t acc_hi   = vsubq_s32(vreinterpretq_s32_u32(pos_hi), vreinterpretq_s32_u32(neg_hi));

            vst1q_u16(out + x, vcombine_u16(vqrshrun_n_s32(acc_lo, K_G_SHIFT),
                                            vqrshrun_n_s32(acc_hi, K_G_SHIFT)));
        }

        for (; x < width; x++) {
            int32_t sum = 4 * (int32_t)r2[x]
                        + 2 * ((int32_t)r1[x] + (int32_t)r3[x] + (int32_t)r2[x - 1] + (int32_t)r2[x + 1])
                        - ((int32_t)r0[x] + (int32_t)r4[x] + (int32_t)r2[x - 2] + (int32_t)r2[x + 2]);
            sum = (sum + (1 << (K_G_SHIFT - 1))) >> K_G_SHIFT;
            out[x] = (uint16_t)(sum < 0 ? 0 : sum > 65535 ? 65535 : sum);
        }
    }

    free(ring);
    return 0;
}

static inline __attribute__((always_inline)) void jbf_accum_tap_hi1(
    uint16x8_t vsrc_a, uint16x8_t vsrc_b,
    uint16x8_t vguide_a, uint16x8_t vguide_b,
    uint16x8_t vcentre_a, uint16x8_t vcentre_b,
    uint16x8_t vsat, uint8x16_t v64,
    uint8x16x4_t lo, uint8x16x2_t hi2,
    uint8_t ws,
    uint16x8_t *den_a, uint16x8_t *den_b,
    uint32x4_t *num_a_lo, uint32x4_t *num_a_hi,
    uint32x4_t *num_b_lo, uint32x4_t *num_b_hi)
{
    uint16x8_t diff_a = vminq_u16(vabdq_u16(vguide_a, vcentre_a), vsat);
    uint16x8_t diff_b = vminq_u16(vabdq_u16(vguide_b, vcentre_b), vsat);
    uint8x16_t idx = vcombine_u8(vqmovn_u16(diff_a), vqmovn_u16(diff_b));
    uint8x16_t wr  = vorrq_u8(vqtbl4q_u8(lo, idx), vqtbl2q_u8(hi2, vsubq_u8(idx, v64)));

    uint8x16_t vws = vdupq_n_u8(ws);
    uint16x8_t w_a = vrshrq_n_u16(vmull_u8(vget_low_u8(wr), vget_low_u8(vws)), 8);
    uint16x8_t w_b = vrshrq_n_u16(vmull_high_u8(wr, vws), 8);

    *den_a = vaddq_u16(*den_a, w_a);
    *den_b = vaddq_u16(*den_b, w_b);
    *num_a_lo = vmlal_u16(*num_a_lo, vget_low_u16(vsrc_a), vget_low_u16(w_a));
    *num_a_hi = vmlal_high_u16(*num_a_hi, vsrc_a, w_a);
    *num_b_lo = vmlal_u16(*num_b_lo, vget_low_u16(vsrc_b), vget_low_u16(w_b));
    *num_b_hi = vmlal_high_u16(*num_b_hi, vsrc_b, w_b);
}

static inline __attribute__((always_inline)) void jbf_accum_tap_hi2(
    uint16x8_t vsrc_a, uint16x8_t vsrc_b,
    uint16x8_t vguide_a, uint16x8_t vguide_b,
    uint16x8_t vcentre_a, uint16x8_t vcentre_b,
    uint16x8_t vsat, uint8x16_t v64,
    uint8x16x4_t lo, uint8x16x4_t hi4,
    uint8_t ws,
    uint16x8_t *den_a, uint16x8_t *den_b,
    uint32x4_t *num_a_lo, uint32x4_t *num_a_hi,
    uint32x4_t *num_b_lo, uint32x4_t *num_b_hi)
{
    uint16x8_t diff_a = vminq_u16(vabdq_u16(vguide_a, vcentre_a), vsat);
    uint16x8_t diff_b = vminq_u16(vabdq_u16(vguide_b, vcentre_b), vsat);
    uint8x16_t idx = vcombine_u8(vqmovn_u16(diff_a), vqmovn_u16(diff_b));
    uint8x16_t wr  = vorrq_u8(vqtbl4q_u8(lo, idx), vqtbl4q_u8(hi4, vsubq_u8(idx, v64)));

    uint8x16_t vws = vdupq_n_u8(ws);
    uint16x8_t w_a = vrshrq_n_u16(vmull_u8(vget_low_u8(wr), vget_low_u8(vws)), 8);
    uint16x8_t w_b = vrshrq_n_u16(vmull_high_u8(wr, vws), 8);

    *den_a = vaddq_u16(*den_a, w_a);
    *den_b = vaddq_u16(*den_b, w_b);
    *num_a_lo = vmlal_u16(*num_a_lo, vget_low_u16(vsrc_a), vget_low_u16(w_a));
    *num_a_hi = vmlal_high_u16(*num_a_hi, vsrc_a, w_a);
    *num_b_lo = vmlal_u16(*num_b_lo, vget_low_u16(vsrc_b), vget_low_u16(w_b));
    *num_b_hi = vmlal_high_u16(*num_b_hi, vsrc_b, w_b);
}

static __attribute__((noinline)) void jbf_plane_tail(
    const uint16_t * restrict src_pad, const uint16_t * restrict guide_pad,
    uint16_t * restrict d, int y, int x_start, int width, int stride, int sat)
{
    for (int x = x_start; x < width; x++) {
        uint16_t gc = guide_pad[(size_t)(y + R) * (size_t)stride + (size_t)(x + R)];
        uint32_t num = 0;
        uint32_t den = 0;
        for (int dy = -R; dy <= R; dy++) {
            const uint16_t *sp = src_pad   + (size_t)(y + dy + R) * (size_t)stride + (size_t)(x + R);
            const uint16_t *gp = guide_pad + (size_t)(y + dy + R) * (size_t)stride + (size_t)(x + R);
            const uint8_t *sw  = spatial_w[dy + R];
            for (int dx = -R; dx <= R; dx++) {
                int diff = (int)gp[dx] - (int)gc;
                if (diff < 0) diff = -diff;
                if (diff > sat) diff = sat;
                uint32_t w = ((uint32_t)range_lut[diff] * (uint32_t)sw[dx + R] + 128u) >> 8;
                den += w;
                num += w * (uint32_t)sp[dx];
            }
        }
        d[x] = (uint16_t)(num / den);
    }
}

#define DEFINE_JBF_PLANE_CORE(SUFFIX, HI_TYPE, HI_LOAD, TAP_FN)                                  \
static __attribute__((noinline)) void jbf_plane_core_##SUFFIX(                                   \
    const uint16_t * restrict src_pad, const uint16_t * restrict guide_pad,                      \
    uint16_t * restrict dst, int height, int width, int stride, int sat,                         \
    uint16x8_t vsat, uint16_t w_center)                                                          \
{                                                                                                \
    static const int dy_off[4] = {-2, -1, 1, 2};                                                 \
    const uint8x16_t v64  = vdupq_n_u8(64);                                                      \
    const uint8x16x4_t lo = vld1q_u8_x4(range_lut);                                              \
    const HI_TYPE hi      = HI_LOAD(range_lut + 64);                                             \
                                                                                                 \
    for (int y = 0; y < height; y++) {                                                           \
        uint16_t * restrict d = dst + (size_t)y * (size_t)width;                                 \
        for (int x = 0; x + 16 <= width; x += 16) {                                              \
            const size_t row0_off = (size_t)(y + R) * (size_t)stride + (size_t)x;                \
            const uint16_t *s0p = src_pad + row0_off;                                            \
            const uint16_t *g0p = guide_pad + row0_off;                                          \
                                                                                                 \
            uint16x8_t s0 = vld1q_u16(s0p), s1 = vld1q_u16(s0p + 8);                             \
            uint16x8_t s2 = vcombine_u16(vld1_u16(s0p + 16), vdup_n_u16(0));                     \
            uint16x8_t g0 = vld1q_u16(g0p), g1 = vld1q_u16(g0p + 8);                             \
            uint16x8_t g2 = vcombine_u16(vld1_u16(g0p + 16), vdup_n_u16(0));                     \
                                                                                                 \
            uint16x8_t vcentre_a = vextq_u16(g0, g1, 2);                                         \
            uint16x8_t vcentre_b = vextq_u16(g1, g2, 2);                                         \
            uint16x8_t vsc_a = vextq_u16(s0, s1, 2);                                             \
            uint16x8_t vsc_b = vextq_u16(s1, s2, 2);                                             \
                                                                                                 \
            uint16x8_t vw_c  = vdupq_n_u16(w_center);                                            \
            uint16x8_t den_a = vw_c, den_b = vw_c;                                               \
            uint32x4_t num_a_lo = vmull_u16(vget_low_u16(vsc_a), vget_low_u16(vw_c));            \
            uint32x4_t num_a_hi = vmull_high_u16(vsc_a, vw_c);                                   \
            uint32x4_t num_b_lo = vmull_u16(vget_low_u16(vsc_b), vget_low_u16(vw_c));            \
            uint32x4_t num_b_hi = vmull_high_u16(vsc_b, vw_c);                                   \
                                                                                                 \
            const uint8_t *sw0 = spatial_w[R];                                                   \
            TAP_FN(s0, s1, g0, g1, vcentre_a, vcentre_b, vsat, v64, lo, hi, sw0[0],              \
                   &den_a, &den_b, &num_a_lo, &num_a_hi, &num_b_lo, &num_b_hi);                  \
            TAP_FN(vextq_u16(s0, s1, 1), vextq_u16(s1, s2, 1),                                   \
                   vextq_u16(g0, g1, 1), vextq_u16(g1, g2, 1),                                   \
                   vcentre_a, vcentre_b, vsat, v64, lo, hi, sw0[1],                              \
                   &den_a, &den_b, &num_a_lo, &num_a_hi, &num_b_lo, &num_b_hi);                  \
            TAP_FN(vextq_u16(s0, s1, 3), vextq_u16(s1, s2, 3),                                   \
                   vextq_u16(g0, g1, 3), vextq_u16(g1, g2, 3),                                   \
                   vcentre_a, vcentre_b, vsat, v64, lo, hi, sw0[3],                              \
                   &den_a, &den_b, &num_a_lo, &num_a_hi, &num_b_lo, &num_b_hi);                  \
            TAP_FN(vextq_u16(s0, s1, 4), vextq_u16(s1, s2, 4),                                   \
                   vextq_u16(g0, g1, 4), vextq_u16(g1, g2, 4),                                   \
                   vcentre_a, vcentre_b, vsat, v64, lo, hi, sw0[4],                              \
                   &den_a, &den_b, &num_a_lo, &num_a_hi, &num_b_lo, &num_b_hi);                  \
                                                                                                 \
            for (int i = 0; i < 4; i++) {                                                        \
                int dy = dy_off[i];                                                              \
                const size_t row_off = (size_t)(y + dy + R) * (size_t)stride + (size_t)x;        \
                const uint16_t *sp = src_pad + row_off;                                          \
                const uint16_t *gp = guide_pad + row_off;                                        \
                                                                                                 \
                s0 = vld1q_u16(sp); s1 = vld1q_u16(sp + 8);                                      \
                s2 = vcombine_u16(vld1_u16(sp + 16), vdup_n_u16(0));                             \
                g0 = vld1q_u16(gp); g1 = vld1q_u16(gp + 8);                                      \
                g2 = vcombine_u16(vld1_u16(gp + 16), vdup_n_u16(0));                             \
                                                                                                 \
                const uint8_t *sw = spatial_w[dy + R];                                           \
                TAP_FN(s0, s1, g0, g1, vcentre_a, vcentre_b, vsat, v64, lo, hi, sw[0],           \
                       &den_a, &den_b, &num_a_lo, &num_a_hi, &num_b_lo, &num_b_hi);              \
                TAP_FN(vextq_u16(s0, s1, 1), vextq_u16(s1, s2, 1),                               \
                       vextq_u16(g0, g1, 1), vextq_u16(g1, g2, 1),                               \
                       vcentre_a, vcentre_b, vsat, v64, lo, hi, sw[1],                           \
                       &den_a, &den_b, &num_a_lo, &num_a_hi, &num_b_lo, &num_b_hi);              \
                TAP_FN(vextq_u16(s0, s1, 2), vextq_u16(s1, s2, 2),                               \
                       vextq_u16(g0, g1, 2), vextq_u16(g1, g2, 2),                               \
                       vcentre_a, vcentre_b, vsat, v64, lo, hi, sw[2],                           \
                       &den_a, &den_b, &num_a_lo, &num_a_hi, &num_b_lo, &num_b_hi);              \
                TAP_FN(vextq_u16(s0, s1, 3), vextq_u16(s1, s2, 3),                               \
                       vextq_u16(g0, g1, 3), vextq_u16(g1, g2, 3),                               \
                       vcentre_a, vcentre_b, vsat, v64, lo, hi, sw[3],                           \
                       &den_a, &den_b, &num_a_lo, &num_a_hi, &num_b_lo, &num_b_hi);              \
                TAP_FN(vextq_u16(s0, s1, 4), vextq_u16(s1, s2, 4),                               \
                       vextq_u16(g0, g1, 4), vextq_u16(g1, g2, 4),                               \
                       vcentre_a, vcentre_b, vsat, v64, lo, hi, sw[4],                           \
                       &den_a, &den_b, &num_a_lo, &num_a_hi, &num_b_lo, &num_b_hi);              \
            }                                                                                    \
                                                                                                 \
            vst1q_u16(d + x,     divide_u16(num_a_lo, num_a_hi, den_a));                         \
            vst1q_u16(d + x + 8, divide_u16(num_b_lo, num_b_hi, den_b));                         \
        }                                                                                        \
    }                                                                                            \
    const int x_tail = width & ~15;                                                              \
    if (x_tail < width) {                                                                        \
        for (int y = 0; y < height; y++) {                                                       \
            jbf_plane_tail(src_pad, guide_pad, dst + (size_t)y * (size_t)width,                  \
                           y, x_tail, width, stride, sat);                                       \
        }                                                                                        \
    }                                                                                            \
}

DEFINE_JBF_PLANE_CORE(hi1, uint8x16x2_t, vld1q_u8_x2, jbf_accum_tap_hi1)
DEFINE_JBF_PLANE_CORE(hi2, uint8x16x4_t, vld1q_u8_x4, jbf_accum_tap_hi2)
#undef DEFINE_JBF_PLANE_CORE

int jbf_neon(const uint16_t * restrict src, const uint16_t * restrict guide,
             uint16_t * restrict dst, int sigma_s, int sigma_r, int sat, int height, int width)
{
    (void)sigma_s;
    (void)sigma_r;
    if (sat > LUT_N - 1) sat = LUT_N - 1;
    const uint16x8_t vsat = vdupq_n_u16((uint16_t)sat);
    const uint16_t w_center = (uint16_t)(((uint32_t)range_lut[0] * spatial_w[R][R] + 128u) >> 8);
    const int w16    = (width + 15) & ~15;
    const int stride = w16 + 2 * R;
    const size_t n   = (size_t)(height + 2 * R) * (size_t)stride;
    uint16_t *src_pad   = malloc(n * sizeof(uint16_t));
    uint16_t *guide_pad = malloc(n * sizeof(uint16_t));
    if (!src_pad || !guide_pad) { free(src_pad); free(guide_pad); return -1; }

    pad_image(src_pad, src, height, width, stride);
    pad_image(guide_pad, guide, height, width, stride);

    if (lut_hi_mode == 1) {
        jbf_plane_core_hi1(src_pad, guide_pad, dst, height, width, stride, sat, vsat, w_center);
    } else {
        jbf_plane_core_hi2(src_pad, guide_pad, dst, height, width, stride, sat, vsat, w_center);
    }

    free(src_pad);
    free(guide_pad);
    return 0;
}

static __attribute__((noinline)) void jbf_green_tail(
    const uint16_t * restrict src_pad, uint16_t * restrict d,
    int y, int x_start, int width, int stride, int p, int sat)
{
    for (int x = x_start; x < width; x++) {
        if ((x & 1) != p) {
            d[x] = 0;
            continue;
        }
        uint16_t gc = src_pad[(size_t)(y + R) * (size_t)stride + (size_t)(x + R)];
        uint32_t num = 0;
        uint32_t den = 0;
        for (int dy = -R; dy <= R; dy++) {
            const uint16_t *sp = src_pad + (size_t)(y + dy + R) * (size_t)stride + (size_t)(x + R);
            const uint8_t *sw  = spatial_w[dy + R];
            for (int dx = -R; dx <= R; dx++) {
                int diff = (int)sp[dx] - (int)gc;
                if (diff < 0) diff = -diff;
                if (diff > sat) diff = sat;
                uint32_t w = ((uint32_t)range_lut[diff] * (uint32_t)sw[dx + R] + 128u) >> 8;
                den += w;
                num += w * (uint32_t)sp[dx];
            }
        }
        d[x] = (uint16_t)(num / den);
    }
}

#define DEFINE_JBF_GREEN_CORE(SUFFIX, P_VAL, HI_TYPE, HI_LOAD, TAP_FN)                           \
static __attribute__((noinline)) void jbf_green_pass_##SUFFIX##_p##P_VAL(                        \
    const uint16_t * restrict src_pad, uint16_t * restrict dst,                                  \
    int height, int width, int stride, int sat,                                                  \
    uint16x8_t vsat, uint16_t w_center)                                                          \
{                                                                                                \
    const uint8x16_t v64  = vdupq_n_u8(64);                                                      \
    const uint8x16x4_t lo = vld1q_u8_x4(range_lut);                                              \
    const HI_TYPE hi      = HI_LOAD(range_lut + 64);                                             \
                                                                                                 \
    for (int y = (P_VAL); y < height; y += 2) {                                                  \
        uint16_t * restrict d = dst + (size_t)y * (size_t)width;                                 \
        for (int x = 0; x + 32 <= width; x += 32) {                                              \
            const uint16_t *row0 = src_pad + (size_t)(y + R) * (size_t)stride + (size_t)x;       \
            uint16x8x2_t q0 = vld2q_u16(row0);                                                   \
            uint16x8x2_t q1 = vld2q_u16(row0 + 16);                                              \
            uint16x4x2_t d2 = vld2_u16(row0 + 32);                                               \
                                                                                                 \
            uint16x8_t S0 = q0.val[(P_VAL)];                                                     \
            uint16x8_t S1 = q1.val[(P_VAL)];                                                     \
            uint16x8_t S2 = vcombine_u16(d2.val[(P_VAL)], d2.val[(P_VAL)]);                      \
            uint16x8_t vcentre_a = vextq_u16(S0, S1, 1);                                         \
            uint16x8_t vcentre_b = vextq_u16(S1, S2, 1);                                         \
                                                                                                 \
            uint16x8_t vw_c  = vdupq_n_u16(w_center);                                            \
            uint16x8_t den_a = vw_c, den_b = vw_c;                                               \
            uint32x4_t num_a_lo = vmull_u16(vget_low_u16(vcentre_a), vget_low_u16(vw_c));        \
            uint32x4_t num_a_hi = vmull_high_u16(vcentre_a, vw_c);                               \
            uint32x4_t num_b_lo = vmull_u16(vget_low_u16(vcentre_b), vget_low_u16(vw_c));        \
            uint32x4_t num_b_hi = vmull_high_u16(vcentre_b, vw_c);                               \
                                                                                                 \
            for (int dy = -R; dy <= R; dy++) {                                                   \
                const uint16_t *row = src_pad + (size_t)(y + dy + R) * (size_t)stride + (size_t)x;\
                q0 = vld2q_u16(row);                                                             \
                q1 = vld2q_u16(row + 16);                                                        \
                d2 = vld2_u16(row + 32);                                                         \
                                                                                                 \
                S0 = q0.val[(P_VAL)];                                                            \
                S1 = q1.val[(P_VAL)];                                                            \
                S2 = vcombine_u16(d2.val[(P_VAL)], d2.val[(P_VAL)]);                             \
                uint16x8_t A0 = q0.val[1 - (P_VAL)];                                             \
                uint16x8_t A1 = q1.val[1 - (P_VAL)];                                             \
                uint16x8_t A2 = vcombine_u16(d2.val[1 - (P_VAL)], d2.val[1 - (P_VAL)]);          \
                                                                                                 \
                const uint8_t *sw = spatial_w[dy + R];                                           \
                TAP_FN(S0, S1, S0, S1, vcentre_a, vcentre_b, vsat, v64, lo, hi, sw[0],           \
                       &den_a, &den_b, &num_a_lo, &num_a_hi, &num_b_lo, &num_b_hi);              \
                if (dy != 0) {                                                                   \
                    TAP_FN(vextq_u16(S0, S1, 1), vextq_u16(S1, S2, 1),                           \
                           vextq_u16(S0, S1, 1), vextq_u16(S1, S2, 1),                           \
                           vcentre_a, vcentre_b, vsat, v64, lo, hi, sw[2],                       \
                           &den_a, &den_b, &num_a_lo, &num_a_hi, &num_b_lo, &num_b_hi);          \
                }                                                                                \
                TAP_FN(vextq_u16(S0, S1, 2), vextq_u16(S1, S2, 2),                               \
                       vextq_u16(S0, S1, 2), vextq_u16(S1, S2, 2),                               \
                       vcentre_a, vcentre_b, vsat, v64, lo, hi, sw[4],                           \
                       &den_a, &den_b, &num_a_lo, &num_a_hi, &num_b_lo, &num_b_hi);              \
                uint16x8_t va = (P_VAL) ? vextq_u16(A0, A1, 1) : A0;                             \
                uint16x8_t vb = (P_VAL) ? vextq_u16(A1, A2, 1) : A1;                             \
                TAP_FN(va, vb, va, vb, vcentre_a, vcentre_b, vsat, v64, lo, hi, sw[1],           \
                       &den_a, &den_b, &num_a_lo, &num_a_hi, &num_b_lo, &num_b_hi);              \
                va = (P_VAL) ? vextq_u16(A0, A1, 2) : vextq_u16(A0, A1, 1);                      \
                vb = (P_VAL) ? vextq_u16(A1, A2, 2) : vextq_u16(A1, A2, 1);                      \
                TAP_FN(va, vb, va, vb, vcentre_a, vcentre_b, vsat, v64, lo, hi, sw[3],           \
                       &den_a, &den_b, &num_a_lo, &num_a_hi, &num_b_lo, &num_b_hi);              \
            }                                                                                    \
                                                                                                 \
            uint16x8_t vz = vdupq_n_u16(0);                                                      \
            uint16x8x2_t out0, out1;                                                             \
            out0.val[(P_VAL)]     = divide_u16(num_a_lo, num_a_hi, den_a);                       \
            out0.val[1 - (P_VAL)] = vz;                                                          \
            out1.val[(P_VAL)]     = divide_u16(num_b_lo, num_b_hi, den_b);                       \
            out1.val[1 - (P_VAL)] = vz;                                                          \
            vst2q_u16(d + x, out0);                                                              \
            vst2q_u16(d + x + 16, out1);                                                         \
        }                                                                                        \
    }                                                                                            \
    const int x_tail = width & ~31;                                                              \
    if (x_tail < width) {                                                                        \
        for (int y = (P_VAL); y < height; y += 2) {                                              \
            jbf_green_tail(src_pad, dst + (size_t)y * (size_t)width,                             \
                           y, x_tail, width, stride, (P_VAL), sat);                              \
        }                                                                                        \
    }                                                                                            \
}

DEFINE_JBF_GREEN_CORE(hi1, 0, uint8x16x2_t, vld1q_u8_x2, jbf_accum_tap_hi1)
DEFINE_JBF_GREEN_CORE(hi1, 1, uint8x16x2_t, vld1q_u8_x2, jbf_accum_tap_hi1)
DEFINE_JBF_GREEN_CORE(hi2, 0, uint8x16x4_t, vld1q_u8_x4, jbf_accum_tap_hi2)
DEFINE_JBF_GREEN_CORE(hi2, 1, uint8x16x4_t, vld1q_u8_x4, jbf_accum_tap_hi2)
#undef DEFINE_JBF_GREEN_CORE

static int jbf_neon_green(const uint16_t * restrict src, uint16_t * restrict dst,
                          int sigma_s, int sigma_r, int sat, int height, int width)
{
    (void)sigma_s;
    (void)sigma_r;
    if (sat > LUT_N - 1) sat = LUT_N - 1;
    const uint16x8_t vsat = vdupq_n_u16((uint16_t)sat);
    const uint16_t w_center = (uint16_t)(((uint32_t)range_lut[0] * spatial_w[R][R] + 128u) >> 8);
    const int w32    = (width + 31) & ~31;
    const int stride = w32 + 2 * R;
    const size_t n   = (size_t)(height + 2 * R) * (size_t)stride;
    uint16_t *src_pad = malloc((n + 32u) * sizeof(uint16_t));
    if (!src_pad) return -1;

    pad_image(src_pad, src, height, width, stride);
    memset(src_pad + n, 0, 32u * sizeof(uint16_t));

    if (lut_hi_mode == 1) {
        jbf_green_pass_hi1_p0(src_pad, dst, height, width, stride, sat, vsat, w_center);
        jbf_green_pass_hi1_p1(src_pad, dst, height, width, stride, sat, vsat, w_center);
    } else {
        jbf_green_pass_hi2_p0(src_pad, dst, height, width, stride, sat, vsat, w_center);
        jbf_green_pass_hi2_p1(src_pad, dst, height, width, stride, sat, vsat, w_center);
    }

    free(src_pad);
    return 0;
}

/*
 * Single-core Bayer fast path. Each raw row has one colour (R or B)
 * and one measured green per pair of samples. The colour window spans
 * nine raw rows, the green window five. Retain only the live rows.
 */
enum { MAX_PAIRS = 320, LEFT = 8, PITCH = MAX_PAIRS + 16, LIVE_ROWS = 9 };
typedef struct {
    uint16_t colour[PITCH], guide[PITCH];
    uint16_t green[2][PITCH];   /* split by column parity */
} BayerRow;

/* Single owner, like the file-scope LUT cache. Keep the workspace off
 * the small bare-metal stack. No per-frame allocation on this path. */
static BayerRow rows[LIVE_ROWS] __attribute__((aligned(64)));
static uint16_t colour_out[MAX_PAIRS] __attribute__((aligned(64)));
static uint16_t green_out[MAX_PAIRS] __attribute__((aligned(64)));

static void pad_colour(uint16_t *p, int n)
{
    p[-1] = p[1];
    p[-2] = p[2];
    p[n] = p[n - 2];
    p[n + 1] = p[n - 3];
}

static inline __attribute__((always_inline)) int prepare_row(
    const uint16_t *src, int y, int height, int width, uint16_t sat, int p)
{
    BayerRow *r = &rows[y % LIVE_ROWS];
    uint16_t *c = r->colour + LEFT, *g = r->guide + LEFT;
    uint16_t *even = r->green[0] + LEFT, *odd = r->green[1] + LEFT;
    uint16_t *real = p ? odd : even, *est = p ? even : odd;
    const uint16_t *line = src + (size_t)y * width;
    const uint16_t *nn = src + (size_t)mirror(y - 2, height) * width;
    const uint16_t *north = src + (size_t)mirror(y - 1, height) * width;
    const uint16_t *south = src + (size_t)mirror(y + 1, height) * width;
    const uint16_t *ss = src + (size_t)mirror(y + 2, height) * width;
    const int n = width / 2;
    const uint16x8_t limit = vdupq_n_u16(sat);

    uint16x8_t bits = vdupq_n_u16(0);
    for (int x = 0; x < n; x += 8) {
        uint16x8x2_t pair = vld2q_u16(line + 2*x);
        bits = vorrq_u16(bits, vorrq_u16(pair.val[0], pair.val[1]));
        vst1q_u16(c + x, pair.val[1-p]);
        vst1q_u16(real + x, pair.val[p]);
    }
    /* A later out-of-range row also invalidates earlier interpolation
     * results. Restart the entire frame with the general kernel. */
    if (vmaxvq_u16(bits) >= 4096) return 0;

    /* Full-resolution reflection preserves Bayer parity. The adjacent
     * samples must be read before clipping the measured green values. */
    real[-1] = real[1-p];
    real[n] = real[n-1-p];
    c[-1] = p ? c[1] : c[0];
    c[n] = p ? c[n-1] : c[n-2];

    for (int x = 0; x < n; x += 8) {
        uint16x8_t ns = vaddq_u16(vld2q_u16(north + 2*x).val[1-p],
                                   vld2q_u16(south + 2*x).val[1-p]);
        uint16x8_t far = vaddq_u16(vld2q_u16(nn + 2*x).val[1-p],
                                    vld2q_u16(ss + 2*x).val[1-p]);
        uint16x8_t ew = vaddq_u16(vld1q_u16(real + x - p),
                                   vld1q_u16(real + x + 1 - p));
        far = vaddq_u16(far, vaddq_u16(vld1q_u16(c + x - 1), vld1q_u16(c + x + 1)));
        /* 12 * 4095 fits unsigned 16-bit. Saturate negative results
         * before rounding, equivalent to clipping after the shift. */
        uint16x8_t pos = vaddq_u16(vshlq_n_u16(vld1q_u16(c + x), 2),
                                   vshlq_n_u16(vaddq_u16(ns, ew), 1));
        uint16x8_t v = vminq_u16(vrshrq_n_u16(vqsubq_u16(pos, far), K_G_SHIFT), limit);
        vst1q_u16(g + x, v);
        vst1q_u16(est + x, v);
    }
    for (int x = 0; x < n; x += 8)
        vst1q_u16(real + x, vminq_u16(vld1q_u16(real + x), limit));

    /* R/B mirror in the half-width planes. Green mirrors in the original
     * image, so the guide and the interpolated green need different halos. */
    pad_colour(c, n);
    pad_colour(g, n);
    even[-1] = even[1]; odd[-1] = odd[0];
    even[n] = even[n-1]; odd[n] = odd[n-2];
    return 1;
}

typedef struct {
    uint16x8_t den[2];
    uint32x4_t num[4];
} Sums;

typedef struct {
    uint8x16x4_t lo;
    uint8x16x2_t hi;
} TapTable;

static TapTable weights[9] __attribute__((aligned(64)));

static inline uint8_t border_weight(int distance2, int delta)
{
    const uint8_t *table = (const uint8_t *)&weights[distance2];
    return delta < 96 ? table[delta] : 0;
}

static void build_weights(void)
{
    /* Compute the old integer weight exactly once per distance and
     * difference. Equal squared distances share one table. */
    for (int y = 0; y <= R; y++) {
        for (int x = y; x <= R; x++) {
            int d = x*x + y*y;
            uint8_t *t = (uint8_t *)&weights[d];
            for (int i = 0; i < 96; i++)
                t[i] = (range_lut[i] * spatial_w[R+y][R+x] + 128) >> 8;
        }
    }
}

static inline __attribute__((always_inline)) uint8x16_t lookup(
    const uint16_t *guide, uint16x8_t ca, uint16x8_t cb, const TapTable *table)
{
    uint16x8_t da = vabdq_u16(vld1q_u16(guide), ca);
    uint16x8_t db = vabdq_u16(vld1q_u16(guide+8), cb);
    /* For the short table all differences >= 96 have zero weight.
     * Saturation to 255 prevents large differences wrapping into range. */
    uint8x16_t idx = vqmovn_high_u16(vqmovn_u16(da), db);
    uint8x16_t w = vqtbl4q_u8(table->lo, idx);
    w = vqtbx2q_u8(w, table->hi, vsubq_u8(idx, vdupq_n_u8(64)));
    return w;
}

static inline __attribute__((always_inline)) void accumulate(
    Sums *s, const uint16_t *value, uint8x16_t w)
{
    uint16x8_t wa = vmovl_u8(vget_low_u8(w)), wb = vmovl_high_u8(w);
    uint16x8_t a = vld1q_u16(value), b = vld1q_u16(value + 8);
    s->den[0] = vaddq_u16(s->den[0], wa);
    s->den[1] = vaddq_u16(s->den[1], wb);
    s->num[0] = vmlal_u16(s->num[0], vget_low_u16(a), vget_low_u16(wa));
    s->num[1] = vmlal_high_u16(s->num[1], a, wa);
    s->num[2] = vmlal_u16(s->num[2], vget_low_u16(b), vget_low_u16(wb));
    s->num[3] = vmlal_high_u16(s->num[3], b, wb);
}

/* A 12-bit input bounds the interpolated guide by ceil(12*4095/8)
 * and therefore every weighted mean by 6143. One refinement squares
 * the reciprocal estimate's relative error, giving <0.5 absolute
 * error here. Nearest integer is then floor or floor+1. The sign of
 * the exact integer remainder corrects the latter. */
static inline uint32x4_t normalize12(uint32x4_t num, uint32x4_t den)
{
    float32x4_t d = vcvtq_f32_u32(den);
    float32x4_t r = vrecpeq_f32(d);
    r = vmulq_f32(r, vrecpsq_f32(d, r));
    uint32x4_t q = vcvtnq_u32_f32(vmulq_f32(vcvtq_f32_u32(num), r));
    int32x4_t rem = vreinterpretq_s32_u32(vmlsq_u32(num, q, den));
    return vreinterpretq_u32_s32(vsraq_n_s32(vreinterpretq_s32_u32(q), rem, 31));
}

static inline uint16x8_t finish8(uint32x4_t a, uint32x4_t b, uint16x8_t d)
{
    return vmovn_high_u32(vmovn_u32(normalize12(a, vmovl_u16(vget_low_u16(d)))),
                          normalize12(b, vmovl_high_u16(d)));
}

typedef struct {
    const uint16_t *src[5], *guide[5], *other[5];
} Window;

/* The weight between two centres is symmetric. Save forward weights
 * shifted to their destination columns, so the next row can consume
 * them directly. Keep separate histories for red, blue and green. */
enum { WEIGHT_LEFT = 16 };
typedef uint8_t WeightRow[5][MAX_PAIRS + 32];
typedef struct {
    WeightRow near[2], far[3];
} History;
static History history[3] __attribute__((aligned(64)));

typedef struct {
    WeightRow *read1, *write1, *read2, *write2;
} Pending;

static inline const uint16_t *guide_at(const Window *w, int dy, int dx, int green)
{
    int i = R + dy;
    if (!green) return w->guide[i] + dx;
    if (dx % 2) return w->other[i] + (dx > 0);
    return w->guide[i] + dx/2;
}

/* In a green row only green sensor sites become output centres.
 * Its other neighbours are interpolated and never have reverse taps. */
static inline int reusable(int dy, int dx, int green)
{
    return !green || (dy + dx) % 2 == 0;
}

static inline int column_offset(int dx, int green, int parity)
{
    /* Floor division by two, including a negative odd coordinate. */
    return green ? (dx + parity + 2) / 2 - 1 : dx;
}

static __attribute__((noinline)) Pending history_for_row(const Window *w, History *h, int y, int n, int green)
{
    Pending q = { &h->near[(y+1)%2], &h->near[y%2],
                  &h->far[(y+1)%3], &h->far[y%3] };
    /* A reflected neighbour outside the frame was never a centre.
     * Seed only those missing entries, including the top two rows. */
    for (int dy = -2; dy < 0; dy++) {
        WeightRow *prev = dy == -1 ? q.read1 : q.read2;
        for (int dx = -2; dx <= 2; dx++) {
            if (!reusable(dy, dx, green)) continue;
            int off = column_offset(dx, green, y & 1);
            int start = 0, end = n;
            if (y >= -dy) {
                if (off < 0) end = -off;
                else if (off > 0) start = n - off;
                else continue;
            }
            const uint16_t *g = guide_at(w, dy, dx, green);
            uint8_t *saved = (*prev)[R-dx] + WEIGHT_LEFT;
            for (int x = start; x < end; x++) {
                int delta = abs((int)g[x] - w->guide[R][x]);
                saved[x] = border_weight(dy*dy + dx*dx, delta);
            }
        }
    }
    return q;
}

/* Constrain GCC's scheduling to one group at a time. Without this,
 * the unrolled window spills vector temporaries into the stack. */
static inline __attribute__((always_inline)) void finish_group(Sums *s)
{
    __asm__ volatile ("" : "+w"(s->den[0]), "+w"(s->den[1]), "+w"(s->num[0]),
                      "+w"(s->num[1]), "+w"(s->num[2]), "+w"(s->num[3]) : : "memory");
}

static inline __attribute__((always_inline)) void apply_tap(
    Sums *s, const Window *win, Pending q, int x, int dy, int dx, int green,
    uint16x8_t ca, uint16x8_t cb, uint8x16_t forward[2])
{
    const uint16_t *g = guide_at(win, dy, dx, green);
    const uint16_t *p = green ? g : win->src[R + dy] + dx;
    uint8x16_t weight;
    if (dy < 0 && reusable(dy, dx, green)) {
        const WeightRow *prev = dy == -1 ? q.read1 : q.read2;
        weight = vld1q_u8((*prev)[R - dx] + WEIGHT_LEFT + x);
    } else {
        weight = lookup(g + x, ca, cb, &weights[dy*dy + dx*dx]);
        if (dy > 0 && reusable(dy, dx, green)) forward[dx > 0] = weight;
    }
    accumulate(s, p + x, weight);
}

/* Delay the byte stores until all lookups in the group are complete.
 * Otherwise GCC reloads the weight table between consecutive taps. */
static inline __attribute__((always_inline)) void save_tap(
    Pending q, int x, int dy, int dx, int green, int parity, const uint8x16_t forward[2])
{
    if (!reusable(dy, dx, green)) return;
    WeightRow *next = dy == 1 ? q.write1 : q.write2;
    int off = column_offset(dx, green, parity);
    vst1q_u8((*next)[R + dx] + WEIGHT_LEFT + x + off, forward[dx > 0]);
}

/* Group taps by squared distance and keep each LUT live for a group.
 * Each 16-pixel block evaluates 12 new colour or 18 new green weights
 * per lane. Reverse weights supply the rest of the 24 neighbours. */
static inline __attribute__((always_inline)) void filter_row(
    const Window *input, uint16_t *dst, int n, int green, Pending q, int parity)
{
    const Window copy = *input;
    const Window *win = &copy;
    /* The first one or two backward neighbours lie in the mirrored
     * left border. Subsequent blocks inherit their weights via EXT. */
    const uint16_t *first = win->guide[R];
    int diff = abs(first[-1] - first[0]);
    uint8x16_t prev1 = vdupq_n_u8(border_weight(green ? 4 : 1, diff));
    uint8x16_t prev2 = vdupq_n_u8(border_weight(4, 0));
    if (!green) {
        int d = abs(first[-2] - first[0]);
        prev2 = vsetq_lane_u8(border_weight(4, d), prev2, 14);
    }
    for (int x = 0; x < n; x += 16) {
        const uint16_t *c = win->guide[R] + x;
        const uint16_t *v = green ? c : win->src[R] + x;
        uint16x8_t ca = vld1q_u16(c), cb = vld1q_u16(c + 8);
        uint16x8_t a = vld1q_u16(v), b = vld1q_u16(v+8);
        uint16x8_t wc = vdupq_n_u16(254); /* round(255 * 255 / 256) */
        Sums s = {{wc, wc},
                  {vmull_u16(vget_low_u16(a), vget_low_u16(wc)), vmull_high_u16(a, wc),
                   vmull_u16(vget_low_u16(b), vget_low_u16(wc)), vmull_high_u16(b, wc)}};

#define TAP(dy, dx) apply_tap(&s, win, q, x, dy, dx, green, ca, cb, forward)
#define SAVE(dy, dx) save_tap(q, x, dy, dx, green, parity, forward)
#define AXIS(k) do { \
    if (green && (k) == 1) { TAP(0,-k); TAP(0,k); } \
    else { \
        int step = green ? 1 : (k); \
        uint8x16_t w = lookup(c + step, ca, cb, &weights[(k)*(k)]); \
        uint8x16_t back = step == 1 ? vextq_u8(prev1, w, 15) : vextq_u8(prev2, w, 14); \
        if (step == 1) prev1 = w; else prev2 = w; \
        accumulate(&s, v + step, w); \
        accumulate(&s, v - step, back); \
    } \
    TAP(-k,0); TAP(k,0); SAVE(k,0); finish_group(&s); \
} while (0)
#define FOUR(i,j) do { \
    TAP(-i,-j); TAP(-i,j); TAP(i,-j); TAP(i,j); \
    SAVE(i,-j); SAVE(i,j); finish_group(&s); \
} while (0)
        uint8x16_t forward[2];
        AXIS(1);
        FOUR(1,1);
        AXIS(2);
        FOUR(1,2);
        FOUR(2,1);
        FOUR(2,2);
#undef SAVE
#undef FOUR
#undef AXIS
#undef TAP
        vst1q_u16(dst+x, finish8(s.num[0], s.num[1], s.den[0]));
        vst1q_u16(dst+x+8, finish8(s.num[2], s.num[3], s.den[1]));
    }
}

static __attribute__((noinline)) void filter_colour(const Window *w, int n, int y)
{
    Pending q = history_for_row(w, &history[y & 1], y/2, n, 0);
    filter_row(w, colour_out, n, 0, q, 0);
}

static __attribute__((noinline)) void filter_green(const Window *w, int n, int y)
{
    Pending q = history_for_row(w, &history[2], y, n, 1);
    filter_row(w, green_out, n, 1, q, y & 1);
}

static int filter_stream(const uint16_t *src, uint16_t *dst, int height, int width, uint16_t sat)
{
    int next = 0, n = width/2;
    Window colour = {0}, green = {0};
    for (int y = 0; y < height; y++) {
        while (next < height && next <= y + 2*R) {
            int ok = (next & 1) ? prepare_row(src, next, height, width, sat, 1)
                                : prepare_row(src, next, height, width, sat, 0);
            if (!ok) return 0;
            next++;
        }
        int p = y & 1;
        for (int i = 0; i < 5; i++) {
            int cy = 2 * mirror(y/2 + i - R, height/2) + p;
            int gy = mirror(y + i - R, height);
            const BayerRow *cr = &rows[cy % LIVE_ROWS], *gr = &rows[gy % LIVE_ROWS];
            colour.src[i] = cr->colour + LEFT;
            colour.guide[i] = cr->guide + LEFT;
            green.guide[i] = gr->green[p] + LEFT;
            green.other[i] = gr->green[1-p] + LEFT + p - 1;
        }
        filter_colour(&colour, n, y);
        filter_green(&green, n, y);
        for (int x = 0; x < n; x += 8) {
            uint16x8_t g = vld1q_u16(green_out + x), c = vld1q_u16(colour_out + x);
            uint16x8x2_t pair = {{p ? c : g, p ? g : c}};
            vst2q_u16(dst + (size_t)y * width + 2*x, pair);
        }
    }
    return 1;
}

int bilateral_filter(const uint16_t * restrict src, uint16_t * restrict dst,
                     uint16_t sigma_s, uint16_t sigma_r, int height, int width, uint16_t sat)
{
    if (!src || !dst || height <= 0 || width <= 0 || (height & 1) || (width & 1)
        || !sigma_s || !sigma_r) return -1;

    bnr_lut(sigma_r, sigma_s);
    /* Both guides are clipped to sat, so differences cannot exceed sat.
     * The short LUT also gives zero for all differences >= 96. */
    if (width <= 2 * MAX_PAIRS && !(width % 32) && lut_hi_mode == 1 &&
        filter_stream(src, dst, height, width, sat)) {
        return 0;
    }

    int ret = -1;
    const size_t n_full = (size_t)width * (size_t)height;
    const int half_w = width / 2;
    const int half_h = height / 2;
    const size_t n_half = (size_t)half_w * (size_t)half_h;

    uint16_t *gest = NULL, *dst_g = NULL;
    uint16_t *r = NULL, *b = NULL, *g_at_r = NULL, *g_at_b = NULL, *dst_r = NULL, *dst_b = NULL;

    gest   = malloc(n_full * sizeof(uint16_t));
    dst_g  = malloc(n_full * sizeof(uint16_t));
    r      = malloc(n_half * sizeof(uint16_t));
    b      = malloc(n_half * sizeof(uint16_t));
    g_at_r = malloc(n_half * sizeof(uint16_t));
    g_at_b = malloc(n_half * sizeof(uint16_t));
    dst_r  = malloc(n_half * sizeof(uint16_t));
    dst_b  = malloc(n_half * sizeof(uint16_t));
    if (!gest || !dst_g || !r || !b || !g_at_r || !g_at_b || !dst_r || !dst_b) goto done;

    if (convolve_kg(src, gest, height, width)) goto done;

    /* Fused green-restore, sat-clamp, and Bayer split into r, b, g_at_r, g_at_b */
    const uint16x8_t vsat = vdupq_n_u16(sat);
    for (int y = 0; y < height; y++) {
        const uint16_t * restrict s_row = src  + (size_t)y * (size_t)width;
        uint16_t * restrict g_row       = gest + (size_t)y * (size_t)width;
        int x = 0;

        if (y & 1) {
            uint16_t * restrict r_row  = r      + (size_t)(y >> 1) * (size_t)half_w;
            uint16_t * restrict gr_row = g_at_r + (size_t)(y >> 1) * (size_t)half_w;
            for (; x + 16 <= width; x += 16) {
                uint16x8x2_t sv = vld2q_u16(s_row + x);
                uint16x8x2_t gv = vld2q_u16(g_row + x);
                uint16x8_t g_even = vminq_u16(gv.val[0], vsat);
                uint16x8_t g_odd  = vminq_u16(sv.val[1], vsat);
                vst2q_u16(g_row + x, (uint16x8x2_t){{g_even, g_odd}});
                vst1q_u16(r_row  + (x >> 1), sv.val[0]);
                vst1q_u16(gr_row + (x >> 1), g_even);
            }
            for (; x < width; x++) {
                uint16_t gv = (x & 1) ? s_row[x] : g_row[x];
                if (gv > sat) gv = sat;
                g_row[x] = gv;
                if ((x & 1) == 0) {
                    r_row[x >> 1]  = s_row[x];
                    gr_row[x >> 1] = gv;
                }
            }
        } else {
            uint16_t * restrict b_row  = b      + (size_t)(y >> 1) * (size_t)half_w;
            uint16_t * restrict gb_row = g_at_b + (size_t)(y >> 1) * (size_t)half_w;
            for (; x + 16 <= width; x += 16) {
                uint16x8x2_t sv = vld2q_u16(s_row + x);
                uint16x8x2_t gv = vld2q_u16(g_row + x);
                uint16x8_t g_even = vminq_u16(sv.val[0], vsat);
                uint16x8_t g_odd  = vminq_u16(gv.val[1], vsat);
                vst2q_u16(g_row + x, (uint16x8x2_t){{g_even, g_odd}});
                vst1q_u16(b_row  + (x >> 1), sv.val[1]);
                vst1q_u16(gb_row + (x >> 1), g_odd);
            }
            for (; x < width; x++) {
                uint16_t gv = (x & 1) ? g_row[x] : s_row[x];
                if (gv > sat) gv = sat;
                g_row[x] = gv;
                if (x & 1) {
                    b_row[x >> 1]  = s_row[x];
                    gb_row[x >> 1] = gv;
                }
            }
        }
    }

    if (jbf_neon(r, g_at_r, dst_r, sigma_s, sigma_r, sat, half_h, half_w)) goto done;
    if (jbf_neon(b, g_at_b, dst_b, sigma_s, sigma_r, sat, half_h, half_w)) goto done;
    if (jbf_neon_green(gest, dst_g, sigma_s, sigma_r, sat, height, width))  goto done;

    /* Vectorized destination Bayer merge from dst_r, dst_g, dst_b */
    for (int y = 0; y < height; y++) {
        const uint16_t * restrict dg_row = dst_g + (size_t)y * (size_t)width;
        uint16_t * restrict d_row        = dst   + (size_t)y * (size_t)width;
        int x = 0;

        if (y & 1) {
            const uint16_t * restrict dr_row = dst_r + (size_t)(y >> 1) * (size_t)half_w;
            for (; x + 16 <= width; x += 16) {
                uint16x8_t   rv = vld1q_u16(dr_row + (x >> 1));
                uint16x8x2_t gv = vld2q_u16(dg_row + x);
                vst2q_u16(d_row + x, (uint16x8x2_t){{rv, gv.val[1]}});
            }
            for (; x < width; x++) {
                d_row[x] = (x & 1) ? dg_row[x] : dr_row[x >> 1];
            }
        } else {
            const uint16_t * restrict db_row = dst_b + (size_t)(y >> 1) * (size_t)half_w;
            for (; x + 16 <= width; x += 16) {
                uint16x8x2_t gv = vld2q_u16(dg_row + x);
                uint16x8_t   bv = vld1q_u16(db_row + (x >> 1));
                vst2q_u16(d_row + x, (uint16x8x2_t){{gv.val[0], bv}});
            }
            for (; x < width; x++) {
                d_row[x] = (x & 1) ? db_row[x >> 1] : dg_row[x];
            }
        }
    }

    ret = 0;
done:
    free(gest); free(dst_g);
    free(r); free(b); free(g_at_r); free(g_at_b); free(dst_r); free(dst_b);
    return ret;
}
