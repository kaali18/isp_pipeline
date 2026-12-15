/*
 * bnr_jbf.c - NEON joint bilateral filter, a port of the Python jbf_fast().
 *
 * Works on one uint16 plane (image + guide of the same size). Use it for:
 *   R plane  with guide = G at R sites   (half resolution)
 *   B plane  with guide = G at B sites   (half resolution)
 *   G plane  with guide = the same G     (pass the same pointer twice)
 *
 * Window 5x5, mirror border (numpy 'reflect'), 8-bit weight tables,
 * 32-bit accumulators, reciprocal + 2 Newton steps for the division.
 * Requires W > 2 and H > 2 (mirror needs more than R pixels).
 *
 * Build:  aarch64-linux-gnu-gcc -O2 -static bnr_jbf.c -o bnr_jbf -lm
 * Self-test: add -DBNR_TEST and run under qemu-aarch64 or on the board.
 */
#include <arm_neon.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define R        2     /* window radius, 5x5 */
#define LEFT_OFF 16    /* empty cells before pixel 0 in a padded row (keeps pixel 0 aligned) */
#define LUT_N    128   /* range table size, weight is 0 beyond ~90 for sigma_r = 25 */

/* ---------------------------------------------------------------- tables */

static uint8_t      range_lut[LUT_N];
static uint8_t      spatial_w[2 * R + 1][2 * R + 1];   /* [dy+R][dx+R] */
static uint8x16x4_t lut_lo, lut_hi;                    /* entries 0..63 and 64..127 */

void bnr_init(float sigma_s, float sigma_r)
{
    for (int d = 0; d < LUT_N; d++) {
        float t = d / sigma_r;
        range_lut[d] = (uint8_t)lrintf(255.0f * expf(-0.5f * t * t));
    }
    for (int dy = -R; dy <= R; dy++)
        for (int dx = -R; dx <= R; dx++)
            spatial_w[dy + R][dx + R] = (uint8_t)lrintf(
                255.0f * expf(-0.5f * (dy * dy + dx * dx) / (sigma_s * sigma_s)));

    lut_lo = vld1q_u8_x4(range_lut);
    lut_hi = vld1q_u8_x4(range_lut + 64);
}

/* --------------------------------------------------------------- padding */

static inline int mirror(int i, int n)          /* numpy 'reflect': -1 -> 1, n -> n-2 */
{
    if (i < 0)  i = -i;
    if (i >= n) i = 2 * (n - 1) - i;
    return i;
}

typedef struct {
    uint16_t *buf[5];     /* 5 padded rows */
    int       tag[5];     /* which source row each slot holds, -1 = none */
    int       stride;
} rowcache_t;

static int rc_init(rowcache_t *c, int W)
{
    int wr = (W + 7) & ~7;                       /* width rounded up to a vector */
    c->stride = LEFT_OFF + wr + 16;              /* slack so the last vector never overruns */
    for (int i = 0; i < 5; i++) {
        void *p = NULL;
        if (posix_memalign(&p, 16, (size_t)c->stride * sizeof(uint16_t))) return -1;
        memset(p, 0, (size_t)c->stride * sizeof(uint16_t));
        c->buf[i] = (uint16_t *)p;
        c->tag[i] = -1;
    }
    return 0;
}

static void rc_free(rowcache_t *c)
{
    for (int i = 0; i < 5; i++) free(c->buf[i]);
}

static void pad_row(uint16_t *dst, const uint16_t *src, int W)
{
    uint16_t *d = dst + LEFT_OFF;
    int x = 0;
    for (; x + 8 <= W; x += 8) vst1q_u16(d + x, vld1q_u16(src + x));
    for (; x < W; x++)         d[x] = src[x];
    for (int k = 1; k <= R; k++) {
        d[-k]        = src[mirror(-k, W)];
        d[W - 1 + k] = src[mirror(W - 1 + k, W)];
    }
}

/* rows[dy + R] -> padded row for source row mirror(y + dy), pointing at pixel 0 */
static void get_rows(rowcache_t *c, const uint16_t *plane, int W, int H, int y,
                     const uint16_t *rows[5])
{
    for (int dy = -R; dy <= R; dy++) {
        int r    = mirror(y + dy, H);
        int slot = r % 5;
        if (c->tag[slot] != r) {
            pad_row(c->buf[slot], plane + (size_t)r * W, W);
            c->tag[slot] = r;
        }
        rows[dy + R] = c->buf[slot] + LEFT_OFF;
    }
}

/* ------------------------------------------------------------- tap loop */

typedef struct {
    uint32x4_t num_lo, num_hi;     /* sum of weight * pixel, pixels 0..3 and 4..7 */
    uint32x4_t den_lo, den_hi;     /* sum of weight */
} acc_t;

static inline void add_tap(acc_t *a, uint16x8_t pix, uint16x8_t g_nb,
                           uint16x8_t g_c, uint8_t ws)
{
    uint16x8_t d16 = vabdq_u16(g_nb, g_c);                    /* |neighbour guide - my guide| */
    d16 = vminq_u16(d16, vdupq_n_u16(LUT_N - 1));             /* clamp to table size */
    uint8x8_t idx = vmovn_u16(d16);

    uint8x8_t w8 = vqtbl4_u8(lut_lo, idx);                    /* idx 0..63, else 0 */
    w8 = vqtbx4_u8(w8, lut_hi, vsub_u8(idx, vdup_n_u8(64)));  /* idx 64..127, else keep */

    uint16x8_t w16 = vmull_u8(w8, vdup_n_u8(ws));             /* range x spatial weight */

    a->num_lo = vmlal_u16(a->num_lo, vget_low_u16(w16), vget_low_u16(pix));
    a->num_hi = vmlal_high_u16(a->num_hi, w16, pix);
    a->den_lo = vaddw_u16(a->den_lo, vget_low_u16(w16));
    a->den_hi = vaddw_high_u16(a->den_hi, w16);
}

static inline uint32x4_t div_round(uint32x4_t num, uint32x4_t den)
{
    float32x4_t n = vcvtq_f32_u32(num);
    float32x4_t d = vcvtq_f32_u32(den);
    float32x4_t r = vrecpeq_f32(d);
    r = vmulq_f32(r, vrecpsq_f32(d, r));
    r = vmulq_f32(r, vrecpsq_f32(d, r));
    return vcvtnq_u32_f32(vmulq_f32(n, r));
}

static void filter_row(const uint16_t *rows[5], const uint16_t *grows[5],
                       uint16_t *out, int W)
{
    for (int x = 0; x < W; x += 8) {
        acc_t a = { vdupq_n_u32(0), vdupq_n_u32(0), vdupq_n_u32(0), vdupq_n_u32(0) };
        uint16x8_t g_c = vld1q_u16(grows[R] + x);

        for (int dy = -R; dy <= R; dy++) {
            for (int dx = -R; dx <= R; dx++) {
                uint16x8_t pix  = vld1q_u16(rows [R + dy] + x + dx);
                uint16x8_t g_nb = vld1q_u16(grows[R + dy] + x + dx);
                add_tap(&a, pix, g_nb, g_c, spatial_w[dy + R][dx + R]);
            }
        }

        uint32x4_t lo = div_round(a.num_lo, a.den_lo);
        uint32x4_t hi = div_round(a.num_hi, a.den_hi);
        uint16x8_t res = vcombine_u16(vqmovn_u32(lo), vqmovn_u32(hi));

        if (x + 8 <= W) {
            vst1q_u16(out + x, res);
        } else {                                   /* tail: do not write past the row */
            uint16_t t[8];
            vst1q_u16(t, res);
            memcpy(out + x, t, (size_t)(W - x) * sizeof(uint16_t));
        }
    }
}

/* ------------------------------------------------------------ public API */

/* img, guide, out: W x H planes, row stride = W. guide == img for self-guided (G). */
int bnr_jbf(const uint16_t *img, const uint16_t *guide, uint16_t *out, int W, int H)
{
    rowcache_t ci, cg;
    int same = (guide == img);

    if (W <= R || H <= R) return -1;
    if (rc_init(&ci, W)) return -1;
    if (!same && rc_init(&cg, W)) { rc_free(&ci); return -1; }

    for (int y = 0; y < H; y++) {
        const uint16_t *rows[5], *grows[5];
        get_rows(&ci, img, W, H, y, rows);
        if (same) memcpy(grows, rows, sizeof rows);
        else      get_rows(&cg, guide, W, H, y, grows);
        filter_row(rows, grows, out + (size_t)y * W, W);
    }

    rc_free(&ci);
    if (!same) rc_free(&cg);
    return 0;
}

/* ------------------------------------------------------------- self-test */
#ifdef BNR_TEST
#include <stdio.h>

/* same quantised tables, plain integer arithmetic */
static void ref_quant(const uint16_t *img, const uint16_t *guide, uint16_t *out, int W, int H)
{
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            uint64_t num = 0, den = 0;
            int gc = guide[y * W + x];
            for (int dy = -R; dy <= R; dy++)
                for (int dx = -R; dx <= R; dx++) {
                    int yy = mirror(y + dy, H), xx = mirror(x + dx, W);
                    int d = abs(guide[yy * W + xx] - gc);
                    if (d > LUT_N - 1) d = LUT_N - 1;
                    uint32_t w = (uint32_t)range_lut[d] * spatial_w[dy + R][dx + R];
                    num += (uint64_t)w * img[yy * W + xx];
                    den += w;
                }
            out[y * W + x] = (uint16_t)((num + den / 2) / den);
        }
}

/* float version, same as the Python code (exact gaussians, table up to sat) */
static void ref_float(const uint16_t *img, const uint16_t *guide, uint16_t *out,
                      int W, int H, float sigma_s, float sigma_r)
{
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            double num = 0, den = 0;
            int gc = guide[y * W + x];
            for (int dy = -R; dy <= R; dy++)
                for (int dx = -R; dx <= R; dx++) {
                    int yy = mirror(y + dy, H), xx = mirror(x + dx, W);
                    double d  = abs(guide[yy * W + xx] - gc);
                    double w  = exp(-0.5 * (dy * dy + dx * dx) / ((double)sigma_s * sigma_s))
                              * exp(-0.5 * (d / sigma_r) * (d / sigma_r));
                    num += w * img[yy * W + xx];
                    den += w;
                }
            out[y * W + x] = (uint16_t)lrint(num / den);
        }
}

static int run_case(const char *name, const uint16_t *img, const uint16_t *guide,
                    int W, int H, float ss, float sr)
{
    size_t n = (size_t)W * H;
    uint16_t *o_neon = malloc(n * 2), *o_q = malloc(n * 2), *o_f = malloc(n * 2);
    int rc = bnr_jbf(img, guide, o_neon, W, H);
    ref_quant(img, guide, o_q, W, H);
    ref_float(img, guide, o_f, W, H, ss, sr);

    int mq = 0, mf = 0, nq = 0, nf = 0;
    for (size_t i = 0; i < n; i++) {
        int dq = abs((int)o_neon[i] - (int)o_q[i]);
        int df = abs((int)o_neon[i] - (int)o_f[i]);
        if (dq) nq++;
        if (df) nf++;
        if (dq > mq) mq = dq;
        if (df > mf) mf = df;
    }
    printf("%-14s rc=%d  vs quantised ref: max diff %d (%d px differ)   vs float ref: max diff %d (%d px differ)\n",
           name, rc, mq, nq, mf, nf);
    free(o_neon); free(o_q); free(o_f);
    return rc != 0 || mq > 1 || mf > 2;
}

int main(void)
{
    const int W = 70, H = 37;                       /* W is not a multiple of 8 on purpose */
    const float ss = 1.5f, sr = 25.0f;
    size_t n = (size_t)W * H;
    uint16_t *img = malloc(n * 2), *guide = malloc(n * 2);

    srand(1);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            int base = 300 + 4 * y + 3 * x + (x > 35 ? 250 : 0);       /* gradient + a vertical edge */
            int v = base + rand() % 41 - 20;                             /* noisy image */
            int g = base + rand() % 7 - 3;                               /* cleaner guide */
            img[y * W + x]   = (uint16_t)(v < 0 ? 0 : v > 959 ? 959 : v);
            guide[y * W + x] = (uint16_t)(g < 0 ? 0 : g > 959 ? 959 : g);
        }

    bnr_init(ss, sr);
    int bad = 0;
    bad |= run_case("guided (R/B)",  img, guide, W, H, ss, sr);
    bad |= run_case("self (G)",      img, img,   W, H, ss, sr);
    bad |= run_case("tiny 11x5",     img, guide, 11, 5, ss, sr);
    printf(bad ? "FAIL\n" : "PASS\n");
    free(img); free(guide);
    return bad;
}
#endif
