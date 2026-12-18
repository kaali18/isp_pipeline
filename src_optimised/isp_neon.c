#ifdef __aarch64__
#pragma GCC target ("cpu=cortex-a53")
#endif
/* Green9 ISP pipeline on one Cortex-A53 with NEON. See isp_neon.h.
 *
 * The frame is processed row by row through small line buffers:
 *   AWB statistics -> black level and unpack -> green guide ->
 *   red/blue bilateral filter (13 taps) with white balance ->
 *   green bilateral filter (9 taps) -> demosaic -> RGB planes.
 *
 * Bilateral weights depend only on |a - b| and distance, so each weight is
 * shared by two pixels: east/south weights are computed, west weights come
 * from the previous vector (EXT) and north weights from byte rows stored
 * by the row above. Division is exact, with reciprocal tables held in
 * registers. Demosaic forms x-1 neighbours from the previous vector.
 * Documentation: docs/SIMD_ISP_Pipeline.md.
 */
#include <arm_neon.h>
#include <string.h>
#include "isp_neon.h"

#define SAT 959              /* maximum output value */
#define GAIN_FRAC 12         /* white-balance gains in Q12 */
#define AWB_STEP 4           /* AWB statistics from one row pair in four */

enum { W = ISP_WIDTH, H = ISP_HEIGHT, N = W/2, CH = H/2, PAD = 8, PITCH = N + PAD*2, BLACK = 64 };
typedef uint16_t plane[PITCH];
typedef uint8_t wrow[PITCH];
typedef struct { plane c, g; } Row;
typedef uint16x8_t V;
typedef uint8x8_t U8;
#define INLINE static inline __attribute__((always_inline))
#define ALIGNED __attribute__((aligned(64)))

/* ------------------------------------------------------------------ */
/* Buffers                                                             */

/* The colour filter needs y +/- 4, its green guide another +/- 2.
 * A second five-line ring feeds the demosaicer after white balance. */
static Row input[13] ALIGNED;
static plane guide[9] ALIGNED;
static Row balanced[5] ALIGNED;

/* Stored south-side weights, reused as north-side weights by later rows.
 * Colour rows are indexed per Bayer parity in the half-height grid. */
static wrow col_s1[2][2] ALIGNED, col_se[2][2] ALIGNED, col_sw[2][2] ALIGNED;
static wrow col_s2[2][3] ALIGNED;
static wrow grn_se[2] ALIGNED, grn_sw[2] ALIGNED, grn_s2[3] ALIGNED;

INLINE int reflect(int y, int n)
{
    if (y < 0) return -y;
    if (y >= n) return 2*n - 2 - y;
    return y;
}

INLINE V correct(V v)
{
    return vminq_u16(vqsubq_u16(v, vdupq_n_u16(BLACK)), vdupq_n_u16(SAT));
}

/* ------------------------------------------------------------------ */
/* AWB: grey-world gains with percentile clipping, from the raw frame  */

#define G_BINS (2 * SAT + 1)
static uint32_t awb_cnt[G_BINS], awb_r[G_BINS], awb_b[G_BINS];

static double awb_pct(double q, uint32_t n)
{
    double pos = q / 100.0 * (double)(n - 1);
    uint32_t k0 = (uint32_t)pos, k1 = (k0 + 1 < n) ? k0 + 1 : k0;
    int v0 = -1, v1 = -1;
    uint32_t seen = 0;
    for (int s = 0; s < G_BINS; s++) {
        seen += awb_cnt[s];
        if (v0 < 0 && seen > k0) v0 = s;
        if (seen > k1) { v1 = s; break; }
    }
    if (v1 < 0) v1 = v0;
    return v0 + (v1 - v0) * (pos - k0);
}

static uint16_t awb_ratio(uint64_t num, uint64_t den)
{
    if (!den) return 1u << GAIN_FRAC;
    uint64_t q = (num + den / 2) / den;
    return q > 65535 ? 65535 : (uint16_t)q;
}

/* Two interleaved histogram copies, so a run of equal bins does not wait
 * on its own previous store. Bin G_BINS collects rejected pairs. */
typedef struct { uint32_t cnt, r, b; } Bin;
static Bin awb_bins[2][G_BINS + 1];

/* step 1: every row pair. step 4: one pair per band of four, rotating.
 * NEON applies the black level and the reject tests to 8 pairs at a time;
 * only the histogram updates are scalar. */
static int awb_raw(const uint16_t *raw, int step, uint16_t *rq, uint16_t *bq)
{
    memset(awb_bins, 0, sizeof awb_bins);
    /* correct() clamps to SAT, so no corrected value can exceed SAT. */
    uint32_t under = 0, over = 0, n = 0;
    int pairs = H / (2*step);
    const V zero = vdupq_n_u16(0), sat = vdupq_n_u16(SAT), reject = vdupq_n_u16(G_BINS);
    uint16_t bin[8] ALIGNED, red[8] ALIGNED, blue[8] ALIGNED;

    for (int i = 0; i < pairs; ++i) {
        int y = 2 * (i * step + i % step);
        const uint16_t *r0 = raw + y*W, *r1 = r0 + W;
        V zeros = zero, kept = zero;       /* per-lane counts, <= 4*40 and 40 */
        for (int x = 0; x < W; x += 16) {
            uint16x8x2_t top = vld2q_u16(r0 + x), bottom = vld2q_u16(r1 + x);
            V gb = correct(top.val[0]), b = correct(top.val[1]);
            V r = correct(bottom.val[0]), gr = correct(bottom.val[1]);
            zeros = vsubq_u16(zeros, vceqq_u16(gb, zero));
            zeros = vsubq_u16(zeros, vceqq_u16(b, zero));
            zeros = vsubq_u16(zeros, vceqq_u16(r, zero));
            zeros = vsubq_u16(zeros, vceqq_u16(gr, zero));
            V s = vaddq_u16(gb, gr);       /* <= 2*SAT */
            V ok = vandq_u16(vandq_u16(vcltq_u16(r, sat), vcltq_u16(b, sat)),
                             vtstq_u16(s, s));
            kept = vsubq_u16(kept, ok);
            vst1q_u16(bin, vbslq_u16(ok, s, reject));
            vst1q_u16(red, r);
            vst1q_u16(blue, b);
            for (int k = 0; k < 8; k += 2) {
                Bin *h0 = &awb_bins[0][bin[k]], *h1 = &awb_bins[1][bin[k+1]];
                h0->cnt++; h0->r += red[k];   h0->b += blue[k];
                h1->cnt++; h1->r += red[k+1]; h1->b += blue[k+1];
            }
        }
        under += vaddlvq_u16(zeros);
        n += vaddlvq_u16(kept);
    }
    for (int k = 0; k < G_BINS; ++k) {
        awb_cnt[k] = awb_bins[0][k].cnt + awb_bins[1][k].cnt;
        awb_r[k] = awb_bins[0][k].r + awb_bins[1][k].r;
        awb_b[k] = awb_bins[0][k].b + awb_bins[1][k].b;
    }
    if (!n) return -1;
    double total = (double)(2 * pairs * W);
    double lo = awb_pct((under / total) * 100.0, n);
    double hi = awb_pct(100.0 - (over / total) * 100.0, n);
    uint64_t sr = 0, sg2 = 0, sb = 0;
    for (int s = 0; s < G_BINS; s++) {
        if (s < lo || s > hi) continue;
        sr += awb_r[s];
        sg2 += (uint64_t)s * awb_cnt[s];
        sb += awb_b[s];
    }
    *rq = awb_ratio(sg2 << (GAIN_FRAC-1), sr);
    *bq = awb_ratio(sg2 << (GAIN_FRAC-1), sb);
    return 0;
}

/* If all sampled pairs are rejected, retry with every pair. */
static int fast_gains(const uint16_t *raw, uint16_t *rq, uint16_t *bq)
{
    if (awb_raw(raw, AWB_STEP, rq, bq) == 0) return 0;
    return awb_raw(raw, 1, rq, bq);
}

/* ------------------------------------------------------------------ */
/* Unpack and green guide                                             */

/* In full-width coordinates mirror -1 to 1, and W to W-2. */
INLINE void pad_pair(Row *row, int p)
{
    uint16_t *c = row->c + PAD, *g = row->g + PAD;
    c[-1] = c[p]; c[N] = c[N - 2 + p];
    g[-1] = g[1-p]; g[N] = g[N - 1 - p];
}

static void fast_unpack(const uint16_t *raw, int y)
{
    Row *row = &input[y % 13];
    int p = y & 1;
    uint16_t *even = (p ? row->c : row->g) + PAD;
    uint16_t *odd  = (p ? row->g : row->c) + PAD;
    for (int x = 0; x < N; x += 8) {
        uint16x8x2_t pair = vld2q_u16(raw + y*W + 2*x);
        vst1q_u16(even + x, correct(pair.val[0]));
        vst1q_u16(odd  + x, correct(pair.val[1]));
    }
    pad_pair(row, p);
}

/* 5x5 green estimate (Malvar-He-Cutler) at the colour sites. */
static void fast_guide(int y)
{
    int p = y & 1;
    Row *row = &input[y % 13];
    uint16_t *c = row->c + PAD, *g = row->g + PAD;
    uint16_t *e = guide[y % 9] + PAD;
    const uint16_t *a = input[reflect(y-2,H) % 13].c + PAD;
    const uint16_t *b = input[reflect(y-1,H) % 13].g + PAD;
    const uint16_t *d = input[reflect(y+1,H) % 13].g + PAD;
    const uint16_t *f = input[reflect(y+2,H) % 13].c + PAD;
    for (int x = 0; x < N; x += 8) {
        V ns = vaddq_u16(vld1q_u16(b+x), vld1q_u16(d+x));
        V ew = vaddq_u16(vld1q_u16(g+x-p), vld1q_u16(g+x+1-p));
        V far = vaddq_u16(vaddq_u16(vld1q_u16(a+x), vld1q_u16(f+x)),
                          vaddq_u16(vld1q_u16(c+x-1), vld1q_u16(c+x+1)));
        V pos = vaddq_u16(vshlq_n_u16(vld1q_u16(c+x), 2), vshlq_n_u16(vaddq_u16(ns,ew), 1));
        V estimate = vrshrq_n_u16(vqsubq_u16(pos, far), 3);
        vst1q_u16(e+x, vminq_u16(estimate, vdupq_n_u16(SAT)));
    }
    /* The colour filter mirrors in the half-width plane. */
    c[-1] = c[1]; c[-2] = c[2]; c[N] = c[N-2]; c[N+1] = c[N-3];
    e[-1] = e[1]; e[-2] = e[2]; e[N] = e[N-2]; e[N+1] = e[N-3];
}

/* ------------------------------------------------------------------ */
/* Bilateral weights and division                                      */

/* Round(6 * exp(-distance^2/8 - (4*index)^2/1250)) for squared
 * distances 1, 2 and 4. Beyond the table the rounded weight is zero.
 * Maximum denominator 6 + 4*(5 + 5 + 4) = 62. 62*959 fits in 16 bits. */
static const uint8_t near_w[16] = {5, 5, 5, 5, 4, 4, 3, 3, 2, 2, 1, 1, 1, 1, 0, 0};
static const uint8_t diag_w[16] = {5, 5, 4, 4, 4, 3, 3, 2, 2, 2, 1, 1, 1, 1, 0, 0};
static const uint8_t far_w[16] = {4, 4, 3, 3, 3, 3, 2, 2, 2, 1, 1, 1, 1, 0, 0, 0};

/* Weight of a pair: table[round(|a - b| / 4)], zero past index 15. */
INLINE U8 weight(V a, V b, uint8x16_t table)
{
    return vqtbl1_u8(table, vqrshrn_n_u16(vabdq_u16(a, b), 2));
}

/* Scalar form, used for the two stored entries just outside the row. */
static uint8_t weight1(uint16_t a, uint16_t b, const uint8_t *table)
{
    uint32_t k = ((uint32_t)(a > b ? a - b : b - a) + 2) >> 2;
    return k < 16 ? table[k] : 0;
}

/* Two weighted sums and two weight totals, to shorten dependency chains.
 * All partial sums stay below 65536 (num) and 256 (den). */
typedef struct { V num0, num1; U8 den0, den1; } Sum;

INLINE void tap0(Sum *s, U8 w, V value)
{
    s->num0 = vmlaq_u16(s->num0, value, vmovl_u8(w));
    s->den0 = vadd_u8(s->den0, w);
}

INLINE void tap1(Sum *s, U8 w, V value)
{
    s->num1 = vmlaq_u16(s->num1, value, vmovl_u8(w));
    s->den1 = vadd_u8(s->den1, w);
}

/* Floor(65536/d) as two byte tables indexed by d, with 6 <= d <= 62. */
static const uint8_t inverse_lo[64] ALIGNED = {
      0,   0,   0,   0,   0,   0, 170, 146,   0, 113, 153,  69,  85, 177,  73,  17,
      0,  15,  56, 121, 204,  48, 162,  33, 170,  61, 216, 123,  36, 211, 136,  66,
      0, 193, 135,  80,  28, 235, 188, 144, 102,  62,  24, 244, 209, 176, 144, 114,
     85,  57,  30,   5, 236, 212, 189, 167, 146, 125, 105,  86,  68,  50,  33,   0,
};
static const uint8_t inverse_hi[64] ALIGNED = {
      0,   0,   0,   0,   0,   0,  42,  36,  32,  28,  25,  23,  21,  19,  18,  17,
     16,  15,  14,  13,  12,  12,  11,  11,  10,  10,   9,   9,   9,   8,   8,   8,
      8,   7,   7,   7,   7,   6,   6,   6,   6,   6,   6,   5,   5,   5,   5,   5,
      5,   5,   5,   5,   4,   4,   4,   4,   4,   4,   4,   4,   4,   4,   4,   0,
};

INLINE V divide(V num, U8 den8, uint8x16x4_t lo_t, uint8x16x4_t hi_t)
{
    uint8x8_t lo = vqtbl4_u8(lo_t, den8);
    uint8x8_t hi = vqtbl4_u8(hi_t, den8);
    V inv = vreinterpretq_u16_u8(vzip1q_u8(vcombine_u8(lo, lo), vcombine_u8(hi, hi)));
    V den = vmovl_u8(den8);
    uint32x4_t a = vmull_u16(vget_low_u16(num), vget_low_u16(inv));
    uint32x4_t b = vmull_high_u16(num, inv);
    V q = vshrn_high_n_u32(vshrn_n_u32(a, 16), b, 16);
    /* The numerator is below 65536, so q is exact or one too small. */
    V rem = vmlsq_u16(num, q, den);
    return vsubq_u16(q, vcgeq_u16(rem, den));
}

INLINE V apply_gain(V c, uint16_t gain)
{
    uint32x4_t lo = vmull_n_u16(vget_low_u16(c), gain);
    uint32x4_t hi = vmull_high_n_u16(c, gain);
    V v = vrshrn_high_n_u32(vrshrn_n_u32(lo, GAIN_FRAC), hi, GAIN_FRAC);
    return vminq_u16(v, vdupq_n_u16(SAT));
}

/* Merge the two chains, divide, optionally apply a white-balance gain. */
INLINE void emit(int x, Sum s, uint16_t *dst, uint16_t gain, int use_gain,
                 uint8x16x4_t lo_t, uint8x16x4_t hi_t)
{
    V q = divide(vaddq_u16(s.num0, s.num1), vadd_u8(s.den0, s.den1), lo_t, hi_t);
    vst1q_u16(dst + x, use_gain ? apply_gain(q, gain) : q);
}

/* ------------------------------------------------------------------ */
/* Colour (red/blue) filter: 13-tap diamond on the half-res plane     */

/* North-side weights are recomputed only where reflection at the top of
 * the frame means no stored row matches (the first two rows per parity). */
INLINE void colour_row(const uint16_t *const *c, const uint16_t *const *e,
                       uint8_t *s1, uint8_t *se, uint8_t *sw, uint8_t *s2,
                       const uint8_t *n1, const uint8_t *nse, const uint8_t *nsw,
                       const uint8_t *n2, int fresh, uint16_t *dst, uint16_t gain)
{
    const uint8x16_t tn = vld1q_u8(near_w), td = vld1q_u8(diag_w), tf = vld1q_u8(far_w);
    const uint8x16x4_t lo_t = vld1q_u8_x4(inverse_lo), hi_t = vld1q_u8_x4(inverse_hi);
    /* Lane 7 of these is the east weight at x = -1 (and -2 for far). */
    V left = vld1q_u16(e[2] - 8);
    U8 prev1 = weight(left, vld1q_u16(e[2] - 7), tn);
    U8 prev2 = weight(left, vld1q_u16(e[2] - 6), tf);
    for (int x = 0; x < N; x += 8) {
        V centre = vld1q_u16(e[2]+x);
        U8 we1 = weight(centre, vld1q_u16(e[2]+x+1), tn);
        U8 we2 = weight(centre, vld1q_u16(e[2]+x+2), tf);
        U8 ww1 = vext_u8(prev1, we1, 7);
        U8 ww2 = vext_u8(prev2, we2, 6);
        prev1 = we1; prev2 = we2;
        U8 ws1 = weight(centre, vld1q_u16(e[3]+x), tn);
        U8 wse = weight(centre, vld1q_u16(e[3]+x+1), td);
        U8 wsw = weight(centre, vld1q_u16(e[3]+x-1), td);
        U8 ws2 = weight(centre, vld1q_u16(e[4]+x), tf);
        vst1_u8(s1+x, ws1); vst1_u8(se+x, wse);
        vst1_u8(sw+x, wsw); vst1_u8(s2+x, ws2);
        U8 wn1, wnw, wne, wn2;
        if (fresh) {
            wn1 = weight(centre, vld1q_u16(e[1]+x), tn);
            wnw = weight(centre, vld1q_u16(e[1]+x-1), td);
            wne = weight(centre, vld1q_u16(e[1]+x+1), td);
            wn2 = weight(centre, vld1q_u16(e[0]+x), tf);
        } else {
            wn1 = vld1_u8(n1+x);
            wnw = vld1_u8(nse+x-1);
            wne = vld1_u8(nsw+x+1);
            wn2 = vld1_u8(n2+x);
        }
        Sum s = {vmulq_n_u16(vld1q_u16(c[2]+x), 6), vdupq_n_u16(0), vdup_n_u8(6), vdup_n_u8(0)};
        tap0(&s, wn1, vld1q_u16(c[1]+x));
        tap0(&s, ws1, vld1q_u16(c[3]+x));
        tap0(&s, ww1, vld1q_u16(c[2]+x-1));
        tap0(&s, we1, vld1q_u16(c[2]+x+1));
        tap0(&s, wnw, vld1q_u16(c[1]+x-1));
        tap0(&s, wne, vld1q_u16(c[1]+x+1));
        tap0(&s, wsw, vld1q_u16(c[3]+x-1));
        tap0(&s, wse, vld1q_u16(c[3]+x+1));
        tap0(&s, wn2, vld1q_u16(c[0]+x));
        tap0(&s, ws2, vld1q_u16(c[4]+x));
        tap0(&s, ww2, vld1q_u16(c[2]+x-2));
        tap0(&s, we2, vld1q_u16(c[2]+x+2));
        emit(x, s, dst, gain, 1, lo_t, hi_t);
    }
    /* Entries just outside the row, read as NW at x=0 and NE at x=N-1. */
    se[-1] = weight1(e[2][-1], e[3][0], diag_w);
    sw[N] = weight1(e[2][N], e[3][N-1], diag_w);
}

static __attribute__((noinline)) void fast_colour(int y, uint16_t gain, uint16_t *dst)
{
    int p = y & 1, r = y >> 1;
    const uint16_t *c[5], *e[5];
    for (int i = 0; i < 5; ++i) {
        int row = 2 * reflect(r + i - 2, CH) + p;
        c[i] = input[row % 13].c + PAD;
        e[i] = guide[row % 9] + PAD;
    }
    uint8_t *s1 = col_s1[p][r & 1] + PAD, *se = col_se[p][r & 1] + PAD;
    uint8_t *sw = col_sw[p][r & 1] + PAD, *s2 = col_s2[p][r % 3] + PAD;
    if (r < 2) {
        colour_row(c, e, s1, se, sw, s2, 0, 0, 0, 0, 1, dst, gain);
    } else {
        colour_row(c, e, s1, se, sw, s2,
                   col_s1[p][(r-1) & 1] + PAD, col_se[p][(r-1) & 1] + PAD,
                   col_sw[p][(r-1) & 1] + PAD, col_s2[p][(r-2) % 3] + PAD, 0, dst, gain);
    }
}

/* ------------------------------------------------------------------ */
/* Green filter at measured green sites                                */

INLINE void green_row(int y, int fresh, uint16_t *dst)
{
    int p = y & 1;
    const uint16_t *g[5];
    for (int i = 0; i < 5; ++i)
        g[i] = input[reflect(y+i-2,H) % 13].g + PAD;
    uint8_t *se = grn_se[y & 1] + PAD, *sw = grn_sw[y & 1] + PAD, *s2 = grn_s2[y % 3] + PAD;
    /* Row y-1 has the other parity: its SE pair at x+p-1 and its SW pair
     * at x+p are this row's NW and NE pairs. */
    const uint8_t *nw_src = grn_se[(y+1) & 1] + PAD + p - 1;
    const uint8_t *ne_src = grn_sw[(y+1) & 1] + PAD + p;
    const uint8_t *n2_src = grn_s2[(y+1) % 3] + PAD;   /* row y-2 */
    const uint8x16_t td = vld1q_u8(diag_w), tf = vld1q_u8(far_w);
    const uint8x16x4_t lo_t = vld1q_u8_x4(inverse_lo), hi_t = vld1q_u8_x4(inverse_hi);
    V left = vld1q_u16(g[2] - 8);
    U8 prev = weight(left, vld1q_u16(g[2] - 7), tf);
    for (int x = 0; x < N; x += 8) {
        V centre = vld1q_u16(g[2]+x);
        V east = vld1q_u16(g[2]+x+1), west = vld1q_u16(g[2]+x-1);
        V sv = vld1q_u16(g[4]+x), sev = vld1q_u16(g[3]+x+p), swv = vld1q_u16(g[3]+x+p-1);
        V nv = vld1q_u16(g[0]+x), nev = vld1q_u16(g[1]+x+p), nwv = vld1q_u16(g[1]+x+p-1);
        U8 we = weight(centre, east, tf);
        U8 ww = vext_u8(prev, we, 7);
        prev = we;
        U8 ws2 = weight(centre, sv, tf);
        U8 wse = weight(centre, sev, td);
        U8 wsw = weight(centre, swv, td);
        vst1_u8(se+x, wse); vst1_u8(sw+x, wsw); vst1_u8(s2+x, ws2);
        U8 wn2, wne, wnw;
        if (fresh) {
            wn2 = weight(centre, nv, tf);
            wne = weight(centre, nev, td);
            wnw = weight(centre, nwv, td);
        } else {
            wn2 = vld1_u8(n2_src+x);
            wne = vld1_u8(ne_src+x);
            wnw = vld1_u8(nw_src+x);
        }
        Sum s = {vmulq_n_u16(centre, 6), vdupq_n_u16(0), vdup_n_u8(6), vdup_n_u8(0)};
        tap0(&s, wnw, nwv); tap1(&s, wne, nev);
        tap0(&s, wsw, swv); tap1(&s, wse, sev);
        tap0(&s, wn2, nv);  tap1(&s, ws2, sv);
        tap0(&s, ww, west); tap1(&s, we, east);
        emit(x, s, dst, 0, 0, lo_t, hi_t);
    }
    /* Entries just outside the row, read by the next row at its edges. */
    se[-1] = weight1(g[2][-1], g[3][p-1], diag_w);
    sw[N] = weight1(g[2][N], g[3][N+p-1], diag_w);
}

/* Rows 0 and 1 compute all weights (no stored row above matches because
 * of the edge reflection); later rows reuse the stored north weights. */
static __attribute__((noinline)) void fast_green9(int y, uint16_t *dst)
{
    if (y < 2) green_row(y, 1, dst); else green_row(y, 0, dst);
}

/* ------------------------------------------------------------------ */
/* Demosaic                                                            */

INLINE V finish(V pos, V neg)
{
    return vminq_u16(vrshrq_n_u16(vqsubq_u16(pos, neg), 4), vdupq_n_u16(SAT));
}

INLINE V at_green(V base, V near, V far, V cross, V diag)
{
    V pos = vaddq_u16(vaddq_u16(base, vshlq_n_u16(near,3)), cross);
    return finish(pos, vshlq_n_u16(vaddq_u16(far,diag),1));
}

INLINE void store_pair(uint16_t *d, V a, V b, int p)
{
    uint16x8x2_t pair = {{p ? b : a, p ? a : b}};
    vst2q_u16(d, pair);
}

/* The five balanced rows around y, and the previous aligned vector of
 * each row that needs an x-1 neighbour. */
typedef struct { const Row *m2, *m1, *row, *p1, *p2; } Window;
typedef struct { V rc, rg, ac, ag, bc, bg; } Carry;

/* Compute only the two missing channels at each sensor site.
 * p is a constant in each specialization, so unused neighbours vanish. */
INLINE void demosaic_vector(const Window *w, Carry *prev, int x, int p,
                            uint16_t *horizontal, uint16_t *g, uint16_t *vertical)
{
    const Row *m2 = w->m2, *m1 = w->m1, *row = w->row, *p1 = w->p1, *p2 = w->p2;
    int i = PAD + x;
    V rc = vld1q_u16(row->c+i), rg = vld1q_u16(row->g+i);
    V ac = vld1q_u16(m1->c+i),  ag = vld1q_u16(m1->g+i);
    V bc = vld1q_u16(p1->c+i),  bg = vld1q_u16(p1->g+i);
    V rcL = vextq_u16(prev->rc, rc, 7), rgL = vextq_u16(prev->rg, rg, 7);
    V acL = vextq_u16(prev->ac, ac, 7), agL = vextq_u16(prev->ag, ag, 7);
    V bcL = vextq_u16(prev->bc, bc, 7), bgL = vextq_u16(prev->bg, bg, 7);
    prev->rc = rc; prev->rg = rg; prev->ac = ac; prev->ag = ag; prev->bc = bc; prev->bg = bg;
    V rcR = vld1q_u16(row->c+i+1), rgR = vld1q_u16(row->g+i+1);
    V acR = vld1q_u16(m1->c+i+1),  agR = vld1q_u16(m1->g+i+1);
    V bcR = vld1q_u16(p1->c+i+1),  bgR = vld1q_u16(p1->g+i+1);
    /* Offset -p and 1-p, or p-1 and p, as left/centre/right. */
    V acA = p ? acL : ac, acB = p ? ac : acR;      /* m1->c at i-p, i+1-p */
    V bcA = p ? bcL : bc, bcB = p ? bc : bcR;
    V agA = p ? ag : agL, agB = p ? agR : ag;      /* m1->g at i+p-1, i+p */
    V bgA = p ? bg : bgL, bgB = p ? bgR : bg;
    V rgA = p ? rgL : rg, rgB = p ? rg : rgR;      /* row->g at i-p, i+1-p */
    V rcA = p ? rc : rcL, rcB = p ? rcR : rc;      /* row->c at i+p-1, i+p */

    V far = vaddq_u16(vaddq_u16(vld1q_u16(m2->c+i), vld1q_u16(p2->c+i)),
                      vaddq_u16(rcL, rcR));
    V near = vaddq_u16(vaddq_u16(ag, bg), vaddq_u16(rgA, rgB));
    V diag = vaddq_u16(vaddq_u16(acA, bcA), vaddq_u16(acB, bcB));
    V kg = finish(vaddq_u16(vshlq_n_u16(rc,3), vshlq_n_u16(near,2)), vshlq_n_u16(far,1));
    V kc = finish(vaddq_u16(vmulq_n_u16(rc,12), vshlq_n_u16(diag,2)), vmulq_n_u16(far,3));
    V base = vmulq_n_u16(rg,10);
    V dg = vaddq_u16(vaddq_u16(agA, bgA), vaddq_u16(agB, bgB));
    V h2g = vaddq_u16(rgL, rgR);
    V v2g = vaddq_u16(vld1q_u16(m2->g+i), vld1q_u16(p2->g+i));
    V kh = at_green(base, vaddq_u16(rcA, rcB), h2g, v2g, dg);
    V kv = at_green(base, vaddq_u16(ac, bc), v2g, h2g, dg);
    store_pair(horizontal + 2*x, kh, rc, p);
    store_pair(g + 2*x, rg, kg, p);
    store_pair(vertical + 2*x, kv, kc, p);
}

INLINE void demosaic_row(int y, int p, uint16_t *r, uint16_t *g, uint16_t *b)
{
    Window w = {&balanced[reflect(y-2,H) % 5], &balanced[reflect(y-1,H) % 5],
                &balanced[y % 5],
                &balanced[reflect(y+1,H) % 5], &balanced[reflect(y+2,H) % 5]};
    uint16_t *horizontal = p ? r : b, *vertical = p ? b : r;
    /* Lane 7 of each is the padded x = -1 sample. */
    Carry prev = {vld1q_u16(w.row->c), vld1q_u16(w.row->g), vld1q_u16(w.m1->c),
                  vld1q_u16(w.m1->g), vld1q_u16(w.p1->c), vld1q_u16(w.p1->g)};
    /* Two vectors per iteration so the carried vectors need no moves. */
    for (int x = 0; x < N; x += 16) {
        demosaic_vector(&w, &prev, x, p, horizontal, g, vertical);
        demosaic_vector(&w, &prev, x + 8, p, horizontal, g, vertical);
    }
}

static __attribute__((noinline)) void fast_demosaic(int y, uint16_t *r, uint16_t *g, uint16_t *b)
{
    if (y & 1) demosaic_row(y, 1, r, g, b);
    else demosaic_row(y, 0, r, g, b);
}

/* ------------------------------------------------------------------ */

int isp_neon(const uint16_t *src, isp_rgb_t *dst)
{
    uint16_t rq, bq;
    if (fast_gains(src, &rq, &bq)) return -1;

    /* Each stage runs only as far ahead as the next one needs: demosaic of
     * row y needs balanced rows up to y+2, the colour filter of row j needs
     * guide rows up to j+4, and the guide of row k needs input up to k+2. */
    int next_raw = 0, next_guide = 0, next_wb = 0;
    for (int y = 0; y < H; ++y) {
        while (next_wb < H && next_wb <= y+2) {
            int j = next_wb++;
            while (next_guide < H && next_guide <= j+4) {
                while (next_raw < H && next_raw <= next_guide+2)
                    fast_unpack(src, next_raw++);
                fast_guide(next_guide++);
            }
            Row *row = &balanced[j % 5];
            fast_colour(j, (j&1) ? rq : bq, row->c + PAD);
            fast_green9(j, row->g + PAD);
            pad_pair(row, j&1);
        }
        fast_demosaic(y, dst->r + y*W, dst->g + y*W, dst->b + y*W);
    }
    return 0;
}
