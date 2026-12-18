# The NEON (SIMD) ISP pipeline on one Cortex-A53

This document explains how the optimized ISP kernel in `src/isp_fast.c` works. It covers every stage, every helper function and every NEON intrinsic it uses. It is written so that someone who knows C, but has not used SIMD before, can follow it from start to finish.

| | |
|---|---|
| Target | ZCU102, one Cortex-A53 core at 1.2 GHz, bare metal (standalone BSP) |
| Input | 640 × 480 raw Bayer frame, `uint16_t`, pattern `Gb B / R Gr`, black level 64 |
| Output | Three full-resolution planes R, G, B, `uint16_t`, values 0…959 |
| Modes | `ISP_GREEN13` and `ISP_GREEN9` (number of taps in the green noise filter) |
| Result | Bit-identical to the previous kernel (`src/isp_prev.c`) in both modes |

Measured on the board (median of 21 runs, BLC through RGB):

| Kernel | Green13 | Green9 |
|---|---:|---:|
| Full 5×5 reference | 20.85 ms | 20.85 ms |
| Previous kernel (`isp_prev.c`) | 10.18 ms | 9.65 ms |
| Option B, first version | 9.42 ms | 8.78 ms |
| Option B, fused division + NEON AWB (current file) | — | ≈ 8.3 ms (reported) |

PSNR against the reference is unchanged: 52.20 dB (Green13) and 51.85 dB (Green9).

---

## Contents

1. [NEON in five minutes](#1-neon-in-five-minutes)
2. [Data layout](#2-data-layout)
3. [The streaming scheduler (`isp_fast`)](#3-the-streaming-scheduler-isp_fast)
4. [Stage 1 – Automatic white balance statistics (`awb_raw`)](#4-stage-1--automatic-white-balance-statistics-awb_raw)
5. [Stage 2 – Unpack and black level (`fast_unpack`)](#5-stage-2--unpack-and-black-level-fast_unpack)
6. [Stage 3 – Green guide (`fast_guide`)](#6-stage-3--green-guide-fast_guide)
7. [The bilateral filter building blocks](#7-the-bilateral-filter-building-blocks)
8. [Stage 4 – Red/blue noise filter (`fast_colour`)](#8-stage-4--redblue-noise-filter-fast_colour)
9. [Stage 5 – Green noise filter (`fast_green9` / `fast_green13`)](#9-stage-5--green-noise-filter-fast_green9--fast_green13)
10. [Stage 6 – Demosaic (`fast_demosaic`)](#10-stage-6--demosaic-fast_demosaic)
11. [Side functions](#11-side-functions)
12. [Reference: every NEON intrinsic used](#12-reference-every-neon-intrinsic-used)
13. [Build switches](#13-build-switches)
14. [How correctness is checked](#14-how-correctness-is-checked)
15. [Source map](#15-source-map)

---

## 1. NEON in five minutes

### 1.1 Registers and lanes

The A53 has 32 NEON registers, `v0`…`v31`, each 128 bits wide. One register can be viewed as:

```
128-bit "Q" register viewed as 8 lanes of uint16 (uint16x8_t):
 ┌──────┬──────┬──────┬──────┬──────┬──────┬──────┬──────┐
 │ lane0│ lane1│ lane2│ lane3│ lane4│ lane5│ lane6│ lane7│
 └──────┴──────┴──────┴──────┴──────┴──────┴──────┴──────┘

64-bit "D" half viewed as 8 lanes of uint8 (uint8x8_t):
 ┌───┬───┬───┬───┬───┬───┬───┬───┐
 │ 0 │ 1 │ 2 │ 3 │ 4 │ 5 │ 6 │ 7 │
 └───┴───┴───┴───┴───┴───┴───┴───┘
```

One NEON instruction applies the same operation to every lane at once. Pixel values here are at most 959 (10 bits), so they live in **16-bit lanes: 8 pixels per instruction**. Filter weights are at most 5, and their sums at most 62, so those live in **8-bit lanes**.

| C type | Meaning | Register |
|---|---|---|
| `uint16x8_t` (alias `V` in the code) | 8 × uint16 | Q (128-bit) |
| `uint8x8_t` (alias `U8`) | 8 × uint8 | D (64-bit) |
| `uint8x16_t` | 16 × uint8 | Q |
| `uint16x4_t` | 4 × uint16 | D |
| `uint32x4_t` | 4 × uint32 | Q |
| `uint16x8x2_t` | two `uint16x8_t` (`.val[0]`, `.val[1]`) | 2 Q |
| `uint8x16x4_t` | four `uint8x16_t` (a 64-byte table) | 4 Q |

### 1.2 How to read an intrinsic's name

Intrinsics are C functions that map (almost) one-to-one onto A64 instructions. Their names follow a pattern:

```
v  q  r  sh  r  n  _n  _u16
│  │  │  │      │   │    └─ element type (u8, u16, u32)
│  │  │  │      │   └────── "_n": one operand is a scalar or an immediate
│  │  │  │      └────────── "n" after the op: Narrowing (result lanes half as wide)
│  │  │  └───────────────── operation (sh = shift, add, mul, abd, tbl, ...)
│  │  └──────────────────── "r": Rounding
│  └─────────────────────── "q" before the op: Saturating; "q" at the end of the op: 128-bit (Q) form
└────────────────────────── every NEON intrinsic starts with v
```

Common markers:

| Marker | Meaning | Example |
|---|---|---|
| `q` suffix on the op | 128-bit form | `vaddq_u16` adds 8 lanes; `vadd_u8` adds 8 byte lanes in 64 bits |
| `q` prefix on the op | saturating (clamps instead of wrapping) | `vqsubq_u16`: 3 − 5 gives 0, not 65534 |
| `r` | rounding: adds half before shifting | `vrshrq_n_u16(x, 3)` = (x + 4) >> 3 |
| `n` (narrow) | result lanes half as wide | `vshrn_n_u32`: 32-bit lanes in, 16-bit lanes out |
| `l` (long) | result lanes twice as wide | `vmull_u16`: 16 × 16 gives 32-bit products |
| `w` (wide) | one operand already wide | `vaddw_u8`: u16 + u8 |
| `_high` | operate on the upper half of a Q register | `vmull_high_u16` multiplies lanes 4…7 |
| `_n` | scalar or immediate operand | `vmulq_n_u16(v, 6)` multiplies every lane by 6 |

Section 12 lists every intrinsic in the file with a lane diagram where it helps.

### 1.3 Things about the A53 that drove the design

- It is an **in-order** core and dual-issues only some instruction pairs. An instruction that needs a result that is not ready yet stalls the core, so long chains of dependent instructions are slow.
- Its load path is 64 bits wide, so a 128-bit load costs about **two cycles**. Removing 128-bit loads was one of the biggest wins.
- 64-bit (D-form) operations are cheaper than 128-bit (Q-form) ones. This is why weights and their sums are kept in 8-bit lanes.
- L1 data cache is 32 KB, and the cache line is 64 bytes. All line buffers together are about 40 KB, but each row step touches only part of them, so the active rows stay in L1.

---

## 2. Data layout

### 2.1 The Bayer pattern and the two half-width planes

The sensor delivers one colour per pixel:

```
column:    0   1   2   3   4   5  ...
row 0:    Gb   B  Gb   B  Gb   B        (even row, parity p = 0)
row 1:     R  Gr   R  Gr   R  Gr        (odd row,  parity p = 1)
row 2:    Gb   B  Gb   B  ...
```

Every row contains 320 green samples and 320 samples of one other colour (B on even rows, R on odd rows). The kernel splits each row into **two half-width planes of 320 values**:

```
           even row (p=0)            odd row (p=1)
g plane:   Gb at raw cols 0,2,4…     Gr at raw cols 1,3,5…
c plane:   B  at raw cols 1,3,5…     R  at raw cols 0,2,4…
```

So `g[x]` is at raw column `2x + p` and `c[x]` is at raw column `2x + 1 − p`. Filters then work on 8 consecutive same-colour samples with one instruction, and no shuffling is needed inside the filter loops.

### 2.2 Padding

Each plane is stored with 8 spare elements on each side:

```c
enum { N = 320, PAD = 8, PITCH = N + 2*PAD };   /* 336 elements per plane */
typedef uint16_t plane[PITCH];
```

Index 0 of the useful data is `plane + PAD`. Filters read up to 2 elements past either edge (`x − 2 … x + 2`), and the padding holds **mirrored copies** of edge samples. This way the inner loops never test for the image border. The vector at `x = −8` (the whole left pad) is also loaded once per row to seed the "previous vector" used by `vext` (Section 8.3).

### 2.3 Line buffers (ring buffers)

The kernel never stores a whole intermediate frame. It keeps only the rows that a later stage still needs, in small rings indexed by `row % size`:

| Buffer | Type | Rows | Contents |
|---|---|---:|---|
| `input[13]` | `Row {plane c, g}` | 13 | black-level-corrected raw rows, split into c and g |
| `guide[9]` | `plane` | 9 | estimated green at each colour site |
| `balanced[5]` | `Row` | 5 | noise-filtered and white-balanced rows, ready for demosaic |
| `col_s1/se/sw[2][2]`, `col_s2[2][3]` | `uint8_t[PITCH]` | 2–3 per parity | stored colour-filter weights (Section 8.3) |
| `grn_se/sw[2]`, `grn_s2[3]` | `uint8_t[PITCH]` | 2–3 | stored green-filter weights |
| `awb_bins[2][1920]` | struct of 3 × u32 | — | AWB histogram, two copies |

All buffers are `static` and 64-byte aligned (`ALIGNED`), so every row starts on a cache line. No memory is allocated at run time.

### 2.4 Frame-edge reflection

At the top and bottom of the frame, rows are mirrored with `reflect()` (Section 11.1): row −1 becomes row 1, and row 480 becomes row 478. Inside a half-width plane, columns are mirrored the same way using the padding.

---

## 3. The streaming scheduler (`isp_fast`)

`isp_fast()` produces the output one RGB row at a time, and computes each earlier stage only just before it is first needed.

```
raw frame (DDR)
   │
   ├──► awb_raw()            whole-frame statistics first → gains rq, bq
   │
   └──► fast_unpack(y)       raw row → input[y%13]  (BLC, split c/g)
            │
            ▼
        fast_guide(y)        input rows y-2..y+2 → guide[y%9]
            │
            ▼
        fast_colour(j)       13-tap filter on c, weights from guide, × WB gain
        fast_green9/13(j)    9 or 13-tap filter on g
            │                → balanced[j%5]
            ▼
        fast_demosaic(y)     balanced rows y-2..y+2 → R,G,B row y (DDR)
```

The dependencies decide how far ahead each stage must run:

- Demosaic of row `y` needs balanced rows `y−2 … y+2`, so balanced row `j` is produced while `j ≤ y + 2`.
- The colour filter of row `j` uses same-colour rows `j−4 … j+4`, so guide rows must exist up to `j + 4`.
- The guide of row `k` uses input rows `k−2 … k+2`, so input rows must exist up to `k + 2`.

The code expresses this with three counters and nested `while` loops:

```c
for (int y = 0; y < H; ++y) {
    while (next_wb < H && next_wb <= y+2) {          /* need balanced row j  */
        int j = next_wb++;
        while (next_guide < H && next_guide <= j+4) { /* need guide up to j+4 */
            while (next_raw < H && next_raw <= next_guide+2)
                fast_unpack(raw, next_raw++);         /* need input up to k+2 */
            fast_guide(next_guide++);
        }
        fast_colour(j, (j&1) ? rq : bq, balanced[j%5].c + PAD);
        fast_green9 or fast_green13(j, balanced[j%5].g + PAD);
        pad_pair(&balanced[j%5], j&1);
    }
    fast_demosaic(y, red + y*W, green + y*W, blue + y*W);
}
```

At steady state the input ring must hold rows `y−2 … y+8` (11 rows), so 13 is enough. The guide ring needs 9 rows (`j−4 … j+4`), and the balanced ring needs 5. The working set stays in L1. Only the raw input and the final RGB output touch DDR.

The colour filter's gain argument `(j&1) ? rq : bq` applies the **red** gain on odd rows (R) and the **blue** gain on even rows (B). White balance is therefore folded into the filter and costs no separate pass.

---

## 4. Stage 1 – Automatic white balance statistics (`awb_raw`)

### 4.1 What it computes

The method is the same as `awb_grey()` in `isp_wb_dm.c` (a grey-world estimate with percentile clipping):

1. For each 2 × 2 Bayer quad (Gb, B, R, Gr), black level is subtracted and values are clamped to 959.
2. `s = Gb + Gr` (0…1918) is used as the brightness of the quad.
3. A quad is kept only if `R < 959`, `B < 959` and `s > 0`, so saturated or black quads are rejected.
4. A histogram indexed by `s` collects, per bin, the count, the sum of R and the sum of B.
5. The percentage of zero-valued samples (`under`) and saturated samples (`over`) sets a low and a high percentile of `s`. Only bins between them are used.
6. `rq = (Σs/2) / ΣR` and `bq = (Σs/2) / ΣB`, in Q12 fixed point (4096 = gain 1.0).

By default (`AWB_STEP = 4`) only 60 of the 240 row pairs are sampled. The sampled pair rotates inside each band of four (`y = 2·(4i + i%4)`). If every sampled quad is rejected, `fast_gains()` retries with all row pairs.

### 4.2 The SIMD part

Each loop iteration handles **16 raw columns of two rows, that is 8 quads**:

```c
uint16x8x2_t top    = vld2q_u16(r0 + x);   /* row y   : Gb B Gb B ... */
uint16x8x2_t bottom = vld2q_u16(r1 + x);   /* row y+1 : R Gr R Gr ... */
V gb = correct(top.val[0]),    b  = correct(top.val[1]);
V r  = correct(bottom.val[0]), gr = correct(bottom.val[1]);
```

`vld2q_u16` loads 16 consecutive values and **de-interleaves** them. Even positions go to `val[0]` and odd positions to `val[1]`:

```
memory: Gb0 B0 Gb1 B1 Gb2 B2 Gb3 B3 Gb4 B4 Gb5 B5 Gb6 B6 Gb7 B7
val[0]: Gb0 Gb1 Gb2 Gb3 Gb4 Gb5 Gb6 Gb7
val[1]: B0  B1  B2  B3  B4  B5  B6  B7
```

Lane *k* of `gb`, `b`, `r` and `gr` now belongs to the same quad *k*. `correct()` (Section 5) subtracts the black level and clamps to 959.

**Counting zero samples.** `vceqq_u16(gb, zero)` gives 0xFFFF in each lane that is zero and 0 elsewhere. As an unsigned number, 0xFFFF is −1, so *subtracting* the mask adds 1 to the counter in those lanes:

```c
zeros = vsubq_u16(zeros, vceqq_u16(gb, zero));   /* +1 where gb == 0 */
```

This runs for the four channels. Each lane counts at most 4 × 40 = 160 per row pair, so 16-bit lanes cannot overflow. After each row pair, `vaddlvq_u16(zeros)` adds the 8 lanes into one 32-bit scalar.

**The keep test** for all 8 quads at once:

```c
V s  = vaddq_u16(gb, gr);
V ok = vandq_u16(vandq_u16(vcltq_u16(r, sat), vcltq_u16(b, sat)),   /* R<959, B<959 */
                 vtstq_u16(s, s));                                   /* s != 0       */
kept = vsubq_u16(kept, ok);                                          /* count kept   */
```

`s ≤ 2·959` always holds because both terms were clamped, so that test is not needed. `over` is always 0 for the same reason (no corrected value can exceed 959). It is kept as a variable so the formula matches `awb_grey()` exactly.

**Rejected quads go to a dummy bin.** Instead of a branch per quad:

```c
vst1q_u16(bin, vbslq_u16(ok, s, reject));   /* ok ? s : 1919 */
```

`vbslq_u16` (bitwise select) takes each bit from `s` where the mask bit is 1, and from `reject` where it is 0. Bin 1919 exists in `awb_bins` but is never read.

### 4.3 The scalar histogram and the two copies

Updating a histogram is a scatter operation: each lane writes to a different, data-dependent address. NEON on ARMv8.0 cannot do that, so this part is scalar. The 8 bins, reds and blues are stored to small stack arrays and read back one at a time.

Equal neighbouring bins are common in smooth images. If quad *k* and quad *k+1* hit the same bin, the second update must wait for the first one's store to finish, which stalls the in-order core. The fix is **two histogram copies**: even quads update copy 0 and odd quads update copy 1, so two consecutive updates never touch the same entry.

```c
Bin *h0 = &awb_bins[0][bin[k]], *h1 = &awb_bins[1][bin[k+1]];
h0->cnt++; h0->r += red[k];   h0->b += blue[k];
h1->cnt++; h1->r += red[k+1]; h1->b += blue[k+1];
```

After all rows, the two copies are added into `awb_cnt/awb_r/awb_b`, and the original percentile code (`awb_pct`, `awb_ratio`) runs unchanged. All sums are exact integers, so the gains are bit-identical to `awb_grey()`. The 32-bit sums cannot overflow: at most 76,800 quads × 958 ≈ 73.6 million.

Cost: about 18 instructions per quad, compared with about 42 in the scalar `awb_grey()` loop.

---

## 5. Stage 2 – Unpack and black level (`fast_unpack`)

```c
INLINE V correct(V v)
{
    return vminq_u16(vqsubq_u16(v, vdupq_n_u16(BLACK)), vdupq_n_u16(SAT));
}
```

- `vdupq_n_u16(64)` puts 64 in all 8 lanes.
- `vqsubq_u16(v, 64)` subtracts with saturation. A raw value below 64 becomes 0 instead of wrapping to a huge number. This is black-level correction plus the lower clamp in one instruction.
- `vminq_u16(…, 959)` clamps the top. Digital gain is 1, so no multiply is needed.

The unpack loop reads 16 raw pixels, splits them with `vld2q_u16`, corrects both halves and writes them to the row's two planes:

```c
uint16_t *even = (p ? row->c : row->g) + PAD;   /* even raw columns */
uint16_t *odd  = (p ? row->g : row->c) + PAD;   /* odd raw columns  */
for (int x = 0; x < N; x += 8) {
    uint16x8x2_t pair = vld2q_u16(raw + y*W + 2*x);
    vst1q_u16(even + x, correct(pair.val[0]));
    vst1q_u16(odd  + x, correct(pair.val[1]));
}
pad_pair(row, p);
```

On an even row, even columns are green, so `even` points to the g plane. On an odd row they are red, so `even` points to the c plane. `pad_pair()` then writes the mirrored edge samples (Section 11.2).

One iteration is 10 instructions for 16 pixels.

---

## 6. Stage 3 – Green guide (`fast_guide`)

The red/blue noise filter needs a green value at every red/blue site, to decide how similar two neighbours are (Section 8). This is the classic 5 × 5 green interpolation (Malvar–He–Cutler):

```
             −1                       G = ( 4·C
              2                           + 2·(N + S + E + W)      ← 4 greens next to C
   −1    2    C    2   −1                 − (NN + SS + EE + WW) )  ← 4 same-colour, 2 away
              2                             / 8
             −1
```

In the half-width planes, the four greens are `g[x−p]` and `g[x+1−p]` (same row) and `g[x]` from rows y±1. The four same-colour samples 2 pixels away are `c[x±1]` (same row) and `c[x]` from rows y±2.

```c
V ns  = vaddq_u16(vld1q_u16(b+x), vld1q_u16(d+x));                 /* N + S   */
V ew  = vaddq_u16(vld1q_u16(g+x-p), vld1q_u16(g+x+1-p));           /* E + W   */
V far = vaddq_u16(vaddq_u16(vld1q_u16(a+x), vld1q_u16(f+x)),       /* NN + SS */
                  vaddq_u16(vld1q_u16(c+x-1), vld1q_u16(c+x+1)));  /* WW + EE */
V pos = vaddq_u16(vshlq_n_u16(vld1q_u16(c+x), 2),                  /* 4C      */
                  vshlq_n_u16(vaddq_u16(ns, ew), 1));               /* + 2(…)  */
V estimate = vrshrq_n_u16(vqsubq_u16(pos, far), 3);                /* /8, rounded, ≥0 */
vst1q_u16(e+x, vminq_u16(estimate, vdupq_n_u16(SAT)));
```

- Multiplying by 4 and by 2 uses `vshlq_n_u16` (shift left), which is cheaper than a multiply.
- `vqsubq_u16` keeps the result non-negative when the negative terms win.
- `vrshrq_n_u16(x, 3)` computes `(x + 4) >> 3`, a rounded division by 8.
- No 16-bit overflow is possible: `pos ≤ 4·959 + 2·4·959 = 11,508`.

After the loop, the guide row and the c plane get two mirrored samples on each side (`e[−1] = e[1]`, `e[−2] = e[2]`, …), because the colour filter reaches 2 elements past the edge.

---

## 7. The bilateral filter building blocks

Both noise filters (colour and green) are **bilateral filters**. Each neighbour gets a weight that depends on:

- **distance**: near, diagonal or far, which selects one of three tables, and
- **similarity**: the bigger the difference |centre − neighbour|, the smaller the weight. This preserves edges.

```
output = ( 6·centre + Σ wᵢ·valueᵢ ) / ( 6 + Σ wᵢ )
```

Four small helpers implement this. They are used by every filter loop.

### 7.1 Weight tables

```c
/* round(6 · exp(−d²/8 − (4k)²/1250)) for squared distance d² = 1, 2, 4 */
near_w[16] = {5,5,5,5,4,4,3,3,2,2,1,1,1,1,0,0};   /* d² = 1 */
diag_w[16] = {5,5,4,4,4,3,3,2,2,2,1,1,1,1,0,0};   /* d² = 2 */
far_w[16]  = {4,4,3,3,3,3,2,2,2,1,1,1,1,0,0,0};   /* d² = 4 */
```

The index `k` is the difference divided by 4, rounded. Past index 15 the weight is 0. Each table is exactly 16 bytes, so it fits in one NEON register and can be read with the 1-register table lookup.

### 7.2 `weight()`: 8 weights with 3 instructions

```c
INLINE U8 weight(V a, V b, uint8x16_t table)
{
    return vqtbl1_u8(table, vqrshrn_n_u16(vabdq_u16(a, b), 2));
}
```

| Step | Intrinsic | What happens per lane |
|---|---|---|
| 1 | `vabdq_u16(a, b)` | absolute difference \|a − b\|, 0…959 |
| 2 | `vqrshrn_n_u16(d, 2)` | `(d + 2) >> 2` (rounded ÷4), narrowed to u8 with saturation |
| 3 | `vqtbl1_u8(table, k)` | `k < 16 ? table[k] : 0` (out-of-range indices give 0) |

Worked example for one lane (centre 100):

```
neighbour 109:  |100−109| = 9   → (9+2)>>2 = 2   → diag_w[2] = 4
neighbour 189:  |100−189| = 89  → (89+2)>>2 = 22 → index ≥ 16 → 0 (edge: ignored)
```

Step 3 is where `vqtbl1_u8` helps: it gives a free "weight is zero for large differences" rule with no compare or branch.

```
vqtbl1_u8(table, idx):
 table: [t0 t1 t2 ... t15]
 idx:   [ 2  0 22  5  1 15  3  9 ]
 out:   [t2 t0  0 t5 t1 t15 t3 t9]     (22 ≥ 16 → 0)
```

`weight1()` is the scalar version of the same formula. It is used for the two stored entries just outside a row (Section 8.4).

### 7.3 `tap0` / `tap1`: adding one neighbour to 8 pixels

```c
typedef struct { V num0, num1; U8 den0, den1; } Sum;

INLINE void tap0(Sum *s, U8 w, V value)
{
    s->num0 = vmlaq_u16(s->num0, value, vmovl_u8(w));   /* num += value · w */
    s->den0 = vadd_u8(s->den0, w);                       /* den += w         */
}
```

- `vmovl_u8(w)` widens the 8 byte weights to 16-bit lanes so they can multiply 16-bit values.
- `vmlaq_u16(acc, a, b)` computes `acc + a·b` in each lane (multiply-accumulate).
- `vadd_u8` adds the byte weights in a cheap 64-bit operation. The largest total is 6 + 4·(5+5+4) = 62, so 8-bit lanes are enough.
- **Overflow:** `num ≤ 62 · 959 = 59,458 < 65,536`, so 16-bit lanes are exact.

`tap1` is the same but writes `num1`/`den1`. With two accumulators, two consecutive taps do not depend on each other, and the in-order core does not stall waiting for the previous multiply-accumulate (about 4 cycles of latency). `tapb(s, split, …)` picks `tap1` when `split` is 1 and `tap0` otherwise. The colour filter and Green13 use one accumulator, because they need the registers for the division tables (Section 7.4).

A sum starts as `{6·centre, 0, 6, 0}`. `vmulq_n_u16(centre, 6)` multiplies every lane by 6, and `vdup_n_u8(6)` fills the weight total with 6.

### 7.4 `divide()`: exact integer division of 8 lanes

NEON has no integer divide, so `num / den` is computed with a reciprocal and a correction.

**Step 1 – look up `inv = floor(65536 / den)`.** `den` is 6…62. The 16-bit reciprocal is stored as two 64-byte tables, `inverse_lo` (low byte) and `inverse_hi` (high byte). Each table fills 4 registers (`uint8x16x4_t`), and `vqtbl4_u8` looks up 8 indices in that 64-byte table:

```c
uint8x8_t lo = vqtbl4_u8(lo_t, den8);
uint8x8_t hi = vqtbl4_u8(hi_t, den8);
```

**Step 2 – combine the bytes into 16-bit lanes.** Interleaving lo and hi bytes gives little-endian 16-bit numbers:

```c
V inv = vreinterpretq_u16_u8(vzip1q_u8(vcombine_u8(lo, lo), vcombine_u8(hi, hi)));
```

```
vzip1q_u8(A, B) takes the low halves and interleaves: A0 B0 A1 B1 … A7 B7
                → bytes lo0 hi0 lo1 hi1 … lo7 hi7
vreinterpretq_u16_u8 → lanes (hi0<<8 | lo0), (hi1<<8 | lo1), …   (no instruction, just a new type)
```

**Step 3 – multiply and keep the high 16 bits:** `q = (num · inv) >> 16`.

```c
uint32x4_t a = vmull_u16(vget_low_u16(num), vget_low_u16(inv));   /* lanes 0-3, 32-bit */
uint32x4_t b = vmull_high_u16(num, inv);                          /* lanes 4-7, 32-bit */
V q = vshrn_high_n_u32(vshrn_n_u32(a, 16), b, 16);                /* >>16, back to 8×u16 */
```

`vmull` produces 32-bit products (a 16 × 16 product does not fit in 16 bits). `vshrn_n_u32(a, 16)` shifts right by 16 and narrows into the lower 4 lanes, and `vshrn_high_n_u32` fills the upper 4 lanes.

**Step 4 – correct by at most one.** Because `inv` is rounded down, `q` is either exact or one too small:

```c
V rem = vmlsq_u16(num, q, den);          /* rem = num − q·den   */
return vsubq_u16(q, vcgeq_u16(rem, den)); /* if rem ≥ den: q + 1 */
```

`vcgeq_u16` returns 0xFFFF (= −1) where `rem ≥ den`, so subtracting the mask adds 1. Worked examples:

```
num = 700, den = 7:  inv = 9362 (hi 36, lo 146)
   q = 700·9362 >> 16 = 99;  rem = 700 − 693 = 7 ≥ 7  → q = 100   ✓
num = 3093, den = 32: inv = 2048
   q = 3093·2048 >> 16 = 96; rem = 21 < 32            → q = 96    ✓
```

This reproduces C integer division exactly for every possible `num` and `den` here. Two shortcut formulas without the correction step were tested for every possible value, and neither is exact.

**Where the tables live.** `lo_t` and `hi_t` occupy 8 of the 32 NEON registers. They are loaded once per row, before the filter loop (`vld1q_u8_x4` loads 64 bytes into 4 registers), and stay in registers for the whole row. That is why the colour and Green13 filters use one accumulator: it frees the registers that keeps the tables from being reloaded.

### 7.5 `apply_gain()`: white balance in Q12

```c
INLINE V apply_gain(V c, uint16_t gain)          /* gain: 4096 = 1.0 */
{
    uint32x4_t lo = vmull_n_u16(vget_low_u16(c), gain);
    uint32x4_t hi = vmull_high_n_u16(c, gain);
    V v = vrshrn_high_n_u32(vrshrn_n_u32(lo, 12), hi, 12);   /* (x·g + 2048) >> 12 */
    return vminq_u16(v, vdupq_n_u16(SAT));
}
```

This multiplies by a scalar into 32-bit lanes, does a rounding narrowing shift by 12, and clamps to 959. Example with gain 1.5 (6144): 500 → 750, and 700 → 1050, clamped to 959.

### 7.6 `emit()`: finishing one vector

```c
V q = divide(vaddq_u16(s.num0, s.num1), vadd_u8(s.den0, s.den1), lo_t, hi_t);
vst1q_u16(dst + x, use_gain ? apply_gain(q, gain) : q);
```

It merges the two accumulators, divides, optionally applies the WB gain, and stores 8 output values. With `FUSED_DIV=0`, `emit()` instead stores `num`/`den` into `row_num`/`row_den`, and `finish_row()` divides the whole row in a second loop. That was the first Option B version, kept for comparison.

---

## 8. Stage 4 – Red/blue noise filter (`fast_colour`)

### 8.1 The 13 taps

The colour filter works on the **half-resolution plane of one colour** (all B rows, or all R rows). One step in this plane is two raw pixels, so the diamond reaches 4 raw pixels away:

```
row r-2:            N2                  far_w
row r-1:      NW    N1    NE            diag_w, near_w, diag_w
row r  :  W2  W1     C    E1   E2       far_w, near_w, ·, near_w, far_w
row r+1:      SW    S1    SE            diag_w, near_w, diag_w
row r+2:            S2                  far_w
```

Weights compare **guide** values (estimated green, Section 6) at the centre and at the neighbour. The averaged values are the **colour** values `c`. Edges are therefore detected on the cleaner green estimate, while red/blue values are averaged.

`fast_colour(y, …)` collects pointers to the 5 same-parity rows (`row = 2·reflect(r+i−2, 240) + p`) for both `c` and `e` (guide), then calls `colour_row()`.

### 8.2 The key idea: each weight is shared by two pixels

The weight between pixels A and B depends only on |A − B| and their distance, so **A's weight for B equals B's weight for A**:

```
E1 weight of pixel x   = weight(e[x], e[x+1])
W1 weight of pixel x+1 = weight(e[x+1], e[x])   ← the same number
```

So only the six **east/south** weights are computed (E1, E2, S1, SE, SW, S2). The six **west/north** weights are taken from earlier results:

| Weight needed | Source | How |
|---|---|---|
| W1 (x−1) | E1 of pixel x−1 | `vext_u8(prev1, we1, 7)`: previous vector's last lane + current lanes 0–6 |
| W2 (x−2) | E2 of pixel x−2 | `vext_u8(prev2, we2, 6)` |
| N1 | S1 of the row above, at x | load from stored row `col_s1[p][(r−1)&1]` |
| NW | SE of the row above, at x−1 | load from `col_se[…] + x − 1` |
| NE | SW of the row above, at x+1 | load from `col_sw[…] + x + 1` |
| N2 | S2 of the row two above, at x | load from `col_s2[p][(r−2)%3]` |

Only **6 of the 12 neighbour weights** are computed with `weight()` (3 instructions each). The rest cost one `vext` or one 8-byte load each.

### 8.3 `vext`: getting the "x − 1" weights without recomputing

`vext_u8(a, b, n)` joins two 8-lane vectors and takes 8 lanes starting at lane *n*:

```
prev1 (E1 for x-8..x-1):  p0 p1 p2 p3 p4 p5 p6 p7
we1   (E1 for x..x+7):    w0 w1 w2 w3 w4 w5 w6 w7

vext_u8(prev1, we1, 7):   p7 w0 w1 w2 w3 w4 w5 w6
                          = E1 for x-1 .. x+6 = W1 for x .. x+7   ✓
vext_u8(prev2, we2, 6):   p6 p7 w0 w1 w2 w3 w4 w5  = W2 for x .. x+7
```

Before the loop, `prev1`/`prev2` are seeded from the vector at `x = −8`. Their last lanes are the east weights at x = −1 and −2, computed from the mirrored padding. This gives exactly what the original code read at the left edge.

### 8.4 Stored weight rows

Each row writes its four south-side weights as bytes:

```c
vst1_u8(s1+x, ws1); vst1_u8(se+x, wse); vst1_u8(sw+x, wsw); vst1_u8(s2+x, ws2);
```

The next row of the same colour reads them back as its north-side weights with `vld1_u8`. Rings of 2 rows (S1, SE, SW) and 3 rows (S2) are enough, kept separately per Bayer parity (B rows and R rows).

Two details keep the reuse exact:

- **Entries outside the row.** NW at x = 0 needs `SE[−1]`, and NE at x = 319 needs `SW[320]`. These come from padded values. They are computed once per row with the scalar `weight1()` after the loop.
- **Top of the frame.** For the first two rows of each colour, reflection makes the "row above" equal to a row below (for example, row −1 is row 1). No stored row matches, so `fresh = 1` recomputes all 12 weights directly. `fast_colour` chooses between the two versions once per row, so the inner loop has no extra test.

### 8.5 Accumulation and output

```c
Sum s = {vmulq_n_u16(vld1q_u16(c[2]+x), 6), vdupq_n_u16(0), vdup_n_u8(6), vdup_n_u8(0)};
tap0(&s, wn1, vld1q_u16(c[1]+x));          /* N1 */
tapb(&s, …, ws1, vld1q_u16(c[3]+x));       /* S1 */
tap0(&s, ww1, vld1q_u16(c[2]+x-1));        /* W1 */
…                                          /* 12 neighbours in total */
emit(x, s, dst, gain, 1, lo_t, hi_t);      /* divide, × WB gain, store */
```

The result goes straight into `balanced[j%5].c`, already white-balanced.

Cost per 8 pixels: 111 instructions, including division and gain, with no table reloads and no register spills. The previous kernel used 124 instructions plus 8 table-register reloads.

---

## 9. Stage 5 – Green noise filter (`fast_green9` / `fast_green13`)

### 9.1 The taps

The green filter runs on **measured** greens. In raw coordinates (C = centre, G = measured green, E = estimated green from the guide):

```
Green13                 Green9
· · G · ·               · · G · ·        G at (0,±2), (±2,0): far_w
· G E G ·               · G · G ·        G at (±1,±1):        diag_w
G E C E G               G · C · G        E at (0,±1), (±1,0): near_w (Green13 only)
· G E G ·               · G · G ·
· · G · ·               · · G · ·
```

In the g plane, the greens at distance 2 are `g[x±1]` (same row) and `g[x]` from rows y±2. The diagonal greens are on rows y±1, which have the other parity, at `g[x+p−1]` and `g[x+p]`.

### 9.2 Weight reuse

The same symmetry trick as Section 8:

| Computed (south/east) | Reused (north/west) | Source |
|---|---|---|
| E (x+1, far) | W | `vext_u8(prev, we, 7)` |
| S2 (row y+2, far) | N2 | stored `grn_s2[(y−2)%3]` |
| SE, SW (row y+1, diag) | NW, NE | stored `grn_se/grn_sw` of row y−1 |

The diagonal mapping depends on parity, because row y−1 has the other parity. Row y−1's SE pair at index `x+p−1` is this row's NW pair, and its SW pair at index `x+p` is this row's NE pair:

```c
const uint8_t *nw_src = grn_se[(y+1) & 1] + PAD + p - 1;   /* row y-1 */
const uint8_t *ne_src = grn_sw[(y+1) & 1] + PAD + p;
```

Green9 computes **4 of its 8** neighbour weights. Green13 adds 4 estimated neighbours (guide rows y±1 and the guide of the same row). Those pairs (measured green vs estimated green) have no mirror partner, so they are always computed.

For Green13, the guide row's padding is temporarily set to full-width mirroring (`e[−1] = e[0]`, `e[N] = e[N−1]`) and restored after the loop, exactly as in the previous kernel.

### 9.3 Specialization

`fast_green9` and `fast_green13` each call the inline `green_row()` with constant arguments, so the compiler builds separate loops without mode tests:

```c
if (y < 2) green_row(y, 0, 1, dst);   /* top rows: compute all weights */
else       green_row(y, 0, 0, dst);   /* steady state: reuse stored weights */
```

Cost per 8 pixels: Green9 73 instructions (previously 76 plus 8 table reloads), Green13 101 (previously 104 plus reloads).

---

## 10. Stage 6 – Demosaic (`fast_demosaic`)

### 10.1 What is computed

Each pixel has one measured colour. Demosaic fills in the other two, using the same Malvar–He–Cutler coefficients as `demosaic_neon()`, scaled to a common denominator of 16:

| Output | Formula (÷16, rounded, clamped to 0…959) |
|---|---|
| G at an R/B site (`kg`) | 8·C + 4·(4 greens) − 2·(4 same-colour 2 away) |
| R at B, or B at R (`kc`) | 12·C + 4·(4 diagonal opposites) − 3·(4 same-colour 2 away) |
| R/B at G, colour left/right (`kh`) | 10·G + 8·(left + right) + (greens 2 up/down) − 2·(greens 2 left/right + 4 diagonal greens) |
| R/B at G, colour above/below (`kv`) | 10·G + 8·(up + down) + (greens 2 left/right) − 2·(greens 2 up/down + 4 diagonal greens) |

```c
INLINE V finish(V pos, V neg)   /* (pos − neg + 8) >> 4, clamped to [0, 959] */
{
    return vminq_u16(vrshrq_n_u16(vqsubq_u16(pos, neg), 4), vdupq_n_u16(SAT));
}
```

`vqsubq_u16` clamps negative results to 0, `vrshrq_n_u16(…, 4)` divides by 16 with rounding, and `vminq_u16` clamps at 959. Multiplications by 2, 4 and 8 are shifts (`vshlq_n_u16`). Multiplications by 3, 10 and 12 use `vmulq_n_u16`.

Only the two **missing** channels are computed at each site. The measured value is copied through.

### 10.2 Getting neighbours with fewer loads

Each iteration handles 8 half-width positions, which is 16 raw pixels. It needs left (x−1), centre and right (x+1) neighbours from 6 row/plane combinations. Loading all three separately took 26 loads per vector in the previous kernel. Now:

- the **centre** vector is loaded aligned;
- the **left** vector is built from the previous iteration's centre with `vextq_u16(prev, cur, 7)`, the same trick as Section 8.3 but on 16-bit lanes;
- the **right** vector is still an unaligned load.

```c
V rc  = vld1q_u16(row->c+i);                 /* centre (aligned)           */
V rcL = vextq_u16(prev->rc, rc, 7);          /* x-1, from the last vector  */
V rcR = vld1q_u16(row->c+i+1);               /* x+1                        */
prev->rc = rc;                               /* carried to the next vector */
```

The 6 carried vectors live in the `Carry` struct. The loop processes **two vectors per iteration** (x and x+8). The carried values then alternate between two sets of registers, and the compiler needs no register copies at the end of each iteration.

Result: 14 loads per vector instead of 26, and 73 instructions instead of 83.

**Parity selection.** On even and odd rows, the needed neighbours sit at different offsets (`i−p`, `i+1−p`, `i+p−1`, `i+p`). The code writes these as `p ? left : centre` selections. `fast_demosaic` calls `demosaic_row` with `p` as a constant (0 or 1), so each version keeps only the vectors it uses, and the unused loads are removed by the compiler.

### 10.3 Writing the output: `vst2q_u16`

The two results for even and odd raw columns are interleaved back into normal pixel order with one store:

```c
INLINE void store_pair(uint16_t *d, V a, V b, int p)
{
    uint16x8x2_t pair = {{p ? b : a, p ? a : b}};
    vst2q_u16(d, pair);
}
```

```
val[0]: a0 a1 a2 a3 a4 a5 a6 a7       vst2q_u16 interleaves:
val[1]: b0 b1 b2 b3 b4 b5 b6 b7   →   memory: a0 b0 a1 b1 a2 b2 … a7 b7  (16 pixels)
```

On an even row (`Gb B`), even columns are green sites and odd columns are B sites, so:

```
blue  plane: store_pair(b, kh, rc, 0) → B at Gb (interpolated), measured B
green plane: store_pair(g, rg, kg, 0) → measured Gb, G at B (interpolated)
red   plane: store_pair(r, kv, kc, 0) → R at Gb (from above/below), R at B (diagonal)
```

On odd rows `p = 1` swaps the roles, and the "horizontal" colour becomes red.

---

## 11. Side functions

### 11.1 `reflect(y, n)`

```c
if (y < 0) return -y;            /* -1 → 1, -2 → 2         */
if (y >= n) return 2*n - 2 - y;  /* n → n-2, n+1 → n-3     */
return y;
```

Mirror-101 reflection at frame edges. It keeps Bayer parity on the full-height grid (rows ±1 have the other parity, rows ±2 the same one). For the colour filter it is applied on the half-height grid (`reflect(r + i − 2, 240)`).

### 11.2 `pad_pair(row, p)`

Fills one padding element on each side of the c and g planes, so that full-width mirroring holds: raw column −1 equals column 1, and column 640 equals column 638.

```c
c[-1] = c[p];  c[N] = c[N - 2 + p];
g[-1] = g[1-p]; g[N] = g[N - 1 - p];
```

Which half-width index corresponds to raw column 1 depends on the row parity, hence the `p` terms. It runs after unpack (for the input ring) and after the filters (for the balanced ring).

### 11.3 `fast_gains()`

Runs `awb_raw()` with `step = 4` (sampled rows). If that fails because no quad was kept, it retries with `step = 1` (all rows), so behaviour matches the previous kernel. It returns −1 only if the full frame also fails, in which case `isp_fast` returns −1.

### 11.4 `weight1(a, b, table)`

The scalar form of `weight()`: `k = (|a − b| + 2) >> 2`, and the result is `table[k]` if `k < 16`, else 0. It is used only for the stored entries just outside a row (Sections 8.4 and 9.2).

### 11.5 `store_sum()`, `finish_row()` (only with `FUSED_DIV=0`)

`store_sum()` writes the merged `num` (u16) and `den` (u8) for 8 pixels into `row_num`/`row_den`. `finish_row()` loads the tables once and divides the stored row in a short loop. This is the first Option B layout, kept so the two can be compared on the board.

### 11.6 Profiling (`-DISP_PROFILE`)

```c
__asm__ volatile("isb\n\tmrs %0, cntpct_el0" : "=r"(t) : : "memory");
```

This reads the ARM generic timer (`CNTPCT_EL0`, the same counter `XTime_GetTime` uses). `isb` makes sure earlier instructions have completed first. `PROF_LAP(i)` adds the time since the last lap to stage *i*: AWB, unpack+guide, colour BNR, green BNR, demosaic. `isp_fast_profile()` returns and optionally resets the totals, and `main.c` prints the per-frame average after each mode. Leave it off for headline timings.

### 11.7 `main.c` harness

- `compare_kernels()` times the previous kernel (`isp_fast_prev`) and the new one on the same frame. It prints both medians and the speed-up, and checks with `memcmp` (outside the timer) that all three RGB planes are identical. It stops the program if they differ.
- `compare_rgb()` reports mean, p99 and maximum error, and PSNR against the 5×5 reference.
- The UART loop accepts additional frames, as described in `src/README.txt`.

---

## 12. Reference: every NEON intrinsic used

The "A64" column is the instruction it compiles to. Lane notation: `a[i]` is lane *i* of `a`.

### Loads and stores

| Intrinsic | A64 | Operation | Used in |
|---|---|---|---|
| `vld1q_u16(p)` | `ldr q` / `ld1` | load 8 × u16 from `p` | everywhere |
| `vst1q_u16(p, v)` | `str q` / `st1` | store 8 × u16 | unpack, guide, filters, AWB scratch |
| `vld1_u8(p)` | `ldr d` | load 8 × u8 | stored weights |
| `vst1_u8(p, v)` | `str d` | store 8 × u8 | stored weights, `row_den` |
| `vld1q_u8(p)` | `ldr q` | load 16 × u8 | weight tables into one register |
| `vld1q_u8_x4(p)` | `ld1 {v0.16b-v3.16b}` | load 64 bytes into 4 registers | reciprocal tables |
| `vld2q_u16(p)` | `ld2 {v0.8h,v1.8h}` | load 16 × u16, de-interleave: even → `val[0]`, odd → `val[1]` | unpack, AWB |
| `vst2q_u16(p, x2)` | `st2 {v0.8h,v1.8h}` | interleave `val[0]`, `val[1]` and store 16 × u16 | demosaic output |

### Set and move

| Intrinsic | A64 | Operation | Used in |
|---|---|---|---|
| `vdupq_n_u16(k)` | `movi`/`dup` | all 8 lanes = k | constants (64, 959, 0, 1919) |
| `vdup_n_u8(k)` | `movi` | all 8 byte lanes = k | weight-total start (6, 0) |
| `vget_low_u16(v)` | (none) | lanes 0–3 as `uint16x4_t` | before `vmull` |
| `vcombine_u8(a, b)` | `ins`/`mov` | `a` in the low half, `b` in the high half | reciprocal bytes |
| `vreinterpretq_u16_u8(v)` | (none) | reinterpret 16 bytes as 8 × u16 | reciprocal bytes |
| `vzip1q_u8(a, b)` | `zip1` | `a0 b0 a1 b1 … a7 b7` | reciprocal bytes |
| `vext_u8(a, b, n)` | `ext` (64-bit) | lanes `a[n..7], b[0..n−1]` | W1/W2 weights |
| `vextq_u16(a, b, n)` | `ext` (128-bit) | lanes `a[n..7], b[0..n−1]` | demosaic x−1 neighbours |

### Arithmetic

| Intrinsic | A64 | Operation per lane | Used in |
|---|---|---|---|
| `vaddq_u16(a, b)` | `add .8h` | a + b (wraps) | sums everywhere |
| `vsubq_u16(a, b)` | `sub .8h` | a − b; with a mask, adds 1 where the mask is set | counters, division correction |
| `vadd_u8(a, b)` | `add .8b` | a + b on 8 bytes (64-bit op) | weight totals |
| `vqsubq_u16(a, b)` | `uqsub` | max(a − b, 0) | black level, guide, demosaic |
| `vminq_u16(a, b)` | `umin` | min(a, b) | clamp to 959 |
| `vabdq_u16(a, b)` | `uabd` | \|a − b\| | weights |
| `vmulq_n_u16(a, k)` | `mul .8h` (by element) | a·k (low 16 bits) | 6·centre, 3/10/12 in demosaic |
| `vmlaq_u16(acc, a, b)` | `mla` | acc + a·b | weighted sum |
| `vmlsq_u16(acc, a, b)` | `mls` | acc − a·b | division remainder |
| `vmull_u16(a, b)` | `umull` | 32-bit a·b, lanes 0–3 | division |
| `vmull_high_u16(a, b)` | `umull2` | 32-bit a·b, lanes 4–7 | division |
| `vmull_n_u16(a, k)` | `umull` (by element) | 32-bit a·k, lanes 0–3 | WB gain |
| `vmull_high_n_u16(a, k)` | `umull2` (by element) | 32-bit a·k, lanes 4–7 | WB gain |
| `vaddlvq_u16(v)` | `uaddlv` | sum of all 8 lanes → u32 scalar | AWB counters |

### Shifts, widening and narrowing

| Intrinsic | A64 | Operation per lane | Used in |
|---|---|---|---|
| `vshlq_n_u16(a, n)` | `shl` | a << n (×2, ×4, ×8) | guide, demosaic |
| `vrshrq_n_u16(a, n)` | `urshr` | (a + 2ⁿ⁻¹) >> n, rounded division by 2ⁿ | guide (÷8), demosaic (÷16) |
| `vqrshrn_n_u16(a, n)` | `uqrshrn` | (a + 2ⁿ⁻¹) >> n, saturated to u8 | weight index |
| `vmovl_u8(a)` | `uxtl` | u8 → u16 | widen weights before `mla` |
| `vshrn_n_u32(a, n)` | `shrn` | (a >> n) → u16, lanes 0–3 | division |
| `vshrn_high_n_u32(lo, a, n)` | `shrn2` | (a >> n) → u16 into lanes 4–7, `lo` in 0–3 | division |
| `vrshrn_n_u32(a, n)` | `rshrn` | rounded (a >> n) → u16, lanes 0–3 | WB gain |
| `vrshrn_high_n_u32(lo, a, n)` | `rshrn2` | rounded (a >> n) → u16 into lanes 4–7 | WB gain |

### Comparisons and bit selection

A comparison sets each lane to all ones (0xFFFF) where it is true, or to 0 where false. These masks are then used with `and`, `bsl` or as −1/0 integers.

| Intrinsic | A64 | Operation per lane | Used in |
|---|---|---|---|
| `vceqq_u16(a, b)` | `cmeq` | a == b ? 0xFFFF : 0 | AWB zero count |
| `vcltq_u16(a, b)` | `cmhi` (swapped) | a < b ? 0xFFFF : 0 | AWB R/B < 959 |
| `vcgeq_u16(a, b)` | `cmhs` | a ≥ b ? 0xFFFF : 0 | division correction |
| `vtstq_u16(a, b)` | `cmtst` | (a & b) ≠ 0 ? 0xFFFF : 0 | AWB s ≠ 0 |
| `vandq_u16(a, b)` | `and` | a & b | combine AWB tests |
| `vbslq_u16(m, a, b)` | `bsl` | (m & a) \| (~m & b), a per-lane "m ? a : b" | AWB reject bin |

### Table lookup

| Intrinsic | A64 | Operation | Used in |
|---|---|---|---|
| `vqtbl1_u8(t, idx)` | `tbl` (1 register) | `idx[i] < 16 ? t[idx[i]] : 0` | bilateral weights |
| `vqtbl4_u8(t4, idx)` | `tbl` (4 registers) | `idx[i] < 64 ? t4[idx[i]] : 0` | reciprocal of the weight total |

### Not intrinsics, but special instructions

| Code | Instruction | Purpose |
|---|---|---|
| `isb; mrs x, cntpct_el0` | `ISB`, `MRS` | serialize, then read the timer (profiling only) |
| `#pragma GCC target("cpu=cortex-a53")` | — | make GCC schedule instructions for the A53 pipeline |

(`isp_prev.c` also uses `vaddw_u8` (u16 + u8 → u16) and `vmovn_u16` (u16 → u8, truncating). The new kernel no longer needs them, because it keeps the weight totals in 8-bit lanes from the start.)

---

## 13. Build switches

All switches are compiler defines (`-D…`). In Vitis: Project Properties → C/C++ Build → Settings → ARM v8 gcc compiler → Symbols. None of them change the output.

| Define | Default | Effect |
|---|---|---|
| `AWB_STEP` | 4 | 1 = AWB statistics from every row pair; 4 = one pair in four |
| `FUSED_DIV` | 1 | 0 = divide in a separate loop per row |
| `DM_SLIDE` | 1 | 0 = demosaic loads x−1 neighbours instead of using `vext` |
| `ISP_PROFILE` | off | defined = print per-stage times for each mode |

---

## 14. How correctness is checked

1. **On the board.** For every frame, `main.c` compares the new kernel's three RGB planes with the previous kernel's using `memcmp` and prints `bit-exact`. If they differ, the program stops. PSNR against the 5×5 reference is printed as before.
2. **On the PC, during development.** Both kernels were compiled for x86 with a scalar emulation of every NEON intrinsic listed in Section 12. They were compared on 14 frames × 2 modes: the built-in image, uniform and full-range noise, hard edges, gradients, a frame whose AWB sample fails (testing the full-frame retry), and all-black and saturated frames. All matched exactly with every build switch.
3. **The checks can fail.** Deliberately planted bugs (a one-pixel edge error, a wrong `vext` offset, and two AWB errors) were all detected.

---

## 15. Source map

All line numbers refer to `src/isp_fast.c`.

| Topic | Function | Line |
|---|---|---:|
| Build switches | — | 37–88 |
| Buffers and rings | `input`, `guide`, `balanced`, weight rows | 95–107 |
| Edge reflection | `reflect` | 109 |
| Black level | `correct` | 116 |
| AWB percentile and gain | `awb_pct`, `awb_ratio` | 127, 142 |
| AWB statistics (NEON) | `awb_raw` | 157 |
| AWB retry | `fast_gains` | 216 |
| Edge padding | `pad_pair` | 228 |
| Unpack | `fast_unpack` | 235 |
| Green guide | `fast_guide` | 250 |
| Weight tables | `near_w`, `diag_w`, `far_w` | 280–282 |
| Weight | `weight`, `weight1` | 285, 291 |
| Accumulators | `Sum`, `tap0`, `tap1`, `tapb` | 299–312, 351 |
| Reciprocal tables and division | `inverse_lo/hi`, `divide` | 314–339 |
| White balance gain | `apply_gain` | 341 |
| Finish a vector | `emit`, `store_sum`, `finish_row` | 356–389 |
| Colour filter | `colour_row`, `fast_colour` | 391, 447 |
| Green filter | `green_row`, `fast_green13`, `fast_green9` | 473, 539, 547 |
| Demosaic arithmetic | `finish`, `at_green`, `store_pair` | 558–574 |
| Demosaic vector | `demosaic_vector` | 583 |
| Demosaic row | `demosaic_row`, `fast_demosaic` | 630, 646 |
| Scheduler | `isp_fast` | 654 |
| Kernel comparison on the board | `compare_kernels` (`main.c`) | 212 |

Related documents: `docs/Green9.md` (design of the Green9 tap pattern and the first optimization round) and `src/README.txt` (how to build and run).
