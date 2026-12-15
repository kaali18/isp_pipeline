# Fixed-point spec: software ISP on Cortex-A35 (NEON)

This file is the contract between three things, kept in sync in this order:

1. `fxp_spec.md` (this file): formats, ranges, rounding
2. `isp_fixed.py`: integer Python model, the bit-exact reference
3. `isp_fmt.h`: C constants used by the scalar C and NEON code

Change this file first, then the model, then the header.

## Global conventions

| Item | Value | Notes |
|---|---|---|
| Sensor data | 10-bit, u16 lanes | 8 lanes per 128-bit register |
| Pattern | GBRG | (0,0)=Gb, (0,1)=B, (1,0)=R, (1,1)=Gr |
| `SAT` | 959 | white level (1023) minus black level (64); derive from the DNG, do not hard-code |
| Rounding | round half up: `floor(x + 0.5)` | matches NEON `vrshr` / `vqrshrn` / `vqrshrun` |
| Saturation | clamp to `[0, SAT]` after every stage | `vmin` against 959 |
| Border mode | mirror (parity-preserving) | scipy `mode='mirror'`; never `'reflect'` on a Bayer mosaic |
| Bit-exactness | fixed-point model vs NEON/C: max error 0 | float pipeline vs fixed model: tolerate 1 to 2 LSB |

### Constants (single source of truth)

| Name | Value | Used by |
|---|---|---|
| `SAT` | 959 | all stages |
| `GAIN_FRAC` | 12 (Q4.12, u16) | DG, WB |
| `CCM_FRAC` | 13 (Q2.13, s16) | CCM |
| `DEMOSAIC_SHIFT` | 4 | demosaic |
| `GAMMA_LUT_SIZE` | 960 | GC |

## Per-stage table

| # | Stage | Input | Intermediate | Output | Constants / rounding | Worst-case range (analytical) | Measured range (from `golden/*.npy`) | NEON ops |
|---|---|---|---|---|---|---|---|---|
| 0 | BLC | u16 raw, 0..1023 | none | u16, 0..959 | per-parity black level, saturating subtract | 0..959 | _fill in_ | `vqsubq_u16` |
| 1 | DG | u16, 0..959 | u32 product | u16, 0..959 | gain Q4.12, max gain 8.0 = 32768 | 959 x 32768 = 31.4M (fits u32) | _fill in_ | `vmull_u16`, `vqrshrn_n_u32(.,12)`, `vminq_u16` |
| 2 | BNR | u16 planes, 0..959 | u32 weighted sum, u16 weight sum | u16, 0..959 | see BNR notes below | num <= 25 x 255 x 959 = 6.1M (u32); den <= 25 x 255 = 6375 (u16) | _fill in_ | `vqtbl4q_u8`, `vmull`, `vmlal`, reciprocal |
| 3 | AE stats | u16, 0..959 | u32 per-strip sum | gain index | mean target = 0.2 x SAT; clip budget 1.5% | per-strip sum in u32; frame total in u64 (32M px x 959 = 3e10 overflows u32) | _fill in_ | `vpadalq`, `vaddvq`, `vcgeq` |
| 4 | WB | u16 planes, 0..959 | u32 product | u16, 0..959 | R, B gains Q4.12; G gain = 1.0 | same as DG | _fill in_ | same as DG |
| 5 | Demosaic (MHC) | u16 Bayer strip, 0..959 | s16 accumulator | u16 RGB, 0..959 | coefficients x2, shift 4, round half up | see demosaic notes below | _fill in_ | `vextq_s16`, `vmlaq_n_s16`, `vrshrq_n_s16`, `vmaxq`, `vminq` |
| 6 | CCM | u16 RGB, 0..959 | s32 accumulator | u16 RGB, 0..959 | coefficients Q2.13 (s16) | 3 x 959 x 32767 = 94M (fits s32) | _fill in_ | `vmull_s16`, `vmlal_s16`, `vqrshrun_n_s32(.,13)`, `vminq_u16` |
| 7 | GC | u16 RGB, 0..959 | none | u8 RGB | 960-entry sRGB OETF LUT | index 0..959 | _fill in_ | scalar LUT first; later `vqtbl4q_u8` piecewise-linear |

## Stage notes

### DG and WB (gains)

- Q4.12 covers gains up to about 15.99, so the maximum gain of 8.0 fits.
- Q8.8 is not enough: its step is 1/256, which at a pixel value of 959 gives up to about 3.7 codes of error, far above the half-LSB budget. Q4.12 gives about 0.12.
- Product to u32, `vqrshrn_n_u32(prod, 12)` narrows with rounding and saturation, then `vminq_u16` clamps to 959.
- WB reuses the DG helper, applied to the R and B planes only.

### Demosaic (Malvar-He-Cutler)

- All coefficients are multiples of 0.5. Multiply each table entry (the numerators over 8) by 2 and use `DEMOSAIC_SHIFT = 4`.
- Largest positive coefficient sum across the four kernels: +28 (kA, kC), +24 (kG). Largest negative sum: -12 (kA, kC), -8 (kG).
- Worst case: 28 x 959 = 26,852 and -12 x 959 = -11,508. Both fit s16, so accumulate in s16 in any order.
- Output must stay 16-bit: use `vrshrq_n_s16(acc, 4)`, then `vmaxq_s16(., 0)` and `vminq_s16(., 959)`. Do not use `vqrshrun_n_s16`, which narrows to u8.
- Compute only the output each CFA site needs. The Python model convolves the full frame four times and keeps a quarter of each result.
- Rows come from the interleaved Bayer strip; column taps come from `vextq`.

### CCM

- Q2.13 covers coefficients in the range -4 to +4. Print `ccm` and check the largest absolute value. If any entry exceeds 4, switch to Q3.12 and update `CCM_FRAC`.
- Pixels are loaded as s16 (values are 0..959, so the cast is safe), accumulated in s32, and narrowed with `vqrshrun_n_s32`, which clamps negatives to 0.

### BNR (draft, to be finalised in the BNR step)

- Spatial weights: 25 constants precomputed from `sigma_s`, stored as u8 (Q0.8).
- Range weight: clamp `|diff|` to 127, shift right by 1, and look up 64 u8 weights with `vqtbl4q_u8`. With `sigma_r = 25`, weights are essentially zero beyond about 100.
- Combined weight: `(w_spatial x w_range) >> 8`, u8.
- Filter G only at true G sites.
- Normalise by reciprocal (`vrecpe` plus Newton steps, or a fixed-point reciprocal table), not by division.

### AE and AWB statistics

- AWB `binned_rgb`: `G = (Gb + Gr) / 2`, computed in fixed point as `(Gb + Gr + 1) >> 1` (`vrhaddq_u16`).
- Replace `np.percentile` with a 1024-bin histogram of G on a subsampled grid (scalar code).
- Gains computed from frame N are applied to frame N+1.

### GC

- LUT index is the CCM output, already clamped to 0..959.
- Start with a scalar LUT (960 B stays in L1). Optimise later.

## Layout

| Stage group | Layout | Why |
|---|---|---|
| BLC, DG, WB, BNR, stats | planar (Gb, B, R, Gr) via `vld2q_u16` | per-colour processing |
| Demosaic | interleaved Bayer strip with `vextq` column taps | needs the full mosaic neighbourhood |
| CCM, GC | interleaved RGB via `vld3q` / `vst3q` | per-pixel 3x3 matrix |

- Strip: start with 32 rows plus a 2-row halo per 5x5 stage, and tune with the profiler.
- Rows are 16-byte aligned, with stride padded to a multiple of 8 pixels so the tail needs no special-case loads.

## Process checklist per stage

1. Write the input range.
2. Derive the worst-case range of every intermediate analytically.
3. Compare against the measured range from `golden/*.npy`; if they disagree, one is wrong.
4. Choose the narrowest lane type that holds the range.
5. Choose fractional bits so the worst-case rounding error is below 0.5 LSB of the 10-bit output.
6. Add an assertion in `isp_fixed.py` (for example `assert out.max() <= SAT`).
7. Lock the row in the table above.

## Open items

- [ ] Fill the "Measured range" column from the golden dumps
- [ ] Confirm the largest absolute CCM coefficient (Q2.13 vs Q3.12)
- [ ] Finalise BNR weight formats and the reciprocal method
- [ ] Decide the GC strategy after the scalar LUT is profiled
