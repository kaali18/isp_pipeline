# Green9 Bayer noise reduction on one Cortex-A53

**Green9 uses nine measured green samples spread across a 5×5 patch of the raw Bayer image.** Those samples form a 3×3 square rotated 45° on the green sampling grid. A conventional, axis-aligned 3×3 window in the raw image would select different pixels. The red and blue filters each use 13 samples in both optimized modes.

In the supplied ZCU102 hardware run, Green9 finished all 21 timed repeats within 10 ms. Its median was **9.686 ms** from black-level correction through RGB demosaicing. The corresponding full-frame reference took **20.934 ms**. The 2.16× speedup includes all the pipeline changes described below.

## 1. Which samples enter the filter?

A *tap* is one sample position in the weighted average, including the centre. The input repeats the Bayer pattern `Gb B / R Gr`. At a measured green site, each immediate horizontal or vertical neighbour is red or blue. To supply a green value at such a position, the reference first interpolates green. Diagonal neighbours and positions two pixels away along a row or column already measure green.

Each grid below spans the same five raw rows and five raw columns. **C** is the centre, **G** is another measured green site, **E** is an estimated green value at a red or blue site, and **·** is omitted.

```text
Reference 5×5       Green13             Green9
G E G E G           · · G · ·           · · G · ·
E G E G E           · G E G ·           · G · G ·
G E C E G           G E C E G           G · C · G
E G E G E           · G E G ·           · G · G ·
G E G E G           · · G · ·           · · G · ·

13 measured         9 measured          9 measured
12 estimated        4 estimated         0 estimated
```

- **Reference → Green13.** Keep positions with `|dx| + |dy| ≤ 2`. This removes the four corners and eight positions of the form (±1, ±2) or (±2, ±1).
- **Green13 → Green9.** Remove the four estimated green values at (±1, 0) and (0, ±1). Keep the centre, four diagonals (±1, ±1) and four positions two pixels away at (±2, 0) and (0, ±2).
- **Where the 3×3 interpretation works.** Set `dx = u + v` and `dy = u − v` for `u, v ∈ {−1, 0, 1}`. The resulting nine offsets are exactly Green9. An axis-aligned 3×3 patch would contain only five measured green sites, including its centre.

The row parity `p = y & 1` selects the green columns. Each row holds 320 measured greens, so one horizontal step in that array equals two raw columns. The implementation mirrors coordinates at frame boundaries.

### Red and blue use a different grid

Both optimized modes use this 13-tap diamond on **each separate 320×240 red or blue plane**. Here **S** is a sample of the same colour as the centre. One step in either axis equals two raw pixels, so the outer taps reach four raw pixels away.

```text
· · S · ·
· S S S ·
S S C S S
· S S S ·
· · S · ·
```

The red and blue filters average their own colour values. They use differences in **interpolated green** to choose the weights. Green9 therefore still computes the green guide at red and blue sites. The four omitted estimates affect only the filter at measured green centres.

### How many taps does this remove?

At 640×480, there are 153,600 green, 76,800 red and 76,800 blue sites. Each raw site produces one denoised Bayer value before demosaicing.

| Mode | Green taps | Taps per red or blue site | Average taps per site | Taps per frame |
|---|---:|---:|---:|---:|
| Reference 5×5 | 25 | 25 | 25 | 7,680,000 |
| Green13 | 13 | 13 | 13 | 3,993,600 |
| Green9 | 9 | 13 | 11 | 3,379,200 |

Green9 removes **614,400** tap contributions per frame relative to Green13 and **56%** relative to the reference. These counts describe filter positions. The reference reuses some symmetric weights, and the optimized pipeline also performs guide generation, white balance and demosaicing. Tap counts alone cannot predict execution time.

## 2. How Green9 computes one value

The bilateral filter gives a neighbour less influence as its intensity differs from the centre. For green sites, the measured green value supplies both the guide and the sample. For red or blue sites, the guide supplies the difference and the colour sample contributes to the sum.

The reference uses spatial σ = 2 and range σ = 25, a centre weight of 254, and individual intensity differences to index the weight tables. Both optimized modes use a centre weight of 6 and group guide differences into steps of four. The three tables in `isp_fast.c` are precomputed. The inner loop uses an integer lookup, with no exponential evaluation.

```text
num = 6 × centre_value
den = 6
for each selected neighbour:
    delta = abs(centre_guide − neighbour_guide)
    k = floor((delta + 2) / 4)
    w = table[distance_squared][k] if k < 16 else 0
    num += w × neighbour_value
    den += w
output = floor(num / den)
```

The table entries follow `round(6 × exp(−d²/8 − (4k)²/1250))`. Squared distance `d²` is measured in the grid being filtered. Several entries become zero even before index 16.

| Table | d² | Weights for indices 0 through 15 |
|---|---:|---|
| `near_w` | 1 | 5 5 5 5 4 4 3 3 2 2 1 1 1 1 0 0 |
| `diag_w` | 2 | 5 5 4 4 4 3 3 2 2 2 1 1 1 1 0 0 |
| `far_w` | 4 | 4 4 3 3 3 3 2 2 2 1 1 1 1 0 0 0 |

Green9's green filter uses `diag_w` and `far_w`. Its red and blue filters use all three tables.

### Worked example from the built-in frame

At zero-based column 200, row 200, the sensor value is 164. Subtracting the black level of 64 gives **100**. The following values are after black-level correction at unity digital gain. Positive y points down.

| Position | (dx, dy) | Value | Absolute difference | Index k | Weight | Weighted value |
|---|---|---:|---:|---:|---:|---:|
| Centre | (0, 0) | 100 | 0 | — | 6 | 600 |
| Northwest | (−1, −1) | 92 | 8 | 2 | 4 | 368 |
| Northeast | (+1, −1) | 109 | 9 | 2 | 4 | 436 |
| Southwest | (−1, +1) | 91 | 9 | 2 | 4 | 364 |
| Southeast | (+1, +1) | 97 | 3 | 1 | 5 | 485 |
| North | (0, −2) | 189 | 89 | 22 | 0 | 0 |
| South | (0, +2) | 107 | 7 | 2 | 3 | 321 |
| West | (−2, 0) | 84 | 16 | 4 | 3 | 252 |
| East | (+2, 0) | 89 | 11 | 3 | 3 | 267 |
| **Total** | | | | | **32** | **3,093** |

The north sample is 89 levels brighter than the centre. Index 22 lies outside the lookup table, giving weight zero. Green9 returns **floor(3,093 / 32) = 96**. Green13 adds the estimated north, south, west and east values 123, 94, 76 and 104 with weights 3, 5, 3 and 5. It returns **floor(4,680 / 48) = 97**. The full reference returns **96** at this location. The compiled ARM kernels reproduced these values under emulation. Agreement at one site does not imply identical frames.

## 3. Other changes shared by Green13 and Green9

| Stage | Implementation and effect |
|---|---|
| Black level and digital gain | At the configured unity gain, the NEON unpack step computes `min(959, max(raw − 64, 0))`. It also separates measured green and colour samples. A different gain would require another scaling operation. |
| Automatic white balance | The original histogram method runs on 60 of the 240 Bayer row pairs. The selected pair rotates within each four-pair band. If the sample has no usable pairs, the code retries on the full frame. Set `AWB_STEP=1` to use all pairs. The red output plane temporarily stores the statistics input. |
| Green guide | The same interpolation formula estimates green at colour sites. It uses the centre, four immediate neighbours and four samples two positions away. Green9 retains this guide for red and blue filtering. |
| NEON arithmetic | Eight lanes accumulate weighted values in 16 bits. The maximum 13-tap denominator is 62, so the numerator is at most 62 × 959 = 59,458. For the nine green taps the maximum denominator is 42 and the numerator is at most 40,278. |
| Normalization | The code looks up `floor(65536 / den)`, multiplies in 32 bits and takes the high half. A remainder check adds one when needed. This reproduces integer division exactly for the chosen weights. The approximations occur in sample selection, weight quantization and AWB sampling. |
| Row buffering and white balance | The filter keeps 13 input rows, nine guide rows and five balanced rows. It applies Q12 red or blue gain to each filtered colour row, avoiding a separate whole-frame white balance pass. A gain of 4096 represents 1.0. |
| Demosaicing | The same coefficients and rounding interpolate the two missing channels at each Bayer site. The output contains three 640×480 planes. The benchmark reference uses actual BLC output and processes all 640 columns. |

## 4. Hardware measurements

The UART log from the ZCU102 confirms that the uploaded 614,400-byte frame matched the built-in sample. The application uses one Cortex-A53 core. Each mode records the first run separately, then times 21 repeats of the same frame. The timer covers black-level correction through RGB output. UART transfer, printing and quality checks are outside the interval.

| Mode | First (ms) | Median (ms) | p95 (ms) | Max (ms) | Within 10 ms | Median speedup |
|---|---:|---:|---:|---:|---:|---:|
| Reference 5×5 | 20.851 | 20.934 | 21.133 | 21.478 | 0/21 | 1.00× |
| Green13 | 10.236 | 10.220 | 10.233 | 10.239 | 0/21 | 2.05× |
| Green9 | 9.714 | 9.686 | 9.702 | 9.744 | 21/21 | 2.16× |

**What the four omitted taps saved.** The two optimized modes differ in their green filter. Green9 reduced the median by **0.534 ms (5.23%)** compared with Green13. The complete change from the reference saved **11.248 ms (53.73%)**. Attributing all 11.248 ms to the four omitted taps would overstate their effect.

A separate reference pass measured BLC 0.260 ms, digital gain 0.342 ms, BNR 15.257 ms, AWB 1.609 ms, white balance 0.523 ms and demosaicing 2.956 ms. BNR accounted for approximately 72.8% of that pass. The log provides end-to-end times for the optimized paths, so it cannot isolate their BNR times.

### Image differences and limits

| Mode | Mean absolute error | p99 absolute error | Maximum error | PSNR |
|---|---:|---:|---:|---:|
| Green13 | 1.177 | 8 | 119 | 52.20 dB |
| Green9 | 1.212 | 9 | 119 | 51.85 dB |

Errors cover 921,600 RGB channel values compared with the corrected reference. Peak signal-to-noise ratio (PSNR) uses a peak of 959. For Green9, at least 99% of channel values differed by at most nine levels. The maximum error of 119 shows why local inspection matters. These metrics measure agreement with the reference. Absolute sensor accuracy would require an independent ground truth.

**Decision.** Green9 met the 10 ms target for this test. The slowest timed run left **0.256 ms** of margin. Validate fine detail, sharp colour boundaries, low light, changing illumination and sustained operation on more frames before treating 10 ms as a guaranteed deadline. A full-frame AWB retry can also affect latency.

## 5. Source map and reproduction

All paths are relative to this document in `isp_test_optimisation/docs`.

| Topic | Implementation |
|---|---|
| Mode selection | [isp_fast.h](../src/isp_fast.h#L6) and [isp_fast.c lines 285–309](../src/isp_fast.c#L285) |
| Green13 and Green9 | [isp_fast.c lines 193–231](../src/isp_fast.c#L193). The two wrappers pass 1 or 0 to `filter_green_row`. |
| Red and blue | [isp_fast.c lines 170–191](../src/isp_fast.c#L170) |
| Weights and exact division | [isp_fast.c lines 111–160](../src/isp_fast.c#L111) |
| AWB, unpack and guide | [isp_fast.c lines 40–109](../src/isp_fast.c#L40) |
| Demosaicing | [isp_fast.c lines 233–283](../src/isp_fast.c#L233) |
| Reference weights and taps | [jbf_process.c lines 642–667](../src/jbf_process.c#L642) and [806–865](../src/jbf_process.c#L806) |
| Timer and RGB metrics | [main.c lines 96–201](../src/main.c#L96) |

Run `isp_test_optimisation` on `psu_cortexa53_0` with UART0 at 115200 baud, 8N1. The built-in frame runs automatically. At `hi . send data`, send a 640×480 little-endian uint16 Bayer frame without a header. Confirm the sample match before comparing with the figures above. See [application instructions](../src/README.txt).
