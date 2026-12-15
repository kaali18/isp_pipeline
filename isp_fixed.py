from pathlib import Path
import numpy as np

from isp_pipeline import ISPPipeline

# Fixed-point constants (must match fxp_spec.md)
SAT = 959             # white_level (1023) - black_level (64)
GAIN_FRAC = 12        # Q4.12 (u16), used by DG and WB
CCM_FRAC = 13         # Q2.13 (s16), used by CCM
DEMOSAIC_SHIFT = 4    # Malvar-He-Cutler shift, used by Demosaic
GAMMA_LUT_SIZE = 960  # sRGB OETF LUT size (0..SAT), used by GC


def gain_to_q(gain):
    """Convert a floating-point gain to Q4.12 uint16."""
    q = round(float(gain) * (1 << GAIN_FRAC))
    assert 0 <= q <= 0xFFFF, f"Gain {gain} out of u16 Q4.{GAIN_FRAC} range: {q}"
    return np.uint16(q)


def blc_fx(bayer, pattern, black, sat=SAT):
    """Black level correction: per-parity saturating subtract (vqsubq_u16)."""
    bayer_i32 = np.asarray(bayer, dtype=np.int32)
    out = np.empty(bayer_i32.shape, dtype=np.uint16)
    for r in range(2):
        for c in range(2):
            offset = int(black[pattern[r][c]])
            out[r::2, c::2] = np.maximum(bayer_i32[r::2, c::2] - offset, 0).astype(np.uint16)
    if out.size:
        assert out.max() <= sat, f"BLC output max {out.max()} exceeds SAT={sat}"
    return out


def dg_fx(img, gain_q, sat=SAT):
    """Digital gain: Q4.12 multiply, round-half-up shift (vqrshrn), clamp to SAT."""
    img_i64 = np.asarray(img, dtype=np.int64)
    gain_i64 = np.asarray(gain_q, dtype=np.int64)
    out = (img_i64 * gain_i64 + (1 << (GAIN_FRAC - 1))) >> GAIN_FRAC
    out = np.clip(out, 0, sat).astype(np.uint16)
    if out.size:
        assert out.max() <= sat, f"DG output max {out.max()} exceeds SAT={sat}"
    return out


def _compare_stages():
    isp = ISPPipeline("raw_image.dng")
    assert isp.sat == SAT, f"DNG SAT {isp.sat} != SAT constant {SAT}"

    golden_dir = Path("golden")
    blc_golden_path = golden_dir / "blc.npy"
    dg_golden_path = golden_dir / "dg.npy"

    if blc_golden_path.exists():
        blc_ref = np.load(blc_golden_path)
        blc_src = str(blc_golden_path)
    else:
        blc_ref = isp.blc()
        blc_src = "ISPPipeline.blc() (golden/blc.npy not found)"

    blc_out = blc_fx(isp.bayer, isp.pattern, isp.black)
    assert np.array_equal(blc_out, blc_ref), "BLC fixed-point output does not match reference"
    print(
        f"BLC vs {blc_src}: exact match, "
        f"range=[{blc_out.min()}, {blc_out.max()}], dtype={blc_out.dtype}"
    )

    # Compare DG across all configured gains (and golden/dg.npy if present)
    if dg_golden_path.exists():
        dg_ref = np.load(dg_golden_path)
        idx = isp.auto_gain_index(blc_ref, isp.gain_array, isp.target_ratio * SAT)
        gain = isp.gain_array[idx]
        gain_q = gain_to_q(gain)
        dg_out = dg_fx(blc_out, gain_q)
        diff = np.abs(dg_ref.astype(np.int32) - dg_out.astype(np.int32))
        assert diff.max() <= 1, f"DG max diff {diff.max()} > 1 LSB vs {dg_golden_path}"
        print(
            f"DG (gain={gain}, gain_q={gain_q}) vs {dg_golden_path}: "
            f"max_diff={diff.max()}, diff_pixels={(diff > 0).sum()}, "
            f"range=[{dg_out.min()}, {dg_out.max()}]"
        )

    for gain in isp.gain_array:
        dg_ref = isp.digital_gain(blc_ref, gain, SAT)
        gain_q = gain_to_q(gain)
        dg_out = dg_fx(blc_out, gain_q)
        diff = np.abs(dg_ref.astype(np.int32) - dg_out.astype(np.int32))
        assert diff.max() <= 1, f"DG max diff {diff.max()} > 1 LSB for gain={gain}"
        print(
            f"DG (gain={gain}, gain_q={gain_q}) vs ISPPipeline.digital_gain: "
            f"max_diff={diff.max()}, diff_pixels={(diff > 0).sum()}, "
            f"range=[{dg_out.min()}, {dg_out.max()}]"
        )


if __name__ == "__main__":
    _compare_stages()
