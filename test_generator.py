from pathlib import Path

import cv2
import numpy as np
import rawpy

from isp_fixed import blc_fx, dg_fx, gain_to_q

BASE_DIR = Path(__file__).resolve().parent
TEST_H, TEST_W = 480, 640  # 640x480 downsample of 3456x4608; multiples of 32 for NEON
GAIN = 1.0


def resize_bayer_cv2(bayer, height, width):
    """Resize a Bayer mosaic per CFA plane to preserve GBRG parity."""
    assert height % 2 == 0 and width % 2 == 0
    resized = np.empty((height, width), dtype=np.uint16)
    for r in range(2):
        for c in range(2):
            resized[r::2, c::2] = cv2.resize(
                bayer[r::2, c::2],
                (width // 2, height // 2),
                interpolation=cv2.INTER_NEAREST,
            )
    return resized


def emit(f, name, arr):
    flat = arr.astype(np.uint16).ravel()
    f.write(f"static const uint16_t {name}[{flat.size}] = {{\n")
    for i in range(0, flat.size, 16):
        f.write("    " + ", ".join(str(v) for v in flat[i : i + 16]) + ",\n")
    f.write("};\n\n")


def main():
    with rawpy.imread(str(BASE_DIR / "raw_image.dng")) as raw:
        bayer = raw.raw_image_visible.astype(np.uint16)
        pattern = raw.raw_pattern
        black = raw.black_level_per_channel

    resized = resize_bayer_cv2(bayer, TEST_H, TEST_W)
    bin_path = BASE_DIR / "image.bin"
    resized.astype("<u2").tofile(bin_path)

    # np.savetxt("image.hex", resized.flatten(), fmt="%04X")
    gain_q = int(gain_to_q(GAIN))
    exp_blc = blc_fx(resized, pattern, black)
    exp_dg = dg_fx(exp_blc, gain_q)

    # black level per position, in (0,0) (0,1) (1,0) (1,1) order
    black_pos = [black[pattern[r][c]] for r in range(2) for c in range(2)]

    header_path = BASE_DIR / "test_data.h"
    with open(header_path, "w") as f:
        f.write("#ifndef TEST_DATA_H\n#define TEST_DATA_H\n#include <stdint.h>\n\n")
        f.write(f"#define TEST_H {TEST_H}\n#define TEST_W {TEST_W}\n")
        f.write(f"#define TEST_GAIN_Q {gain_q}\n\n")
        f.write(
            "static const uint16_t TEST_BLACK[4] = {"
            + ", ".join(map(str, black_pos))
            + "};\n\n"
        )
        emit(f, "test_raw", resized)
        emit(f, "test_blc_exp", exp_blc)
        emit(f, "test_dg_exp", exp_dg)
        f.write("#endif\n")

    print(
        f"wrote {header_path.name} and {bin_path.name} ({TEST_H}x{TEST_W}), "
        f"gain_q = {gain_q}, "
        f"raw=[{resized.min()}, {resized.max()}], "
        f"blc=[{exp_blc.min()}, {exp_blc.max()}], "
        f"dg=[{exp_dg.min()}, {exp_dg.max()}]"
    )


if __name__ == "__main__":
    main()
