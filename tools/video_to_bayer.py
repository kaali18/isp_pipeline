"""Convert 293917.mp4 into 30 consecutive headerless GBRG Bayer frames.

Run with Python 3, NumPy and OpenCV. Each pixel is a 10-bit sample in the
low bits of a little-endian uint16. Each frame occupies 614,400 bytes.
"""

from pathlib import Path

import cv2
import numpy as np


VIDEO = Path(__file__).with_name("293917.mp4")
OUTPUT = VIDEO.with_suffix(".bin")
WIDTH, HEIGHT = 640, 480
SECONDS, SAMPLES_PER_SECOND = 10, 3
BLACK, WHITE = 64, 1023


def make_lut():
    """Approximate linear sensor intensities by undoing an sRGB transfer curve."""
    v = np.arange(256) / 255.0
    linear = np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4)
    return np.floor(BLACK + linear * (WHITE - BLACK) + 0.5).astype("<u2")


def to_bayer(frame, lut):
    # Center-crop to 4:3 before resizing so the image keeps its proportions.
    h, w = frame.shape[:2]
    crop_w = min(w, h * WIDTH // HEIGHT)
    crop_h = min(h, w * HEIGHT // WIDTH)
    x, y = (w - crop_w) // 2, (h - crop_h) // 2
    crop = frame[y:y + crop_h, x:x + crop_w]
    bgr = cv2.resize(crop, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)

    # OpenCV channels are B=0, G=1, R=2. Keep one channel per pixel.
    raw = np.empty((HEIGHT, WIDTH), dtype="<u2")
    raw[0::2, 0::2] = lut[bgr[0::2, 0::2, 1]]  # G
    raw[0::2, 1::2] = lut[bgr[0::2, 1::2, 0]]  # B
    raw[1::2, 0::2] = lut[bgr[1::2, 0::2, 2]]  # R
    raw[1::2, 1::2] = lut[bgr[1::2, 1::2, 1]]  # G
    return raw


def sample_video(path):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open {path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps < SAMPLES_PER_SECOND:
            raise RuntimeError(f"Invalid or too low frame rate: {fps}")

        lut = make_lut()
        count = SECONDS * SAMPLES_PER_SECOND
        frames = np.empty((count, HEIGHT, WIDTH), dtype="<u2")
        source_index = -1
        for i in range(count):
            # At 30 fps this selects frames 0, 10, 20, ... 290.
            target = round(i * fps / SAMPLES_PER_SECOND)
            while source_index < target:
                if not cap.grab():
                    raise RuntimeError(f"Video ended before frame {target}")
                source_index += 1
            ok, frame = cap.retrieve()
            if not ok:
                raise RuntimeError(f"Cannot decode frame {target}")
            frames[i] = to_bayer(frame, lut)
        return frames
    finally:
        cap.release()


if __name__ == "__main__":
    frames = sample_video(VIDEO)
    frames.tofile(OUTPUT)
    print(f"Wrote {len(frames)} frames to {OUTPUT} ({frames.nbytes:,} bytes)")
