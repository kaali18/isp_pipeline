#!/usr/bin/env python3
"""Turn the RGB .bin from isp_uart.py into a video file. Needs NumPy and OpenCV.

  python3 rgb_to_video.py 293917_rgb.bin 293917_rgb.mp4 --fps 3

Input: frames one after another, each the R, G and B planes of 640 x 480
little-endian uint16 (values 0..959, 1,843,200 bytes per frame).

The ISP output is linear light (there is no gamma stage in the pipeline), so
for viewing the video applies the standard sRGB display curve. --linear
writes the values only scaled to 0..255. The .bin itself is not changed.
"""
import argparse
import os
import sys

import cv2
import numpy as np

W, H = 640, 480
PIX = W * H
RGB_BYTES = PIX * 2 * 3
SAT = 959


def display_lut(linear):
    v = np.arange(1024, dtype=np.float64).clip(0, SAT) / SAT
    if not linear:
        v = np.where(v <= 0.0031308, 12.92 * v, 1.055 * v ** (1 / 2.4) - 0.055)
    return np.round(v * 255).astype(np.uint8)


def convert(src, out, fps, linear=False):
    size = os.path.getsize(src)
    if size == 0 or size % RGB_BYTES:
        sys.exit(f'{src}: {size:,} bytes is not a whole number of {RGB_BYTES:,}-byte RGB frames')
    frames = size // RGB_BYTES
    fourcc = cv2.VideoWriter_fourcc(*('MJPG' if out.lower().endswith('.avi') else 'mp4v'))
    writer = cv2.VideoWriter(out, fourcc, fps, (W, H))
    if not writer.isOpened():
        sys.exit(f'OpenCV cannot write {out}; try a .avi file name instead')
    lut = display_lut(linear)
    with open(src, 'rb') as f:
        for _ in range(frames):
            planes = np.frombuffer(f.read(RGB_BYTES), dtype='<u2').reshape(3, H, W)
            planes = np.minimum(planes, 1023)
            bgr = np.dstack((lut[planes[2]], lut[planes[1]], lut[planes[0]]))
            writer.write(bgr)
    writer.release()
    print(f'Wrote {out}: {frames} frames at {fps} fps ({frames / fps:.1f} s)')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('input', help='RGB .bin from isp_uart.py')
    ap.add_argument('output', help='video file (.mp4 or .avi)')
    ap.add_argument('--fps', type=float, default=3, help='frames per second (default 3: 30 frames = 10 s)')
    ap.add_argument('--linear', action='store_true', help='no display gamma, only scale 0..959 to 0..255')
    a = ap.parse_args()
    convert(a.input, a.output, a.fps, a.linear)


if __name__ == '__main__':
    main()
