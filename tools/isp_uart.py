#!/usr/bin/env python3
"""Send a whole raw video to the board, get all processed RGB frames back.

Works with isp_test_optimisation (src/main.c). Needs pyserial.

  python3 isp_uart.py /dev/ttyUSB0 293917.bin 293917_rgb.bin
  python3 isp_uart.py /dev/ttyUSB0 293917.bin 293917_rgb.bin --video 293917_rgb.mp4 --fps 3

Input .bin : raw frames one after another, each 640 x 480 little-endian
             uint16 (614,400 bytes), Bayer Gb B / R Gr, black level 64.
             Up to 60 frames (MAX_FRAMES in main.c).
Output .bin: the processed frames in the same order, each the R, G and B
             planes of 640 x 480 little-endian uint16 (values 0..959,
             1,843,200 bytes per frame).
--video    : also write a video (needs NumPy and OpenCV, see rgb_to_video.py).

All frames are sent in one go; the board stores them, processes them back to
back, prints the time of each frame, then sends all RGB frames back.

Close any other serial terminal (GtkTerm, Vitis terminal) on the port first.
Start the board application and this script in either order.
"""
import argparse
import os
import struct
import sys
import time

import serial

W, H = 640, 480
RAW_BYTES = W * H * 2
RGB_BYTES = W * H * 2 * 3
PROMPT = b'hi . send data'


def read_line(port):
    line = bytearray()
    while True:
        b = port.read(1)
        if not b:
            continue
        if b == b'\n':
            return bytes(line).rstrip(b'\r')
        line += b


def progress(label, done, total, t0):
    rate = done / max(time.time() - t0, 1e-6)
    left = (total - done) / rate if rate else 0
    sys.stdout.write(f'\r  {label}: {100 * done // total:3d}%  {done:,} / {total:,} bytes'
                     f'  ({time.time() - t0:4.0f} s, ~{left:4.0f} s left)   ')
    sys.stdout.flush()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('port', help='serial port, e.g. /dev/ttyUSB0')
    ap.add_argument('input', help='raw video .bin (N x 614,400 bytes)')
    ap.add_argument('output', help='RGB output .bin')
    ap.add_argument('--baud', type=int, default=921600, help='must match UART_BAUD in main.c (default 921600)')
    ap.add_argument('--frames', type=int, help='send only the first N frames')
    ap.add_argument('--video', metavar='FILE', help='also write a video (.mp4 or .avi)')
    ap.add_argument('--fps', type=float, default=3, help='video frame rate (default 3: 30 frames = 10 s)')
    a = ap.parse_args()

    size = os.path.getsize(a.input)
    if size == 0 or size % RAW_BYTES:
        sys.exit(f'{a.input}: {size:,} bytes is not a whole number of {RAW_BYTES:,}-byte frames')
    frames = size // RAW_BYTES
    if a.frames:
        frames = min(frames, a.frames)
    with open(a.input, 'rb') as f:
        raw = f.read(frames * RAW_BYTES)

    up, down = frames * RAW_BYTES * 10 / a.baud, frames * RGB_BYTES * 10 / a.baud
    print(f'{frames} frames at {a.baud} baud: about {up / 60:.1f} min up + {down / 60:.1f} min down')

    with serial.Serial(a.port, a.baud, timeout=1) as port:
        print('Waiting for the board prompt (run the application if it is not running)...')
        while True:
            line = read_line(port)
            if line:
                print('board>', line.decode(errors='replace'))
            if PROMPT in line:
                break

        port.write(struct.pack('<I', frames))
        t0 = time.time()
        step = 16384
        for i in range(0, len(raw), step):
            port.write(raw[i:i + step])
            progress('sending raw video ', min(i + step, len(raw)), len(raw), t0)
        port.flush()
        print()

        times, whole = [], None
        while True:
            line = read_line(port)
            text = line.decode(errors='replace')
            if line:
                print('board>', text)
            if line.startswith(b'ERROR'):
                sys.exit('The board reported an error; check the baud rate and the port, then try again.')
            if text.startswith('Frame ') and text.endswith(' ms'):
                times.append(float(text.split(':')[1].split('ms')[0]))
            if text.startswith('Whole video:'):
                whole = text
            if line.startswith(b'RGB '):
                n, per = map(int, line.split()[1:3])
                if n != frames or per != RGB_BYTES:
                    sys.exit(f'unexpected reply: {text}')
                break

        total = frames * RGB_BYTES
        t0 = time.time()
        with open(a.output, 'wb') as out:
            got = 0
            while got < total:
                chunk = port.read(min(65536, total - got))
                out.write(chunk)
                got += len(chunk)
                progress('receiving RGB video', got, total, t0)
        print()

    print(f'\nSaved {frames} RGB frames to {a.output} ({total:,} bytes)')
    if times:
        print(f'isp_neon per frame: average {sum(times) / len(times):.3f} ms, '
              f'min {min(times):.3f} ms, max {max(times):.3f} ms')
    if whole:
        print(whole)

    if a.video:
        try:
            import rgb_to_video
            rgb_to_video.convert(a.output, a.video, a.fps)
        except ImportError as e:
            here = os.path.dirname(os.path.abspath(__file__))
            print(f'\nNo video written ({e}). Convert the .bin with a Python that has NumPy and OpenCV:\n'
                  f'  python3 {os.path.join(here, "rgb_to_video.py")} {a.output} {a.video} --fps {a.fps:g}')


if __name__ == '__main__':
    main()
