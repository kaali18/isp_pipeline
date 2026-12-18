Green9 ISP pipeline (NEON) on one ZCU102 Cortex-A53

Files
  isp_neon.h   API: isp_neon(src, dst), isp_rgb_t, ISP_WIDTH/HEIGHT/PIXELS
  isp_neon.c   the pipeline (Green9, NEON SIMD, single core)
  lscript.ld   linker script
  main.c       UART frame loop: receive, time isp_neon(), send RGB back
  ../tools/isp_uart.py      PC script: sends the raw video, saves the RGB .bin
  ../tools/rgb_to_video.py  PC script: RGB .bin -> .mp4 video

Using the function

  #include "isp_neon.h"

  static uint16_t  src[ISP_PIXELS];   /* 640 x 480 raw Bayer frame   */
  static isp_rgb_t dst;               /* dst.r, dst.g, dst.b planes  */

  if (isp_neon(src, &dst) != 0) { /* no usable pixels for white balance */ }

  Input : 640 x 480 uint16, Bayer Gb B / R Gr (row 0 = Gb B), 10-bit,
          black level 64.
  Output: three 640 x 480 uint16 planes R, G, B, values 0..959.
  Stages: AWB statistics, black level, green guide, bilateral noise filter
          (13 taps red/blue, 9 taps green) with white balance, demosaic.
  Time  : about 8.3 ms per frame on one A53 core at 1.2 GHz.

  isp_neon() keeps internal static line buffers (about 40 KB), so call it
  from one thread at a time. src and dst must not overlap.

Running a video (whole clip in one go)

1. Put the frames one after another in one raw file: 640 x 480
   little-endian uint16 per frame, no header, 614,400 bytes per frame.
   Up to 60 frames (MAX_FRAMES in main.c); 30 frames = 18,432,000 bytes.
2. Build and run isp_test_optimisation on psu_cortexa53_0 from Vitis.
3. Close GtkTerm / the Vitis serial terminal (the script needs the port)
   and run on the PC (pyserial needed):

     python3 isp_uart.py /dev/ttyUSB0 293917.bin 293917_rgb.bin --video 293917_rgb.mp4

   Start the board application and the script in either order. The board
   repeats "hi . send data" every 2 s until data arrives.

What happens:
  - the script sends the frame count and all raw frames in one transfer;
  - the board stores the whole clip in DDR, then runs isp_neon() on every
    frame back to back and prints the time of each frame and the average,
    min, max and total;
  - the board sends all RGB frames back in one transfer and the script
    writes them to one .bin file, then makes the video.

Output .bin: the frames in input order, 1,843,200 bytes each: R plane,
G plane, B plane, 640 x 480 little-endian uint16, values 0..959. A frame
the board cannot white-balance (all black or saturated) is sent as black.

Video: --video needs NumPy and OpenCV in the Python that runs the script.
If they are missing, the script still saves the .bin and prints the
command to convert it later, for example with the tools/venv Python:

     venv/bin/python rgb_to_video.py 293917_rgb.bin 293917_rgb.mp4 --fps 3

The default 3 fps matches 30 frames taken from a 10 s clip. The ISP output
is linear (no gamma stage), so the video applies the sRGB display curve;
--linear skips it. The .bin always holds the unmodified ISP output.

Only the isp_neon() calls are timed. UART transfer and printing are
outside the timer.

Transfer time
At 921600 baud (default on both sides) 30 frames take about 3.3 min to
send and 10 min to receive. If the board reports "ERROR received only ..."
the line is losing bytes: build with -DUART_BAUD=115200 and run the script
with --baud 115200 (about 27 + 80 min for 30 frames).

The previous sources (reference pipeline, previous kernel, Green13,
comparison and profiling code) are in ../backup_before_cleanup.
