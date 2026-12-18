/* Receive a whole raw video over UART0, process every frame with
 * isp_neon(), then send all RGB frames back. Use with tools/isp_uart.py.
 *
 *   board: "hi . send data"   (repeated every 2 s until data arrives)
 *   PC:    frame count N (uint32 little-endian), then N raw frames
 *          (640 x 480 little-endian uint16 each, Gb B / R Gr, 614,400 bytes)
 *   board: processes all N frames, prints the time of each, a summary and
 *          the time for the whole video
 *   board: "RGB N 1843200", then N RGB frames, each the R, G and B planes
 *          (640 x 480 little-endian uint16, values 0..959)
 *
 * A frame that cannot be white-balanced (no usable pixels) is sent as black.
 * Only the isp_neon() calls are timed; UART transfer and printing are not.
 */
#include <stdint.h>
#include <string.h>
#include "isp_neon.h"
#include "xil_printf.h"
#include "xtime_l.h"
#include "xuartps.h"

/* Must match --baud of tools/isp_uart.py. */
#ifndef UART_BAUD
#define UART_BAUD 921600
#endif

/* Largest video accepted, in frames (each frame uses 2.4 MB of DDR). */
#ifndef MAX_FRAMES
#define MAX_FRAMES 60
#endif

static XUartPs uart;
static uint16_t src[MAX_FRAMES][ISP_PIXELS] __attribute__((aligned(64)));
static isp_rgb_t dst[MAX_FRAMES] __attribute__((aligned(64)));
static XTime frame_time[MAX_FRAMES];

static int init_uart(void)
{
    XUartPs_Config *cfg = XUartPs_LookupConfig(XPAR_PSU_UART_0_DEVICE_ID);
    if (!cfg || XUartPs_CfgInitialize(&uart, cfg, cfg->BaseAddress) != XST_SUCCESS)
        return XST_FAILURE;
    return XUartPs_SetBaudRate(&uart, UART_BAUD);
}

static XTime now(void)
{
    XTime t;
    __asm__ volatile("dsb sy\n\tisb" : : : "memory");
    XTime_GetTime(&t);
    return t;
}

/* Receive exactly `bytes`. Returns the number received, which is less than
 * `bytes` only if the line stayed silent for 3 seconds. */
static u32 receive(void *buffer, u32 bytes)
{
    u8 *p = buffer;
    u32 got = 0;
    XTime last = now();
    while (got < bytes) {
        u32 count = XUartPs_Recv(&uart, p + got, bytes - got);
        if (count) {
            got += count;
            last = now();
        } else if (now() - last > 3 * (XTime)COUNTS_PER_SECOND) {
            break;
        }
    }
    return got;
}

/* Discard input until the line has been silent for 3 seconds. */
static void drain(void)
{
    u8 junk[64];
    while (receive(junk, sizeof junk) == sizeof junk) { }
}

static void send(const void *buffer, u32 bytes)
{
    const u8 *p = buffer;
    while (bytes) {
        u32 count = XUartPs_Send(&uart, (u8 *)p, bytes);
        p += count;
        bytes -= count;
    }
    while (XUartPs_IsSending(&uart)) { }
}

/* Repeat the prompt every 2 s until data arrives, so the PC script finds
 * it whenever it is started. */
static void prompt_until_data(void)
{
    XTime last = 0;
    for (;;) {
        XTime t = now();
        if (!last || t - last >= 2 * (XTime)COUNTS_PER_SECOND) {
            xil_printf("\r\nUp to %d frames. hi . send data\r\n", MAX_FRAMES);
            last = t;
        }
        if (XUartPs_IsReceiveData(uart.Config.BaseAddress)) return;
    }
}

static void print_ms(XTime ticks)
{
    uint64_t us = (ticks * 1000000ULL + COUNTS_PER_SECOND/2) / COUNTS_PER_SECOND;
    xil_printf("%d.%03d ms", (int)(us / 1000), (int)(us % 1000));
}

int main(void)
{
    if (init_uart() != XST_SUCCESS) {
        xil_printf("UART0 initialization failed.\r\n");
        return XST_FAILURE;
    }
    xil_printf("\r\nGreen9 ISP (NEON), Cortex-A53 #0, 640x480, UART %d baud\r\n", UART_BAUD);

    for (;;) {
        prompt_until_data();

        uint32_t frames = 0;
        if (receive(&frames, sizeof frames) != sizeof frames || frames < 1 || frames > MAX_FRAMES) {
            xil_printf("ERROR frame count %d (must be 1..%d)\r\n", (int)frames, MAX_FRAMES);
            drain();
            continue;
        }
        u32 want = frames * (u32)sizeof src[0];
        u32 got = receive(src, want);
        if (got != want) {
            xil_printf("ERROR received only %d of %d bytes\r\n", (int)got, (int)want);
            drain();
            continue;
        }
        xil_printf("Received %d frames, processing...\r\n", (int)frames);

        /* Process the whole video first; print afterwards. */
        int failed = 0;
        XTime video_start = now();
        for (uint32_t i = 0; i < frames; ++i) {
            XTime start = now();
            int status = isp_neon(src[i], &dst[i]);
            frame_time[i] = now() - start;
            if (status) {
                memset(&dst[i], 0, sizeof dst[i]);
                frame_time[i] = 0;
                ++failed;
            }
        }
        XTime video_time = now() - video_start;

        XTime total = 0, best = 0, worst = 0;
        int done = 0;
        for (uint32_t i = 0; i < frames; ++i) {
            xil_printf("Frame %d: ", (int)i + 1);
            if (!frame_time[i]) {
                xil_printf("no usable pixels for white balance, sent as black\r\n");
                continue;
            }
            print_ms(frame_time[i]);
            xil_printf("\r\n");
            if (!done || frame_time[i] < best) best = frame_time[i];
            if (frame_time[i] > worst) worst = frame_time[i];
            total += frame_time[i];
            ++done;
        }
        if (done) {
            xil_printf("isp_neon over %d frames: average ", done);
            print_ms(total / done);
            xil_printf(", min ");
            print_ms(best);
            xil_printf(", max ");
            print_ms(worst);
            xil_printf(", total ");
            print_ms(total);
            xil_printf("\r\n");
        }
        if (failed) xil_printf("%d frame(s) sent as black\r\n", failed);

        /* Wall time of the whole processing loop, first frame to last. */
        uint64_t fps100 = video_time ? (frames * 100ULL * COUNTS_PER_SECOND + video_time/2) / video_time : 0;
        xil_printf("Whole video: %d frames processed in ", (int)frames);
        print_ms(video_time);
        xil_printf(" (%d.%02d frames per second)\r\n", (int)(fps100 / 100), (int)(fps100 % 100));

        xil_printf("RGB %d %d\r\n", (int)frames, (int)sizeof dst[0]);
        send(dst, frames * (u32)sizeof dst[0]);
    }
}
