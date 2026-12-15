#include <stdio.h>
#include <stdint.h>

#include "isp_fmt.h"
#include "isp_neon.h"
#include "test_data.h"

#define TEST_PIXELS (TEST_H * TEST_W)

static int check_arrays(const char *label, const uint16_t *got,
                        const uint16_t *exp, int count)
{
    int mismatches = 0;
    uint16_t max_err = 0;

    for (int i = 0; i < count; i++) {
        uint16_t diff = got[i] > exp[i] ? (uint16_t)(got[i] - exp[i])
                                        : (uint16_t)(exp[i] - got[i]);
        if (diff > 0) {
            if (mismatches == 0) {
                printf("FAIL %s: first mismatch at idx=%d got=%u exp=%u\n",
                       label, i, got[i], exp[i]);
            }
            mismatches++;
            if (diff > max_err) {
                max_err = diff;
            }
        }
    }

    if (mismatches == 0) {
        printf("PASS %s: %d pixels matched bit-exact (max_err=0)\n", label, count);
        return 0;
    }

    printf("FAIL %s: %d/%d mismatches (max_err=%u)\n",
           label, mismatches, count, max_err);
    return 1;
}

static int check_edge_cases(void)
{
    const uint16_t black[4] = {64, 65, 66, 67};
    /* 2x19 odd-width frame: exercises 16-px NEON body + 3-px scalar tail */
    uint16_t raw[38];
    uint16_t blc_s[38], blc_n[38];
    uint16_t dg_s[38], dg_n[38];

    for (int i = 0; i < 38; i++) {
        raw[i] = (uint16_t)(50 + i * 26); /* spans below black up to 1012 */
    }
    raw[0] = 0;
    raw[1] = 65;
    raw[37] = 1023;

    blc_scalar(raw, blc_s, 2, 19, black);
    dg_scalar(blc_s, dg_s, 38, 32768); /* 8.0x gain -> tests SAT clamping */

#ifdef USE_NEON
    blc_neon(raw, blc_n, 2, 19, black);
    dg_neon(blc_n, dg_n, 38, 32768);
    if (check_arrays("blc_neon edge/tail", blc_n, blc_s, 38) != 0) {
        return 1;
    }
    if (check_arrays("dg_neon edge/tail (8.0x)", dg_n, dg_s, 38) != 0) {
        return 1;
    }
#else
    (void)blc_n;
    (void)dg_n;
    if (blc_s[0] != 0 || blc_s[1] != 0 || dg_s[37] != SAT) {
        printf("FAIL scalar edge cases\n");
        return 1;
    }
    printf("PASS scalar edge cases (0-sat, SAT=%u clamp)\n", SAT);
#endif
    return 0;
}

int main(void)
{
    static uint16_t blc_buf[TEST_PIXELS];
    static uint16_t dg_buf[TEST_PIXELS];
    int fail = 0;

    blc_scalar(test_raw, blc_buf, TEST_H, TEST_W, TEST_BLACK);
    fail |= check_arrays("blc_scalar vs test_blc_exp", blc_buf, test_blc_exp, TEST_PIXELS);

    dg_scalar(blc_buf, dg_buf, TEST_PIXELS, TEST_GAIN_Q);
    fail |= check_arrays("dg_scalar vs test_dg_exp", dg_buf, test_dg_exp, TEST_PIXELS);

#ifdef USE_NEON
    static uint16_t blc_neon_buf[TEST_PIXELS];
    static uint16_t dg_neon_buf[TEST_PIXELS];

    blc_neon(test_raw, blc_neon_buf, TEST_H, TEST_W, TEST_BLACK);
    fail |= check_arrays("blc_neon vs test_blc_exp", blc_neon_buf, test_blc_exp, TEST_PIXELS);

    dg_neon(blc_neon_buf, dg_neon_buf, TEST_PIXELS, TEST_GAIN_Q);
    fail |= check_arrays("dg_neon vs test_dg_exp", dg_neon_buf, test_dg_exp, TEST_PIXELS);
#endif

    fail |= check_edge_cases();
    return fail ? 1 : 0;
}
