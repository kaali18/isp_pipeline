#ifndef ISP_STAGES_H
#define ISP_STAGES_H
#include <stdint.h>


void blc_neon  (const uint16_t *in, uint16_t *out, int h, int w, const uint16_t black[4]);


void dg_neon  (const uint16_t *in, uint16_t *out, int n, uint16_t gain_q);

#endif
