#ifndef ISP_NEON_H
#define ISP_NEON_H

#include <stdint.h>
#include "isp_fmt.h"

/* Scalar C reference implementations */
void blc_scalar(const uint16_t *src, uint16_t *dst, int height, int width,
                const uint16_t black[4]);
void dg_scalar(const uint16_t *src, uint16_t *dst, int count, uint16_t gain_q);

/* ARM NEON SIMD implementations */
void blc_neon(const uint16_t *src, uint16_t *dst, int height, int width,
              const uint16_t black[4]);
void dg_neon(const uint16_t *src, uint16_t *dst, int count, uint16_t gain_q);

#endif /* ISP_NEON_H */
