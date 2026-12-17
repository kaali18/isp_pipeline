#ifndef ISP_STAGES_H
#define ISP_STAGES_H
#include <stdint.h>


void blc_neon  (const uint16_t *in, uint16_t *out, int h, int w, const uint16_t black[4]);


void dg_neon  (const uint16_t *in, uint16_t *out, int n, uint16_t gain_q);

//int jbf_neon(const uint16_t *src, const uint16_t *guide,uint16_t *dst, int win, int sigma_s, int sigma_r, int sat,int height, int width);
int jbf_neon(const uint16_t *src, const uint16_t *guide,uint16_t *dst, int sigma_s, int sigma_r, int sat,int height, int width);
void pad_image(uint16_t *dst, const uint16_t *src, int height, int width, int stride);
void pad_row(uint16_t *dst, const uint16_t *src, int width, int stride);
void bnr_lut(int sigma_r, int sigma_s);
void mirror(int i, int n);
void convolve(const uint16_t *src, const uint16_t *kernel, uint16_t *dst, int height, int width);
int bilateral_filter(const uint16_t *src, uint16_t *dst, uint16_t sigma_s, uint16_t sigma_r, int height, int width, uint16_t sat);
int demosaic_neon(const uint16_t *src, uint16_t *r_out, uint16_t *g_out, uint16_t *b_out, int height, int width);
int awb_grey(const uint16_t *dg, int height, int width, uint16_t *r_gain, uint16_t *b_gain);
void wb_neon(const uint16_t *src, uint16_t *dst, int height, int width, uint16_t r_gain_q, uint16_t b_gain_q);
#endif
