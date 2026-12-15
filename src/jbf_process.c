 */
#include <arm_neon.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define R        2     /* window radius, 5x5 */
#define LUT_N    128    /* range table size, weight is 0 beyond ~90 for sigma_r = 25 */


static uint8_t      range_lut[LUT_N];
static uint8_t      spatial_w[2 * R + 1][2 * R + 1];   /* [dy+R][dx+R] */
static uint8x16x4_t lut_lo, lut_hi;                    /* entries 0..63 and 64..127 */

void bnr_lut(int sigma_r, int sigma_s)
{
    /* range LUT */
    for (int i = 0; i < LUT_N; i++) {
        float x = (float)i / (float)sigma_r;
        range_lut[i] = (uint8_t)(expf(-0.5f * x * x) * 255.0f + 0.5f);
    }

    /* spatial weights */
    for (int dy = -R; dy <= R; dy++) {
        for (int dx = -R; dx <= R; dx++) {
            float x = sqrtf((float)(dx * dx + dy * dy)) / (float)sigma_s;
            spatial_w[dy + R][dx + R] = (uint8_t)(expf(-0.5f * x * x) * 255.0f + 0.5f);
        }
    }
    

    /* LUT vectors */
    lut_lo = (uint8x16x4_t){vld1q_u8(range_lut + 0),vld1q_u8(range_lut + 16),vld1q_u8(range_lut + 32),vld1q_u8(range_lut + 48)};
    lut_hi = (uint8x16x4_t){vld1q_u8(range_lut + 64),vld1q_u8(range_lut + 80),vld1q_u8(range_lut + 96),vld1q_u8(range_lut + 112)};
}



static inline int mirror(int i, int n){
    if (i<0) return -i;
    if (i>=n) return 2*n-i-2;
    return i;
}

static void pad_row(uint16_t *dst, const uint16_t *src, int width){
    uint16_t *d = dst+R;
    int x = 0;
    for (; x+8 <= width; x+=8) {
        vst1q_u16(d+x, vld1q_u16(src+x));
    }
    for (; x < width; x++) {
        d[x] = src[x]; 
    }

    for (int k = 1; k<=R; k++){
        d[-k] = src[mirror(-k, width)];
        d[width-1+k] = src[mirror(width-1+k, width)];
    }
}

static void pad_image(uint16_t *dst, const uint16_t *src, int height, int width){
    for (int y = 0; y<height; y++){
        pad_row(dst + (size_t)(y+R)*(size_t)(width+2*R), src + (size_t)(y+R)*(size_t)width, width);
    }
    for (int k = 1; k<=R; k++){
        memcpy(dst - (size_t)(R-k)*(size_t)(width+2*R),dst + (size_t)(R+mirror(-k, height))*(size_t)(width+2*R),(size_t)(width+2*R)*sizeof(uint16_t));
        memcpy(dst + (size_t)(R+height-1+k)*(size_t)(width+2*R),dst + (size_t)(R+mirror(height-1+k, height))*(size_t)(width+2*R), (size_t)(width+2*R)*sizeof(uint16_t));
    }
}

void jbf_neon(const uint16_t *src, const uint16_t *guide,uint16_t *dst, int sigma_s, int sigma_r, int sat,int height, int width){
    bnr_lut(sigma_r, sigma_s);
    stride = ((width + 15) & ~15)+2*R;
    uint16_t *src_pad = malloc((size_t)(height+2*R)* stride *sizeof(uint16_t));
    uint16_t *guide_pad = malloc((size_t)(height+2*R)* stride *sizeof(uint16_t));
    pad_image(src_pad, src, height, width);
    pad_image(guide_pad, guide, height, width);
    for (int y = 0; y<height; y++){
        for (int x = 0; x<width; x+=8){
            uint16x8_t vguide_pad = vld1q_u16(guide_pad + (size_t)(y+R)*(size_t)stride + (size_t)(x+R));
    if(sat>LUT_N-1) sat = LUT_N-1;
    const uint16x8_t vsat = vdupq_n_u16((uint16_t)sat);
    for (int dy = -R; dy <= R; dy++) {
        for (int dx = -R; dx <= R; dx++) {
            uint16x8_t vw_s = vld1q_u16(spatial_w[dy + R][dx + R]);
            //using padded image to plat nb values of image in joint bilateral filter
            uint16x8_t vguide = vld1q_u16(guide_pad + (size_t)(dy + R) * (size_t)(width + 2 * R) + (size_t)(dx + R));
            uint16x8_t vsrc = vld1q_u16(src_pad + (size_t)(dy + R) * (size_t)(width + 2 * R) + (size_t)(dx + R));
            uint16x8_t vdiff = vabdq_u16(vguide, vguide_pad);
            vdiff = vminq_u16(vdiff, vsat);
            uint8x8 idx8 = vqmovn_u16(vdiff);
            uint8x16_t idx = vcombine_u8(idx8, idx8);

            uint16x8_t vweight_range = vorrq_u16(vtbl4_u8(lut_lo, idx), vtbl4_u8(lut_hi, vsubq_u8(idx, vdupq_n_u8(64))));
            uint16x8_t vweight = vmulq_u16(vweight_range, vw_s);
            return vmulq_u16(vsrc, vweight)/vweight;
        }
    }
}
free(src_pad);
free(guide_pad);
    