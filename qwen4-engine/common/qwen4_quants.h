#ifndef QWEN4_QUANTS_H
#define QWEN4_QUANTS_H

#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>
#include "iq_tables.h"

// GGML type IDs matching llama.cpp
enum q4_ggml_type {
    Q4_GGML_F32     = 0,
    Q4_GGML_F16     = 1,
    Q4_GGML_Q4_0    = 2,
    Q4_GGML_Q8_0    = 8,
    Q4_GGML_Q2_K    = 10,
    Q4_GGML_Q3_K    = 11,
    Q4_GGML_Q4_K    = 12,
    Q4_GGML_Q5_K    = 13,
    Q4_GGML_Q6_K    = 14,
    Q4_GGML_IQ2_XXS = 16,
    Q4_GGML_IQ4_NL  = 20,
    Q4_GGML_BF16    = 30,
    Q4_GGML_Q1_0    = 41,
};

static inline float q4_fp16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &out, 4);
    return f;
}

static inline uint16_t q4_f32_to_fp16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x1000u) >> 13));
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
}

static inline float q4_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline size_t q4_ggml_block_size(int type) {
    switch (type) {
        case Q4_GGML_F32:     return 1;
        case Q4_GGML_F16:     return 1;
        case Q4_GGML_BF16:    return 1;
        case Q4_GGML_Q4_0:    return 32;
        case Q4_GGML_Q8_0:    return 32;
        case Q4_GGML_IQ4_NL:  return 32;
        case Q4_GGML_Q1_0:    return 128;
        case Q4_GGML_Q2_K:    return 256;
        case Q4_GGML_Q4_K:    return 256;
        case Q4_GGML_Q5_K:    return 256;
        case Q4_GGML_IQ2_XXS: return 256;
        default: return 0;
    }
}

static inline size_t q4_ggml_type_bytes(int type) {
    switch (type) {
        case Q4_GGML_F32:     return 4;
        case Q4_GGML_F16:     return 2;
        case Q4_GGML_BF16:    return 2;
        case Q4_GGML_Q4_0:    return 18;
        case Q4_GGML_Q8_0:    return 34;
        case Q4_GGML_IQ4_NL:  return 18;
        case Q4_GGML_Q1_0:    return 18;  // 2B fp16 d + 16B qs (128 bits)
        case Q4_GGML_Q2_K:    return 84;  // 16B scales + 64B qs + 2B d + 2B dmin
        case Q4_GGML_Q4_K:    return 144; // 2B d + 2B dmin + 12B scales + 128B qs
        case Q4_GGML_Q5_K:    return 176; // 2B d + 2B dmin + 12B scales + 32B qh + 128B qs
        case Q4_GGML_IQ2_XXS: return 66;  // 2B d + 64B qs
        default: return 0;
    }
}

static inline size_t q4_ggml_row_bytes(int type, size_t n_elems) {
    size_t bs = q4_ggml_block_size(type);
    return (n_elems / bs) * q4_ggml_type_bytes(type);
}

static inline void q4_get_scale_min_k4(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >>  4) | ((q[j - 0] >> 6) << 4);
    }
}

// Exact bit-compatible row dequantization matching llama.cpp ggml-quants.c
static inline void q4_dequant_row(int type, const void * src, float * dst, size_t k) {
    const uint8_t * p = (const uint8_t *) src;
    switch (type) {
        case Q4_GGML_F32:
            memcpy(dst, src, k * sizeof(float));
            return;
        case Q4_GGML_F16: {
            const uint16_t * h = (const uint16_t *) src;
            for (size_t i = 0; i < k; ++i) dst[i] = q4_fp16_to_f32(h[i]);
            return;
        }
        case Q4_GGML_BF16: {
            const uint16_t * b = (const uint16_t *) src;
            for (size_t i = 0; i < k; ++i) dst[i] = q4_bf16_to_f32(b[i]);
            return;
        }
        case Q4_GGML_Q8_0: {
            size_t nb = k / 32;
            for (size_t i = 0; i < nb; ++i, p += 34) {
                uint16_t dh; memcpy(&dh, p, 2);
                float d = q4_fp16_to_f32(dh);
                const int8_t * qs = (const int8_t *)(p + 2);
                for (int j = 0; j < 32; ++j) dst[i*32 + j] = qs[j] * d;
            }
            return;
        }
        case Q4_GGML_Q4_0: {
            size_t nb = k / 32;
            for (size_t i = 0; i < nb; ++i, p += 18) {
                uint16_t dh; memcpy(&dh, p, 2);
                float d = q4_fp16_to_f32(dh);
                const uint8_t * qs = p + 2;
                for (int j = 0; j < 16; ++j) {
                    int x0 = (qs[j] & 0x0F) - 8;
                    int x1 = (qs[j] >> 4) - 8;
                    dst[i*32 + j]      = x0 * d;
                    dst[i*32 + j + 16] = x1 * d;
                }
            }
            return;
        }
        case Q4_GGML_IQ4_NL: {
            size_t nb = k / 32;
            for (size_t i = 0; i < nb; ++i, p += 18) {
                uint16_t dh; memcpy(&dh, p, 2);
                float d = q4_fp16_to_f32(dh);
                const uint8_t * qs = p + 2;
                for (int j = 0; j < 16; ++j) {
                    dst[i*32 + j]      = d * (float)kvalues_iq4nl[qs[j] & 0x0F];
                    dst[i*32 + j + 16] = d * (float)kvalues_iq4nl[qs[j] >> 4];
                }
            }
            return;
        }
        case Q4_GGML_Q1_0: {
            size_t nb = k / 128;
            for (size_t i = 0; i < nb; ++i, p += 18) {
                uint16_t dh; memcpy(&dh, p, 2);
                float d = q4_fp16_to_f32(dh);
                float neg_d = -d;
                const uint8_t * qs = p + 2;
                for (int j = 0; j < 128; ++j) {
                    uint8_t bit = (qs[j >> 3] >> (j & 7)) & 1u;
                    dst[i*128 + j] = bit ? d : neg_d;
                }
            }
            return;
        }
        case Q4_GGML_Q2_K: {
            size_t nb = k / 256;
            float * y = dst;
            for (size_t i = 0; i < nb; ++i, p += 84) {
                const uint8_t * scales = p;
                const uint8_t * q = p + 16;
                uint16_t dh, dminh;
                memcpy(&dh, p + 80, 2);
                memcpy(&dminh, p + 82, 2);
                float d = q4_fp16_to_f32(dh);
                float min = q4_fp16_to_f32(dminh);
                int is = 0;
                for (int n = 0; n < 256; n += 128) {
                    int shift = 0;
                    for (int j = 0; j < 4; ++j) {
                        uint8_t sc = scales[is++];
                        float dl = d * (sc & 0xF);
                        float ml = min * (sc >> 4);
                        for (int l = 0; l < 16; ++l) *y++ = dl * ((int8_t)((q[l] >> shift) & 3)) - ml;
                        sc = scales[is++];
                        dl = d * (sc & 0xF);
                        ml = min * (sc >> 4);
                        for (int l = 0; l < 16; ++l) *y++ = dl * ((int8_t)((q[l + 16] >> shift) & 3)) - ml;
                        shift += 2;
                    }
                    q += 32;
                }
            }
            return;
        }
        case Q4_GGML_Q4_K: {
            size_t nb = k / 256;
            float * y = dst;
            for (size_t i = 0; i < nb; ++i, p += 144) {
                uint16_t dh, dminh;
                memcpy(&dh, p, 2);
                memcpy(&dminh, p + 2, 2);
                float d = q4_fp16_to_f32(dh);
                float min = q4_fp16_to_f32(dminh);
                const uint8_t * sc = p + 4;
                const uint8_t * q  = p + 16;
                int is = 0;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc1, m1, sc2, m2;
                    q4_get_scale_min_k4(is + 0, sc, &sc1, &m1);
                    q4_get_scale_min_k4(is + 1, sc, &sc2, &m2);
                    float d1 = d * sc1, mn1 = min * m1;
                    float d2 = d * sc2, mn2 = min * m2;
                    for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - mn1;
                    for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >>  4) - mn2;
                    q += 32;
                    is += 2;
                }
            }
            return;
        }
        case Q4_GGML_Q5_K: {
            size_t nb = k / 256;
            float * y = dst;
            for (size_t i = 0; i < nb; ++i, p += 176) {
                uint16_t dh, dminh;
                memcpy(&dh, p, 2);
                memcpy(&dminh, p + 2, 2);
                float d = q4_fp16_to_f32(dh);
                float min = q4_fp16_to_f32(dminh);
                const uint8_t * sc = p + 4;
                const uint8_t * qh = p + 16;
                const uint8_t * ql = p + 48;
                int is = 0;
                uint8_t u1 = 1, u2 = 2;
                for (int j = 0; j < 256; j += 64) {
                    uint8_t sc1, m1, sc2, m2;
                    q4_get_scale_min_k4(is + 0, sc, &sc1, &m1);
                    q4_get_scale_min_k4(is + 1, sc, &sc2, &m2);
                    float d1 = d * sc1, mn1 = min * m1;
                    float d2 = d * sc2, mn2 = min * m2;
                    for (int l = 0; l < 32; ++l) *y++ = d1 * ((ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0)) - mn1;
                    for (int l = 0; l < 32; ++l) *y++ = d2 * ((ql[l] >>  4) + ((qh[l] & u2) ? 16 : 0)) - mn2;
                    ql += 32;
                    is += 2;
                    u1 <<= 2;
                    u2 <<= 2;
                }
            }
            return;
        }
        case Q4_GGML_IQ2_XXS: {
            size_t nb = k / 256;
            float * y = dst;
            uint32_t aux32[2];
            const uint8_t * aux8 = (const uint8_t *) aux32;
            for (size_t i = 0; i < nb; ++i, p += 66) {
                uint16_t dh; memcpy(&dh, p, 2);
                float d = q4_fp16_to_f32(dh);
                const uint16_t * qs = (const uint16_t *)(p + 2);
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    memcpy(aux32, qs + 4 * ib32, 8);
                    float db = d * (0.5f + (float)(aux32[1] >> 28)) * 0.25f;
                    for (int l = 0; l < 4; ++l) {
                        const uint8_t * grid = (const uint8_t *)(iq2xxs_grid + aux8[l]);
                        uint8_t signs = ksigns_iq2xs[(aux32[1] >> (7 * l)) & 127];
                        for (int j = 0; j < 8; ++j) {
                            y[j] = db * (float)grid[j] * ((signs & kmask_iq2xs[j]) ? -1.0f : 1.0f);
                        }
                        y += 8;
                    }
                }
            }
            return;
        }
        default:
            memset(dst, 0, k * sizeof(float));
            return;
    }
}

#endif
