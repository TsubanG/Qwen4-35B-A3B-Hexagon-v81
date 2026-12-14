#ifndef QWEN4_PACK_QUANTS_H
#define QWEN4_PACK_QUANTS_H

#include "../common/qwen4_quants.h"
#include "iq_tables_extra.h"

#ifndef Q4_GGML_IQ2_XS
#define Q4_GGML_IQ2_XS  17
#define Q4_GGML_IQ3_XXS 18
#define Q4_GGML_IQ2_S   22
#endif

static inline size_t pack_ggml_row_bytes(int type, size_t n_elems) {
    switch (type) {
        case Q4_GGML_Q6_K:    return (n_elems / 256u) * 210u;
        case Q4_GGML_IQ2_XS:  return (n_elems / 256u) * 74u;
        case Q4_GGML_IQ2_S:   return (n_elems / 256u) * 82u;
        case Q4_GGML_IQ3_XXS: return (n_elems / 256u) * 98u;
        default: return q4_ggml_row_bytes(type, n_elems);
    }
}

static inline void pack_dequant_row(int type, const void * src, float * dst, size_t k) {
    const uint8_t * p = (const uint8_t *) src;
    switch (type) {
        case Q4_GGML_Q6_K: {
            size_t nb = k / 256u;
            float * y = dst;
            for (size_t i = 0; i < nb; ++i, p += 210u) {
                const uint8_t * ql = p;
                const uint8_t * qh = p + 128u;
                const int8_t  * sc = (const int8_t *)(p + 192u);
                uint16_t dh; memcpy(&dh, p + 208u, 2);
                float d = q4_fp16_to_f32(dh);
                for (int n = 0; n < 256; n += 128) {
                    for (int l = 0; l < 32; ++l) {
                        int is = l / 16;
                        int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                        int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                        int8_t q3 = (int8_t)((ql[l +  0] >>  4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                        int8_t q4 = (int8_t)((ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                        y[l +  0] = d * sc[is + 0] * q1;
                        y[l + 32] = d * sc[is + 2] * q2;
                        y[l + 64] = d * sc[is + 4] * q3;
                        y[l + 96] = d * sc[is + 6] * q4;
                    }
                    y += 128; ql += 64; qh += 32; sc += 8;
                }
            }
            return;
        }
        case Q4_GGML_IQ2_XS: {
            size_t nb = k / 256u;
            float * y = dst;
            float db[2];
            for (size_t i = 0; i < nb; ++i, p += 74u) {
                uint16_t dh; memcpy(&dh, p, 2);
                float d = q4_fp16_to_f32(dh);
                const uint16_t * qs = (const uint16_t *)(p + 2u);
                const uint8_t  * scales = p + 66u;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    db[0] = d * (0.5f + (scales[ib32] & 0xf)) * 0.25f;
                    db[1] = d * (0.5f + (scales[ib32] >>  4)) * 0.25f;
                    for (int l = 0; l < 4; ++l) {
                        uint16_t q = qs[4 * ib32 + l];
                        const uint8_t * grid = (const uint8_t *)(iq2xs_grid + (q & 511u));
                        uint8_t signs = ksigns_iq2xs[q >> 9];
                        for (int j = 0; j < 8; ++j) {
                            y[j] = db[l / 2] * grid[j] * ((signs & kmask_iq2xs[j]) ? -1.0f : 1.0f);
                        }
                        y += 8;
                    }
                }
            }
            return;
        }
        case Q4_GGML_IQ2_S: {
            size_t nb = k / 256u;
            float * y = dst;
            float db[2];
            for (size_t i = 0; i < nb; ++i, p += 82u) {
                uint16_t dh; memcpy(&dh, p, 2);
                float d = q4_fp16_to_f32(dh);
                const uint8_t * qs = p + 2u;
                const uint8_t * qh = p + 66u;
                const uint8_t * scales = p + 74u;
                const uint8_t * signs = qs + 32u;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    db[0] = d * (0.5f + (scales[ib32] & 0xf)) * 0.25f;
                    db[1] = d * (0.5f + (scales[ib32] >>  4)) * 0.25f;
                    for (int l = 0; l < 4; ++l) {
                        float dl = db[l / 2];
                        const uint8_t * grid = (const uint8_t *)(iq2s_grid + (qs[l] | (qh[ib32] << (8 - 2 * l) & 0x300)));
                        for (int j = 0; j < 8; ++j) {
                            y[j] = dl * grid[j] * ((signs[l] & kmask_iq2xs[j]) ? -1.0f : 1.0f);
                        }
                        y += 8;
                    }
                    qs += 4;
                    signs += 4;
                }
            }
            return;
        }
        case Q4_GGML_IQ3_XXS: {
            size_t nb = k / 256u;
            float * y = dst;
            for (size_t i = 0; i < nb; ++i, p += 98u) {
                uint16_t dh; memcpy(&dh, p, 2);
                float d = q4_fp16_to_f32(dh);
                const uint8_t * qs = p + 2u;
                const uint8_t * ss = qs + 64u;
                for (int ib32 = 0; ib32 < 8; ++ib32) {
                    uint32_t aux32;
                    memcpy(&aux32, ss + 4 * ib32, 4);
                    float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
                    for (int l = 0; l < 4; ++l) {
                        uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
                        const uint8_t * g1 = (const uint8_t *)(iq3xxs_grid + qs[2 * l + 0]);
                        const uint8_t * g2 = (const uint8_t *)(iq3xxs_grid + qs[2 * l + 1]);
                        for (int j = 0; j < 4; ++j) {
                            y[j + 0] = db * g1[j] * ((signs & kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                            y[j + 4] = db * g2[j] * ((signs & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                        }
                        y += 8;
                    }
                    qs += 8;
                }
            }
            return;
        }
        default:
            q4_dequant_row(type, src, dst, k);
            return;
    }
}

static inline void pack_quant_q1_0(const float * x, uint8_t * dst, size_t k) {
    size_t nb = k / 128u;
    for (size_t i = 0; i < nb; ++i, x += 128u, dst += 18u) {
        float sum_abs = 0.0f;
        for (int j = 0; j < 128; ++j) sum_abs += fabsf(x[j]);
        uint16_t dh = q4_f32_to_fp16(sum_abs / 128.0f);
        memcpy(dst, &dh, 2);
        uint8_t * qs = dst + 2u;
        memset(qs, 0, 16u);
        for (int j = 0; j < 128; ++j) {
            if (x[j] >= 0.0f) qs[j >> 3] |= (uint8_t)(1u << (j & 7));
        }
    }
}

static inline float pack_make_qkx2_quants(
        int n, int nmax, const float * x, const float * weights,
        uint8_t * L, float * the_min, uint8_t * Laux,
        float rmin, float rdelta, int nstep) {
    float min = x[0], max = x[0];
    double sum_w = weights[0], sum_x = sum_w * (double)x[0];
    for (int i = 1; i < n; ++i) {
        if (x[i] < min) min = x[i];
        if (x[i] > max) max = x[i];
        double w = weights[i];
        sum_w += w;
        sum_x += w * (double)x[i];
    }
    if (min > 0.0f) min = 0.0f;
    if (max <= min) {
        for (int i = 0; i < n; ++i) L[i] = 0;
        *the_min = -min;
        return 0.0f;
    }
    float span = max - min;
    float iscale = (float)nmax / span;
    float scale = 1.0f / iscale;
    float best_error = 0.0f;
    for (int i = 0; i < n; ++i) {
        int l = (int)lrintf(iscale * (x[i] - min));
        if (l < 0) l = 0;
        if (l > nmax) l = nmax;
        L[i] = (uint8_t)l;
        float diff = fabsf(scale * L[i] + min - x[i]);
        best_error += weights[i] * diff;
    }
    for (int is = 0; is <= nstep; ++is) {
        iscale = (rmin + rdelta * is + (float)nmax) / span;
        double sum_l = 0.0, sum_l2 = 0.0, sum_xl = 0.0;
        for (int i = 0; i < n; ++i) {
            int l = (int)lrintf(iscale * (x[i] - min));
            if (l < 0) l = 0;
            if (l > nmax) l = nmax;
            Laux[i] = (uint8_t)l;
            double w = weights[i];
            sum_l  += w * (double)l;
            sum_l2 += w * (double)l * (double)l;
            sum_xl += w * (double)l * (double)x[i];
        }
        double D = sum_w * sum_l2 - sum_l * sum_l;
        if (D > 1e-12 * sum_w * sum_l2 && sum_l2 > 0.0) {
            float this_scale = (float)((sum_w * sum_xl - sum_x * sum_l) / D);
            float this_min   = (float)((sum_l2 * sum_x - sum_l * sum_xl) / D);
            if (this_min > 0.0f) {
                this_min = 0.0f;
                this_scale = (float)(sum_xl / sum_l2);
            }
            if (isfinite(this_scale) && isfinite(this_min) &&
                this_scale >= 0.0f && this_scale <= 4.0f * span && (-this_min) <= 4.0f * span) {
                float cur_error = 0.0f;
                for (int i = 0; i < n; ++i) {
                    cur_error += weights[i] * fabsf(this_scale * Laux[i] + this_min - x[i]);
                }
                if (cur_error < best_error) {
                    memcpy(L, Laux, (size_t)n);
                    best_error = cur_error;
                    scale = this_scale;
                    min = this_min;
                }
            }
        }
    }
    *the_min = -min;
    return scale;
}

static inline void pack_quant_q2_k(const float * x, uint8_t * dst, size_t k) {
    size_t nb = k / 256u;
    uint8_t L[256], Laux[16];
    float weights[16], mins[16], scales[16];
    for (size_t i = 0; i < nb; ++i, x += 256u, dst += 84u) {
        uint8_t * sc_out = dst;
        uint8_t * qs_out = dst + 16u;
        float max_scale = 0.0f, max_min = 0.0f;
        for (int j = 0; j < 16; ++j) {
            for (int l = 0; l < 16; ++l) weights[l] = fabsf(x[16 * j + l]);
            float s = pack_make_qkx2_quants(16, 3, x + 16 * j, weights, L + 16 * j, &mins[j], Laux, -0.5f, 0.1f, 15);
            if (!isfinite(s) || s < 0.0f) s = 0.0f;
            if (!isfinite(mins[j]) || mins[j] < 0.0f) mins[j] = 0.0f;
            scales[j] = s;
            if (s > max_scale) max_scale = s;
            if (mins[j] > max_min) max_min = mins[j];
        }
        if (max_scale > 65000.0f) max_scale = 65000.0f;
        if (max_min > 65000.0f)   max_min   = 65000.0f;
        uint16_t dh = 0, dminh = 0;
        if (max_scale > 0.0f) {
            float isc = 15.0f / max_scale;
            for (int j = 0; j < 16; ++j) {
                int l = (int)lrintf(isc * scales[j]);
                if (l < 0) l = 0;
                if (l > 15) l = 15;
                sc_out[j] = (uint8_t)l;
            }
            dh = q4_f32_to_fp16(max_scale / 15.0f);
        } else {
            memset(sc_out, 0, 16u);
        }
        if (max_min > 0.0f) {
            float isc = 15.0f / max_min;
            for (int j = 0; j < 16; ++j) {
                int l = (int)lrintf(isc * mins[j]);
                if (l < 0) l = 0;
                if (l > 15) l = 15;
                sc_out[j] |= (uint8_t)(l << 4);
            }
            dminh = q4_f32_to_fp16(max_min / 15.0f);
        }
        memcpy(dst + 80u, &dh, 2);
        memcpy(dst + 82u, &dminh, 2);
        float d_act = q4_fp16_to_f32(dh), dm_act = q4_fp16_to_f32(dminh);
        for (int j = 0; j < 16; ++j) {
            float d  = d_act * (sc_out[j] & 0xF);
            if (d == 0.0f) {
                for (int ii = 0; ii < 16; ++ii) L[16 * j + ii] = 0;
                continue;
            }
            float dm = dm_act * (sc_out[j] >> 4);
            for (int ii = 0; ii < 16; ++ii) {
                int l = (int)lrintf((x[16 * j + ii] + dm) / d);
                if (l < 0) l = 0;
                if (l > 3) l = 3;
                L[16 * j + ii] = (uint8_t)l;
            }
        }
        for (int j = 0; j < 256; j += 128) {
            for (int l = 0; l < 32; ++l) {
                qs_out[j / 4 + l] = (uint8_t)(L[j + l] | (L[j + l + 32] << 2) | (L[j + l + 64] << 4) | (L[j + l + 96] << 6));
            }
        }
    }
}

static uint8_t g_iq2xxs_lut[6561];
static int     g_iq2xxs_ready = 0;

static void pack_iq2_init(void) {
    if (g_iq2xxs_ready) return;
    static const int vals[3] = { 8, 25, 43 };
    int pow3[8];
    pow3[0] = 1;
    for (int i = 1; i < 8; ++i) pow3[i] = pow3[i - 1] * 3;
    for (int code = 0; code < 6561; ++code) {
        int tmp = code;
        int t[8];
        for (int j = 0; j < 8; ++j) { t[j] = vals[tmp % 3]; tmp /= 3; }
        int best_g = 0, best_err = 0x7fffffff;
        for (int g = 0; g < 256; ++g) {
            const uint8_t * gg = (const uint8_t *)(iq2xxs_grid + g);
            int err = 0;
            for (int j = 0; j < 8; ++j) {
                int diff = t[j] - (int)gg[j];
                err += diff * diff;
            }
            if (err < best_err) { best_err = err; best_g = g; if (err == 0) break; }
        }
        g_iq2xxs_lut[code] = (uint8_t)best_g;
    }
    g_iq2xxs_ready = 1;
}

static inline void pack_quant_iq2_xxs(const float * x, uint8_t * dst, size_t k) {
    static const int pow3[8] = { 1, 3, 9, 27, 81, 243, 729, 2187 };
    size_t nb = k / 256u;
    for (size_t ibl = 0; ibl < nb; ++ibl, x += 256u, dst += 66u) {
        float db_ib[8];
        uint8_t gids[8][4];
        uint8_t signs_ib[8][4];
        float max_db = 0.0f;

        for (int ib = 0; ib < 8; ++ib) {
            const float * xb = x + 32 * ib;
            float xval[32];
            for (int l = 0; l < 4; ++l) {
                int nflip = 0;
                uint8_t s = 0;
                for (int j = 0; j < 8; ++j) {
                    float v = xb[8 * l + j];
                    if (v >= 0.0f) xval[8 * l + j] = v;
                    else { xval[8 * l + j] = -v; nflip++; s |= (uint8_t)(1u << j); }
                }
                if (nflip & 1) {
                    int imin = 0;
                    float amin = xval[8 * l];
                    for (int j = 1; j < 8; ++j) {
                        if (xval[8 * l + j] < amin) { amin = xval[8 * l + j]; imin = j; }
                    }
                    xval[8 * l + imin] = -xval[8 * l + imin];
                    s ^= (uint8_t)(1u << imin);
                }
                signs_ib[ib][l] = s & 127u;
            }

            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) {
                float a = fabsf(xval[i]);
                if (a > amax) amax = a;
            }
            if (amax < 1e-15f) {
                db_ib[ib] = 0.0f;
                memset(gids[ib], 0, 4);
                continue;
            }

            float best_score = -1.0f, best_db = 0.0f;
            uint8_t best_g[4] = {0, 0, 0, 0};
            for (int step = 0; step < 11; ++step) {
                float inv_sc = (26.0f + 3.0f * (float)step) / amax; // scale amax into [26..56] vs 43
                float sum_gx = 0.0f, sum_gg = 0.0f;
                uint8_t cur_g[4];
                for (int l = 0; l < 4; ++l) {
                    int code = 0;
                    for (int j = 0; j < 8; ++j) {
                        float ax = xval[8 * l + j] * inv_sc;
                        int t = (ax < 16.5f) ? 0 : (ax < 34.0f ? 1 : 2);
                        code += t * pow3[j];
                    }
                    uint8_t gid = g_iq2xxs_lut[code];
                    cur_g[l] = gid;
                    const uint8_t * gg = (const uint8_t *)(iq2xxs_grid + gid);
                    for (int j = 0; j < 8; ++j) {
                        float gv = (float)gg[j];
                        sum_gx += gv * xval[8 * l + j];
                        sum_gg += gv * gv;
                    }
                }
                if (sum_gg > 0.0f && sum_gx > 0.0f) {
                    float score = (sum_gx * sum_gx) / sum_gg;
                    if (score > best_score) {
                        best_score = score;
                        best_db = sum_gx / sum_gg;
                        memcpy(best_g, cur_g, 4);
                    }
                }
            }
            db_ib[ib] = best_db;
            memcpy(gids[ib], best_g, 4);
            if (best_db > max_db) max_db = best_db;
        }

        if (max_db <= 0.0f) {
            memset(dst, 0, 66u);
            continue;
        }
        float d = max_db / 3.875f;
        uint16_t dh = q4_f32_to_fp16(d);
        memcpy(dst, &dh, 2);
        float d_act = q4_fp16_to_f32(dh);
        uint32_t q2[16];
        memset(q2, 0, sizeof(q2));
        for (int ib = 0; ib < 8; ++ib) {
            int ls = (int)lrintf(db_ib[ib] / (0.25f * d_act) - 0.5f);
            if (ls < 0) ls = 0;
            if (ls > 15) ls = 15;
            q2[2 * ib + 0] = (uint32_t)gids[ib][0]
                           | ((uint32_t)gids[ib][1] << 8)
                           | ((uint32_t)gids[ib][2] << 16)
                           | ((uint32_t)gids[ib][3] << 24);
            q2[2 * ib + 1] = ((uint32_t)signs_ib[ib][0])
                           | ((uint32_t)signs_ib[ib][1] << 7)
                           | ((uint32_t)signs_ib[ib][2] << 14)
                           | ((uint32_t)signs_ib[ib][3] << 21)
                           | ((uint32_t)ls << 28);
        }
        memcpy(dst + 2u, q2, 64u);
    }
}

#endif
