// =========================================================================
// M3 BATCHED SHARED-WEIGHT ENGINE (B = 1..8) + DFLASH-2 SPECULATIVE DRAFTER
// Included inside qwen4_dsp.c — runs 100% inside Hexagon v81 DSP!
// =========================================================================

// Forward declarations for HMX FP16 v2 engine (defined in qwen4_dsp_hmx.h)
#ifndef HMX_CHAIN_MAT_T_DEFINED
#define HMX_CHAIN_MAT_T_DEFINED
typedef struct {
    const q4hex_tref_t * t;
    uint64_t             src_base;
    int                  out_mode;   // 0=store Y[b][r], 1=LM_Head top-32, 2=MoE weighted-add
    float              * y_out;
    uint32_t             y_stride;
    int32_t              vocab_base;
    uint32_t             ct_off;     // optional start col-tile (0 = matrix start)
    uint32_t             ct_cnt;     // optional col-tile count (0 = full matrix)
} hmx_chain_mat_t;
#endif

static void hmx_pack_act_fp16(dsp_ctx_t * ctx, const float * X, uint32_t x_stride, uint32_t B, uint32_t K, float act_scale[Q4_MAX_BATCH]);
static void dsp_hmx_matvec_chain_pack(dsp_ctx_t * ctx, const float * x_in, uint32_t x_stride, uint32_t x_K,
                                      const hmx_chain_mat_t * mats, uint32_t n_mats, uint32_t B, float * act_scale_out);
static void dsp_hmx_matvec_chain(dsp_ctx_t * ctx, const hmx_chain_mat_t * mats, uint32_t n_mats, uint32_t B, const float act_scale[Q4_MAX_BATCH]);
static void dsp_hmx_matvec_core(dsp_ctx_t * ctx, const q4hex_tref_t * t, uint64_t src_base, uint32_t B,
                                const float act_scale[Q4_MAX_BATCH], int out_mode,
                                float * y_out, uint32_t y_stride, int32_t vocab_base,
                                const uint8_t * tok_idx, const float * moe_wt);
static void run_hc_mix_hmx_batch_ex(dsp_ctx_t * ctx, uint32_t B,
                                    int do_combine, const float * comb_blk_out, const float (*comb_inj)[Q4_HC_MULT],
                                    const q4hex_tref_t * t_norm, const q4hex_tref_t * t_di, const q4hex_tref_t * t_up,
                                    float * mixed_out, float (*inj_out)[Q4_HC_MULT], int has_inj);
static void run_hc_mix_hmx_batch(dsp_ctx_t * ctx, uint32_t B,
                                 const q4hex_tref_t * t_norm, const q4hex_tref_t * t_di, const q4hex_tref_t * t_up,
                                 float * mixed_out, float (*inj_out)[Q4_HC_MULT], int has_inj);
static void run_moe_hmx_batch(dsp_ctx_t * ctx, const q4hex_layer_t * L, uint32_t B, const float * cur, float * out, uint32_t * unique_sum);

// Expand K/64 FP16 weight scales of one Q4_64 row -> K/64 FP32 (supports K up to 10240 -> 160 scales!)
static inline void expand_q4_wscales_hvx(const uint16_t * sc_ptr, uint32_t K, float * dst_f) {
    uint32_t n_sc = K >> 6; // 4, 8, 32, 64, 96, 128, or 160
    uint32_t done = 0;
    while (done < n_sc) {
        HVX_Vector v_sc;
        memcpy(&v_sc, sc_ptr + done, 128);
        HVX_VectorPair sh = hvx_hf_to_sf_pair(v_sc);
        HVX_Vector lo = Q6_V_lo_W(sh);
        memcpy(dst_f + done, &lo, 128);
        done += 32u;
        if (done < n_sc) {
            HVX_Vector hi = Q6_V_hi_W(sh);
            memcpy(dst_f + done, &hi, 128);
            done += 32u;
        }
    }
}

// Pre-pack [B][K/128] scale-pair HVX vectors: vxs[b][2c+0] = [xs[b][4c+0]x16, xs[b][4c+1]x16]
static inline void build_batch_vxs(uint32_t B, uint32_t K, const float (*l1_xs64)[192], HVX_Vector (*vxs)[80]) {
    const HVX_VectorPred q_lo64 = Q6_Q_vsetq_R(64);
    uint32_t n_pairs = K >> 7; // K/128 <= 80
    for (uint32_t b = 0; b < B; ++b) {
        const uint32_t * xu = (const uint32_t *) l1_xs64[b];
        for (uint32_t p = 0; p < n_pairs; ++p) {
            vxs[b][p] = Q6_V_vmux_QVV(q_lo64, Q6_V_vsplat_R((int32_t)xu[2u * p + 0u]),
                                              Q6_V_vsplat_R((int32_t)xu[2u * p + 1u]));
        }
    }
}

// 2-ROW x B-TOKEN BATCHED Q4_64 KERNEL:
//   - DMA'd & nibble-unpacked ONCE for all B tokens!
//   - 16 accumulator registers for B=8 -> ZERO register spills!
//   - ZERO scalar loads inside inner token loop!
static __attribute__((noinline)) void dot2_q4_64_batch_hvx(
        const uint8_t * w0, uint32_t rb, uint32_t K, uint32_t B,
        const int8_t * xq_base, uint32_t xq_stride,
        const HVX_Vector (*vxs)[80], th_scratch_t * scr, float out2[Q4_MAX_BATCH][2]) {
    const uint8_t * qs0 = w0;
    const uint8_t * qs1 = w0 + rb;
    const uint32_t sc_off = K >> 1;
    expand_q4_wscales_hvx((const uint16_t *)(qs0 + sc_off), K, scr->b_ws[0]);
    expand_q4_wscales_hvx((const uint16_t *)(qs1 + sc_off), K, scr->b_ws[1]);
    const uint32_t * u0 = (const uint32_t *) scr->b_ws[0];
    const uint32_t * u1 = (const uint32_t *) scr->b_ws[1];

    const HVX_Vector v0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v8  = Q6_Vb_vsplat_R(8);
    const HVX_VectorPred q_lo64 = Q6_Q_vsetq_R(64);

    HVX_Vector a0[Q4_MAX_BATCH], a1[Q4_MAX_BATCH];
    for (uint32_t b = 0; b < B; ++b) { a0[b] = Q6_V_vzero(); a1[b] = Q6_V_vzero(); }

    uint32_t n_chunks = K >> 8;
    for (uint32_t c = 0; c < n_chunks; ++c) {
        uint32_t coff = c << 7;
        uint32_t si   = c << 2;
        uint32_t pi   = c << 1;

        HVX_Vector vq0, vq1;
        memcpy(&vq0, qs0 + coff, 128);
        memcpy(&vq1, qs1 + coff, 128);

        HVX_Vector w0l = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vq0, v0f), v8);
        HVX_Vector w0h = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vq0, 4), v8);
        HVX_Vector w1l = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vq1, v0f), v8);
        HVX_Vector w1h = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vq1, 4), v8);

        HVX_Vector ws0l = Q6_V_vmux_QVV(q_lo64, Q6_V_vsplat_R((int32_t)u0[si + 0]), Q6_V_vsplat_R((int32_t)u0[si + 1]));
        HVX_Vector ws0h = Q6_V_vmux_QVV(q_lo64, Q6_V_vsplat_R((int32_t)u0[si + 2]), Q6_V_vsplat_R((int32_t)u0[si + 3]));
        HVX_Vector ws1l = Q6_V_vmux_QVV(q_lo64, Q6_V_vsplat_R((int32_t)u1[si + 0]), Q6_V_vsplat_R((int32_t)u1[si + 1]));
        HVX_Vector ws1h = Q6_V_vmux_QVV(q_lo64, Q6_V_vsplat_R((int32_t)u1[si + 2]), Q6_V_vsplat_R((int32_t)u1[si + 3]));

        for (uint32_t b = 0; b < B; ++b) {
            const HVX_Vector * xqv = (const HVX_Vector *)(xq_base + b * xq_stride);
            HVX_Vector xq0 = xqv[pi + 0u];
            HVX_Vector xq1 = xqv[pi + 1u];
            HVX_Vector vx0 = vxs[b][pi + 0u];
            HVX_Vector vx1 = vxs[b][pi + 1u];

            HVX_Vector d0l = Q6_Vw_vrmpy_VbVb(w0l, xq0);
            HVX_Vector d0h = Q6_Vw_vrmpy_VbVb(w0h, xq1);
            HVX_Vector d1l = Q6_Vw_vrmpy_VbVb(w1l, xq0);
            HVX_Vector d1h = Q6_Vw_vrmpy_VbVb(w1h, xq1);

            a0[b] = Q6_Vsf_vadd_VsfVsf(a0[b], Q6_Vsf_vadd_VsfVsf(
                        Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(d0l), Q6_Vsf_vmpy_VsfVsf(ws0l, vx0)),
                        Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(d0h), Q6_Vsf_vmpy_VsfVsf(ws0h, vx1))));
            a1[b] = Q6_Vsf_vadd_VsfVsf(a1[b], Q6_Vsf_vadd_VsfVsf(
                        Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(d1l), Q6_Vsf_vmpy_VsfVsf(ws1l, vx0)),
                        Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(d1h), Q6_Vsf_vmpy_VsfVsf(ws1h, vx1))));
        }
    }
    for (uint32_t b = 0; b < B; ++b) hvx_hsum2_sf(a0[b], a1[b], out2[b]);
}

static __attribute__((noinline)) void dot1_q4_64_batch_hvx(
        const uint8_t * w0, uint32_t K, uint32_t B,
        const int8_t * xq_base, uint32_t xq_stride,
        const HVX_Vector (*vxs)[80], th_scratch_t * scr, float out1[Q4_MAX_BATCH]) {
    expand_q4_wscales_hvx((const uint16_t *)(w0 + (K >> 1)), K, scr->b_ws[0]);
    const uint32_t * u0 = (const uint32_t *) scr->b_ws[0];
    const HVX_Vector v0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v8  = Q6_Vb_vsplat_R(8);
    const HVX_VectorPred q_lo64 = Q6_Q_vsetq_R(64);
    HVX_Vector a0[Q4_MAX_BATCH];
    for (uint32_t b = 0; b < B; ++b) a0[b] = Q6_V_vzero();
    uint32_t n_chunks = K >> 8;
    for (uint32_t c = 0; c < n_chunks; ++c) {
        uint32_t si = c << 2, pi = c << 1;
        HVX_Vector vq0; memcpy(&vq0, w0 + (c << 7), 128);
        HVX_Vector w0l = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vq0, v0f), v8);
        HVX_Vector w0h = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vq0, 4), v8);
        HVX_Vector ws0l = Q6_V_vmux_QVV(q_lo64, Q6_V_vsplat_R((int32_t)u0[si + 0]), Q6_V_vsplat_R((int32_t)u0[si + 1]));
        HVX_Vector ws0h = Q6_V_vmux_QVV(q_lo64, Q6_V_vsplat_R((int32_t)u0[si + 2]), Q6_V_vsplat_R((int32_t)u0[si + 3]));
        for (uint32_t b = 0; b < B; ++b) {
            const HVX_Vector * xqv = (const HVX_Vector *)(xq_base + b * xq_stride);
            HVX_Vector d0l = Q6_Vw_vrmpy_VbVb(w0l, xqv[pi + 0u]);
            HVX_Vector d0h = Q6_Vw_vrmpy_VbVb(w0h, xqv[pi + 1u]);
            a0[b] = Q6_Vsf_vadd_VsfVsf(a0[b], Q6_Vsf_vadd_VsfVsf(
                        Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(d0l), Q6_Vsf_vmpy_VsfVsf(ws0l, vxs[b][pi + 0u])),
                        Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(d0h), Q6_Vsf_vmpy_VsfVsf(ws0h, vxs[b][pi + 1u]))));
        }
    }
    for (uint32_t b = 0; b < B; ++b) out1[b] = hvx_hsum_sf(a0[b]);
}

// 2-ROW x B-TOKEN BATCHED F32 KERNEL (Router ffn_gate_inp [2048 -> 256]!)
static __attribute__((noinline)) void dot2_f32_batch_hvx(
        const float * w0, uint32_t K, uint32_t B,
        const float * x_base, uint32_t x_stride, float out2[Q4_MAX_BATCH][2]) {
    const float * w1 = w0 + K;
    HVX_Vector a0[Q4_MAX_BATCH], a1[Q4_MAX_BATCH];
    for (uint32_t b = 0; b < B; ++b) { a0[b] = Q6_V_vzero(); a1[b] = Q6_V_vzero(); }
    uint32_t nv = K >> 5;
    for (uint32_t i = 0; i < nv; ++i) {
        uint32_t off = i << 5;
        HVX_Vector v0, v1;
        memcpy(&v0, w0 + off, 128);
        memcpy(&v1, w1 + off, 128);
        for (uint32_t b = 0; b < B; ++b) {
            HVX_Vector vx;
            memcpy(&vx, x_base + b * x_stride + off, 128);
            a0[b] = Q6_Vsf_vadd_VsfVsf(a0[b], Q6_Vsf_vmpy_VsfVsf(v0, vx));
            a1[b] = Q6_Vsf_vadd_VsfVsf(a1[b], Q6_Vsf_vmpy_VsfVsf(v1, vx));
        }
    }
    for (uint32_t b = 0; b < B; ++b) hvx_hsum2_sf(a0[b], a1[b], out2[b]);
}

// =========================================================================
// PARALLEL 8-THREAD BATCHED DENSE MATVEC (Q4_64 / F32 + LM_HEAD TOP-16!)
// =========================================================================
typedef struct {
    const q4hex_tref_t * tref;
    uint64_t             src_base;
    const float *        x_f32;
    uint32_t             x_stride;
    float *              y_out;
    uint32_t             y_stride;
    uint32_t             B;
    int                  lm_argmax_mode;
    int32_t              vocab_base;
} mv_batch_arg_t;

static void mv_batch_parallel_fn(dsp_ctx_t * ctx, uint32_t tid, void * varg) {
    const mv_batch_arg_t * a = (const mv_batch_arg_t *) varg;
    const q4hex_tref_t * t = a->tref;
    uint32_t N  = t->n_out;
    uint32_t K  = t->n_in;
    uint32_t rb = t->row_bytes;
    uint32_t dtype = t->dtype;
    uint32_t B  = a->B;

    uint32_t rows_per_th = (N + NUM_THREADS - 1u) / NUM_THREADS;
    if (N >= 32u) rows_per_th = (rows_per_th + 3u) & ~3u;
    uint32_t r0 = tid * rows_per_th;
    uint32_t r1 = r0 + rows_per_th;
    if (r1 > N) r1 = N;
    if (r0 >= r1) return;

    uint32_t max_tile_rows = DMA_SLOT_BYTES / rb;
    if (max_tile_rows >= 4u) max_tile_rows &= ~3u;
    if (max_tile_rows < 1u)  max_tile_rows = 1u;
    uint32_t total_rows = r1 - r0;
    uint32_t n_tiles = (total_rows + max_tile_rows - 1u) / max_tile_rows;

    dma2d_t * descs = &ctx->dma_desc_ddr[tid * 3u];
    uint8_t * s0 = ctx->dma_slots[tid][0];
    uint8_t * s1 = ctx->dma_slots[tid][1];
    th_scratch_t * scr = ctx->l1_th[tid];

    if (dtype == Q4HEX_Q4_64) {
        build_batch_vxs(B, K, ctx->l1_b_xs64, scr->b_vxs);
    }

    uint32_t cur_rows = (total_rows < max_tile_rows) ? total_rows : max_tile_rows;
    fill_dma_desc(&descs[0], (uint64_t)(uintptr_t)s0, a->src_base + (uint64_t)r0 * rb, cur_rows * rb);
    dmstart_hw(&descs[0]);

    uint32_t row_cursor = r0;
    for (uint32_t ti = 0; ti < n_tiles; ++ti) {
        uint32_t cur_slot = ti & 1u;
        uint32_t this_rows = (row_cursor + max_tile_rows <= r1) ? max_tile_rows : (r1 - row_cursor);
        if (ti + 1u < n_tiles) {
            uint32_t nxt_slot = cur_slot ^ 1u;
            uint32_t nxt_row  = row_cursor + this_rows;
            uint32_t nxt_rows = (nxt_row + max_tile_rows <= r1) ? max_tile_rows : (r1 - nxt_row);
            fill_dma_desc(&descs[nxt_slot], (uint64_t)(uintptr_t)(nxt_slot ? s1 : s0),
                          a->src_base + (uint64_t)nxt_row * rb, nxt_rows * rb);
            dmlink_hw(&descs[cur_slot], &descs[nxt_slot]);
        }
        while (!((volatile const dma2d_t *)&descs[cur_slot])->done) dmpoll_hw();

        const uint8_t * wp = cur_slot ? s1 : s0;
        uint32_t r = 0;
        if (dtype == Q4HEX_Q4_64) {
            for (; r + 2u <= this_rows; r += 2u, wp += 2u * rb) {
                float vals[Q4_MAX_BATCH][2];
                dot2_q4_64_batch_hvx(wp, rb, K, B, ctx->vtcm_b_xq64, Q4DF2_N_ENC_IN, scr->b_vxs, scr, vals);
                uint32_t gr = row_cursor + r;
                if (a->lm_argmax_mode) {
                    for (uint32_t b = 0; b < B; ++b) {
                        float * tv = ctx->b_lm_top_val[tid][b];
                        int32_t * ti_arr = ctx->b_lm_top_id[tid][b];
                        for (uint32_t k = 0; k < 2u; ++k) {
                            float v = vals[b][k];
                            if (__builtin_expect(v > tv[15], 0)) {
                                int p = 15;
                                while (p > 0 && v > tv[p - 1]) { tv[p] = tv[p - 1]; ti_arr[p] = ti_arr[p - 1]; p--; }
                                tv[p] = v; ti_arr[p] = a->vocab_base + (int32_t)(gr + k);
                            }
                        }
                    }
                } else {
                    for (uint32_t b = 0; b < B; ++b) {
                        a->y_out[b * a->y_stride + gr + 0u] = vals[b][0];
                        a->y_out[b * a->y_stride + gr + 1u] = vals[b][1];
                    }
                }
            }
            for (; r < this_rows; ++r, wp += rb) {
                float vals[Q4_MAX_BATCH];
                dot1_q4_64_batch_hvx(wp, K, B, ctx->vtcm_b_xq64, Q4DF2_N_ENC_IN, scr->b_vxs, scr, vals);
                uint32_t gr = row_cursor + r;
                if (a->lm_argmax_mode) {
                    for (uint32_t b = 0; b < B; ++b) {
                        float v = vals[b];
                        float * tv = ctx->b_lm_top_val[tid][b];
                        int32_t * ti_arr = ctx->b_lm_top_id[tid][b];
                        if (__builtin_expect(v > tv[15], 0)) {
                            int p = 15;
                            while (p > 0 && v > tv[p - 1]) { tv[p] = tv[p - 1]; ti_arr[p] = ti_arr[p - 1]; p--; }
                            tv[p] = v; ti_arr[p] = a->vocab_base + (int32_t)gr;
                        }
                    }
                } else {
                    for (uint32_t b = 0; b < B; ++b) a->y_out[b * a->y_stride + gr] = vals[b];
                }
            }
        } else { // Q4HEX_F32
            for (; r + 2u <= this_rows; r += 2u, wp += 2u * rb) {
                float vals[Q4_MAX_BATCH][2];
                dot2_f32_batch_hvx((const float *)wp, K, B, a->x_f32, a->x_stride, vals);
                uint32_t gr = row_cursor + r;
                for (uint32_t b = 0; b < B; ++b) {
                    a->y_out[b * a->y_stride + gr + 0u] = vals[b][0];
                    a->y_out[b * a->y_stride + gr + 1u] = vals[b][1];
                }
            }
            for (; r < this_rows; ++r, wp += rb) {
                uint32_t gr = row_cursor + r;
                for (uint32_t b = 0; b < B; ++b) {
                    a->y_out[b * a->y_stride + gr] = dot_f32_hvx((const float *)wp, a->x_f32 + b * a->x_stride, K);
                }
            }
        }
        row_cursor += this_rows;
    }
    dmwait_hw();
}

static inline void quantize_batch_blk64(dsp_ctx_t * ctx, const float * x_base, uint32_t x_stride, uint32_t K, uint32_t B) {
    for (uint32_t b = 0; b < B; ++b) {
        quantize_x_blk64(x_base + b * x_stride, ctx->vtcm_b_xq64 + b * Q4DF2_N_ENC_IN, ctx->l1_b_xs64[b], K);
    }
}

static inline void dsp_matvec_batch_preq(dsp_ctx_t * ctx, const q4hex_tref_t * t, uint64_t src_base,
                                         const float * x_base, uint32_t x_stride,
                                         float * y_base, uint32_t y_stride, uint32_t B) {
    if (t->dtype >= Q4HEX_Q4_64_T) {
        hmx_chain_mat_t m = { t, src_base, 0, y_base, y_stride, 0 };
        dsp_hmx_matvec_chain_pack(ctx, x_base, x_stride, t->n_in, &m, 1u, B, NULL);
        return;
    }
    mv_batch_arg_t arg = { t, src_base, x_base, x_stride, y_base, y_stride, B, 0, 0 };
    pool_run(ctx, mv_batch_parallel_fn, &arg);
}

static inline void dsp_matvec_batch(dsp_ctx_t * ctx, const q4hex_tref_t * t, uint64_t src_base,
                                    const float * x_base, uint32_t x_stride,
                                    float * y_base, uint32_t y_stride, uint32_t B) {
    if (t->dtype >= Q4HEX_Q4_64_T) {
        hmx_chain_mat_t m = { t, src_base, 0, y_base, y_stride, 0 };
        dsp_hmx_matvec_chain_pack(ctx, x_base, x_stride, t->n_in, &m, 1u, B, NULL);
        return;
    }
    if (t->dtype == Q4HEX_Q4_64) {
        quantize_batch_blk64(ctx, x_base, x_stride, t->n_in, B);
    }
    mv_batch_arg_t arg = { t, src_base, x_base, x_stride, y_base, y_stride, B, 0, 0 };
    pool_run(ctx, mv_batch_parallel_fn, &arg);
}

static inline uint64_t tref_va(const dsp_ctx_t * ctx, const q4hex_tref_t * t) {
    return ctx->hdr.slab_dsp_vas[t->slab_idx] + t->slab_offset;
}
static inline uint64_t df2_tref_va(const dsp_ctx_t * ctx, const q4hex_tref_t * t) {
    return ctx->hdr.slab_dsp_vas[ctx->df2_hdr.slab_idx] + t->slab_offset;
}

// =========================================================================
// BATCHED HYPER-CONNECTIONS (HC_MIX + HC_COMBINE)
// =========================================================================
typedef struct {
    uint32_t B;
    float *  res_hc; // [B][8192]
    float *  xn_out; // [B][8192]
} hc_norm_batch_arg_t;

static void hc_norm_batch_worker(dsp_ctx_t * ctx, uint32_t tid, void * varg) {
    const hc_norm_batch_arg_t * a = (const hc_norm_batch_arg_t *) varg;
    uint32_t B = a->B;
    uint32_t total = B * Q4_HC_MULT; // up to 32 streams
    for (uint32_t idx = tid; idx < total; idx += NUM_THREADS) {
        uint32_t b = idx >> 2;
        uint32_t c = idx & 3u;
        const float * x  = a->res_hc + b * Q4_HC_DIM + c * Q4_N_EMBD;
        const float * w  = ctx->vtcm_norm_w + c * Q4_N_EMBD;
        float       * y  = a->xn_out + b * Q4_HC_DIM + c * Q4_N_EMBD;
        rms_norm_f32(y, x, w, Q4_N_EMBD);
        if (ctx->hdr.version < 2u) {
            quantize_x_blk64(y, ctx->vtcm_b_xq64 + b * Q4DF2_N_ENC_IN + c * Q4_N_EMBD,
                             ctx->l1_b_xs64[b] + c * 32u, Q4_N_EMBD);
        }
    }
}

typedef struct {
    uint64_t src_base;
    uint32_t rb;
    uint32_t B;
    float *  mixed_out; // [B][2048]
} hc_up_batch_arg_t;

// Reads hc_up [256 -> 8192] ONCE for all B tokens!
static void hc_up_mix_batch_worker(dsp_ctx_t * ctx, uint32_t tid, void * varg) {
    const hc_up_batch_arg_t * a = (const hc_up_batch_arg_t *) varg;
    uint32_t rb = a->rb;
    uint32_t B  = a->B;
    uint32_t ch_off = tid * 256u;
    uint32_t stream_bytes = 256u * rb;

    dma2d_t * descs = &ctx->dma_desc_ddr[tid * 3u];
    uint8_t * s0 = ctx->dma_slots[tid][0];
    uint8_t * s1 = ctx->dma_slots[tid][1];
    fill_dma_desc(&descs[0], (uint64_t)(uintptr_t)s0, a->src_base + (uint64_t)ch_off * rb, stream_bytes);
    dmstart_hw(&descs[0]);

    const HVX_Vector v0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v8  = Q6_Vb_vsplat_R(8);
    const HVX_Vector v025 = hvx_splat_f32(0.25f);
    th_scratch_t * scr = ctx->l1_th[tid];
    build_batch_vxs(B, Q4_HC_LR, ctx->l1_b_xs64, scr->b_vxs);

    // Zero per-thread output accumulator in L1D: scr->b_moe_acc[b][0..255] (reused as 256-ch HC acc!)
    for (uint32_t b = 0; b < B; ++b) {
        HVX_Vector * dp = (HVX_Vector *) scr->b_moe_acc[b];
        for (int v = 0; v < 8; ++v) dp[v] = Q6_V_vzero();
    }

    const float * xn = ctx->vtcm_b_tmp_b;
    for (uint32_t c = 0; c < Q4_HC_MULT; ++c) {
        uint32_t cs = c & 1u;
        if (c + 1u < Q4_HC_MULT) {
            uint32_t ns = cs ^ 1u;
            uint64_t nsrc = a->src_base + (uint64_t)((c + 1u) * Q4_N_EMBD + ch_off) * rb;
            fill_dma_desc(&descs[ns], (uint64_t)(uintptr_t)(ns ? s1 : s0), nsrc, stream_bytes);
            dmlink_hw(&descs[cs], &descs[ns]);
        }
        while (!((volatile const dma2d_t *)&descs[cs])->done) dmpoll_hw();

        const uint8_t * wp = cs ? s1 : s0;
        float (*gtmp)[32] = (float (*)[32]) scr->b_down_tmp[0]; // 1 KB in L1D (zero stack!)
        for (uint32_t v = 0; v < 8u; ++v) {
            // Compute 32 gates x B tokens (16 pairs of 2-row batched K=256 Q4_64 dots!)
            for (uint32_t r = 0; r < 32u; r += 2u, wp += 2u * rb) {
                HVX_Vector vq0, vq1, vs_raw0, vs_raw1;
                memcpy(&vq0, wp + 0u * rb, 128);
                memcpy(&vq1, wp + 1u * rb, 128);
                memcpy(&vs_raw0, wp + 0u * rb + 128u, 128);
                memcpy(&vs_raw1, wp + 1u * rb + 128u, 128);

                HVX_Vector w0l = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vq0, v0f), v8);
                HVX_Vector w0h = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vq0, 4), v8);
                HVX_Vector w1l = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vq1, v0f), v8);
                HVX_Vector w1h = Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vq1, 4), v8);

                HVX_Vector sf0 = Q6_V_lo_W(hvx_hf_to_sf_pair(vs_raw0));
                HVX_Vector sf1 = Q6_V_lo_W(hvx_hf_to_sf_pair(vs_raw1));
                HVX_Vector t0 = Q6_V_lo_W(Q6_W_vshuff_VVR(sf0, sf0, -4)); t0 = Q6_V_lo_W(Q6_W_vshuff_VVR(t0, t0, -4));
                t0 = Q6_V_lo_W(Q6_W_vshuff_VVR(t0, t0, -4)); HVX_VectorPair p0 = Q6_W_vshuff_VVR(t0, t0, -4);
                HVX_Vector t1 = Q6_V_lo_W(Q6_W_vshuff_VVR(sf1, sf1, -4)); t1 = Q6_V_lo_W(Q6_W_vshuff_VVR(t1, t1, -4));
                t1 = Q6_V_lo_W(Q6_W_vshuff_VVR(t1, t1, -4)); HVX_VectorPair p1 = Q6_W_vshuff_VVR(t1, t1, -4);
                HVX_Vector ws0l = Q6_V_lo_W(p0), ws0h = Q6_V_hi_W(p0);
                HVX_Vector ws1l = Q6_V_lo_W(p1), ws1h = Q6_V_hi_W(p1);

                for (uint32_t b = 0; b < B; ++b) {
                    const HVX_Vector * xqv = (const HVX_Vector *)(ctx->vtcm_b_xq64 + b * Q4DF2_N_ENC_IN);
                    HVX_Vector d0l = Q6_Vw_vrmpy_VbVb(w0l, xqv[0]);
                    HVX_Vector d0h = Q6_Vw_vrmpy_VbVb(w0h, xqv[1]);
                    HVX_Vector d1l = Q6_Vw_vrmpy_VbVb(w1l, xqv[0]);
                    HVX_Vector d1h = Q6_Vw_vrmpy_VbVb(w1h, xqv[1]);
                    HVX_Vector r0 = Q6_Vsf_vadd_VsfVsf(
                        Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(d0l), Q6_Vsf_vmpy_VsfVsf(ws0l, scr->b_vxs[b][0])),
                        Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(d0h), Q6_Vsf_vmpy_VsfVsf(ws0h, scr->b_vxs[b][1])));
                    HVX_Vector r1 = Q6_Vsf_vadd_VsfVsf(
                        Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(d1l), Q6_Vsf_vmpy_VsfVsf(ws1l, scr->b_vxs[b][0])),
                        Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(d1h), Q6_Vsf_vmpy_VsfVsf(ws1h, scr->b_vxs[b][1])));
                    hvx_hsum2_sf(r0, r1, &gtmp[b][r]);
                }
            }
            for (uint32_t b = 0; b < B; ++b) {
                HVX_Vector vx;
                memcpy(&vx, xn + b * Q4_HC_DIM + c * Q4_N_EMBD + ch_off + (v << 5), 128);
                HVX_Vector vg = *(const HVX_Vector *) gtmp[b];
                HVX_Vector * accp = (HVX_Vector *)(scr->b_moe_acc[b] + (v << 5));
                *accp = Q6_Vsf_vadd_VsfVsf(*accp, Q6_Vsf_vmpy_VsfVsf(vx, hvx_sigmoid_sf(vg)));
            }
        }
    }
    dmwait_hw();
    for (uint32_t b = 0; b < B; ++b) {
        const HVX_Vector * sp = (const HVX_Vector *) scr->b_moe_acc[b];
        for (uint32_t v = 0; v < 8u; ++v) {
            HVX_Vector res = Q6_Vsf_vmpy_VsfVsf(sp[v], v025);
            memcpy(a->mixed_out + b * Q4_N_EMBD + ch_off + (v << 5), &res, 128);
        }
    }
}

static __attribute__((noinline)) void run_hc_mix_batch(
        dsp_ctx_t * ctx, uint32_t B,
        const q4hex_tref_t * t_norm, const q4hex_tref_t * t_di, const q4hex_tref_t * t_up,
        float * mixed_out, float (*inj_out)[Q4_HC_MULT], int has_inj) {
    if (t_di->dtype >= Q4HEX_Q4_64_T) {
        run_hc_mix_hmx_batch(ctx, B, t_norm, t_di, t_up, mixed_out, inj_out, has_inj);
        return;
    }
    dma_load_tref_f32(ctx, t_norm, ctx->vtcm_norm_w);
    hc_norm_batch_arg_t na = { B, ctx->vtcm_b_res_hc, ctx->vtcm_b_tmp_b };
    pool_run(ctx, hc_norm_batch_worker, &na);

    float * lo_inj = ctx->vtcm_b_tmp_c; // [B][260], stride 288 (aligned)
    const uint32_t lo_stride = 288u;
    dsp_matvec_batch_preq(ctx, t_di, tref_va(ctx, t_di), ctx->vtcm_b_tmp_b, Q4_HC_DIM, lo_inj, lo_stride, B);

    const HVX_Vector v_025 = hvx_splat_f32(0.25f);
    for (uint32_t b = 0; b < B; ++b) {
        float * lb = lo_inj + b * lo_stride;
        if (has_inj && inj_out) {
            for (int c = 0; c < Q4_HC_MULT; ++c) inj_out[b][c] = lb[Q4_HC_LR + c] * 0.25f;
        }
        for (int v = 0; v < 8; ++v) {
            HVX_Vector * p = (HVX_Vector *)(lb + (v << 5));
            *p = hvx_silu_sf(Q6_Vsf_vmpy_VsfVsf(*p, v_025));
        }
        quantize_x_blk64(lb, ctx->vtcm_b_xq64 + b * Q4DF2_N_ENC_IN, ctx->l1_b_xs64[b], Q4_HC_LR);
    }
    hc_up_batch_arg_t uma = { tref_va(ctx, t_up), t_up->row_bytes, B, mixed_out };
    pool_run(ctx, hc_up_mix_batch_worker, &uma);
}

typedef struct {
    uint32_t      B;
    const float * blk_out; // [B][2048]
    float         w[Q4_MAX_BATCH][Q4_HC_MULT];
} hc_comb_batch_arg_t;

static void hc_combine_batch_worker(dsp_ctx_t * ctx, uint32_t tid, void * varg) {
    const hc_comb_batch_arg_t * a = (const hc_comb_batch_arg_t *) varg;
    uint32_t off = tid * 256u; // 8 HVX vectors per thread
    for (uint32_t b = 0; b < a->B; ++b) {
        const float * bo = a->blk_out + b * Q4_N_EMBD + off;
        float * rhc = ctx->vtcm_b_res_hc + b * Q4_HC_DIM;
        HVX_Vector w0 = hvx_splat_f32(a->w[b][0]), w1 = hvx_splat_f32(a->w[b][1]);
        HVX_Vector w2 = hvx_splat_f32(a->w[b][2]), w3 = hvx_splat_f32(a->w[b][3]);
        for (uint32_t v = 0; v < 8u; ++v) {
            uint32_t idx = off + (v << 5);
            HVX_Vector vb; memcpy(&vb, bo + (v << 5), 128);
            HVX_Vector * p0 = (HVX_Vector *)(rhc + 0 * Q4_N_EMBD + idx);
            HVX_Vector * p1 = (HVX_Vector *)(rhc + 1 * Q4_N_EMBD + idx);
            HVX_Vector * p2 = (HVX_Vector *)(rhc + 2 * Q4_N_EMBD + idx);
            HVX_Vector * p3 = (HVX_Vector *)(rhc + 3 * Q4_N_EMBD + idx);
            *p0 = Q6_Vsf_vadd_VsfVsf(*p0, Q6_Vsf_vmpy_VsfVsf(w0, vb));
            *p1 = Q6_Vsf_vadd_VsfVsf(*p1, Q6_Vsf_vmpy_VsfVsf(w1, vb));
            *p2 = Q6_Vsf_vadd_VsfVsf(*p2, Q6_Vsf_vmpy_VsfVsf(w2, vb));
            *p3 = Q6_Vsf_vadd_VsfVsf(*p3, Q6_Vsf_vmpy_VsfVsf(w3, vb));
        }
    }
}

static void run_hc_combine_batch(dsp_ctx_t * ctx, uint32_t B, const float * blk_out, const float (*inj)[Q4_HC_MULT]) {
    static hc_comb_batch_arg_t ca;
    ca.B = B;
    ca.blk_out = blk_out;
    for (uint32_t b = 0; b < B; ++b) {
        for (int c = 0; c < Q4_HC_MULT; ++c) ca.w[b][c] = 2.0f * sigmoid_f(inj[b][c]);
    }
    pool_run(ctx, hc_combine_batch_worker, &ca);
}

// =========================================================================
// BATCHED LAYER 1 PLE (ENGRAM) WITH ZERO-COPY CAUSAL HISTORY + COMMIT-B0!
// =========================================================================
static void commit_ple_hist(dsp_ctx_t * ctx, uint32_t k) {
    if (k == 0) return;
    if (k > Q4_MAX_SPEC_BATCH) k = Q4_MAX_SPEC_BATCH;
    float (*hist)[Q4_HC_DIM] = ctx->state->ple_hist;
    uint32_t keep = (k < Q4_PLE_HIST) ? (Q4_PLE_HIST - k) : 0u;
    if (keep > 0) memmove(&hist[0][0], &hist[k][0], keep * Q4_HC_DIM * sizeof(float));
    uint32_t src_start = (k > Q4_PLE_HIST) ? (k - Q4_PLE_HIST) : 0u;
    for (uint32_t i = src_start; i < k; ++i) {
        memcpy(&hist[keep + (i - src_start)][0], ctx->state->ple_spec_normed[i], Q4_HC_DIM * sizeof(float));
    }
}

static void commit_ple_hist_from_vtcm(dsp_ctx_t * ctx, const float * normed, uint32_t k) {
    if (k == 0) return;
    float (*hist)[Q4_HC_DIM] = ctx->state->ple_hist;
    uint32_t keep = (k < Q4_PLE_HIST) ? (Q4_PLE_HIST - k) : 0u;
    if (keep > 0) memmove(&hist[0][0], &hist[k][0], keep * Q4_HC_DIM * sizeof(float));
    uint32_t src_start = (k > Q4_PLE_HIST) ? (k - Q4_PLE_HIST) : 0u;
    for (uint32_t i = src_start; i < k; ++i) {
        vtcm_to_l1d_vec(&hist[keep + (i - src_start)][0], normed + i * Q4_HC_DIM, Q4_HC_DIM * sizeof(float));
    }
}

static __attribute__((noinline)) void run_ple_batch(
        dsp_ctx_t * ctx, const q4hex_layer_t * L, uint32_t B, uint32_t prev_commit_k, uint32_t commit_now) {
    if (prev_commit_k > 0) commit_ple_hist(ctx, prev_commit_k);

    uint64_t tw0 = HAP_perf_get_time_us();
    while (1) {
        cache_inval((const void *)&ctx->io->ple_ready, 64);
        if (ctx->io->ple_ready) break;
        asm volatile(" pause(#64)");
    }
    cache_inval((const void *)ctx->io->batch_ple_embd, B * Q4_N_EMBD * sizeof(float));
    ctx->io->us_ple_wait = HAP_perf_get_time_us() - tw0;

    float * ple_emb = ctx->vtcm_b_cur;      // [B][2048]
    memcpy(ple_emb, ctx->io->batch_ple_embd, B * Q4_N_EMBD * sizeof(float));

    float * key = ctx->vtcm_b_tmp_a;        // [B][8192]
    float * val = ctx->vtcm_b_blk_out;      // [B][2048]
    if (L->ple_key.dtype >= Q4HEX_Q4_64_T) {
        hmx_chain_mat_t ch[2] = {
            { &L->ple_key,   tref_va(ctx, &L->ple_key),   0, key, Q4_HC_DIM, 0 },
            { &L->ple_value, tref_va(ctx, &L->ple_value), 0, val, Q4_N_EMBD, 0 }
        };
        dsp_hmx_matvec_chain_pack(ctx, ple_emb, Q4_N_EMBD, Q4_N_EMBD, ch, 2u, B, NULL);
    } else {
        quantize_batch_blk64(ctx, ple_emb, Q4_N_EMBD, Q4_N_EMBD, B);
        dsp_matvec_batch_preq(ctx, &L->ple_key,   tref_va(ctx, &L->ple_key),   ple_emb, Q4_N_EMBD, key, Q4_HC_DIM, B);
        dsp_matvec_batch_preq(ctx, &L->ple_value, tref_va(ctx, &L->ple_value), ple_emb, Q4_N_EMBD, val, Q4_N_EMBD, B);
    }

    float * key_n = ctx->vtcm_b_tmp_b;      // [B][8192]
    float * gated = ctx->vtcm_b_tmp_c;      // [B][8192]
    dma_load_tref_f32(ctx, &L->ple_norm_key, ctx->vtcm_norm_w);
    for (uint32_t b = 0; b < B; ++b) {
        for (int c = 0; c < Q4_HC_MULT; ++c) {
            rms_norm_f32(key_n + b * Q4_HC_DIM + c * Q4_N_EMBD,
                         key   + b * Q4_HC_DIM + c * Q4_N_EMBD,
                         ctx->vtcm_norm_w + c * Q4_N_EMBD, Q4_N_EMBD);
        }
    }
    dma_load_tref_f32(ctx, &L->ple_norm_query, ctx->vtcm_norm_w);
    float inv_sqrt_d = 1.0f / sqrtf((float)Q4_N_EMBD);
    for (uint32_t b = 0; b < B; ++b) {
        for (int c = 0; c < Q4_HC_MULT; ++c) {
            float * qn = key + b * Q4_HC_DIM + c * Q4_N_EMBD;
            rms_norm_f32(qn, ctx->vtcm_b_res_hc + b * Q4_HC_DIM + c * Q4_N_EMBD,
                         ctx->vtcm_norm_w + c * Q4_N_EMBD, Q4_N_EMBD);
            float dot = dot_f32_hvx(key_n + b * Q4_HC_DIM + c * Q4_N_EMBD, qn, Q4_N_EMBD);
            float sc  = dot * inv_sqrt_d;
            float mag = sqrtf(fabsf(sc) > 1e-6f ? fabsf(sc) : 1e-6f);
            float sgn = (sc > 0.0f) ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
            HVX_Vector vgt = hvx_splat_f32(sigmoid_f(sgn * mag));
            const float * vb = val + b * Q4_N_EMBD;
            float * gb = gated + b * Q4_HC_DIM + c * Q4_N_EMBD;
            for (int v = 0; v < 64; ++v) {
                HVX_Vector vv; memcpy(&vv, vb + (v << 5), 128);
                HVX_Vector vg = Q6_Vsf_vmpy_VsfVsf(vv, vgt);
                memcpy(gb + (v << 5), &vg, 128);
            }
        }
    }
    dma_load_tref_f32(ctx, &L->ple_norm_conv, ctx->vtcm_norm_w);
    float * normed = key_n; // [B][8192] in VTCM
    for (uint32_t b = 0; b < B; ++b) {
        for (int c = 0; c < Q4_HC_MULT; ++c) {
            rms_norm_f32(normed + b * Q4_HC_DIM + c * Q4_N_EMBD,
                         gated  + b * Q4_HC_DIM + c * Q4_N_EMBD,
                         ctx->vtcm_norm_w + c * Q4_N_EMBD, Q4_N_EMBD);
        }
    }

    dma_load_tref_f32(ctx, &L->ple_conv1d, ctx->vtcm_norm_w);
    float (*hist)[Q4_HC_DIM] = ctx->state->ple_hist;
    for (uint32_t ch = 0; ch < Q4_HC_DIM; ch += 32u) {
        HVX_Vector wc0, wc1, wc2, wc3;
        memcpy(&wc0, ctx->vtcm_norm_w + ch * 4u +  0, 128);
        memcpy(&wc1, ctx->vtcm_norm_w + ch * 4u + 32, 128);
        memcpy(&wc2, ctx->vtcm_norm_w + ch * 4u + 64, 128);
        memcpy(&wc3, ctx->vtcm_norm_w + ch * 4u + 96, 128);
        HVX_VectorPair d01 = Q6_W_vdeal_VVR(wc1, wc0, -4);
        HVX_VectorPair d23 = Q6_W_vdeal_VVR(wc3, wc2, -4);
        HVX_VectorPair e02 = Q6_W_vdeal_VVR(Q6_V_lo_W(d23), Q6_V_lo_W(d01), -4);
        HVX_VectorPair e13 = Q6_W_vdeal_VVR(Q6_V_hi_W(d23), Q6_V_hi_W(d01), -4);
        HVX_Vector vw0 = Q6_V_lo_W(e02), vw1 = Q6_V_lo_W(e13);
        HVX_Vector vw2 = Q6_V_hi_W(e02), vw3 = Q6_V_hi_W(e13);

        for (uint32_t b = 0; b < B; ++b) {
            const float * h0 = (b >= 9u) ? (normed + (b - 9u) * Q4_HC_DIM) : hist[0u + b];
            const float * h3 = (b >= 6u) ? (normed + (b - 6u) * Q4_HC_DIM) : hist[3u + b];
            const float * h6 = (b >= 3u) ? (normed + (b - 3u) * Q4_HC_DIM) : hist[6u + b];
            const float * h9 = normed + b * Q4_HC_DIM;
            HVX_Vector vh0, vh3, vh6, vh9, vr, vg;
            memcpy(&vh0, h0 + ch, 128); memcpy(&vh3, h3 + ch, 128);
            memcpy(&vh6, h6 + ch, 128); memcpy(&vh9, h9 + ch, 128);
            HVX_Vector sum = Q6_Vsf_vadd_VsfVsf(
                Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vw0, vh0), Q6_Vsf_vmpy_VsfVsf(vw1, vh3)),
                Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(vw2, vh6), Q6_Vsf_vmpy_VsfVsf(vw3, vh9)));
            HVX_Vector vs = hvx_silu_sf(sum);
            float * res_b = ctx->vtcm_b_res_hc + b * Q4_HC_DIM;
            memcpy(&vr, res_b + ch, 128);
            memcpy(&vg, gated + b * Q4_HC_DIM + ch, 128);
            vr = Q6_Vsf_vadd_VsfVsf(vr, Q6_Vsf_vadd_VsfVsf(vg, vs));
            memcpy(res_b + ch, &vr, 128);
        }
    }
    if (commit_now) {
        commit_ple_hist_from_vtcm(ctx, normed, B);
    } else {
        // Speculative verify: b=0 is ALWAYS accepted -> commit b=0 immediately, save b=1..B-1!
        commit_ple_hist_from_vtcm(ctx, normed, 1u);
        for (uint32_t b = 1u; b < B && (b - 1u) < Q4_MAX_SPEC_BATCH; ++b) {
            vtcm_to_l1d_vec(ctx->state->ple_spec_normed[b - 1u], normed + b * Q4_HC_DIM, Q4_HC_DIM * sizeof(float));
        }
    }
}

// =========================================================================
// BATCHED GATED DELTANET (VTCM-RESIDENT RECURRENCE + ZERO-COPY LAZY COMMIT!)
// =========================================================================
typedef struct {
    int           gidx;
    uint32_t      B;
    uint32_t      prev_commit_k;
    uint32_t      commit_now;
    const float * qkvz;     // [B][12288]
    const float * w_conv;   // [8192*4]
    float       * conv_out; // [B][8192]
} gdn_conv_batch_arg_t;

static void gdn_conv_batch_worker(dsp_ctx_t * ctx, uint32_t tid, void * varg) {
    const gdn_conv_batch_arg_t * a = (const gdn_conv_batch_arg_t *) varg;
    float (*hist)[Q4_GDN_CONV_CH] = ctx->state->gdn_conv[a->gidx];
    uint32_t c0 = tid * 1024u;
    uint32_t B  = a->B;

    // Step 1: Lazy-commit previous accepted tokens' conv history in parallel!
    uint32_t pk = a->prev_commit_k;
    if (pk > 0) {
        if (pk == 1u) {
            memcpy(&hist[0][c0], &hist[1][c0], 1024u * sizeof(float));
            memcpy(&hist[1][c0], &hist[2][c0], 1024u * sizeof(float));
            memcpy(&hist[2][c0], &ctx->state->gdn_spec_qkv[a->gidx][0][c0], 1024u * sizeof(float));
        } else if (pk == 2u) {
            memcpy(&hist[0][c0], &hist[2][c0], 1024u * sizeof(float));
            memcpy(&hist[1][c0], &ctx->state->gdn_spec_qkv[a->gidx][0][c0], 1024u * sizeof(float));
            memcpy(&hist[2][c0], &ctx->state->gdn_spec_qkv[a->gidx][1][c0], 1024u * sizeof(float));
        } else {
            memcpy(&hist[0][c0], &ctx->state->gdn_spec_qkv[a->gidx][pk - 3u][c0], 1024u * sizeof(float));
            memcpy(&hist[1][c0], &ctx->state->gdn_spec_qkv[a->gidx][pk - 2u][c0], 1024u * sizeof(float));
            memcpy(&hist[2][c0], &ctx->state->gdn_spec_qkv[a->gidx][pk - 1u][c0], 1024u * sizeof(float));
        }
    }

    // Step 2: Pure HVX 4-way vdeal vectorized causal conv1d + SiLU (ZERO scalar loop!)
    for (uint32_t ch = c0; ch < c0 + 1024u; ch += 32u) {
        HVX_Vector wc0, wc1, wc2, wc3;
        memcpy(&wc0, a->w_conv + ch * 4u +  0, 128);
        memcpy(&wc1, a->w_conv + ch * 4u + 32, 128);
        memcpy(&wc2, a->w_conv + ch * 4u + 64, 128);
        memcpy(&wc3, a->w_conv + ch * 4u + 96, 128);
        HVX_VectorPair d01 = Q6_W_vdeal_VVR(wc1, wc0, -4);
        HVX_VectorPair d23 = Q6_W_vdeal_VVR(wc3, wc2, -4);
        HVX_VectorPair e02 = Q6_W_vdeal_VVR(Q6_V_lo_W(d23), Q6_V_lo_W(d01), -4);
        HVX_VectorPair e13 = Q6_W_vdeal_VVR(Q6_V_hi_W(d23), Q6_V_hi_W(d01), -4);
        HVX_Vector vw0 = Q6_V_lo_W(e02), vw1 = Q6_V_lo_W(e13);
        HVX_Vector vw2 = Q6_V_hi_W(e02), vw3 = Q6_V_hi_W(e13);

        for (uint32_t b = 0; b < B; ++b) {
            const float * h0 = (b >= 3u) ? (a->qkvz + (b - 3u) * 12288u) : hist[0u + b];
            const float * h1 = (b >= 2u) ? (a->qkvz + (b - 2u) * 12288u) : hist[1u + b];
            const float * h2 = (b >= 1u) ? (a->qkvz + (b - 1u) * 12288u) : hist[2u + b];
            const float * h3 = a->qkvz + b * 12288u;
            HVX_Vector vh0, vh1, vh2, vh3;
            memcpy(&vh0, h0 + ch, 128); memcpy(&vh1, h1 + ch, 128);
            memcpy(&vh2, h2 + ch, 128); memcpy(&vh3, h3 + ch, 128);
            HVX_Vector sum_q = Q6_Vqf32_vadd_Vqf32Vqf32(
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vw0, vh0), Q6_Vqf32_vmpy_VsfVsf(vw1, vh1)),
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vw2, vh2), Q6_Vqf32_vmpy_VsfVsf(vw3, vh3)));
            HVX_Vector sum = Q6_Vsf_equals_Vqf32(sum_q);
            HVX_Vector vo = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(sum_q, hvx_sigmoid_qf32(sum)));
            memcpy(a->conv_out + b * Q4_GDN_CONV_CH + ch, &vo, 128);
        }
    }

    // Step 3: Commit conv history directly (all B for commit_now=1, or b=0 + save b=1..B-1 for verify!)
    if (a->commit_now) {
        if (B == 1u) {
            memcpy(&hist[0][c0], &hist[1][c0], 1024u * sizeof(float));
            memcpy(&hist[1][c0], &hist[2][c0], 1024u * sizeof(float));
            vtcm_to_l1d_vec(&hist[2][c0], a->qkvz + 0u * 12288u + c0, 1024u * sizeof(float));
        } else if (B == 2u) {
            memcpy(&hist[0][c0], &hist[2][c0], 1024u * sizeof(float));
            vtcm_to_l1d_vec(&hist[1][c0], a->qkvz + 0u * 12288u + c0, 1024u * sizeof(float));
            vtcm_to_l1d_vec(&hist[2][c0], a->qkvz + 1u * 12288u + c0, 1024u * sizeof(float));
        } else {
            vtcm_to_l1d_vec(&hist[0][c0], a->qkvz + (B - 3u) * 12288u + c0, 1024u * sizeof(float));
            vtcm_to_l1d_vec(&hist[1][c0], a->qkvz + (B - 2u) * 12288u + c0, 1024u * sizeof(float));
            vtcm_to_l1d_vec(&hist[2][c0], a->qkvz + (B - 1u) * 12288u + c0, 1024u * sizeof(float));
        }
    } else {
        // Speculative verify: commit b=0 immediately, save b=1..B-1 into gdn_spec_qkv[0..B-2]!
        memcpy(&hist[0][c0], &hist[1][c0], 1024u * sizeof(float));
        memcpy(&hist[1][c0], &hist[2][c0], 1024u * sizeof(float));
        vtcm_to_l1d_vec(&hist[2][c0], a->qkvz + 0u * 12288u + c0, 1024u * sizeof(float));
        for (uint32_t b = 1u; b < B && (b - 1u) < Q4_MAX_SPEC_BATCH; ++b) {
            vtcm_to_l1d_vec(&ctx->state->gdn_spec_qkv[a->gidx][b - 1u][c0], a->qkvz + b * 12288u + c0, 1024u * sizeof(float));
        }
    }

    // Step 4: FUSED parallel Q/K L2-norm across tid=0..3!
    if (tid < 4u) {
        for (uint32_t b = 0; b < B; ++b) {
            float * cb = a->conv_out + b * Q4_GDN_CONV_CH;
            for (uint32_t lh = 0; lh < 8u; ++lh) {
                HVX_Vector * hp = (HVX_Vector *)(cb + c0 + lh * 128u);
                HVX_Vector sv = Q6_Vsf_vadd_VsfVsf(
                    Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hp[0], hp[0]), Q6_Vsf_vmpy_VsfVsf(hp[1], hp[1])),
                    Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(hp[2], hp[2]), Q6_Vsf_vmpy_VsfVsf(hp[3], hp[3])));
                HVX_Vector vi = hvx_splat_f32(1.0f / sqrtf(hvx_hsum_sf(sv) + RMS_EPS));
                hp[0] = Q6_Vsf_vmpy_VsfVsf(hp[0], vi);
                hp[1] = Q6_Vsf_vmpy_VsfVsf(hp[1], vi);
                hp[2] = Q6_Vsf_vmpy_VsfVsf(hp[2], vi);
                hp[3] = Q6_Vsf_vmpy_VsfVsf(hp[3], vi);
            }
        }
    }
}

// Single-head in-place GDN FP16 VTCM recurrence step (qh == NULL -> replay-only!)
static __attribute__((noinline)) void gdn_head_step_inplace(
        uint16_t * S_vtcm, const float * kv, const float * vh, const float * qh,
        float dec, float bval, float * head_out) {
    const float q_scale = 1.0f / sqrtf((float)Q4_GDN_HEAD_D);
    HVX_Vector vdec = hvx_splat_f32(dec);
    HVX_Vector vk0, vk1, vk2, vk3, vq0, vq1, vq2, vq3;
    memcpy(&vk0, kv + 0,  128); memcpy(&vk1, kv + 32, 128);
    memcpy(&vk2, kv + 64, 128); memcpy(&vk3, kv + 96, 128);
    if (qh) {
        memcpy(&vq0, qh + 0,  128); memcpy(&vq1, qh + 32, 128);
        memcpy(&vq2, qh + 64, 128); memcpy(&vq3, qh + 96, 128);
    }

    for (int j = 0; j < Q4_GDN_HEAD_D; j += 4) {
        HVX_Vector * rp0 = (HVX_Vector *)(S_vtcm + (j + 0) * Q4_GDN_HEAD_D);
        HVX_Vector * rp1 = (HVX_Vector *)(S_vtcm + (j + 1) * Q4_GDN_HEAD_D);
        HVX_Vector * rp2 = (HVX_Vector *)(S_vtcm + (j + 2) * Q4_GDN_HEAD_D);
        HVX_Vector * rp3 = (HVX_Vector *)(S_vtcm + (j + 3) * Q4_GDN_HEAD_D);

        HVX_VectorPair p00 = Q6_Wsf_vcvt_Vhf(rp0[0]), p01 = Q6_Wsf_vcvt_Vhf(rp0[1]);
        HVX_VectorPair p10 = Q6_Wsf_vcvt_Vhf(rp1[0]), p11 = Q6_Wsf_vcvt_Vhf(rp1[1]);
        HVX_VectorPair p20 = Q6_Wsf_vcvt_Vhf(rp2[0]), p21 = Q6_Wsf_vcvt_Vhf(rp2[1]);
        HVX_VectorPair p30 = Q6_Wsf_vcvt_Vhf(rp3[0]), p31 = Q6_Wsf_vcvt_Vhf(rp3[1]);

        HVX_Vector r00 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p00), vdec), r01 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p00), vdec);
        HVX_Vector r02 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p01), vdec), r03 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p01), vdec);
        HVX_Vector r10 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p10), vdec), r11 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p10), vdec);
        HVX_Vector r12 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p11), vdec), r13 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p11), vdec);
        HVX_Vector r20 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p20), vdec), r21 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p20), vdec);
        HVX_Vector r22 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p21), vdec), r23 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p21), vdec);
        HVX_Vector r30 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p30), vdec), r31 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p30), vdec);
        HVX_Vector r32 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(p31), vdec), r33 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(p31), vdec);

        HVX_Vector k0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(r00, vk0), Q6_Vsf_vmpy_VsfVsf(r01, vk1)),
                                           Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(r02, vk2), Q6_Vsf_vmpy_VsfVsf(r03, vk3)));
        HVX_Vector k1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(r10, vk0), Q6_Vsf_vmpy_VsfVsf(r11, vk1)),
                                           Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(r12, vk2), Q6_Vsf_vmpy_VsfVsf(r13, vk3)));
        HVX_Vector k2 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(r20, vk0), Q6_Vsf_vmpy_VsfVsf(r21, vk1)),
                                           Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(r22, vk2), Q6_Vsf_vmpy_VsfVsf(r23, vk3)));
        HVX_Vector k3 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(r30, vk0), Q6_Vsf_vmpy_VsfVsf(r31, vk1)),
                                           Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(r32, vk2), Q6_Vsf_vmpy_VsfVsf(r33, vk3)));
        float sk4[4];
        hvx_hsum4_sf(k0, k1, k2, k3, sk4);

        HVX_Vector d0 = hvx_splat_f32((vh[j + 0] - sk4[0]) * bval);
        HVX_Vector d1 = hvx_splat_f32((vh[j + 1] - sk4[1]) * bval);
        HVX_Vector d2 = hvx_splat_f32((vh[j + 2] - sk4[2]) * bval);
        HVX_Vector d3 = hvx_splat_f32((vh[j + 3] - sk4[3]) * bval);

        r00 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d0, vk0), r00); r01 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d0, vk1), r01);
        r02 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d0, vk2), r02); r03 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d0, vk3), r03);
        r10 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d1, vk0), r10); r11 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d1, vk1), r11);
        r12 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d1, vk2), r12); r13 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d1, vk3), r13);
        r20 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d2, vk0), r20); r21 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d2, vk1), r21);
        r22 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d2, vk2), r22); r23 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d2, vk3), r23);
        r30 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d3, vk0), r30); r31 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d3, vk1), r31);
        r32 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d3, vk2), r32); r33 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(d3, vk3), r33);

        rp0[0] = Q6_Vhf_vcvt_VsfVsf(r00, r01); rp0[1] = Q6_Vhf_vcvt_VsfVsf(r02, r03);
        rp1[0] = Q6_Vhf_vcvt_VsfVsf(r10, r11); rp1[1] = Q6_Vhf_vcvt_VsfVsf(r12, r13);
        rp2[0] = Q6_Vhf_vcvt_VsfVsf(r20, r21); rp2[1] = Q6_Vhf_vcvt_VsfVsf(r22, r23);
        rp3[0] = Q6_Vhf_vcvt_VsfVsf(r30, r31); rp3[1] = Q6_Vhf_vcvt_VsfVsf(r32, r33);

        if (qh) {
            HVX_Vector q0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(r00, vq0), Q6_Vsf_vmpy_VsfVsf(r01, vq1)),
                                               Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(r02, vq2), Q6_Vsf_vmpy_VsfVsf(r03, vq3)));
            HVX_Vector q1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(r10, vq0), Q6_Vsf_vmpy_VsfVsf(r11, vq1)),
                                               Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(r12, vq2), Q6_Vsf_vmpy_VsfVsf(r13, vq3)));
            HVX_Vector q2 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(r20, vq0), Q6_Vsf_vmpy_VsfVsf(r21, vq1)),
                                               Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(r22, vq2), Q6_Vsf_vmpy_VsfVsf(r23, vq3)));
            HVX_Vector q3 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(r30, vq0), Q6_Vsf_vmpy_VsfVsf(r31, vq1)),
                                               Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(r32, vq2), Q6_Vsf_vmpy_VsfVsf(r33, vq3)));
            float sq4[4];
            hvx_hsum4_sf(q0, q1, q2, q3, sq4);
            head_out[j + 0] = sq4[0] * q_scale;
            head_out[j + 1] = sq4[1] * q_scale;
            head_out[j + 2] = sq4[2] * q_scale;
            head_out[j + 3] = sq4[3] * q_scale;
        }
    }
}

typedef struct {
    int     gidx;
    uint32_t B;
    uint32_t prev_commit_k;
    uint32_t commit_now;
    float * conv_out; // [B][8192]
    float * qkvz;     // [B][12288] (z is at +8192)
    float   beta[Q4_MAX_BATCH][32];
    float   dec[Q4_MAX_BATCH][32];
    float * ssm_norm;
    float * gdn_out;  // [B][4096]
} gdn_recur_batch_arg_t;

// Fast 4-row horizontal sum packed into lanes [0..3] of ONE HVX vector (pack-early tree: 21 HVX ops vs 43 -> 2x faster!)
static inline HVX_Vector hvx_hsum4_pack_sf(HVX_Vector v0, HVX_Vector v1, HVX_Vector v2, HVX_Vector v3) {
    HVX_Vector q0 = Q6_Vqf32_vadd_VsfVsf(v0, Q6_V_vror_VR(v0, 64));
    HVX_Vector q1 = Q6_Vqf32_vadd_VsfVsf(v1, Q6_V_vror_VR(v1, 64));
    HVX_Vector q2 = Q6_Vqf32_vadd_VsfVsf(v2, Q6_V_vror_VR(v2, 64));
    HVX_Vector q3 = Q6_Vqf32_vadd_VsfVsf(v3, Q6_V_vror_VR(v3, 64));
    HVX_Vector p01 = Q6_V_lo_W(Q6_W_vshuff_VVR(q1, q0, -4));
    HVX_Vector p23 = Q6_V_lo_W(Q6_W_vshuff_VVR(q3, q2, -4));
    p01 = Q6_Vqf32_vadd_Vqf32Vqf32(p01, Q6_V_vror_VR(p01, 64));
    p23 = Q6_Vqf32_vadd_Vqf32Vqf32(p23, Q6_V_vror_VR(p23, 64));
    HVX_Vector p = Q6_V_lo_W(Q6_W_vshuff_VVR(p23, p01, -8));
    p = Q6_Vqf32_vadd_Vqf32Vqf32(p, Q6_V_vror_VR(p, 64));
    p = Q6_Vqf32_vadd_Vqf32Vqf32(p, Q6_V_vror_VR(p, 32));
    p = Q6_Vqf32_vadd_Vqf32Vqf32(p, Q6_V_vror_VR(p, 16));
    return Q6_Vsf_equals_Vqf32(p);
}

// Zero-spill helper: replay pk previously-accepted tokens in-place on S_vtcm (k outer -> hoisted K/dec/beta!)
static __attribute__((noinline)) void gdn_replay_head_vtcm(
        uint16_t * restrict S_vtcm, const dsp_state_t * st, int gidx, uint32_t h,
        uint32_t pk, th_scratch_t * restrict scr) {
    uint32_t dv_buf[32] __attribute__((aligned(128)));
    for (uint32_t k = 0; k < pk; ++k) {
        vtcm_to_l1d_vec(scr->tmp_vh, st->gdn_spec_v[gidx][k] + h * Q4_GDN_HEAD_D, Q4_GDN_HEAD_D * sizeof(float));
        const HVX_Vector vk0 = scr->gdn_skhf[k][0];
        const HVX_Vector vk1 = scr->gdn_skhf[k][1];
        const HVX_Vector vd  = scr->gdn_svdec[k];
        const HVX_Vector v_dec_sf  = hvx_splat_f32(st->gdn_spec_dec[gidx][k][h]);
        const HVX_Vector v_beta_qf = hvx_sf_to_qf32(hvx_splat_f32(st->gdn_spec_beta[gidx][k][h]));

        #pragma clang loop unroll(disable)
        for (int j = 0; j < Q4_GDN_HEAD_D; j += 4) {
            HVX_Vector * rp0 = (HVX_Vector *)(S_vtcm + (j + 0) * Q4_GDN_HEAD_D);
            HVX_Vector * rp1 = (HVX_Vector *)(S_vtcm + (j + 1) * Q4_GDN_HEAD_D);
            HVX_Vector * rp2 = (HVX_Vector *)(S_vtcm + (j + 2) * Q4_GDN_HEAD_D);
            HVX_Vector * rp3 = (HVX_Vector *)(S_vtcm + (j + 3) * Q4_GDN_HEAD_D);

            HVX_Vector s00 = rp0[0], s01 = rp0[1];
            HVX_Vector s10 = rp1[0], s11 = rp1[1];
            HVX_Vector s20 = rp2[0], s21 = rp2[1];
            HVX_Vector s30 = rp3[0], s31 = rp3[1];

            HVX_Vector k0 = Q6_Vsf_vdmpyacc_VsfVhfVhf(Q6_Vsf_vdmpy_VhfVhf(s00, vk0), s01, vk1);
            HVX_Vector k1 = Q6_Vsf_vdmpyacc_VsfVhfVhf(Q6_Vsf_vdmpy_VhfVhf(s10, vk0), s11, vk1);
            HVX_Vector k2 = Q6_Vsf_vdmpyacc_VsfVhfVhf(Q6_Vsf_vdmpy_VhfVhf(s20, vk0), s21, vk1);
            HVX_Vector k3 = Q6_Vsf_vdmpyacc_VsfVhfVhf(Q6_Vsf_vdmpy_VhfVhf(s30, vk0), s31, vk1);

            HVX_Vector vsk = hvx_hsum4_pack_sf(k0, k1, k2, k3);
            HVX_Vector vvh; memcpy(&vvh, scr->tmp_vh + j, 128);
            HVX_Vector vdf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(
                Q6_Vqf32_vsub_VsfVqf32(vvh, Q6_Vqf32_vmpy_VsfVsf(vsk, v_dec_sf)), v_beta_qf));
            HVX_Vector vdh = Q6_Vhf_vcvt_VsfVsf(vdf, vdf);
            memcpy(dv_buf, &vdh, 128);

            // Compute s*vd first to completely hide 4-cycle L1D store->load forwarding!
            HVX_Vector t00 = Q6_Vqf16_vmpy_VhfVhf(s00, vd), t01 = Q6_Vqf16_vmpy_VhfVhf(s01, vd);
            HVX_Vector t10 = Q6_Vqf16_vmpy_VhfVhf(s10, vd), t11 = Q6_Vqf16_vmpy_VhfVhf(s11, vd);
            HVX_Vector t20 = Q6_Vqf16_vmpy_VhfVhf(s20, vd), t21 = Q6_Vqf16_vmpy_VhfVhf(s21, vd);
            HVX_Vector t30 = Q6_Vqf16_vmpy_VhfVhf(s30, vd), t31 = Q6_Vqf16_vmpy_VhfVhf(s31, vd);

            HVX_Vector dv0 = Q6_V_vsplat_R((int32_t)dv_buf[0]);
            rp0[0] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vmpy_VhfVhf(dv0, vk0), t00));
            rp0[1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vmpy_VhfVhf(dv0, vk1), t01));
            HVX_Vector dv1 = Q6_V_vsplat_R((int32_t)dv_buf[1]);
            rp1[0] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vmpy_VhfVhf(dv1, vk0), t10));
            rp1[1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vmpy_VhfVhf(dv1, vk1), t11));
            HVX_Vector dv2 = Q6_V_vsplat_R((int32_t)dv_buf[2]);
            rp2[0] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vmpy_VhfVhf(dv2, vk0), t20));
            rp2[1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vmpy_VhfVhf(dv2, vk1), t21));
            HVX_Vector dv3 = Q6_V_vsplat_R((int32_t)dv_buf[3]);
            rp3[0] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vmpy_VhfVhf(dv3, vk0), t30));
            rp3[1] = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vmpy_VhfVhf(dv3, vk1), t31));
        }
    }
}

// Zero-spill helper: run current batch b=0..B-1 on S_vtcm (1-vcvt + 4-vsplat -> peak 18 HVX regs, 0 spills!)
static __attribute__((noinline)) void gdn_batch_head_vtcm(
        uint16_t * restrict S_vtcm, const gdn_recur_batch_arg_t * a, uint32_t h,
        th_scratch_t * restrict scr) {
    const uint32_t B = a->B;
    const uint32_t commit_now = a->commit_now;
    uint32_t dv_buf[32] __attribute__((aligned(128)));

    #pragma clang loop unroll(disable)
    for (int j = 0; j < Q4_GDN_HEAD_D; j += 4) {
        HVX_Vector * rp0 = (HVX_Vector *)(S_vtcm + (j + 0) * Q4_GDN_HEAD_D);
        HVX_Vector * rp1 = (HVX_Vector *)(S_vtcm + (j + 1) * Q4_GDN_HEAD_D);
        HVX_Vector * rp2 = (HVX_Vector *)(S_vtcm + (j + 2) * Q4_GDN_HEAD_D);
        HVX_Vector * rp3 = (HVX_Vector *)(S_vtcm + (j + 3) * Q4_GDN_HEAD_D);

        HVX_Vector s00 = rp0[0], s01 = rp0[1];
        HVX_Vector s10 = rp1[0], s11 = rp1[1];
        HVX_Vector s20 = rp2[0], s21 = rp2[1];
        HVX_Vector s30 = rp3[0], s31 = rp3[1];

        #pragma clang loop unroll(disable)
        for (uint32_t b = 0; b < B; ++b) {
            HVX_Vector vk0 = scr->gdn_khf[b][0], vk1 = scr->gdn_khf[b][1];

            HVX_Vector k0 = Q6_Vsf_vdmpyacc_VsfVhfVhf(Q6_Vsf_vdmpy_VhfVhf(s00, vk0), s01, vk1);
            HVX_Vector k1 = Q6_Vsf_vdmpyacc_VsfVhfVhf(Q6_Vsf_vdmpy_VhfVhf(s10, vk0), s11, vk1);
            HVX_Vector k2 = Q6_Vsf_vdmpyacc_VsfVhfVhf(Q6_Vsf_vdmpy_VhfVhf(s20, vk0), s21, vk1);
            HVX_Vector k3 = Q6_Vsf_vdmpyacc_VsfVhfVhf(Q6_Vsf_vdmpy_VhfVhf(s30, vk0), s31, vk1);

            HVX_Vector vsk = hvx_hsum4_pack_sf(k0, k1, k2, k3);
            HVX_Vector vvh; memcpy(&vvh, scr->b_hu[b] + j, 128);
            HVX_Vector vdf = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(
                Q6_Vqf32_vsub_VsfVqf32(vvh, Q6_Vqf32_vmpy_VsfVsf(vsk, scr->gdn_vdec_sf[b])),
                scr->gdn_vbeta_qf[b]));
            HVX_Vector vdh = Q6_Vhf_vcvt_VsfVsf(vdf, vdf);
            memcpy(dv_buf, &vdh, 128);

            HVX_Vector vd = scr->gdn_vdec[b];
            HVX_Vector t00 = Q6_Vqf16_vmpy_VhfVhf(s00, vd), t01 = Q6_Vqf16_vmpy_VhfVhf(s01, vd);
            HVX_Vector t10 = Q6_Vqf16_vmpy_VhfVhf(s10, vd), t11 = Q6_Vqf16_vmpy_VhfVhf(s11, vd);
            HVX_Vector t20 = Q6_Vqf16_vmpy_VhfVhf(s20, vd), t21 = Q6_Vqf16_vmpy_VhfVhf(s21, vd);
            HVX_Vector t30 = Q6_Vqf16_vmpy_VhfVhf(s30, vd), t31 = Q6_Vqf16_vmpy_VhfVhf(s31, vd);

            HVX_Vector dv = Q6_V_vsplat_R((int32_t)dv_buf[0]);
            s00 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vmpy_VhfVhf(dv, vk0), t00));
            s01 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vmpy_VhfVhf(dv, vk1), t01));
            dv  = Q6_V_vsplat_R((int32_t)dv_buf[1]);
            s10 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vmpy_VhfVhf(dv, vk0), t10));
            s11 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vmpy_VhfVhf(dv, vk1), t11));
            dv  = Q6_V_vsplat_R((int32_t)dv_buf[2]);
            s20 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vmpy_VhfVhf(dv, vk0), t20));
            s21 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vmpy_VhfVhf(dv, vk1), t21));
            dv  = Q6_V_vsplat_R((int32_t)dv_buf[3]);
            s30 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vmpy_VhfVhf(dv, vk0), t30));
            s31 = Q6_Vhf_equals_Vqf16(Q6_Vqf16_vadd_Vqf16Vqf16(Q6_Vqf16_vmpy_VhfVhf(dv, vk1), t31));

            if (!commit_now && b == 0u) {
                rp0[0] = s00; rp0[1] = s01;
                rp1[0] = s10; rp1[1] = s11;
                rp2[0] = s20; rp2[1] = s21;
                rp3[0] = s30; rp3[1] = s31;
            }

            HVX_Vector vq0 = scr->gdn_qhf[b][0], vq1 = scr->gdn_qhf[b][1];
            HVX_Vector q0 = Q6_Vsf_vdmpyacc_VsfVhfVhf(Q6_Vsf_vdmpy_VhfVhf(s00, vq0), s01, vq1);
            HVX_Vector q1 = Q6_Vsf_vdmpyacc_VsfVhfVhf(Q6_Vsf_vdmpy_VhfVhf(s10, vq0), s11, vq1);
            HVX_Vector q2 = Q6_Vsf_vdmpyacc_VsfVhfVhf(Q6_Vsf_vdmpy_VhfVhf(s20, vq0), s21, vq1);
            HVX_Vector q3 = Q6_Vsf_vdmpyacc_VsfVhfVhf(Q6_Vsf_vdmpy_VhfVhf(s30, vq0), s31, vq1);
            HVX_Vector vout = hvx_hsum4_pack_sf(q0, q1, q2, q3);
            memcpy(scr->b_hg[b] + j, &vout, 128);
        }

        if (commit_now) {
            rp0[0] = s00; rp0[1] = s01;
            rp1[0] = s10; rp1[1] = s11;
            rp2[0] = s20; rp2[1] = s21;
            rp3[0] = s30; rp3[1] = s31;
        }
    }
}

static void gdn_recur_batch_worker(dsp_ctx_t * ctx, uint32_t tid, void * varg) {
    const gdn_recur_batch_arg_t * a = (const gdn_recur_batch_arg_t *) varg;
    const uint32_t s_bytes = Q4_GDN_HEAD_D * Q4_GDN_HEAD_D * sizeof(uint16_t);
    const HVX_Vector v_qscale = hvx_splat_f32(1.0f / sqrtf((float)Q4_GDN_HEAD_D));
    dma2d_t * d_in  = &ctx->dma_desc_ddr[tid * 3u];
    dma2d_t * d_out = &ctx->dma_desc_ddr[tid * 3u + 2];
    th_scratch_t * scr = ctx->l1_th[tid];
    uint32_t B = a->B;
    uint32_t pk = a->prev_commit_k;

    uint32_t h0 = tid * 4u;
    fill_dma_desc(&d_in[0], (uint64_t)(uintptr_t)ctx->vtcm_gdn_buf[tid][0],
                  (uint64_t)(uintptr_t)ctx->state->gdn_state[a->gidx][h0], s_bytes);
    dmstart_hw(&d_in[0]);

    for (uint32_t lh = 0; lh < 4u; ++lh) {
        uint32_t cs = lh & 1u;
        uint32_t h  = tid * 4u + lh;
        uint32_t kh = h % Q4_GDN_K_HEADS;

        if (lh == 0u) {
            while (!((volatile const dma2d_t *)&d_in[0])->done) dmpoll_hw();
        } else {
            // d_out was dmlink'd AFTER d_in[cs] at end of lh-1 -> waiting d_out guarantees BOTH d_in[cs] & d_out finished!
            while (!((volatile const dma2d_t *)d_out)->done) dmpoll_hw();
        }
        if (lh + 1u < 4u) {
            uint32_t ns = cs ^ 1u;
            fill_dma_desc(&d_in[ns], (uint64_t)(uintptr_t)ctx->vtcm_gdn_buf[tid][ns],
                          (uint64_t)(uintptr_t)ctx->state->gdn_state[a->gidx][h + 1u], s_bytes);
            dmstart_hw(&d_in[ns]);
        }

        // Pre-convert K/Q/dec (RNE FP16!) ONCE per head in L1D scratch
        for (uint32_t k = 0; k < pk; ++k) {
            const float * kv = ctx->state->gdn_spec_k[a->gidx][k] + kh * Q4_GDN_HEAD_D;
            HVX_Vector x0, x1, x2, x3;
            memcpy(&x0, kv + 0, 128); memcpy(&x1, kv + 32, 128);
            memcpy(&x2, kv + 64, 128); memcpy(&x3, kv + 96, 128);
            scr->gdn_skhf[k][0] = Q6_Vhf_vcvt_VsfVsf(x0, x1);
            scr->gdn_skhf[k][1] = Q6_Vhf_vcvt_VsfVsf(x2, x3);
            scr->gdn_svdec[k]   = Q6_Vh_vsplat_R((int16_t)f32_to_fp16(ctx->state->gdn_spec_dec[a->gidx][k][h]));
        }
        for (uint32_t b = 0; b < B; ++b) {
            const float * cb = a->conv_out + b * Q4_GDN_CONV_CH;
            const float * qh = cb + kh * Q4_GDN_HEAD_D;
            const float * kv = cb + 2048u + kh * Q4_GDN_HEAD_D;
            vtcm_to_l1d_vec(scr->b_hu[b], cb + 4096u + h * Q4_GDN_HEAD_D, Q4_GDN_HEAD_D * sizeof(float));
            HVX_Vector x0, x1, x2, x3;
            memcpy(&x0, kv + 0, 128); memcpy(&x1, kv + 32, 128);
            memcpy(&x2, kv + 64, 128); memcpy(&x3, kv + 96, 128);
            scr->gdn_khf[b][0] = Q6_Vhf_vcvt_VsfVsf(x0, x1);
            scr->gdn_khf[b][1] = Q6_Vhf_vcvt_VsfVsf(x2, x3);
            memcpy(&x0, qh + 0, 128); memcpy(&x1, qh + 32, 128);
            memcpy(&x2, qh + 64, 128); memcpy(&x3, qh + 96, 128);
            scr->gdn_qhf[b][0] = Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x0, v_qscale), Q6_Vsf_vmpy_VsfVsf(x1, v_qscale));
            scr->gdn_qhf[b][1] = Q6_Vhf_vcvt_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x2, v_qscale), Q6_Vsf_vmpy_VsfVsf(x3, v_qscale));
            scr->gdn_vdec[b]     = Q6_Vh_vsplat_R((int16_t)f32_to_fp16(a->dec[b][h]));
            scr->gdn_vdec_sf[b]  = hvx_splat_f32(a->dec[b][h]);
            scr->gdn_vbeta_qf[b] = hvx_sf_to_qf32(hvx_splat_f32(a->beta[b][h]));
        }

        uint16_t * S_vtcm = ctx->vtcm_gdn_buf[tid][cs];
        if (pk > 0u) gdn_replay_head_vtcm(S_vtcm, ctx->state, a->gidx, h, pk, scr);
        gdn_batch_head_vtcm(S_vtcm, a, h, scr);

        // Hardware-link d_out AFTER d_in[cs^1] (zero polling stall while running epilogue!)
        fill_dma_desc(d_out, (uint64_t)(uintptr_t)ctx->state->gdn_state[a->gidx][h],
                      (uint64_t)(uintptr_t)S_vtcm, s_bytes);
        if (lh + 1u < 4u) {
            dmlink_hw(&d_in[cs ^ 1u], d_out);
        } else {
            dmstart_hw(d_out);
        }

        for (uint32_t b = 0; b < B; ++b) {
            if (!a->commit_now && b >= 1u && (b - 1u) < Q4_MAX_SPEC_BATCH) {
                memcpy(ctx->state->gdn_spec_v[a->gidx][b - 1u] + h * Q4_GDN_HEAD_D, scr->b_hu[b], Q4_GDN_HEAD_D * sizeof(float));
                ctx->state->gdn_spec_dec[a->gidx][b - 1u][h]  = a->dec[b][h];
                ctx->state->gdn_spec_beta[a->gidx][b - 1u][h] = a->beta[b][h];
            }
            float * ho_dst = a->gdn_out + b * Q4_GDN_VAL_D + h * Q4_GDN_HEAD_D;
            rms_norm_f32(ho_dst, scr->b_hg[b], a->ssm_norm, Q4_GDN_HEAD_D);
            const HVX_Vector * zh = (const HVX_Vector *)(a->qkvz + b * 12288u + 8192u + h * Q4_GDN_HEAD_D);
            HVX_Vector * hp = (HVX_Vector *) ho_dst;
            for (int v = 0; v < 4; ++v) {
                hp[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_sf_to_qf32(hp[v]), hvx_sigmoid_qf32(zh[v])));
            }
            if (ctx->hdr.version < 2u && b < Q4_MAX_SPEC_BATCH) {
                quantize_x_blk64(ho_dst, ctx->vtcm_b_xq64 + b * Q4DF2_N_ENC_IN + h * Q4_GDN_HEAD_D,
                                 scr->b_hs64[b] + lh * 2u, Q4_GDN_HEAD_D);
            }
        }
    }
    dmwait_hw();
}

// Standalone commit worker (used by Q4_CMD_COMMIT_ONLY when switching modes)
typedef struct { int gidx; uint32_t pk; } gdn_commit_arg_t;
static void gdn_commit_only_worker(dsp_ctx_t * ctx, uint32_t tid, void * varg) {
    const gdn_commit_arg_t * a = (const gdn_commit_arg_t *) varg;
    uint32_t c0 = tid * 1024u;
    float (*hist)[Q4_GDN_CONV_CH] = ctx->state->gdn_conv[a->gidx];
    uint32_t pk = a->pk;
    if (pk == 1u) {
        memcpy(&hist[0][c0], &hist[1][c0], 1024u * sizeof(float));
        memcpy(&hist[1][c0], &hist[2][c0], 1024u * sizeof(float));
        memcpy(&hist[2][c0], &ctx->state->gdn_spec_qkv[a->gidx][0][c0], 1024u * sizeof(float));
    } else if (pk == 2u) {
        memcpy(&hist[0][c0], &hist[2][c0], 1024u * sizeof(float));
        memcpy(&hist[1][c0], &ctx->state->gdn_spec_qkv[a->gidx][0][c0], 1024u * sizeof(float));
        memcpy(&hist[2][c0], &ctx->state->gdn_spec_qkv[a->gidx][1][c0], 1024u * sizeof(float));
    } else if (pk >= 3u) {
        memcpy(&hist[0][c0], &ctx->state->gdn_spec_qkv[a->gidx][pk - 3u][c0], 1024u * sizeof(float));
        memcpy(&hist[1][c0], &ctx->state->gdn_spec_qkv[a->gidx][pk - 2u][c0], 1024u * sizeof(float));
        memcpy(&hist[2][c0], &ctx->state->gdn_spec_qkv[a->gidx][pk - 1u][c0], 1024u * sizeof(float));
    }
    const uint32_t s_bytes = Q4_GDN_HEAD_D * Q4_GDN_HEAD_D * sizeof(uint16_t);
    dma2d_t * d = &ctx->dma_desc_ddr[tid * 3u];
    uint16_t * S_vtcm = ctx->vtcm_gdn_buf[tid][0];
    for (uint32_t lh = 0; lh < 4u; ++lh) {
        uint32_t h = tid * 4u + lh, kh = h % Q4_GDN_K_HEADS;
        dma_copy_sync(d, (uint64_t)(uintptr_t)S_vtcm, (uint64_t)(uintptr_t)ctx->state->gdn_state[a->gidx][h], s_bytes);
        for (uint32_t k = 0; k < pk; ++k) {
            gdn_head_step_inplace(S_vtcm,
                                  ctx->state->gdn_spec_k[a->gidx][k] + kh * Q4_GDN_HEAD_D,
                                  ctx->state->gdn_spec_v[a->gidx][k] + h  * Q4_GDN_HEAD_D,
                                  NULL, ctx->state->gdn_spec_dec[a->gidx][k][h], ctx->state->gdn_spec_beta[a->gidx][k][h], NULL);
        }
        dma_copy_sync(d, (uint64_t)(uintptr_t)ctx->state->gdn_state[a->gidx][h], (uint64_t)(uintptr_t)S_vtcm, s_bytes);
    }
}

static __attribute__((noinline)) void run_gdn_batch(
        dsp_ctx_t * ctx, int il, const q4hex_layer_t * L, uint32_t B,
        uint32_t prev_commit_k, uint32_t commit_now, const float * cur, float * out) {
    int gidx = ctx->gdn_idx[il];
    float * qkvz = ctx->vtcm_b_tmp_a; // [B][12288]

    if (L->attn_qkv_gate.dtype >= Q4HEX_Q4_64_T) {
        hmx_chain_mat_t ch[2] = {
            { &L->attn_qkv_gate,  tref_va(ctx, &L->attn_qkv_gate),  0, qkvz,           12288u, 0, 0u, 0u },
            { &L->ssm_beta_alpha, tref_va(ctx, &L->ssm_beta_alpha), 0, ctx->vtcm_misc, 64u,    0, 0u, 0u }
        };
        dsp_hmx_matvec_chain_pack(ctx, cur, Q4_N_EMBD, Q4_N_EMBD, ch, 2u, B, NULL);
    } else {
        quantize_batch_blk64(ctx, cur, Q4_N_EMBD, Q4_N_EMBD, B);
        dsp_matvec_batch_preq(ctx, &L->attn_qkv_gate,  tref_va(ctx, &L->attn_qkv_gate),  cur, Q4_N_EMBD, qkvz, 12288u, B);
        dsp_matvec_batch_preq(ctx, &L->ssm_beta_alpha, tref_va(ctx, &L->ssm_beta_alpha), cur, Q4_N_EMBD, ctx->vtcm_misc, 64u, B);
    }

    float * ba       = ctx->vtcm_misc + 0;    // [24][64] = 1536 floats
    float * dt_bias  = ctx->vtcm_misc + 2048;
    float * ssm_a    = ctx->vtcm_misc + 2112;
    float * ssm_norm = ctx->vtcm_misc + 2176;
    dma_load_tref_f32(ctx, &L->ssm_dt_bias, dt_bias);
    dma_load_tref_f32(ctx, &L->ssm_a,       ssm_a);
    dma_load_tref_f32(ctx, &L->ssm_norm,    ssm_norm);

    // Kick 128 KB ssm_conv1d DMA async so it overlaps with beta/dec HVX math!
    dma2d_t * d_conv = &ctx->dma_desc_ddr[0];
    fill_dma_desc(d_conv, (uint64_t)(uintptr_t)ctx->vtcm_norm_w, tref_va(ctx, &L->ssm_conv1d),
                  L->ssm_conv1d.n_out * L->ssm_conv1d.row_bytes);
    dmstart_hw(d_conv);

    static gdn_recur_batch_arg_t ga;
    ga.gidx          = gidx;
    ga.B             = B;
    ga.prev_commit_k = prev_commit_k;
    ga.commit_now    = commit_now;
    ga.conv_out      = ctx->vtcm_b_tmp_b;
    ga.qkvz          = qkvz;
    ga.ssm_norm      = ssm_norm;
    ga.gdn_out       = ctx->vtcm_b_tmp_c;
    // Pure HVX beta & dec computation (ZERO scalar expf/log1pf@plt calls! 32 heads = 1 HVX vector!)
    HVX_Vector v_dt, v_a;
    memcpy(&v_dt, dt_bias, 128);
    memcpy(&v_a,  ssm_a,   128);
    const HVX_Vector v_one   = hvx_splat_f32(1.0f);
    const HVX_Vector v_20    = hvx_splat_f32(20.0f);
    const HVX_Vector v_ln2   = hvx_splat_f32(0.69314718056f);
    const HVX_Vector v_c1    = hvx_splat_f32(0.9999964239f);
    const HVX_Vector v_c2    = hvx_splat_f32(-0.4998741238f);
    const HVX_Vector v_c3    = hvx_splat_f32(0.3317990258f);
    const HVX_Vector v_c4    = hvx_splat_f32(-0.2407338084f);
    const HVX_Vector v_c5    = hvx_splat_f32(0.1676540711f);
    const HVX_Vector v_biasi = Q6_V_vsplat_R(0x3F800000);
    const HVX_Vector v_mmask = Q6_V_vsplat_R(0x007FFFFF);
    for (uint32_t b = 0; b < B; ++b) {
        HVX_Vector vb_raw, va_raw;
        memcpy(&vb_raw, ba + b * 64u,      128);
        memcpy(&va_raw, ba + b * 64u + 32, 128);
        HVX_Vector v_beta = hvx_sigmoid_sf(vb_raw);
        memcpy(ga.beta[b], &v_beta, 128);
        // softplus(x) = (x > 20) ? x : log(1 + exp(x))
        HVX_Vector x  = Q6_Vsf_vadd_VsfVsf(va_raw, v_dt);
        HVX_Vector y  = Q6_Vsf_vadd_VsfVsf(v_one, hvx_exp_sf(Q6_Vsf_vfmin_VsfVsf(x, v_20)));
        // Exact IEEE log(y): y = 2^e * m, m in [1, 2), u = m - 1 in [0, 1) -> ln(1+u) poly
        HVX_Vector ei = Q6_Vw_vasr_VwR(Q6_Vw_vsub_VwVw(y, v_biasi), 23);
        HVX_Vector ef = Q6_Vsf_equals_Vw(ei);
        HVX_Vector mf = Q6_V_vor_VV(Q6_V_vand_VV(y, v_mmask), v_biasi);
        HVX_Vector u  = Q6_Vsf_vsub_VsfVsf(mf, v_one);
        HVX_Vector p  = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(u, v_c5), v_c4);
        p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(u, p), v_c3);
        p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(u, p), v_c2);
        p = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(u, p), v_c1);
        HVX_Vector sp = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(ef, v_ln2), Q6_Vsf_vmpy_VsfVsf(u, p));
        HVX_VectorPred q_big = Q6_Q_vcmp_gt_VsfVsf(x, v_20);
        sp = Q6_V_vmux_QVV(q_big, x, sp);
        HVX_Vector v_dec = hvx_exp_sf(Q6_Vsf_vmpy_VsfVsf(sp, v_a));
        memcpy(ga.dec[b], &v_dec, 128);
    }

    dmwait_hw();
    gdn_conv_batch_arg_t ca = { gidx, B, prev_commit_k, commit_now, qkvz, ctx->vtcm_norm_w, ctx->vtcm_b_tmp_b };
    pool_run(ctx, gdn_conv_batch_worker, &ca);
    pool_run(ctx, gdn_recur_batch_worker, &ga);
    // Save b=1..B-1 normalized K AFTER gdn_recur_batch_worker finishes reading prev_commit_k from gdn_spec_k!
    if (!commit_now) {
        for (uint32_t b = 1u; b < B && (b - 1u) < Q4_MAX_SPEC_BATCH; ++b) {
            vtcm_to_l1d_vec(ctx->state->gdn_spec_k[gidx][b - 1u], ctx->vtcm_b_tmp_b + b * Q4_GDN_CONV_CH + 2048u, 2048u * sizeof(float));
        }
    }

    if (ctx->hdr.version < 2u) {
        for (uint32_t b = 0; b < B && b < Q4_MAX_SPEC_BATCH; ++b) {
            for (int t = 0; t < NUM_THREADS; ++t) {
                memcpy(ctx->l1_b_xs64[b] + t * 8, ctx->l1_th[t]->b_hs64[b], 8 * sizeof(float));
            }
        }
    }
    dsp_matvec_batch_preq(ctx, &L->ssm_out, tref_va(ctx, &L->ssm_out), ctx->vtcm_b_tmp_c, Q4_GDN_VAL_D, out, Q4_N_EMBD, B);
}

// =========================================================================
// BATCHED QSA SPARSE ATTENTION (FUSED 8-THREAD Q/K NORM + IMRoPE + KV-STORE + ATTN!)
// Eliminates single-thread Q-norm/RoPE bottleneck AND eliminates Q & G VTCM copies!
// =========================================================================
typedef struct {
    int           qidx;
    int           pos0;
    uint32_t      B;
    const float * q_full;   // [B][8192] (interleaved 16x [Q:256, G:256]!)
    const float * k_cur;    // [B][512]
    const float * v_cur;    // [B][512]
    const float * qn;       // [256]
    const float * kn;       // [256]
    float       * attn_out; // [B][4096]
    float         cos_t[Q4_MAX_BATCH][32] __attribute__((aligned(128)));
    float         sin_t[Q4_MAX_BATCH][32] __attribute__((aligned(128)));
    atomic_uint   bar_cnt   __attribute__((aligned(64)));
    atomic_uint   bar_gen   __attribute__((aligned(64)));
} qsa_batch_arg_t;

static void qsa_heads_batch_worker(dsp_ctx_t * ctx, uint32_t tid, void * varg) {
    qsa_batch_arg_t * a = (qsa_batch_arg_t *) varg;
    const float scale = 1.0f / sqrtf((float)Q4_QSA_HEAD_D);
    float * scores = ctx->l1_th[tid]->qsa_scores;
    const uint32_t B = a->B;

    // Step 1: Parallel cos/sin + K-norm + IMRoPE + FP16 KV-cache store across tid < B!
    for (uint32_t b = tid; b < B; b += NUM_THREADS) {
        int pos = a->pos0 + (int)b;
        #pragma clang loop unroll(disable)
        for (int i = 0; i < 32; ++i) {
            float ang = (float)pos * ctx->rope_inv_freq[i];
            a->cos_t[b][i] = cosf(ang);
            a->sin_t[b][i] = sinf(ang);
        }
        HVX_Vector vc, vs;
        memcpy(&vc, a->cos_t[b], 128);
        memcpy(&vs, a->sin_t[b], 128);

        float k_normed[512] __attribute__((aligned(128)));
        const float * kb = a->k_cur + b * 512u;
        const float * vb = a->v_cur + b * 512u;
        for (int kh = 0; kh < Q4_QSA_KV_HEADS; ++kh) {
            float * knh = k_normed + kh * Q4_QSA_HEAD_D;
            rms_norm_f32(knh, kb + kh * Q4_QSA_HEAD_D, a->kn, Q4_QSA_HEAD_D);
            HVX_Vector x0, x1;
            memcpy(&x0, knh + 0,  128);
            memcpy(&x1, knh + 32, 128);
            HVX_Vector r0 = Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x0, vc), Q6_Vsf_vmpy_VsfVsf(x1, vs));
            HVX_Vector r1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x0, vs), Q6_Vsf_vmpy_VsfVsf(x1, vc));
            memcpy(knh + 0,  &r0, 128);
            memcpy(knh + 32, &r1, 128);
        }
        HVX_Vector * K_dst = (HVX_Vector *) ctx->state->k_cache[a->qidx][pos];
        HVX_Vector * V_dst = (HVX_Vector *) ctx->state->v_cache[a->qidx][pos];
        for (int i = 0; i < 8; ++i) {
            HVX_Vector k0, k1, v0, v1;
            memcpy(&k0, k_normed + (2 * i + 0) * 32, 128);
            memcpy(&k1, k_normed + (2 * i + 1) * 32, 128);
            HVX_VectorPair dk = Q6_W_vdeal_VVR(k1, k0, -4);
            K_dst[i] = Q6_Vhf_vcvt_VsfVsf(Q6_V_lo_W(dk), Q6_V_hi_W(dk));
            memcpy(&v0, vb + (2 * i + 0) * 32, 128);
            memcpy(&v1, vb + (2 * i + 1) * 32, 128);
            HVX_VectorPair dv = Q6_W_vdeal_VVR(v1, v0, -4);
            V_dst[i] = Q6_Vhf_vcvt_VsfVsf(Q6_V_lo_W(dv), Q6_V_hi_W(dv));
        }
    }
    // Drain HVX vector stores to k_cache/v_cache BEFORE releasing barrier!
    asm volatile("syncht\n" ::: "memory");
    if (atomic_fetch_add_explicit(&a->bar_cnt, 1u, memory_order_acq_rel) == (NUM_THREADS - 1u)) {
        atomic_store_explicit(&a->bar_gen, 1u, memory_order_release);
    } else {
        while (atomic_load_explicit(&a->bar_gen, memory_order_acquire) == 0u) asm volatile(" pause(#4)");
    }

    // Step 2: Parallel 8-thread fused Q-norm + IMRoPE -> qhf[4] + Attention + direct gate from q_full!
    float q_tmp[Q4_QSA_HEAD_D] __attribute__((aligned(128)));
    for (uint32_t lh = 0; lh < 2u; ++lh) {
        uint32_t h  = tid * 2u + lh;
        uint32_t kh = h / (Q4_QSA_HEADS / Q4_QSA_KV_HEADS);

        for (uint32_t b = 0; b < B; ++b) {
            int n_kv = a->pos0 + (int)b + 1;
            const float * qsrc = a->q_full + b * 8192u + h * (2u * Q4_QSA_HEAD_D);
            rms_norm_f32(q_tmp, qsrc, a->qn, Q4_QSA_HEAD_D);
            HVX_Vector vc, vs, x0, x1;
            memcpy(&vc, a->cos_t[b], 128);
            memcpy(&vs, a->sin_t[b], 128);
            memcpy(&x0, q_tmp + 0,  128);
            memcpy(&x1, q_tmp + 32, 128);
            HVX_Vector r0 = Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x0, vc), Q6_Vsf_vmpy_VsfVsf(x1, vs));
            HVX_Vector r1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x0, vs), Q6_Vsf_vmpy_VsfVsf(x1, vc));
            memcpy(q_tmp + 0,  &r0, 128);
            memcpy(q_tmp + 32, &r1, 128);

            HVX_Vector qhf[4];
            for (int c = 0; c < 4; ++c) {
                HVX_Vector q0, q1;
                memcpy(&q0, q_tmp + (2 * c + 0) * 32, 128);
                memcpy(&q1, q_tmp + (2 * c + 1) * 32, 128);
                HVX_VectorPair dq = Q6_W_vdeal_VVR(q1, q0, -4);
                qhf[c] = Q6_Vhf_vcvt_VsfVsf(Q6_V_lo_W(dq), Q6_V_hi_W(dq));
            }

            float max_s = -1e30f;
            int tk = 0;
            for (; tk + 4 <= n_kv; tk += 4) {
                const HVX_Vector * kp0 = (const HVX_Vector *)(ctx->state->k_cache[a->qidx][tk + 0] + kh * Q4_QSA_HEAD_D);
                const HVX_Vector * kp1 = (const HVX_Vector *)(ctx->state->k_cache[a->qidx][tk + 1] + kh * Q4_QSA_HEAD_D);
                const HVX_Vector * kp2 = (const HVX_Vector *)(ctx->state->k_cache[a->qidx][tk + 2] + kh * Q4_QSA_HEAD_D);
                const HVX_Vector * kp3 = (const HVX_Vector *)(ctx->state->k_cache[a->qidx][tk + 3] + kh * Q4_QSA_HEAD_D);
                HVX_Vector a0 = Q6_Vsf_vdmpyacc_VsfVhfVhf(Q6_Vsf_vdmpyacc_VsfVhfVhf(Q6_Vsf_vdmpyacc_VsfVhfVhf(Q6_Vsf_vdmpy_VhfVhf(qhf[0], kp0[0]), qhf[1], kp0[1]), qhf[2], kp0[2]), qhf[3], kp0[3]);
                HVX_Vector a1 = Q6_Vsf_vdmpyacc_VsfVhfVhf(Q6_Vsf_vdmpyacc_VsfVhfVhf(Q6_Vsf_vdmpyacc_VsfVhfVhf(Q6_Vsf_vdmpy_VhfVhf(qhf[0], kp1[0]), qhf[1], kp1[1]), qhf[2], kp1[2]), qhf[3], kp1[3]);
                HVX_Vector a2 = Q6_Vsf_vdmpyacc_VsfVhfVhf(Q6_Vsf_vdmpyacc_VsfVhfVhf(Q6_Vsf_vdmpyacc_VsfVhfVhf(Q6_Vsf_vdmpy_VhfVhf(qhf[0], kp2[0]), qhf[1], kp2[1]), qhf[2], kp2[2]), qhf[3], kp2[3]);
                HVX_Vector a3 = Q6_Vsf_vdmpyacc_VsfVhfVhf(Q6_Vsf_vdmpyacc_VsfVhfVhf(Q6_Vsf_vdmpyacc_VsfVhfVhf(Q6_Vsf_vdmpy_VhfVhf(qhf[0], kp3[0]), qhf[1], kp3[1]), qhf[2], kp3[2]), qhf[3], kp3[3]);
                float s4[4];
                hvx_hsum4_sf(a0, a1, a2, a3, s4);
                for (int r = 0; r < 4; ++r) {
                    float s = s4[r] * scale;
                    scores[tk + r] = s;
                    if (s > max_s) max_s = s;
                }
            }
            for (; tk < n_kv; ++tk) {
                const HVX_Vector * kp = (const HVX_Vector *)(ctx->state->k_cache[a->qidx][tk] + kh * Q4_QSA_HEAD_D);
                HVX_Vector acc = Q6_Vsf_vdmpy_VhfVhf(qhf[0], kp[0]);
                acc = Q6_Vsf_vdmpyacc_VsfVhfVhf(acc, qhf[1], kp[1]);
                acc = Q6_Vsf_vdmpyacc_VsfVhfVhf(acc, qhf[2], kp[2]);
                acc = Q6_Vsf_vdmpyacc_VsfVhfVhf(acc, qhf[3], kp[3]);
                float s = hvx_hsum_sf(acc) * scale;
                scores[tk] = s;
                if (s > max_s) max_s = s;
            }
            float sum_e = 0.0f;
            int t = 0;
            HVX_Vector vmax = hvx_splat_f32(max_s), vsum_q = Q6_V_vzero();
            for (; t + 32 <= n_kv; t += 32) {
                HVX_Vector * sp = (HVX_Vector *)(scores + t);
                HVX_Vector pe_q = hvx_exp_qf32(Q6_Vsf_vsub_VsfVsf(*sp, vmax));
                *sp = Q6_Vsf_equals_Vqf32(pe_q);
                vsum_q = Q6_Vqf32_vadd_Vqf32Vqf32(vsum_q, pe_q);
            }
            sum_e = hvx_hsum_sf(Q6_Vsf_equals_Vqf32(vsum_q));
            for (; t < n_kv; ++t) { float e = expf(scores[t] - max_s); scores[t] = e; sum_e += e; }
            float inv_e = 1.0f / sum_e;

            HVX_Vector vo_q[8];
            for (int v = 0; v < 8; ++v) vo_q[v] = Q6_V_vzero();
            for (int ti = 0; ti < n_kv; ++ti) {
                HVX_Vector vw = hvx_splat_f32(scores[ti] * inv_e);
                const HVX_Vector * vp = (const HVX_Vector *)(ctx->state->v_cache[a->qidx][ti] + kh * Q4_QSA_HEAD_D);
                for (int c = 0; c < 4; ++c) {
                    HVX_VectorPair vf = Q6_Wsf_vcvt_Vhf(vp[c]);
                    vo_q[2 * c + 0] = Q6_Vqf32_vadd_Vqf32Vqf32(vo_q[2 * c + 0], Q6_Vqf32_vmpy_VsfVsf(vw, Q6_V_lo_W(vf)));
                    vo_q[2 * c + 1] = Q6_Vqf32_vadd_Vqf32Vqf32(vo_q[2 * c + 1], Q6_Vqf32_vmpy_VsfVsf(vw, Q6_V_hi_W(vf)));
                }
            }
            float * oh = a->attn_out + b * 4096u + h * Q4_QSA_HEAD_D;
            const HVX_Vector * gh = (const HVX_Vector *)(qsrc + Q4_QSA_HEAD_D);
            for (int c = 0; c < 4; ++c) {
                HVX_VectorPair sh = Q6_W_vshuff_VVR(vo_q[2 * c + 1], vo_q[2 * c + 0], -4);
                HVX_Vector r0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_lo_W(sh), hvx_sigmoid_qf32(gh[2 * c + 0])));
                HVX_Vector r1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_V_hi_W(sh), hvx_sigmoid_qf32(gh[2 * c + 1])));
                memcpy(oh + ((2 * c + 0) << 5), &r0, 128);
                memcpy(oh + ((2 * c + 1) << 5), &r1, 128);
            }
            if (ctx->hdr.version < 2u) {
                quantize_x_blk64(oh, ctx->vtcm_b_xq64 + b * Q4DF2_N_ENC_IN + h * Q4_QSA_HEAD_D,
                                 ctx->l1_th[tid]->b_hs64[b] + lh * 4u, Q4_QSA_HEAD_D);
            }
        }
    }
}

static __attribute__((noinline)) void run_qsa_batch(
        dsp_ctx_t * ctx, int il, const q4hex_layer_t * L, uint32_t B, int pos0, const float * cur, float * out) {
    int qidx = ctx->qsa_idx[il];
    float * q_full = ctx->vtcm_b_tmp_a;        // [B][8192]
    float * k_cur  = ctx->vtcm_misc + 0;       // [24][512] -> 12288 floats
    float * v_cur  = ctx->vtcm_misc + 12288;   // [24][512] -> 12288 floats
    float * qn     = ctx->vtcm_misc + 24576;   // [256]
    float * kn     = ctx->vtcm_misc + 24832;   // [256]

    if (L->attn_q.dtype >= Q4HEX_Q4_64_T) {
        hmx_chain_mat_t ch[3] = {
            { &L->attn_q, tref_va(ctx, &L->attn_q), 0, q_full, 8192u, 0, 0u, 0u },
            { &L->attn_k, tref_va(ctx, &L->attn_k), 0, k_cur,   512u, 0, 0u, 0u },
            { &L->attn_v, tref_va(ctx, &L->attn_v), 0, v_cur,   512u, 0, 0u, 0u }
        };
        dsp_hmx_matvec_chain_pack(ctx, cur, Q4_N_EMBD, Q4_N_EMBD, ch, 3u, B, NULL);
    } else {
        quantize_batch_blk64(ctx, cur, Q4_N_EMBD, Q4_N_EMBD, B);
        dsp_matvec_batch_preq(ctx, &L->attn_q, tref_va(ctx, &L->attn_q), cur, Q4_N_EMBD, q_full, 8192u, B);
        dsp_matvec_batch_preq(ctx, &L->attn_k, tref_va(ctx, &L->attn_k), cur, Q4_N_EMBD, k_cur,   512u, B);
        dsp_matvec_batch_preq(ctx, &L->attn_v, tref_va(ctx, &L->attn_v), cur, Q4_N_EMBD, v_cur,   512u, B);
    }
    // Static-linked qn & kn DMAs (2 x 1 KB, zero dmlink race!)
    dma2d_t * d0 = &ctx->dma_desc_ddr[0], * d1 = &ctx->dma_desc_ddr[1];
    fill_dma_desc(d0, (uint64_t)(uintptr_t)qn, tref_va(ctx, &L->attn_q_norm), L->attn_q_norm.n_out * L->attn_q_norm.row_bytes);
    fill_dma_desc(d1, (uint64_t)(uintptr_t)kn, tref_va(ctx, &L->attn_k_norm), L->attn_k_norm.n_out * L->attn_k_norm.row_bytes);
    d0->next = d1;
    asm volatile(" release(%0):at" : : "r"(d1));
    dmstart_hw(d0); dmwait_hw();

    static qsa_batch_arg_t qa;
    qa.qidx     = qidx;
    qa.pos0     = pos0;
    qa.B        = B;
    qa.q_full   = q_full;
    qa.k_cur    = k_cur;
    qa.v_cur    = v_cur;
    qa.qn       = qn;
    qa.kn       = kn;
    qa.attn_out = ctx->vtcm_b_tmp_c;
    atomic_store_explicit(&qa.bar_cnt, 0u, memory_order_relaxed);
    atomic_store_explicit(&qa.bar_gen, 0u, memory_order_relaxed);
    pool_run(ctx, qsa_heads_batch_worker, &qa);
    if (ctx->hdr.version < 2u) {
        for (uint32_t b = 0; b < B && b < Q4_MAX_SPEC_BATCH; ++b) {
            for (int t = 0; t < NUM_THREADS; ++t) {
                memcpy(ctx->l1_b_xs64[b] + t * 8, ctx->l1_th[t]->b_hs64[b], 8 * sizeof(float));
            }
        }
    }
    dsp_matvec_batch_preq(ctx, &L->attn_output, tref_va(ctx, &L->attn_output), ctx->vtcm_b_tmp_c, 4096u, out, Q4_N_EMBD, B);
}

// =========================================================================
// FAST DEDUPLICATED BATCHED MoE (TILE-LEVEL KERNELS + WORK STEALING!)
// =========================================================================

// Tile-level batched IQ2_XXS: ZERO per-row call overhead, hoisted vxs, vgather ONCE for all m tokens!
static __attribute__((noinline)) void matvec_tile_iq2_xxs_batch(
        const uint8_t * tile, uint32_t tr, uint32_t rb, uint32_t K, uint32_t m,
        const HVX_Vector * xq_ptrs[Q4_MAX_BATCH], const float * xs_ptrs[Q4_MAX_BATCH],
        const iq2_vtcm_t * vt, th_scratch_t * scr, float * out_ptrs[Q4_MAX_BATCH]) {
    uint32_t nb = K >> 8; // 8 (K=2048) or 2 (K=512)
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v_127  = Q6_V_vsplat_R(127);
    const HVX_Vector v_half = hvx_splat_f32(0.5f);
    const HVX_Vector v_025  = hvx_splat_f32(0.25f);
    const HVX_VectorPred q_lo64 = Q6_Q_vsetq_R(64);
    const int32_t base_glo = (int32_t)(uintptr_t)vt->grid_lo;
    const int32_t base_ghi = (int32_t)(uintptr_t)vt->grid_hi;
    const int32_t base_nlo = (int32_t)(uintptr_t)vt->neg_lo;
    const int32_t base_nhi = (int32_t)(uintptr_t)vt->neg_hi;
    volatile HVX_Vector * gbuf = (volatile HVX_Vector *) vt->gbuf;

    // Pre-build vxs0/vxs1 ONCE for the entire tile (hoisted out of 1024-row loop!)
    for (uint32_t t = 0; t < m; ++t) {
        const uint32_t * xu = (const uint32_t *) xs_ptrs[t];
        for (uint32_t i = 0; i < nb; ++i) {
            scr->b_vxs[t][2u * i + 0u] = Q6_V_vmux_QVV(q_lo64, Q6_V_vsplat_R((int32_t)xu[4u * i + 0u]),
                                                               Q6_V_vsplat_R((int32_t)xu[4u * i + 1u]));
            scr->b_vxs[t][2u * i + 1u] = Q6_V_vmux_QVV(q_lo64, Q6_V_vsplat_R((int32_t)xu[4u * i + 2u]),
                                                               Q6_V_vsplat_R((int32_t)xu[4u * i + 3u]));
        }
    }

    const uint8_t * wp = tile;
    uint32_t r = 0;
    if (m == 1u) {
        // Ultra-tight specialized m==1 fast path (ZERO inner token loop, hoisted vxs!)
        const HVX_Vector * xqv = xq_ptrs[0];
        const HVX_Vector * vxs = scr->b_vxs[0];
        float * yo = out_ptrs[0];
        for (; r + 2u <= tr; r += 2u, wp += 2u * rb) {
            const uint8_t * p0 = wp, * p1 = wp + rb;
            HVX_Vector acc0 = v_zero, acc1 = v_zero;
            for (uint32_t i = 0; i < nb; ++i, p0 += 66, p1 += 66) {
                HVX_Vector r0_raw, r1_raw;
                memcpy(&r0_raw, p0, 128); memcpy(&r1_raw, p1, 128);
                HVX_Vector r0_qs = Q6_V_valign_VVI(r0_raw, r0_raw, 2);
                HVX_VectorPair de0 = Q6_W_vdeal_VVR(r0_qs, r0_qs, -4);
                HVX_Vector a0_0 = Q6_V_lo_W(de0), a1_0 = Q6_V_hi_W(de0);
                HVX_Vector gi0 = Q6_Vw_vasl_VwR(Q6_V_lo_W(Q6_W_vshuff_VVR(v_zero, Q6_V_lo_W(Q6_W_vshuff_VVR(v_zero, a0_0, -1)), -2)), 2);
                HVX_Vector s00 = Q6_Vw_vasl_VwR(Q6_V_vand_VV(a1_0, v_127), 2);
                HVX_Vector s01 = Q6_Vw_vasl_VwR(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(a1_0,  7), v_127), 2);
                HVX_Vector s02 = Q6_Vw_vasl_VwR(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(a1_0, 14), v_127), 2);
                HVX_Vector s03 = Q6_Vw_vasl_VwR(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(a1_0, 21), v_127), 2);
                HVX_Vector si0 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_lo_W(Q6_W_vshuff_VVR(s03, s02, -4)), Q6_V_lo_W(Q6_W_vshuff_VVR(s01, s00, -4)), -8));
                Q6_vgather_ARMVw((HVX_Vector *)&gbuf[0], base_glo, 1023, gi0);
                Q6_vgather_ARMVw((HVX_Vector *)&gbuf[1], base_ghi, 1023, gi0);
                Q6_vgather_ARMVw((HVX_Vector *)&gbuf[2], base_nlo,  511, si0);
                Q6_vgather_ARMVw((HVX_Vector *)&gbuf[3], base_nhi,  511, si0);

                HVX_Vector r1_qs = Q6_V_valign_VVI(r1_raw, r1_raw, 2);
                HVX_VectorPair de1 = Q6_W_vdeal_VVR(r1_qs, r1_qs, -4);
                HVX_Vector a0_1 = Q6_V_lo_W(de1), a1_1 = Q6_V_hi_W(de1);
                HVX_Vector gi1 = Q6_Vw_vasl_VwR(Q6_V_lo_W(Q6_W_vshuff_VVR(v_zero, Q6_V_lo_W(Q6_W_vshuff_VVR(v_zero, a0_1, -1)), -2)), 2);
                HVX_Vector s10 = Q6_Vw_vasl_VwR(Q6_V_vand_VV(a1_1, v_127), 2);
                HVX_Vector s11 = Q6_Vw_vasl_VwR(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(a1_1,  7), v_127), 2);
                HVX_Vector s12 = Q6_Vw_vasl_VwR(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(a1_1, 14), v_127), 2);
                HVX_Vector s13 = Q6_Vw_vasl_VwR(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(a1_1, 21), v_127), 2);
                HVX_Vector si1 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_lo_W(Q6_W_vshuff_VVR(s13, s12, -4)), Q6_V_lo_W(Q6_W_vshuff_VVR(s11, s10, -4)), -8));
                Q6_vgather_ARMVw((HVX_Vector *)&gbuf[4], base_glo, 1023, gi1);
                Q6_vgather_ARMVw((HVX_Vector *)&gbuf[5], base_ghi, 1023, gi1);
                Q6_vgather_ARMVw((HVX_Vector *)&gbuf[6], base_nlo,  511, si1);
                Q6_vgather_ARMVw((HVX_Vector *)&gbuf[7], base_nhi,  511, si1);

                HVX_Vector xq0 = xqv[2u * i + 0u], xq1 = xqv[2u * i + 1u];
                HVX_Vector vx0 = vxs[2u * i + 0u], vx1 = vxs[2u * i + 1u];

                HVX_Vector d0_25 = Q6_Vsf_vmpy_VsfVsf(hvx_bcast_lane0_8(Q6_V_lo_W(Q6_Wsf_vcvt_Vhf(r0_raw))), v_025);
                HVX_Vector sc0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vuw_vlsr_VuwR(a1_0, 28)), v_half), d0_25);
                HVX_Vector sc0_2 = Q6_V_lo_W(Q6_W_vshuff_VVR(sc0, sc0, -4));
                HVX_Vector sc0_4 = Q6_V_lo_W(Q6_W_vshuff_VVR(sc0_2, sc0_2, -4));
                HVX_VectorPair sc0_8 = Q6_W_vshuff_VVR(sc0_4, sc0_4, -4);
                HVX_Vector g0l = gbuf[0], g0h = gbuf[1], n0l = gbuf[2], n0h = gbuf[3];
                g0l = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(g0l, n0l), n0l);
                g0h = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(g0h, n0h), n0h);
                HVX_VectorPair wp0 = Q6_W_vshuff_VVR(g0h, g0l, -4);
                acc0 = Q6_Vsf_vadd_VsfVsf(acc0, Q6_Vsf_vadd_VsfVsf(
                    Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vrmpy_VbVb(Q6_V_lo_W(wp0), xq0)), Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(sc0_8), vx0)),
                    Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vrmpy_VbVb(Q6_V_hi_W(wp0), xq1)), Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(sc0_8), vx1))));

                HVX_Vector d1_25 = Q6_Vsf_vmpy_VsfVsf(hvx_bcast_lane0_8(Q6_V_lo_W(Q6_Wsf_vcvt_Vhf(r1_raw))), v_025);
                HVX_Vector sc1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vuw_vlsr_VuwR(a1_1, 28)), v_half), d1_25);
                HVX_Vector sc1_2 = Q6_V_lo_W(Q6_W_vshuff_VVR(sc1, sc1, -4));
                HVX_Vector sc1_4 = Q6_V_lo_W(Q6_W_vshuff_VVR(sc1_2, sc1_2, -4));
                HVX_VectorPair sc1_8 = Q6_W_vshuff_VVR(sc1_4, sc1_4, -4);
                HVX_Vector g1l = gbuf[4], g1h = gbuf[5], n1l = gbuf[6], n1h = gbuf[7];
                g1l = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(g1l, n1l), n1l);
                g1h = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(g1h, n1h), n1h);
                HVX_VectorPair wp1 = Q6_W_vshuff_VVR(g1h, g1l, -4);
                acc1 = Q6_Vsf_vadd_VsfVsf(acc1, Q6_Vsf_vadd_VsfVsf(
                    Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vrmpy_VbVb(Q6_V_lo_W(wp1), xq0)), Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(sc1_8), vx0)),
                    Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vrmpy_VbVb(Q6_V_hi_W(wp1), xq1)), Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(sc1_8), vx1))));
            }
            hvx_hsum2_sf(acc0, acc1, yo + r);
        }
        for (; r < tr; ++r, wp += rb) yo[r] = dot_iq2_xxs_hvx(wp, K, xqv, xs_ptrs[0], vt);
        return;
    }

    // Shared-weight m >= 2 fast path: vgather & unpack ONCE, dot against ALL m tokens!
    for (; r + 2u <= tr; r += 2u, wp += 2u * rb) {
        const uint8_t * p0 = wp, * p1 = wp + rb;
        HVX_Vector acc0[Q4_MAX_BATCH], acc1[Q4_MAX_BATCH];
        for (uint32_t t = 0; t < m; ++t) { acc0[t] = v_zero; acc1[t] = v_zero; }
        for (uint32_t i = 0; i < nb; ++i, p0 += 66, p1 += 66) {
            HVX_Vector r0_raw, r1_raw;
            memcpy(&r0_raw, p0, 128); memcpy(&r1_raw, p1, 128);
            HVX_Vector r0_qs = Q6_V_valign_VVI(r0_raw, r0_raw, 2);
            HVX_VectorPair de0 = Q6_W_vdeal_VVR(r0_qs, r0_qs, -4);
            HVX_Vector a0_0 = Q6_V_lo_W(de0), a1_0 = Q6_V_hi_W(de0);
            HVX_Vector gi0 = Q6_Vw_vasl_VwR(Q6_V_lo_W(Q6_W_vshuff_VVR(v_zero, Q6_V_lo_W(Q6_W_vshuff_VVR(v_zero, a0_0, -1)), -2)), 2);
            HVX_Vector s00 = Q6_Vw_vasl_VwR(Q6_V_vand_VV(a1_0, v_127), 2);
            HVX_Vector s01 = Q6_Vw_vasl_VwR(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(a1_0,  7), v_127), 2);
            HVX_Vector s02 = Q6_Vw_vasl_VwR(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(a1_0, 14), v_127), 2);
            HVX_Vector s03 = Q6_Vw_vasl_VwR(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(a1_0, 21), v_127), 2);
            HVX_Vector si0 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_lo_W(Q6_W_vshuff_VVR(s03, s02, -4)), Q6_V_lo_W(Q6_W_vshuff_VVR(s01, s00, -4)), -8));
            Q6_vgather_ARMVw((HVX_Vector *)&gbuf[0], base_glo, 1023, gi0);
            Q6_vgather_ARMVw((HVX_Vector *)&gbuf[1], base_ghi, 1023, gi0);
            Q6_vgather_ARMVw((HVX_Vector *)&gbuf[2], base_nlo,  511, si0);
            Q6_vgather_ARMVw((HVX_Vector *)&gbuf[3], base_nhi,  511, si0);

            HVX_Vector r1_qs = Q6_V_valign_VVI(r1_raw, r1_raw, 2);
            HVX_VectorPair de1 = Q6_W_vdeal_VVR(r1_qs, r1_qs, -4);
            HVX_Vector a0_1 = Q6_V_lo_W(de1), a1_1 = Q6_V_hi_W(de1);
            HVX_Vector gi1 = Q6_Vw_vasl_VwR(Q6_V_lo_W(Q6_W_vshuff_VVR(v_zero, Q6_V_lo_W(Q6_W_vshuff_VVR(v_zero, a0_1, -1)), -2)), 2);
            HVX_Vector s10 = Q6_Vw_vasl_VwR(Q6_V_vand_VV(a1_1, v_127), 2);
            HVX_Vector s11 = Q6_Vw_vasl_VwR(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(a1_1,  7), v_127), 2);
            HVX_Vector s12 = Q6_Vw_vasl_VwR(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(a1_1, 14), v_127), 2);
            HVX_Vector s13 = Q6_Vw_vasl_VwR(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(a1_1, 21), v_127), 2);
            HVX_Vector si1 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_lo_W(Q6_W_vshuff_VVR(s13, s12, -4)), Q6_V_lo_W(Q6_W_vshuff_VVR(s11, s10, -4)), -8));
            Q6_vgather_ARMVw((HVX_Vector *)&gbuf[4], base_glo, 1023, gi1);
            Q6_vgather_ARMVw((HVX_Vector *)&gbuf[5], base_ghi, 1023, gi1);
            Q6_vgather_ARMVw((HVX_Vector *)&gbuf[6], base_nlo,  511, si1);
            Q6_vgather_ARMVw((HVX_Vector *)&gbuf[7], base_nhi,  511, si1);

            HVX_Vector d0_25 = Q6_Vsf_vmpy_VsfVsf(hvx_bcast_lane0_8(Q6_V_lo_W(Q6_Wsf_vcvt_Vhf(r0_raw))), v_025);
            HVX_Vector sc0 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vuw_vlsr_VuwR(a1_0, 28)), v_half), d0_25);
            HVX_Vector sc0_2 = Q6_V_lo_W(Q6_W_vshuff_VVR(sc0, sc0, -4));
            HVX_Vector sc0_4 = Q6_V_lo_W(Q6_W_vshuff_VVR(sc0_2, sc0_2, -4));
            HVX_VectorPair sc0_8 = Q6_W_vshuff_VVR(sc0_4, sc0_4, -4);
            HVX_Vector g0l = gbuf[0], g0h = gbuf[1], n0l = gbuf[2], n0h = gbuf[3];
            g0l = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(g0l, n0l), n0l);
            g0h = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(g0h, n0h), n0h);
            HVX_VectorPair wp0 = Q6_W_vshuff_VVR(g0h, g0l, -4);
            HVX_Vector w0l = Q6_V_lo_W(wp0), w0h = Q6_V_hi_W(wp0);
            HVX_Vector s0l = Q6_V_lo_W(sc0_8), s0h = Q6_V_hi_W(sc0_8);

            HVX_Vector d1_25 = Q6_Vsf_vmpy_VsfVsf(hvx_bcast_lane0_8(Q6_V_lo_W(Q6_Wsf_vcvt_Vhf(r1_raw))), v_025);
            HVX_Vector sc1 = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vuw_vlsr_VuwR(a1_1, 28)), v_half), d1_25);
            HVX_Vector sc1_2 = Q6_V_lo_W(Q6_W_vshuff_VVR(sc1, sc1, -4));
            HVX_Vector sc1_4 = Q6_V_lo_W(Q6_W_vshuff_VVR(sc1_2, sc1_2, -4));
            HVX_VectorPair sc1_8 = Q6_W_vshuff_VVR(sc1_4, sc1_4, -4);
            HVX_Vector g1l = gbuf[4], g1h = gbuf[5], n1l = gbuf[6], n1h = gbuf[7];
            g1l = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(g1l, n1l), n1l);
            g1h = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(g1h, n1h), n1h);
            HVX_VectorPair wp1 = Q6_W_vshuff_VVR(g1h, g1l, -4);
            HVX_Vector w1l = Q6_V_lo_W(wp1), w1h = Q6_V_hi_W(wp1);
            HVX_Vector s1l = Q6_V_lo_W(sc1_8), s1h = Q6_V_hi_W(sc1_8);

            for (uint32_t t = 0; t < m; ++t) {
                HVX_Vector xq0 = xq_ptrs[t][2u * i + 0u], xq1 = xq_ptrs[t][2u * i + 1u];
                HVX_Vector vx0 = scr->b_vxs[t][2u * i + 0u], vx1 = scr->b_vxs[t][2u * i + 1u];
                acc0[t] = Q6_Vsf_vadd_VsfVsf(acc0[t], Q6_Vsf_vadd_VsfVsf(
                    Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vrmpy_VbVb(w0l, xq0)), Q6_Vsf_vmpy_VsfVsf(s0l, vx0)),
                    Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vrmpy_VbVb(w0h, xq1)), Q6_Vsf_vmpy_VsfVsf(s0h, vx1))));
                acc1[t] = Q6_Vsf_vadd_VsfVsf(acc1[t], Q6_Vsf_vadd_VsfVsf(
                    Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vrmpy_VbVb(w1l, xq0)), Q6_Vsf_vmpy_VsfVsf(s1l, vx0)),
                    Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vrmpy_VbVb(w1h, xq1)), Q6_Vsf_vmpy_VsfVsf(s1h, vx1))));
            }
        }
        for (uint32_t t = 0; t < m; ++t) hvx_hsum2_sf(acc0[t], acc1[t], out_ptrs[t] + r);
    }
    for (; r < tr; ++r, wp += rb) {
        for (uint32_t t = 0; t < m; ++t) out_ptrs[t][r] = dot_iq2_xxs_hvx(wp, K, xq_ptrs[t], xs_ptrs[t], vt);
    }
}

// Tile-level batched Q1_128: unpack bits ONCE per 2 rows, dot against ALL m tokens!
static __attribute__((noinline)) void matvec_tile_q1_128_batch(
        const uint8_t * tile, uint32_t tr, uint32_t rb, uint32_t K, uint32_t m,
        const HVX_Vector * xq128_ptrs[Q4_MAX_BATCH], const float * xs128_ptrs[Q4_MAX_BATCH],
        th_scratch_t * scr, float * out_ptrs[Q4_MAX_BATCH]) {
    if (m == 1u) {
        const uint8_t * wp = tile;
        uint32_t r = 0;
        for (; r + 4u <= tr; r += 4u, wp += 4u * rb) dot4_q1_128_hvx(wp, rb, K, xq128_ptrs[0], xs128_ptrs[0], scr, out_ptrs[0] + r);
        for (; r < tr; ++r, wp += rb) out_ptrs[0][r] = dot_q1_128_hvx(wp, K, xq128_ptrs[0], xs128_ptrs[0]);
        return;
    }
    const HVX_Vector v_bmask = *(const HVX_Vector *) g_bitmask_128;
    const HVX_Vector v_zero  = Q6_V_vzero();
    const HVX_Vector v_pos1  = Q6_Vb_vsplat_R(1);
    const HVX_Vector v_neg1  = Q6_Vb_vsplat_R(-1);
    uint32_t nb = K >> 7;
    const uint8_t * wp = tile;
    uint32_t r = 0;
    for (; r + 2u <= tr; r += 2u, wp += 2u * rb) {
        vtcm_to_l1d_vec(scr->row_buf, wp, 2u * rb);
        const uint8_t * p0 = scr->row_buf, * p1 = scr->row_buf + rb;
        for (uint32_t b = 0; b < nb; ++b) {
            memcpy(&scr->sc_h[0  + b], p0 + b * 18u, 2);
            memcpy(&scr->sc_h[16 + b], p1 + b * 18u, 2);
        }
        HVX_Vector sh_lo = Q6_V_lo_W(hvx_hf_to_sf_pair(*(const HVX_Vector *)scr->sc_h));
        memcpy(scr->sc_f, &sh_lo, 128);

        HVX_Vector a0[Q4_MAX_BATCH], a1[Q4_MAX_BATCH];
        for (uint32_t t = 0; t < m; ++t) { a0[t] = v_zero; a1[t] = v_zero; }
        for (uint32_t b = 0; b < nb; ++b, p0 += 18, p1 += 18) {
            HVX_Vector t0, t1;
            memcpy(&t0, p0 + 2, 128); memcpy(&t1, p1 + 2, 128);
            HVX_Vector v0 = Q6_V_lo_W(Q6_W_vshuff_VVR(t0, t0, -1)); v0 = Q6_V_lo_W(Q6_W_vshuff_VVR(v0, v0, -2)); v0 = Q6_V_lo_W(Q6_W_vshuff_VVR(v0, v0, -4));
            HVX_Vector v1 = Q6_V_lo_W(Q6_W_vshuff_VVR(t1, t1, -1)); v1 = Q6_V_lo_W(Q6_W_vshuff_VVR(v1, v1, -2)); v1 = Q6_V_lo_W(Q6_W_vshuff_VVR(v1, v1, -4));
            HVX_Vector w0 = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV(v0, v_bmask), v_zero), v_neg1, v_pos1);
            HVX_Vector w1 = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV(v1, v_bmask), v_zero), v_neg1, v_pos1);
            float sf0 = scr->sc_f[0 + b], sf1 = scr->sc_f[16 + b];
            for (uint32_t t = 0; t < m; ++t) {
                HVX_Vector xq = xq128_ptrs[t][b];
                float xsb = xs128_ptrs[t][b];
                a0[t] = Q6_Vsf_vadd_VsfVsf(a0[t], Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vrmpy_VbVb(w0, xq)), hvx_splat_f32(sf0 * xsb)));
                a1[t] = Q6_Vsf_vadd_VsfVsf(a1[t], Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vrmpy_VbVb(w1, xq)), hvx_splat_f32(sf1 * xsb)));
            }
        }
        for (uint32_t t = 0; t < m; ++t) hvx_hsum2_sf(a0[t], a1[t], out_ptrs[t] + r);
    }
    for (; r < tr; ++r, wp += rb) {
        for (uint32_t t = 0; t < m; ++t) out_ptrs[t][r] = dot_q1_128_hvx(wp, K, xq128_ptrs[t], xs128_ptrs[t]);
    }
}

// Tile-level batched Q2_K: unpack 2-bit weights ONCE per row, dot against ALL m tokens!
static __attribute__((noinline)) void matvec_tile_q2_k_batch(
        const uint8_t * tile, uint32_t tr, uint32_t rb, uint32_t K, uint32_t m,
        const HVX_Vector * xq_ptrs[Q4_MAX_BATCH], const float * xs_ptrs[Q4_MAX_BATCH],
        const HVX_Vector * xsum_ptrs[Q4_MAX_BATCH], th_scratch_t * scr, float * out_ptrs[Q4_MAX_BATCH]) {
    if (m == 1u) {
        const uint8_t * wp = tile;
        uint32_t r = 0;
        for (; r + 2u <= tr; r += 2u, wp += 2u * rb) dot2_q2_k_hvx(wp, rb, K, xq_ptrs[0], xs_ptrs[0], xsum_ptrs[0], out_ptrs[0] + r);
        for (; r < tr; ++r, wp += rb) out_ptrs[0][r] = dot_q2_k_hvx(wp, K, xq_ptrs[0], xs_ptrs[0], xsum_ptrs[0]);
        return;
    }
    uint32_t nb = K >> 8;
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v03 = Q6_Vb_vsplat_R(3), v0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_VectorPred q32 = Q6_Q_vsetq_R(32), q64 = Q6_Q_vsetq_R(64), q96 = Q6_Q_vsetq_R(96);
    for (uint32_t t = 0; t < m; ++t) {
        const uint32_t * xu = (const uint32_t *) xs_ptrs[t];
        for (uint32_t i = 0; i < nb; ++i) {
            scr->b_vxs[t][2u * i + 0u] = Q6_V_vmux_QVV(q64, Q6_V_vsplat_R((int32_t)xu[4u * i + 0u]), Q6_V_vsplat_R((int32_t)xu[4u * i + 1u]));
            scr->b_vxs[t][2u * i + 1u] = Q6_V_vmux_QVV(q64, Q6_V_vsplat_R((int32_t)xu[4u * i + 2u]), Q6_V_vsplat_R((int32_t)xu[4u * i + 3u]));
        }
    }
    const uint8_t * wp = tile;
    for (uint32_t r = 0; r < tr; ++r, wp += rb) {
        const uint8_t * p0 = wp;
        HVX_Vector a0[Q4_MAX_BATCH], m0[Q4_MAX_BATCH];
        for (uint32_t t = 0; t < m; ++t) { a0[t] = v_zero; m0[t] = v_zero; }
        for (uint32_t i = 0; i < nb; ++i, p0 += 84) {
            HVX_Vector b0; memcpy(&b0, p0, 128);
            HVX_Vector d_lo = Q6_V_lo_W(hvx_hf_to_sf_pair(Q6_V_vror_VR(b0, 80)));
            HVX_Vector vd = hvx_bcast_lane0(d_lo), vmn = hvx_bcast_lane1(d_lo);
            HVX_Vector sl = Q6_V_lo_W(Q6_W_vshuff_VVR(v_zero, Q6_V_lo_W(Q6_W_vshuff_VVR(v_zero, Q6_V_vand_VV(b0, v0f), -1)), -2));
            HVX_Vector sh = Q6_V_lo_W(Q6_W_vshuff_VVR(v_zero, Q6_V_lo_W(Q6_W_vshuff_VVR(v_zero, Q6_Vub_vlsr_VubR(b0, 4), -1)), -2));
            HVX_Vector vmn_sh = Q6_Vsf_vmpy_VsfVsf(vmn, Q6_Vsf_equals_Vw(sh));
            HVX_Vector scf = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(sl), vd);
            HVX_Vector sc2 = Q6_V_lo_W(Q6_W_vshuff_VVR(scf, scf, -4));
            HVX_VectorPair sc4 = Q6_W_vshuff_VVR(sc2, sc2, -4);
            HVX_Vector sc_lo = Q6_V_lo_W(sc4), sc_hi = Q6_V_hi_W(sc4);
            HVX_Vector qh0 = Q6_V_vror_VR(b0, 16);
            HVX_Vector vq0 = Q6_V_vmux_QVV(q64,
                Q6_V_vmux_QVV(q32, Q6_V_vand_VV(qh0, v03), Q6_V_vror_VR(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(qh0, 2), v03), 96)),
                Q6_V_vmux_QVV(q96, Q6_V_vror_VR(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(qh0, 4), v03), 64), Q6_V_vror_VR(Q6_Vub_vlsr_VubR(qh0, 6), 32)));
            HVX_Vector qh1 = Q6_V_vror_VR(b0, 48);
            HVX_Vector vq1 = Q6_V_vmux_QVV(q64,
                Q6_V_vmux_QVV(q32, Q6_V_vand_VV(qh1, v03), Q6_V_vror_VR(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(qh1, 2), v03), 96)),
                Q6_V_vmux_QVV(q96, Q6_V_vror_VR(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(qh1, 4), v03), 64), Q6_V_vror_VR(Q6_Vub_vlsr_VubR(qh1, 6), 32)));
            for (uint32_t t = 0; t < m; ++t) {
                m0[t] = Q6_Vsf_vadd_VsfVsf(m0[t], Q6_Vsf_vmpy_VsfVsf(vmn_sh, xsum_ptrs[t][i]));
                a0[t] = Q6_Vsf_vadd_VsfVsf(a0[t], Q6_Vsf_vadd_VsfVsf(
                    Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vrmpy_VbVb(vq0, xq_ptrs[t][2u*i+0u])), Q6_Vsf_vmpy_VsfVsf(sc_lo, scr->b_vxs[t][2u*i+0u])),
                    Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vrmpy_VbVb(vq1, xq_ptrs[t][2u*i+1u])), Q6_Vsf_vmpy_VsfVsf(sc_hi, scr->b_vxs[t][2u*i+1u]))));
            }
        }
        for (uint32_t t = 0; t < m; ++t) out_ptrs[t][r] = hvx_hsum_sf(Q6_Vsf_vsub_VsfVsf(a0[t], m0[t]));
    }
}

static void single_thread_matvec_batch(
        dsp_ctx_t * ctx, uint32_t tid, const q4hex_tref_t * t, uint64_t src_base, uint32_t m,
        const HVX_Vector * xq64_ptrs[Q4_MAX_BATCH], const float * xs64_ptrs[Q4_MAX_BATCH],
        const HVX_Vector * xq128_ptrs[Q4_MAX_BATCH], const float * xs128_ptrs[Q4_MAX_BATCH],
        const HVX_Vector * xsum_ptrs[Q4_MAX_BATCH], float * out_ptrs[Q4_MAX_BATCH]) {
    uint32_t N = t->n_out, K = t->n_in, rb = t->row_bytes, dtype = t->dtype;
    uint32_t max_rows = DMA_SLOT_BYTES / rb;
    if (max_rows >= 4u) max_rows &= ~3u;
    if (max_rows < 1u)  max_rows = 1u;
    uint32_t n_tiles = (N + max_rows - 1u) / max_rows;
    dma2d_t * descs = &ctx->dma_desc_ddr[tid * 3u];
    uint8_t * s0 = ctx->dma_slots[tid][0];
    uint8_t * s1 = ctx->dma_slots[tid][1];
    th_scratch_t * scr = ctx->l1_th[tid];

    uint32_t first_rows = (N < max_rows) ? N : max_rows;
    fill_dma_desc(&descs[0], (uint64_t)(uintptr_t)s0, src_base, first_rows * rb);
    dmstart_hw(&descs[0]);

    uint32_t rcur = 0;
    for (uint32_t ti = 0; ti < n_tiles; ++ti) {
        uint32_t cs = ti & 1u;
        uint32_t tr = (rcur + max_rows <= N) ? max_rows : (N - rcur);
        if (ti + 1u < n_tiles) {
            uint32_t ns = cs ^ 1u;
            uint32_t nr = rcur + tr;
            uint32_t ntr = (nr + max_rows <= N) ? max_rows : (N - nr);
            fill_dma_desc(&descs[ns], (uint64_t)(uintptr_t)(ns ? s1 : s0), src_base + (uint64_t)nr * rb, ntr * rb);
            dmlink_hw(&descs[cs], &descs[ns]);
        }
        while (!((volatile const dma2d_t *)&descs[cs])->done) dmpoll_hw();
        const uint8_t * wp = cs ? s1 : s0;
        float * tile_out[Q4_MAX_BATCH];
        for (uint32_t j = 0; j < m; ++j) tile_out[j] = out_ptrs[j] + rcur;

        if (dtype == Q4HEX_Q1_128) {
            matvec_tile_q1_128_batch(wp, tr, rb, K, m, xq128_ptrs, xs128_ptrs, scr, tile_out);
        } else if (dtype == Q4HEX_IQ2_XXS) {
            matvec_tile_iq2_xxs_batch(wp, tr, rb, K, m, xq64_ptrs, xs64_ptrs, &ctx->iq2_vt[tid], scr, tile_out);
        } else {
            matvec_tile_q2_k_batch(wp, tr, rb, K, m, xq64_ptrs, xs64_ptrs, xsum_ptrs, scr, tile_out);
        }
        rcur += tr;
    }
    dmwait_hw();
}

typedef struct {
    const q4hex_layer_t * L;
    uint32_t              B;
    uint32_t              n_unique;
    atomic_uint           next_u;
    uint16_t              u_eid[Q4_N_EXPERTS];
    uint8_t               u_cnt[Q4_N_EXPERTS];
    uint8_t               u_tok[Q4_N_EXPERTS][Q4_MAX_BATCH];
    float                 u_wt[Q4_N_EXPERTS][Q4_MAX_BATCH];
} moe_batch_arg_t;

static void moe_experts_batch_worker(dsp_ctx_t * ctx, uint32_t tid, void * varg) {
    moe_batch_arg_t * a = (moe_batch_arg_t *) varg;
    const q4hex_layer_t * L = a->L;
    th_scratch_t * scr = ctx->l1_th[tid];
    uint32_t B = a->B;

    for (uint32_t b = 0; b < B; ++b) {
        HVX_Vector * ap = (HVX_Vector *) scr->b_moe_acc[b];
        for (int v = 0; v < 64; ++v) ap[v] = Q6_V_vzero();
    }

    uint64_t g_tbl = tref_va(ctx, &L->ffn_gate_exps);
    uint64_t u_tbl = tref_va(ctx, &L->ffn_up_exps);
    uint64_t d_tbl = tref_va(ctx, &L->ffn_down_exps);

    while (1) {
        uint32_t u = atomic_fetch_add_explicit(&a->next_u, 1u, memory_order_relaxed);
        if (u >= a->n_unique) break;

        uint32_t e = a->u_eid[u];
        uint32_t m = a->u_cnt[u];

        const HVX_Vector * xq64_p[Q4_MAX_BATCH];
        const float      * xs64_p[Q4_MAX_BATCH];
        const HVX_Vector * xq128_p[Q4_MAX_BATCH];
        const float      * xs128_p[Q4_MAX_BATCH];
        float            * hg_p[Q4_MAX_BATCH];
        float            * hu_p[Q4_MAX_BATCH];
        for (uint32_t j = 0; j < m; ++j) {
            uint32_t tb = a->u_tok[u][j];
            xq64_p[j]  = (const HVX_Vector *)(ctx->vtcm_b_xq64  + tb * Q4DF2_N_ENC_IN);
            xs64_p[j]  = ctx->l1_b_xs64[tb];
            xq128_p[j] = (const HVX_Vector *)(ctx->vtcm_b_xq128 + tb * Q4_HC_DIM);
            xs128_p[j] = ctx->l1_b_xs128[tb];
            hg_p[j]    = scr->b_hg[j];
            hu_p[j]    = scr->b_hu[j];
        }

        single_thread_matvec_batch(ctx, tid, &L->ffn_gate_exps, g_tbl + (uint64_t)e * L->ffn_gate_exps.exp_bytes,
                                   m, xq64_p, xs64_p, xq128_p, xs128_p, NULL, hg_p);
        single_thread_matvec_batch(ctx, tid, &L->ffn_up_exps,   u_tbl + (uint64_t)e * L->ffn_up_exps.exp_bytes,
                                   m, xq64_p, xs64_p, xq128_p, xs128_p, NULL, hu_p);

        const HVX_Vector * hq_p[Q4_MAX_BATCH];
        const float      * hs_p[Q4_MAX_BATCH];
        const HVX_Vector * hsum_p[Q4_MAX_BATCH];
        float            * dn_p[Q4_MAX_BATCH];
        for (uint32_t j = 0; j < m; ++j) {
            for (int v = 0; v < 16; ++v) {
                HVX_Vector * pg = (HVX_Vector *)(scr->b_hg[j] + (v << 5));
                HVX_Vector * pu = (HVX_Vector *)(scr->b_hu[j] + (v << 5));
                *pg = Q6_Vsf_vmpy_VsfVsf(hvx_silu_sf(*pg), *pu);
            }
            quantize_x_blk64(scr->b_hg[j], scr->b_hq64[j], scr->b_hs64[j], Q4_N_FF_EXP);
            if (L->ffn_down_exps.dtype == Q4HEX_Q2_K) {
                memset(scr->b_hsum16[j], 0, 64 * sizeof(float));
                for (int blk = 0; blk < 2; ++blk) {
                    for (int sb = 0; sb < 16; ++sb) {
                        float s = 0.0f;
                        const float * p = scr->b_hg[j] + blk * 256 + sb * 16;
                        for (int k = 0; k < 16; ++k) s += p[k];
                        scr->b_hsum16[j][blk * 32 + sb] = s;
                    }
                }
            }
            hq_p[j]   = (const HVX_Vector *) scr->b_hq64[j];
            hs_p[j]   = scr->b_hs64[j];
            hsum_p[j] = (const HVX_Vector *) scr->b_hsum16[j];
            dn_p[j]   = scr->b_down_tmp[j];
        }

        single_thread_matvec_batch(ctx, tid, &L->ffn_down_exps, d_tbl + (uint64_t)e * L->ffn_down_exps.exp_bytes,
                                   m, hq_p, hs_p, NULL, NULL, hsum_p, dn_p);

        for (uint32_t j = 0; j < m; ++j) {
            uint32_t tb = a->u_tok[u][j];
            HVX_Vector vw = hvx_splat_f32(a->u_wt[u][j]);
            HVX_Vector * acc = (HVX_Vector *) scr->b_moe_acc[tb];
            const HVX_Vector * dn = (const HVX_Vector *) scr->b_down_tmp[j];
            for (int v = 0; v < 64; ++v) acc[v] = Q6_Vsf_vadd_VsfVsf(acc[v], Q6_Vsf_vmpy_VsfVsf(vw, dn[v]));
        }
    }
}

typedef struct { uint32_t B; float * out; } moe_batch_red_arg_t;
static void moe_batch_reduce_worker(dsp_ctx_t * ctx, uint32_t tid, void * varg) {
    const moe_batch_red_arg_t * a = (const moe_batch_red_arg_t *) varg;
    uint32_t off = tid * 256u;
    for (uint32_t b = 0; b < a->B; ++b) {
        float * ob = a->out + b * Q4_N_EMBD;
        for (uint32_t v = 0; v < 8u; ++v) {
            uint32_t idx = off + (v << 5);
            HVX_Vector acc = *(const HVX_Vector *)(ctx->l1_th[0]->b_moe_acc[b] + idx);
            for (int t = 1; t < NUM_THREADS; ++t) {
                acc = Q6_Vsf_vadd_VsfVsf(acc, *(const HVX_Vector *)(ctx->l1_th[t]->b_moe_acc[b] + idx));
            }
            memcpy(ob + idx, &acc, 128);
        }
    }
}

static __attribute__((noinline)) void run_moe_batch(
        dsp_ctx_t * ctx, const q4hex_layer_t * L, uint32_t B, const float * cur, float * out, uint32_t * unique_sum) {
    if (L->ffn_gate_exps.dtype >= Q4HEX_Q4_64_T) {
        run_moe_hmx_batch(ctx, L, B, cur, out, unique_sum);
        return;
    }
    float * logits = ctx->vtcm_misc + 0;    // [B][256]
    float * probs  = ctx->vtcm_misc + 2048; // [B][256]
    dsp_matvec_batch(ctx, &L->ffn_gate_inp, tref_va(ctx, &L->ffn_gate_inp), cur, Q4_N_EMBD, logits, 256u, B);

    static moe_batch_arg_t ma; // static -> zero stack usage on Thread 0!
    ma.L = L;
    ma.B = B;
    ma.n_unique = 0;
    atomic_init(&ma.next_u, 0);
    int16_t exp_to_u[Q4_N_EXPERTS];
    for (int e = 0; e < Q4_N_EXPERTS; ++e) exp_to_u[e] = -1;

    for (uint32_t b = 0; b < B; ++b) {
        const float * lb = logits + b * 256u;
        float * pb = probs + b * 256u;
        HVX_Vector vmax = *(const HVX_Vector *)(lb + 0);
        for (int v = 1; v < 8; ++v) vmax = Q6_Vsf_vfmax_VsfVsf(vmax, *(const HVX_Vector *)(lb + (v << 5)));
        HVX_Vector v_max_s = hvx_splat_f32(hvx_hmax_sf(vmax));
        HVX_Vector v_sum = Q6_V_vzero();
        for (int v = 0; v < 8; ++v) {
            HVX_Vector pe = hvx_exp_sf(Q6_Vsf_vsub_VsfVsf(*(const HVX_Vector *)(lb + (v << 5)), v_max_s));
            *(HVX_Vector *)(pb + (v << 5)) = pe;
            v_sum = Q6_Vsf_vadd_VsfVsf(v_sum, pe);
        }
        HVX_Vector v_inv = hvx_splat_f32(1.0f / hvx_hsum_sf(v_sum));
        for (int v = 0; v < 8; ++v) {
            HVX_Vector * pp = (HVX_Vector *)(pb + (v << 5));
            *pp = Q6_Vsf_vmpy_VsfVsf(*pp, v_inv);
        }
        vtcm_to_l1d_vec(ctx->l1_th[0]->hg, pb, Q4_N_EXPERTS * sizeof(float));
        float * lprobs = ctx->l1_th[0]->hg;

        int top_e[Q4_N_EXP_USED];
        float top_w[Q4_N_EXP_USED], w_sum = 0.0f;
        for (int k = 0; k < Q4_N_EXP_USED; ++k) {
            int best = 0; float bv = -1.0f;
            for (int e = 0; e < Q4_N_EXPERTS; ++e) { if (lprobs[e] > bv) { bv = lprobs[e]; best = e; } }
            top_e[k] = best; top_w[k] = bv; w_sum += bv; lprobs[best] = -2.0f;
        }
        for (int k = 0; k < Q4_N_EXP_USED; ++k) {
            int e = top_e[k];
            float w = top_w[k] / w_sum;
            int16_t u = exp_to_u[e];
            if (u < 0) {
                u = (int16_t)(ma.n_unique++);
                exp_to_u[e] = u;
                ma.u_eid[u] = (uint16_t)e;
                ma.u_cnt[u] = 0;
            }
            uint8_t c = ma.u_cnt[u]++;
            ma.u_tok[u][c] = (uint8_t)b;
            ma.u_wt[u][c]  = w;
        }
    }
    *unique_sum += ma.n_unique;

    quantize_batch_blk64(ctx, cur, Q4_N_EMBD, Q4_N_EMBD, B);
    if (L->ffn_gate_exps.dtype == Q4HEX_Q1_128) {
        for (uint32_t b = 0; b < B; ++b) {
            quantize_x_blk128(cur + b * Q4_N_EMBD, ctx->vtcm_b_xq128 + b * Q4_HC_DIM, ctx->l1_b_xs128[b], Q4_N_EMBD);
        }
    }

    pool_run(ctx, moe_experts_batch_worker, &ma);
    moe_batch_red_arg_t ra = { B, out };
    pool_run(ctx, moe_batch_reduce_worker, &ra);

    // Batched Shared Expert (reads weights ONCE for all B tokens!)
    float * sg_w = ctx->vtcm_misc + 4096; // [2048]
    float * hg   = ctx->vtcm_b_tmp_b;     // [B][512]
    float * hu   = ctx->vtcm_b_tmp_c;     // [B][512]
    float * hd   = ctx->vtcm_b_tmp_a;     // [B][2048]
    dma_load_tref_f32(ctx, &L->ffn_gate_inp_shexp, sg_w);
    float sg[Q4_MAX_BATCH];
    for (uint32_t b = 0; b < B; ++b) sg[b] = sigmoid_f(dot_f32_hvx(sg_w, cur + b * Q4_N_EMBD, Q4_N_EMBD));

    dsp_matvec_batch_preq(ctx, &L->ffn_gate_shexp, tref_va(ctx, &L->ffn_gate_shexp), cur, Q4_N_EMBD, hg, Q4_N_FF_SHEXP, B);
    dsp_matvec_batch_preq(ctx, &L->ffn_up_shexp,   tref_va(ctx, &L->ffn_up_shexp),   cur, Q4_N_EMBD, hu, Q4_N_FF_SHEXP, B);
    for (uint32_t b = 0; b < B; ++b) {
        float * hgb = hg + b * Q4_N_FF_SHEXP;
        const float * hub = hu + b * Q4_N_FF_SHEXP;
        for (int v = 0; v < 16; ++v) {
            HVX_Vector * pg = (HVX_Vector *)(hgb + (v << 5));
            const HVX_Vector * pu = (const HVX_Vector *)(hub + (v << 5));
            *pg = Q6_Vsf_vmpy_VsfVsf(hvx_silu_sf(*pg), *pu);
        }
    }
    dsp_matvec_batch(ctx, &L->ffn_down_shexp, tref_va(ctx, &L->ffn_down_shexp), hg, Q4_N_FF_SHEXP, hd, Q4_N_EMBD, B);
    for (uint32_t b = 0; b < B; ++b) {
        HVX_Vector vsg = hvx_splat_f32(sg[b]);
        float * ob = out + b * Q4_N_EMBD;
        const float * hdb = hd + b * Q4_N_EMBD;
        for (int v = 0; v < 64; ++v) {
            HVX_Vector * po = (HVX_Vector *)(ob + (v << 5));
            const HVX_Vector * pd = (const HVX_Vector *)(hdb + (v << 5));
            *po = Q6_Vsf_vadd_VsfVsf(*po, Q6_Vsf_vmpy_VsfVsf(vsg, *pd));
        }
    }
}

// =========================================================================
// BATCHED TARGET FORWARD PASS (Q4_CMD_STEP_BATCH, B = 1..8)
// =========================================================================
static __attribute__((noinline)) void run_step_batch(dsp_ctx_t * ctx) {
    uint32_t B = ctx->io->batch_n;
    if (B < 1u) B = 1u;
    if (B > Q4_MAX_BATCH) B = Q4_MAX_BATCH;
    int pos0             = ctx->io->pos;
    uint32_t commit_now  = ctx->io->commit_now;
    uint32_t prev_k      = ctx->io->prev_commit_k;
    uint32_t cap_feats   = ctx->io->capture_target_feats;
    uint32_t logits_mask = ctx->io->logits_mask;

    uint64_t t_start = HAP_perf_get_time_us();
    uint64_t c_start = get_pcycles();
    uint64_t us_hc = 0, us_gdn = 0, us_qsa = 0, us_moe = 0, us_lm = 0;
    uint32_t unique_sum = 0;
    ctx->io->us_ple_wait = 0;

    // Initialize 4-way HC residual streams for all B tokens
    for (uint32_t b = 0; b < B; ++b) {
        for (int c = 0; c < Q4_HC_MULT; ++c) {
            memcpy(ctx->vtcm_b_res_hc + b * Q4_HC_DIM + c * Q4_N_EMBD,
                   ctx->io->batch_tok_embd[b], Q4_N_EMBD * sizeof(float));
        }
    }

    static float inj[Q4_MAX_BATCH][Q4_HC_MULT];
    const HVX_Vector v_025 = hvx_splat_f32(0.25f);
    int pending_combine = 0;

    for (int il = 0; il < Q4_N_LAYERS; ++il) {
        const q4hex_layer_t * L = &ctx->hdr.layers[il];

        // Capture target layer inputs for DFlash-2 at [20, 24, 28, 32, 36] (BEFORE PLE/HC!)
        if (cap_feats && il >= 20 && il <= 36 && ((il - 20) & 3) == 0) {
            int ti = (il - 20) >> 2;
            for (uint32_t b = 0; b < B; ++b) {
                const float * rhc = ctx->vtcm_b_res_hc + b * Q4_HC_DIM;
                float * dst = ctx->state->target_feats[b][ti];
                for (int v = 0; v < 64; ++v) {
                    uint32_t off = (uint32_t)(v << 5);
                    HVX_Vector s0, s1, s2, s3;
                    memcpy(&s0, rhc + 0 * Q4_N_EMBD + off, 128);
                    memcpy(&s1, rhc + 1 * Q4_N_EMBD + off, 128);
                    memcpy(&s2, rhc + 2 * Q4_N_EMBD + off, 128);
                    memcpy(&s3, rhc + 3 * Q4_N_EMBD + off, 128);
                    HVX_Vector m = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vadd_VsfVsf(s0, s1), Q6_Vsf_vadd_VsfVsf(s2, s3)), v_025);
                    memcpy(dst + off, &m, 128);
                }
            }
        }

        if (L->is_ple) run_ple_batch(ctx, L, B, prev_k, commit_now);

        uint64_t t0 = HAP_perf_get_time_us();
        if (L->hc_attn_down_inject.dtype >= Q4HEX_Q4_64_T) {
            run_hc_mix_hmx_batch_ex(ctx, B, pending_combine, ctx->vtcm_b_blk_out, inj,
                                    &L->hc_attn_norm, &L->hc_attn_down_inject, &L->hc_attn_up,
                                    ctx->vtcm_b_cur, inj, 1);
            pending_combine = 0;
        } else {
            run_hc_mix_batch(ctx, B, &L->hc_attn_norm, &L->hc_attn_down_inject, &L->hc_attn_up, ctx->vtcm_b_cur, inj, 1);
        }
        uint64_t t1 = HAP_perf_get_time_us();
        us_hc += (t1 - t0);

        if (L->is_recr) {
            run_gdn_batch(ctx, il, L, B, prev_k, commit_now, ctx->vtcm_b_cur, ctx->vtcm_b_blk_out);
            uint64_t t2 = HAP_perf_get_time_us();
            us_gdn += (t2 - t1);
        } else {
            run_qsa_batch(ctx, il, L, B, pos0, ctx->vtcm_b_cur, ctx->vtcm_b_blk_out);
            uint64_t t2 = HAP_perf_get_time_us();
            us_qsa += (t2 - t1);
        }

        t0 = HAP_perf_get_time_us();
        if (L->hc_ffn_down_inject.dtype >= Q4HEX_Q4_64_T) {
            // FUSE hc_combine(GDN/QSA) + hc_ffn_mix into ONE single pool_run!
            run_hc_mix_hmx_batch_ex(ctx, B, 1, ctx->vtcm_b_blk_out, inj,
                                    &L->hc_ffn_norm, &L->hc_ffn_down_inject, &L->hc_ffn_up,
                                    ctx->vtcm_b_cur, inj, 1);
        } else {
            run_hc_combine_batch(ctx, B, ctx->vtcm_b_blk_out, inj);
            run_hc_mix_batch(ctx, B, &L->hc_ffn_norm, &L->hc_ffn_down_inject, &L->hc_ffn_up, ctx->vtcm_b_cur, inj, 1);
        }
        t1 = HAP_perf_get_time_us();
        us_hc += (t1 - t0);

        run_moe_batch(ctx, L, B, ctx->vtcm_b_cur, ctx->vtcm_b_blk_out, &unique_sum);
        uint64_t t2 = HAP_perf_get_time_us();
        us_moe += (t2 - t1);

        int need_res_now = (il == Q4_N_LAYERS - 1) || (il == 0) ||
                           (L->hc_attn_down_inject.dtype < Q4HEX_Q4_64_T) ||
                           (cap_feats && (il == 19 || il == 23 || il == 27 || il == 31 || il == 35));
        if (need_res_now) {
            run_hc_combine_batch(ctx, B, ctx->vtcm_b_blk_out, inj);
            pending_combine = 0;
        } else {
            // Defer hc_combine(MoE) to fuse into next layer's hc_attn_mix!
            pending_combine = 1;
        }
    }

    if (logits_mask != 0) {
        uint64_t t0 = HAP_perf_get_time_us();
        // Compact only the requested tokens into lm_B [1..B]
        uint32_t lm_map[Q4_MAX_BATCH], lm_B = 0;
        for (uint32_t b = 0; b < B; ++b) {
            if (logits_mask & (1u << b)) lm_map[lm_B++] = b;
        }
        // Run output_hc_mix on all B (tiny: 2.7 MB) or compact res_hc first
        if (lm_B < B) {
            for (uint32_t i = 0; i < lm_B; ++i) {
                if (lm_map[i] != i) {
                    memcpy(ctx->vtcm_b_res_hc + i * Q4_HC_DIM, ctx->vtcm_b_res_hc + lm_map[i] * Q4_HC_DIM, Q4_HC_DIM * sizeof(float));
                }
            }
        }
        run_hc_mix_batch(ctx, lm_B, &ctx->hdr.output_hc_norm, &ctx->hdr.output_hc_down, &ctx->hdr.output_hc_up, ctx->vtcm_b_cur, NULL, 0);

        if (ctx->hdr.output_lo.dtype >= Q4HEX_Q4_64_T) {
            for (uint32_t i = 0; i < lm_B; ++i) {
                for (int k = 0; k < 32; ++k) { ctx->b_lm_top_id[0][i][k] = 0; ctx->b_lm_top_val[0][i][k] = -1e30f; }
            }
            hmx_chain_mat_t lm_ch[2] = {
                { &ctx->hdr.output_lo, tref_va(ctx, &ctx->hdr.output_lo), 1, NULL, 0, 0 },
                { &ctx->hdr.output_hi, tref_va(ctx, &ctx->hdr.output_hi), 1, NULL, 0, Q4_N_VOCAB_HALF }
            };
            dsp_hmx_matvec_chain_pack(ctx, ctx->vtcm_b_cur, Q4_N_EMBD, Q4_N_EMBD, lm_ch, 2u, lm_B, NULL);
            for (uint32_t i = 0; i < lm_B; ++i) {
                uint32_t b = lm_map[i];
                ctx->io->batch_argmax_token[b] = ctx->b_lm_top_id[0][i][0];
                ctx->io->batch_argmax_logit[b] = ctx->b_lm_top_val[0][i][0];
                // Update self-adaptive draft-only vocab slice mask from target's top-1 token ONLY (target ALWAYS scans 100% 248K!)
                int32_t tid0 = ctx->b_lm_top_id[0][i][0];
                if (tid0 >= 147456 && tid0 < 245760)      ctx->df2_vocab_mask |= 4u;
                else if (tid0 >= 98304 && tid0 < 147456)  ctx->df2_vocab_mask |= 2u;
                else if (tid0 >= 65536 && tid0 < 98304)   ctx->df2_vocab_mask |= 1u;
                for (int k = 0; k < 32; ++k) {
                    ctx->io->batch_top_ids[b][k]    = ctx->b_lm_top_id[0][i][k];
                    ctx->io->batch_top_logits[b][k] = ctx->b_lm_top_val[0][i][k];
                }
                for (int k = 32; k < 64; ++k) {
                    ctx->io->batch_top_ids[b][k]    = 0;
                    ctx->io->batch_top_logits[b][k] = -1e30f;
                }
            }
        } else {
            quantize_batch_blk64(ctx, ctx->vtcm_b_cur, Q4_N_EMBD, Q4_N_EMBD, lm_B);
            for (int t = 0; t < NUM_THREADS; ++t) {
                for (uint32_t i = 0; i < lm_B; ++i) {
                    for (int k = 0; k < 16; ++k) { ctx->b_lm_top_id[t][i][k] = 0; ctx->b_lm_top_val[t][i][k] = -1e30f; }
                }
            }
            mv_batch_arg_t lo = { &ctx->hdr.output_lo, tref_va(ctx, &ctx->hdr.output_lo), ctx->vtcm_b_cur, Q4_N_EMBD, NULL, 0, lm_B, 1, 0 };
            pool_run(ctx, mv_batch_parallel_fn, &lo);
            mv_batch_arg_t hi = { &ctx->hdr.output_hi, tref_va(ctx, &ctx->hdr.output_hi), ctx->vtcm_b_cur, Q4_N_EMBD, NULL, 0, lm_B, 1, Q4_N_VOCAB_HALF };
            pool_run(ctx, mv_batch_parallel_fn, &hi);

            for (uint32_t i = 0; i < lm_B; ++i) {
                uint32_t b = lm_map[i];
                int32_t top_ids[64]; float top_vals[64];
                for (int k = 0; k < 64; ++k) { top_ids[k] = 0; top_vals[k] = -1e30f; }
                for (int t = 0; t < NUM_THREADS; ++t) {
                    for (int k = 0; k < 16; ++k) {
                        float v = ctx->b_lm_top_val[t][i][k];
                        int32_t id = ctx->b_lm_top_id[t][i][k];
                        if (v > top_vals[63]) {
                            int p = 63;
                            while (p > 0 && v > top_vals[p - 1]) { top_vals[p] = top_vals[p - 1]; top_ids[p] = top_ids[p - 1]; p--; }
                            top_vals[p] = v; top_ids[p] = id;
                        }
                    }
                }
                ctx->io->batch_argmax_token[b] = top_ids[0];
                ctx->io->batch_argmax_logit[b] = top_vals[0];
                memcpy(ctx->io->batch_top_ids[b],    top_ids,  sizeof(top_ids));
                memcpy(ctx->io->batch_top_logits[b], top_vals, sizeof(top_vals));
            }
        }
        us_lm = HAP_perf_get_time_us() - t0;
    }

    ctx->io->total_us       = HAP_perf_get_time_us() - t_start;
    ctx->io->pcycles        = get_pcycles() - c_start;
    ctx->io->us_hc          = us_hc;
    ctx->io->us_gdn         = us_gdn;
    ctx->io->us_qsa         = us_qsa;
    ctx->io->us_moe         = us_moe;
    ctx->io->us_lm_head     = us_lm;
    ctx->io->moe_unique_sum = unique_sum;
}

// =========================================================================
// DFLASH-2 INJECT & DRAFT INSIDE HEXAGON v81 DSP!
// =========================================================================
static void apply_df2_neox_rope(const dsp_ctx_t * ctx, float * vec, int pos) {
    const int half = Q4DF2_HEAD_D / 2; // 64
    for (int i = 0; i < half; ++i) {
        float ang = (float)pos * ctx->df2_rope_inv_freq[i];
        float c = cosf(ang), s = sinf(ang);
        float x0 = vec[i], x1 = vec[i + half];
        vec[i]        = x0 * c - x1 * s;
        vec[i + half] = x0 * s + x1 * c;
    }
}

// Exact build_dflash2_conv (kernel=2, group=16, side=0 or 1) — 8-thread parallelized!
typedef struct {
    uint32_t      B;
    const float * hidden_in;
    const float * dyn_l1; // [B][Q4DF2_CONV_PROJ]
    const float * base_t0;
    const float * base_t1;
    int           side;
    float       * out;
} df2_conv_arg_t;

static void df2_conv_worker(dsp_ctx_t * ctx, uint32_t tid, void * varg) {
    (void) ctx;
    const df2_conv_arg_t * a = (const df2_conv_arg_t *) varg;
    const HVX_VectorPred q_lo64 = Q6_Q_vsetq_R(64);
    uint32_t g0 = tid * 16u, g1 = g0 + 16u; // 128 groups / 8 threads = 16 groups/thread!
    for (uint32_t b = 0; b < a->B; ++b) {
        const float * db = a->dyn_l1 + b * Q4DF2_CONV_PROJ;
        const float * d0 = db + (a->side * 2 + 0) * Q4DF2_CONV_GROUPS;
        const float * d1 = db + (a->side * 2 + 1) * Q4DF2_CONV_GROUPS;
        const float * h0 = a->hidden_in + b * Q4DF2_N_EMBD;
        const float * h1 = (b > 0) ? (a->hidden_in + (b - 1u) * Q4DF2_N_EMBD) : NULL;
        float * ob = a->out + b * Q4DF2_N_EMBD;
        for (uint32_t g = g0; g < g1; g += 2u) {
            uint32_t off = g * Q4DF2_CONV_G;
            HVX_Vector vd0 = Q6_V_vmux_QVV(q_lo64, hvx_splat_f32(d0[g]), hvx_splat_f32(d0[g + 1u]));
            HVX_Vector vb0, vh0;
            memcpy(&vb0, a->base_t0 + off, 128);
            memcpy(&vh0, h0 + off, 128);
            HVX_Vector res_q = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(vd0, vb0), hvx_sf_to_qf32(vh0));
            if (h1) {
                HVX_Vector vd1 = Q6_V_vmux_QVV(q_lo64, hvx_splat_f32(d1[g]), hvx_splat_f32(d1[g + 1u]));
                HVX_Vector vb1, vh1;
                memcpy(&vb1, a->base_t1 + off, 128);
                memcpy(&vh1, h1 + off, 128);
                res_q = Q6_Vqf32_vadd_Vqf32Vqf32(res_q, Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vadd_VsfVsf(vd1, vb1), hvx_sf_to_qf32(vh1)));
            }
            HVX_Vector res = Q6_Vsf_equals_Vqf32(res_q);
            memcpy(ob + off, &res, 128);
        }
    }
}

static __attribute__((noinline)) void run_df2_conv(
        dsp_ctx_t * ctx, uint32_t B, const float * hidden_in, const float * dyn,
        const q4hex_tref_t * t_base, int side, float * out) {
    dma_load_tref_f32(ctx, t_base, ctx->vtcm_norm_w); // 32 KB -> 8192 floats
    float * dyn_l1 = (float *) ctx->l1_th[0]->b_moe_acc[0];
    vtcm_to_l1d_vec(dyn_l1, dyn, B * Q4DF2_CONV_PROJ * sizeof(float));
    df2_conv_arg_t ca = {
        B, hidden_in, dyn_l1,
        ctx->vtcm_norm_w + ((side * 2 + 0) * Q4DF2_N_EMBD),
        ctx->vtcm_norm_w + ((side * 2 + 1) * Q4DF2_N_EMBD),
        side, out
    };
    pool_run(ctx, df2_conv_worker, &ca);
}

typedef struct {
    uint32_t B;
    float * gate;
    const float * up;
} df2_silu_arg_t;

static void df2_silu_worker(dsp_ctx_t * ctx, uint32_t tid, void * varg) {
    (void) ctx;
    const df2_silu_arg_t * a = (const df2_silu_arg_t *) varg;
    uint32_t v0 = tid * 24u, v1 = v0 + 24u; // 192 vectors / 8 threads = 24 vecs/thread!
    for (uint32_t b = 0; b < a->B; ++b) {
        HVX_Vector * pg = (HVX_Vector *)(a->gate + b * Q4DF2_N_FF);
        const HVX_Vector * pu = (const HVX_Vector *)(a->up + b * Q4DF2_N_FF);
        for (uint32_t v = v0; v < v1; ++v) {
            HVX_Vector g = pg[v];
            pg[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(g, pu[v]), hvx_sigmoid_qf32(g)));
        }
    }
}

static __attribute__((noinline)) void run_dflash2_inject(dsp_ctx_t * ctx) {
    if (!ctx->has_df2) return;
    uint64_t t0 = HAP_perf_get_time_us();
    uint32_t n = ctx->io->batch_n;
    if (n < 1u) n = 1u;
    if (n > Q4_MAX_BATCH) n = Q4_MAX_BATCH;
    int pos0 = ctx->io->pos;
    const q4df2_header_t * D = &ctx->df2_hdr;

    // 1. fc [10240 -> 2048] directly from ctx->state->target_feats[0..n-1] (already contiguous [n][10240]!)
    const float * tf = &ctx->state->target_feats[0][0][0];
    float * inp_g = ctx->vtcm_b_cur; // [n][2048]
    dsp_matvec_batch(ctx, &D->fc, df2_tref_va(ctx, &D->fc), tf, Q4DF2_N_ENC_IN, inp_g, Q4DF2_N_EMBD, n);

    // 2. enc_output_norm
    dma_load_tref_f32(ctx, &D->enc_output_norm, ctx->vtcm_norm_w);
    for (uint32_t b = 0; b < n; ++b) {
        rms_norm_f32(inp_g + b * Q4DF2_N_EMBD, inp_g + b * Q4DF2_N_EMBD, ctx->vtcm_norm_w, Q4DF2_N_EMBD);
    }

    // 3. Project K, V for all 5 DFlash-2 layers (pack inp_g into HMX ONCE instead of 10x!)
    float * k_cur = ctx->vtcm_df2_k; // [n][256]
    float * v_cur = ctx->vtcm_df2_v; // [n][256]
    float * kn    = ctx->vtcm_misc;  // [128]
    float act_sc[Q4_MAX_BATCH];
    int use_hmx = (D->layers[0].attn_k.dtype >= Q4HEX_Q4_64_T);
    if (use_hmx) {
        hmx_pack_act_fp16(ctx, inp_g, Q4DF2_N_EMBD, n, Q4DF2_N_EMBD, act_sc);
    } else {
        quantize_batch_blk64(ctx, inp_g, Q4DF2_N_EMBD, Q4DF2_N_EMBD, n);
    }

    // Precompute NeoX RoPE cos/sin ONCE for all 5 layers!
    static float ca[Q4_MAX_BATCH][64] __attribute__((aligned(128)));
    static float sa[Q4_MAX_BATCH][64] __attribute__((aligned(128)));
    for (uint32_t b = 0; b < n; ++b) {
        int pos = pos0 + (int)b;
        for (int i = 0; i < 64; ++i) {
            float ang = (float)pos * ctx->df2_rope_inv_freq[i];
            ca[b][i] = cosf(ang);
            sa[b][i] = sinf(ang);
        }
    }

    for (int il = 0; il < Q4DF2_N_LAYERS; ++il) {
        const q4df2_layer_t * L = &D->layers[il];
        if (use_hmx) {
            hmx_chain_mat_t ch[2] = {
                { &L->attn_k, df2_tref_va(ctx, &L->attn_k), 0, k_cur, 256u, 0 },
                { &L->attn_v, df2_tref_va(ctx, &L->attn_v), 0, v_cur, 256u, 0 }
            };
            dsp_hmx_matvec_chain(ctx, ch, 2u, n, act_sc);
        } else {
            dsp_matvec_batch_preq(ctx, &L->attn_k, df2_tref_va(ctx, &L->attn_k), inp_g, Q4DF2_N_EMBD, k_cur, 256u, n);
            dsp_matvec_batch_preq(ctx, &L->attn_v, df2_tref_va(ctx, &L->attn_v), inp_g, Q4DF2_N_EMBD, v_cur, 256u, n);
        }
        dma_load_tref_f32(ctx, &L->attn_k_norm, kn);

        for (uint32_t b = 0; b < n; ++b) {
            int pos = pos0 + (int)b;
            int slot = pos % Q4DF2_SWA;
            HVX_Vector vc0, vc1, vs0, vs1;
            memcpy(&vc0, ca[b] + 0, 128); memcpy(&vc1, ca[b] + 32, 128);
            memcpy(&vs0, sa[b] + 0, 128); memcpy(&vs1, sa[b] + 32, 128);
            for (int kh = 0; kh < Q4DF2_KV_HEADS; ++kh) {
                float * khp = k_cur + b * 256u + kh * Q4DF2_HEAD_D;
                rms_norm_f32(khp, khp, kn, Q4DF2_HEAD_D);
                HVX_Vector x0, x1, y0, y1;
                memcpy(&x0, khp + 0, 128); memcpy(&x1, khp + 32, 128);
                memcpy(&y0, khp + 64, 128); memcpy(&y1, khp + 96, 128);
                HVX_Vector rx0 = Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x0, vc0), Q6_Vsf_vmpy_VsfVsf(y0, vs0));
                HVX_Vector rx1 = Q6_Vsf_vsub_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x1, vc1), Q6_Vsf_vmpy_VsfVsf(y1, vs1));
                HVX_Vector ry0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x0, vs0), Q6_Vsf_vmpy_VsfVsf(y0, vc0));
                HVX_Vector ry1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x1, vs1), Q6_Vsf_vmpy_VsfVsf(y1, vc1));
                memcpy(khp + 0, &rx0, 128); memcpy(khp + 32, &rx1, 128);
                memcpy(khp + 64, &ry0, 128); memcpy(khp + 96, &ry1, 128);
            }
            // Pure HVX FP32 -> contiguous FP16 KV-cache store (4 vectors instead of 512 scalar calls!)
            HVX_Vector * K_dst = (HVX_Vector *) ctx->state->df2_k_cache[il][slot];
            HVX_Vector * V_dst = (HVX_Vector *) ctx->state->df2_v_cache[il][slot];
            const HVX_Vector * ks = (const HVX_Vector *)(k_cur + b * 256u);
            const HVX_Vector * vp = (const HVX_Vector *)(v_cur + b * 256u);
            for (int i = 0; i < 4; ++i) {
                HVX_VectorPair dk = Q6_W_vdeal_VVR(ks[2 * i + 1], ks[2 * i + 0], -4);
                K_dst[i] = Q6_Vhf_vcvt_VsfVsf(Q6_V_lo_W(dk), Q6_V_hi_W(dk));
                HVX_VectorPair dv = Q6_W_vdeal_VVR(vp[2 * i + 1], vp[2 * i + 0], -4);
                V_dst[i] = Q6_Vhf_vcvt_VsfVsf(Q6_V_lo_W(dv), Q6_V_hi_W(dv));
            }
        }
    }
    ctx->io->us_df2_inject = HAP_perf_get_time_us() - t0;
}

typedef struct {
    int      il;
    int      pos0;
    uint32_t B;
    const float * Q;        // [B][2048]
    const float * noise_K;  // [B][256]
    const float * noise_V;  // [B][256]
    float *       attn_out; // [B][2048]
} df2_attn_arg_t;

static void df2_attn_worker(dsp_ctx_t * ctx, uint32_t tid, void * varg) {
    const df2_attn_arg_t * a = (const df2_attn_arg_t *) varg;
    const float scale = 1.0f / sqrtf((float)Q4DF2_HEAD_D);
    float * scores = ctx->l1_th[tid]->df2_scores;

    // Each of 8 threads handles 2 Q heads (16 heads total, 8 Q heads per KV head)
    for (uint32_t lh = 0; lh < 2u; ++lh) {
        uint32_t h  = tid * 2u + lh;
        uint32_t kh = h / (Q4DF2_HEADS / Q4DF2_KV_HEADS);

        for (uint32_t b = 0; b < a->B; ++b) {
            int p_q = a->pos0 + (int)b;
            int p_min = p_q - (Q4DF2_SWA - 1);
            if (p_min < 0) p_min = 0;
            int n_ctx = (a->pos0 > p_min) ? (a->pos0 - p_min) : 0;
            int n_noi = (int)b + 1; // causal within noise block (dflash.attention.causal = True)!
            int n_tot = n_ctx + n_noi;

            const float * qh = a->Q + b * Q4DF2_N_EMBD + h * Q4DF2_HEAD_D;
            HVX_Vector qv[4], qhf[2];
            for (int v = 0; v < 4; ++v) memcpy(&qv[v], qh + (v << 5), 128);
            for (int c = 0; c < 2; ++c) {
                HVX_VectorPair dq = Q6_W_vdeal_VVR(qv[2 * c + 1], qv[2 * c + 0], -4);
                qhf[c] = Q6_Vhf_vcvt_VsfVsf(Q6_V_lo_W(dq), Q6_V_hi_W(dq));
            }

            float max_s = -1e30f;
            // 1. Attend over injected target KV cache [p_min .. pos0 - 1] (4-way unrolled + bitmask SWA!)
            int ic = 0;
            for (; ic + 4 <= n_ctx; ic += 4) {
                const HVX_Vector * kp0 = (const HVX_Vector *)(ctx->state->df2_k_cache[a->il][(p_min + ic + 0) & (Q4DF2_SWA - 1)] + kh * Q4DF2_HEAD_D);
                const HVX_Vector * kp1 = (const HVX_Vector *)(ctx->state->df2_k_cache[a->il][(p_min + ic + 1) & (Q4DF2_SWA - 1)] + kh * Q4DF2_HEAD_D);
                const HVX_Vector * kp2 = (const HVX_Vector *)(ctx->state->df2_k_cache[a->il][(p_min + ic + 2) & (Q4DF2_SWA - 1)] + kh * Q4DF2_HEAD_D);
                const HVX_Vector * kp3 = (const HVX_Vector *)(ctx->state->df2_k_cache[a->il][(p_min + ic + 3) & (Q4DF2_SWA - 1)] + kh * Q4DF2_HEAD_D);
                HVX_Vector a0 = Q6_Vsf_vdmpyacc_VsfVhfVhf(Q6_Vsf_vdmpy_VhfVhf(qhf[0], kp0[0]), qhf[1], kp0[1]);
                HVX_Vector a1 = Q6_Vsf_vdmpyacc_VsfVhfVhf(Q6_Vsf_vdmpy_VhfVhf(qhf[0], kp1[0]), qhf[1], kp1[1]);
                HVX_Vector a2 = Q6_Vsf_vdmpyacc_VsfVhfVhf(Q6_Vsf_vdmpy_VhfVhf(qhf[0], kp2[0]), qhf[1], kp2[1]);
                HVX_Vector a3 = Q6_Vsf_vdmpyacc_VsfVhfVhf(Q6_Vsf_vdmpy_VhfVhf(qhf[0], kp3[0]), qhf[1], kp3[1]);
                float s4[4];
                hvx_hsum4_sf(a0, a1, a2, a3, s4);
                for (int r = 0; r < 4; ++r) {
                    float s = s4[r] * scale;
                    scores[ic + r] = s;
                    if (s > max_s) max_s = s;
                }
            }
            for (; ic < n_ctx; ++ic) {
                int slot = (p_min + ic) & (Q4DF2_SWA - 1);
                const HVX_Vector * kp = (const HVX_Vector *)(ctx->state->df2_k_cache[a->il][slot] + kh * Q4DF2_HEAD_D);
                HVX_Vector acc = Q6_Vsf_vdmpyacc_VsfVhfVhf(Q6_Vsf_vdmpy_VhfVhf(qhf[0], kp[0]), qhf[1], kp[1]);
                float s = hvx_hsum_sf(acc) * scale;
                scores[ic] = s;
                if (s > max_s) max_s = s;
            }
            // 2. Attend over noise block's own K [0 .. b]
            for (int j = 0; j < n_noi; ++j) {
                const float * nk = a->noise_K + j * 256u + kh * Q4DF2_HEAD_D;
                HVX_Vector k0, k1, k2, k3;
                memcpy(&k0, nk + 0, 128); memcpy(&k1, nk + 32, 128); memcpy(&k2, nk + 64, 128); memcpy(&k3, nk + 96, 128);
                HVX_Vector acc_q = Q6_Vqf32_vadd_Vqf32Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(qv[0], k0), Q6_Vqf32_vmpy_VsfVsf(qv[1], k1)),
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(qv[2], k2), Q6_Vqf32_vmpy_VsfVsf(qv[3], k3)));
                float s = hvx_hsum_sf(Q6_Vsf_equals_Vqf32(acc_q)) * scale;
                scores[n_ctx + j] = s;
                if (s > max_s) max_s = s;
            }

            // Softmax (qf32-chained!)
            float sum_e = 0.0f;
            int t = 0;
            HVX_Vector vmax = hvx_splat_f32(max_s), vsum_q = Q6_V_vzero();
            for (; t + 32 <= n_tot; t += 32) {
                HVX_Vector * sp = (HVX_Vector *)(scores + t);
                HVX_Vector pe_q = hvx_exp_qf32(Q6_Vsf_vsub_VsfVsf(*sp, vmax));
                *sp = Q6_Vsf_equals_Vqf32(pe_q);
                vsum_q = Q6_Vqf32_vadd_Vqf32Vqf32(vsum_q, pe_q);
            }
            sum_e = hvx_hsum_sf(Q6_Vsf_equals_Vqf32(vsum_q));
            for (; t < n_tot; ++t) { float e = expf(scores[t] - max_s); scores[t] = e; sum_e += e; }
            float inv_e = 1.0f / sum_e;

            // Accumulate ctx V in qf32 directly on even/odd vcvt pairs -> ZERO inner vshuff & ZERO .sf=.qf32!
            HVX_Vector vc_q[4] = { Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero(), Q6_V_vzero() };
            for (int i = 0; i < n_ctx; ++i) {
                HVX_Vector vw = hvx_splat_f32(scores[i] * inv_e);
                int slot = (p_min + i) & (Q4DF2_SWA - 1);
                const HVX_Vector * vp = (const HVX_Vector *)(ctx->state->df2_v_cache[a->il][slot] + kh * Q4DF2_HEAD_D);
                HVX_VectorPair vf0 = Q6_Wsf_vcvt_Vhf(vp[0]);
                HVX_VectorPair vf1 = Q6_Wsf_vcvt_Vhf(vp[1]);
                vc_q[0] = Q6_Vqf32_vadd_Vqf32Vqf32(vc_q[0], Q6_Vqf32_vmpy_VsfVsf(vw, Q6_V_lo_W(vf0)));
                vc_q[1] = Q6_Vqf32_vadd_Vqf32Vqf32(vc_q[1], Q6_Vqf32_vmpy_VsfVsf(vw, Q6_V_hi_W(vf0)));
                vc_q[2] = Q6_Vqf32_vadd_Vqf32Vqf32(vc_q[2], Q6_Vqf32_vmpy_VsfVsf(vw, Q6_V_lo_W(vf1)));
                vc_q[3] = Q6_Vqf32_vadd_Vqf32Vqf32(vc_q[3], Q6_Vqf32_vmpy_VsfVsf(vw, Q6_V_hi_W(vf1)));
            }
            HVX_VectorPair sh0 = Q6_W_vshuff_VVR(vc_q[1], vc_q[0], -4);
            HVX_VectorPair sh1 = Q6_W_vshuff_VVR(vc_q[3], vc_q[2], -4);
            HVX_Vector vo_q[4] = { Q6_V_lo_W(sh0), Q6_V_hi_W(sh0), Q6_V_lo_W(sh1), Q6_V_hi_W(sh1) };
            for (int j = 0; j < n_noi; ++j) {
                HVX_Vector vw = hvx_splat_f32(scores[n_ctx + j] * inv_e);
                const float * nv = a->noise_V + j * 256u + kh * Q4DF2_HEAD_D;
                HVX_Vector v0, v1, v2, v3;
                memcpy(&v0, nv + 0, 128); memcpy(&v1, nv + 32, 128); memcpy(&v2, nv + 64, 128); memcpy(&v3, nv + 96, 128);
                vo_q[0] = Q6_Vqf32_vadd_Vqf32Vqf32(vo_q[0], Q6_Vqf32_vmpy_VsfVsf(vw, v0));
                vo_q[1] = Q6_Vqf32_vadd_Vqf32Vqf32(vo_q[1], Q6_Vqf32_vmpy_VsfVsf(vw, v1));
                vo_q[2] = Q6_Vqf32_vadd_Vqf32Vqf32(vo_q[2], Q6_Vqf32_vmpy_VsfVsf(vw, v2));
                vo_q[3] = Q6_Vqf32_vadd_Vqf32Vqf32(vo_q[3], Q6_Vqf32_vmpy_VsfVsf(vw, v3));
            }
            float * oh = a->attn_out + b * Q4DF2_N_EMBD + h * Q4DF2_HEAD_D;
            for (int v = 0; v < 4; ++v) {
                HVX_Vector res = Q6_Vsf_equals_Vqf32(vo_q[v]);
                memcpy(oh + (v << 5), &res, 128);
            }
        }
    }
}

static __attribute__((noinline)) void run_dflash2_draft(dsp_ctx_t * ctx) {
    if (!ctx->has_df2) return;
    uint64_t t0 = HAP_perf_get_time_us();
    uint32_t B = ctx->io->batch_n;
    if (B < 2u) B = 2u;
    if (B > Q4DF2_BLOCK_SIZE) B = Q4DF2_BLOCK_SIZE;
    int pos0 = ctx->io->pos;
    const q4df2_header_t * D = &ctx->df2_hdr;

    float * cur = ctx->vtcm_b_cur; // [B][2048]
    memcpy(cur, ctx->io->batch_tok_embd, B * Q4DF2_N_EMBD * sizeof(float));

    // Hoist NeoX RoPE cos/sin ONCE for all 5 DFlash-2 layers (5x fewer cosf/sinf calls!)
    static float df2_ca[Q4DF2_BLOCK_SIZE][64] __attribute__((aligned(128)));
    static float df2_sa[Q4DF2_BLOCK_SIZE][64] __attribute__((aligned(128)));
    for (uint32_t b = 0; b < B; ++b) {
        int pos = pos0 + (int)b;
        for (int i = 0; i < 64; ++i) {
            float ang = (float)pos * ctx->df2_rope_inv_freq[i];
            df2_ca[b][i] = cosf(ang);
            df2_sa[b][i] = sinf(ang);
        }
    }

    for (int il = 0; il < Q4DF2_N_LAYERS; ++il) {
        const q4df2_layer_t * L = &D->layers[il];

        // 1. Attention RMSNorm + Dynamic Conv (side=0)
        float * norm_x = ctx->vtcm_b_blk_out; // [B][2048]
        float * conv_x = ctx->vtcm_b_tmp_b;   // [B][2048]
        dma_load_tref_f32(ctx, &L->attn_norm, ctx->vtcm_norm_w);
        for (uint32_t b = 0; b < B; ++b) rms_norm_f32(norm_x + b * Q4DF2_N_EMBD, cur + b * Q4DF2_N_EMBD, ctx->vtcm_norm_w, Q4DF2_N_EMBD);
        dsp_matvec_batch(ctx, &L->attn_conv_proj, df2_tref_va(ctx, &L->attn_conv_proj), norm_x, Q4DF2_N_EMBD, ctx->vtcm_df2_dyn, Q4DF2_CONV_PROJ, B);
        run_df2_conv(ctx, B, norm_x, ctx->vtcm_df2_dyn, &L->attn_conv_base, 0, conv_x);

        // 2. Chained Q -> K -> V projections (ZERO bubbles!)
        float * Q = ctx->vtcm_b_tmp_c; // [B][2048]
        float * K = ctx->vtcm_df2_k;   // [B][256]
        float * V = ctx->vtcm_df2_v;   // [B][256]
        if (L->attn_q.dtype >= Q4HEX_Q4_64_T) {
            hmx_chain_mat_t qkv_ch[3] = {
                { &L->attn_q, df2_tref_va(ctx, &L->attn_q), 0, Q, Q4DF2_N_EMBD, 0 },
                { &L->attn_k, df2_tref_va(ctx, &L->attn_k), 0, K, 256u,         0 },
                { &L->attn_v, df2_tref_va(ctx, &L->attn_v), 0, V, 256u,         0 }
            };
            dsp_hmx_matvec_chain_pack(ctx, conv_x, Q4DF2_N_EMBD, Q4DF2_N_EMBD, qkv_ch, 3u, B, NULL);
        } else {
            quantize_batch_blk64(ctx, conv_x, Q4DF2_N_EMBD, Q4DF2_N_EMBD, B);
            dsp_matvec_batch_preq(ctx, &L->attn_q, df2_tref_va(ctx, &L->attn_q), conv_x, Q4DF2_N_EMBD, Q, Q4DF2_N_EMBD, B);
            dsp_matvec_batch_preq(ctx, &L->attn_k, df2_tref_va(ctx, &L->attn_k), conv_x, Q4DF2_N_EMBD, K, 256u, B);
            dsp_matvec_batch_preq(ctx, &L->attn_v, df2_tref_va(ctx, &L->attn_v), conv_x, Q4DF2_N_EMBD, V, 256u, B);
        }

        float * qn = ctx->vtcm_misc + 0;
        float * kn = ctx->vtcm_misc + 128;
        dma_load_tref_f32(ctx, &L->attn_q_norm, qn);
        dma_load_tref_f32(ctx, &L->attn_k_norm, kn);
        for (uint32_t b = 0; b < B; ++b) {
            HVX_Vector vc0, vc1, vs0, vs1;
            memcpy(&vc0, df2_ca[b] + 0, 128); memcpy(&vc1, df2_ca[b] + 32, 128);
            memcpy(&vs0, df2_sa[b] + 0, 128); memcpy(&vs1, df2_sa[b] + 32, 128);
            for (int h = 0; h < Q4DF2_HEADS; ++h) {
                float * qp = Q + b * Q4DF2_N_EMBD + h * Q4DF2_HEAD_D;
                rms_norm_f32(qp, qp, qn, Q4DF2_HEAD_D);
                HVX_Vector x0, x1, y0, y1;
                memcpy(&x0, qp + 0, 128); memcpy(&x1, qp + 32, 128);
                memcpy(&y0, qp + 64, 128); memcpy(&y1, qp + 96, 128);
                HVX_Vector rx0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0, vc0), Q6_Vqf32_vmpy_VsfVsf(y0, vs0)));
                HVX_Vector rx1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x1, vc1), Q6_Vqf32_vmpy_VsfVsf(y1, vs1)));
                HVX_Vector ry0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0, vs0), Q6_Vqf32_vmpy_VsfVsf(y0, vc0)));
                HVX_Vector ry1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x1, vs1), Q6_Vqf32_vmpy_VsfVsf(y1, vc1)));
                memcpy(qp + 0, &rx0, 128); memcpy(qp + 32, &rx1, 128);
                memcpy(qp + 64, &ry0, 128); memcpy(qp + 96, &ry1, 128);
            }
            for (int kh = 0; kh < Q4DF2_KV_HEADS; ++kh) {
                float * kp = K + b * 256u + kh * Q4DF2_HEAD_D;
                rms_norm_f32(kp, kp, kn, Q4DF2_HEAD_D);
                HVX_Vector x0, x1, y0, y1;
                memcpy(&x0, kp + 0, 128); memcpy(&x1, kp + 32, 128);
                memcpy(&y0, kp + 64, 128); memcpy(&y1, kp + 96, 128);
                HVX_Vector rx0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0, vc0), Q6_Vqf32_vmpy_VsfVsf(y0, vs0)));
                HVX_Vector rx1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x1, vc1), Q6_Vqf32_vmpy_VsfVsf(y1, vs1)));
                HVX_Vector ry0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0, vs0), Q6_Vqf32_vmpy_VsfVsf(y0, vc0)));
                HVX_Vector ry1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x1, vs1), Q6_Vqf32_vmpy_VsfVsf(y1, vc1)));
                memcpy(kp + 0, &rx0, 128); memcpy(kp + 32, &rx1, 128);
                memcpy(kp + 64, &ry0, 128); memcpy(kp + 96, &ry1, 128);
            }
        }

        // 3. Causal SWA Attention + Output Projection + Dynamic Conv (side=1) + Residual
        df2_attn_arg_t aa = { il, pos0, B, Q, K, V, conv_x };
        pool_run(ctx, df2_attn_worker, &aa);
        dsp_matvec_batch(ctx, &L->attn_output, df2_tref_va(ctx, &L->attn_output), conv_x, Q4DF2_N_EMBD, norm_x, Q4DF2_N_EMBD, B);
        run_df2_conv(ctx, B, norm_x, ctx->vtcm_df2_dyn, &L->attn_conv_base, 1, conv_x);
        for (uint32_t b = 0; b < B; ++b) {
            HVX_Vector * pc = (HVX_Vector *)(cur + b * Q4DF2_N_EMBD);
            const HVX_Vector * pa = (const HVX_Vector *)(conv_x + b * Q4DF2_N_EMBD);
            for (int v = 0; v < 64; ++v) pc[v] = Q6_Vsf_vadd_VsfVsf(pc[v], pa[v]);
        }

        // 4. FFN RMSNorm + Dynamic Conv (side=0) + Chained SwiGLU [2048 -> 6144 -> 2048] + Dynamic Conv (side=1) + Residual
        dma_load_tref_f32(ctx, &L->ffn_norm, ctx->vtcm_norm_w);
        for (uint32_t b = 0; b < B; ++b) rms_norm_f32(norm_x + b * Q4DF2_N_EMBD, cur + b * Q4DF2_N_EMBD, ctx->vtcm_norm_w, Q4DF2_N_EMBD);
        dsp_matvec_batch(ctx, &L->ffn_conv_proj, df2_tref_va(ctx, &L->ffn_conv_proj), norm_x, Q4DF2_N_EMBD, ctx->vtcm_df2_dyn, Q4DF2_CONV_PROJ, B);
        run_df2_conv(ctx, B, norm_x, ctx->vtcm_df2_dyn, &L->ffn_conv_base, 0, conv_x);

        float * gate = ctx->vtcm_b_tmp_a; // [B][6144]
        float * up   = ctx->vtcm_b_tmp_c; // [B][6144]
        if (L->ffn_gate.dtype >= Q4HEX_Q4_64_T) {
            hmx_chain_mat_t ffn_ch[2] = {
                { &L->ffn_gate, df2_tref_va(ctx, &L->ffn_gate), 0, gate, Q4DF2_N_FF, 0 },
                { &L->ffn_up,   df2_tref_va(ctx, &L->ffn_up),   0, up,   Q4DF2_N_FF, 0 }
            };
            dsp_hmx_matvec_chain_pack(ctx, conv_x, Q4DF2_N_EMBD, Q4DF2_N_EMBD, ffn_ch, 2u, B, NULL);
        } else {
            quantize_batch_blk64(ctx, conv_x, Q4DF2_N_EMBD, Q4DF2_N_EMBD, B);
            dsp_matvec_batch_preq(ctx, &L->ffn_gate, df2_tref_va(ctx, &L->ffn_gate), conv_x, Q4DF2_N_EMBD, gate, Q4DF2_N_FF, B);
            dsp_matvec_batch_preq(ctx, &L->ffn_up,   df2_tref_va(ctx, &L->ffn_up),   conv_x, Q4DF2_N_EMBD, up,   Q4DF2_N_FF, B);
        }
        df2_silu_arg_t sa = { B, gate, up };
        pool_run(ctx, df2_silu_worker, &sa);
        dsp_matvec_batch(ctx, &L->ffn_down, df2_tref_va(ctx, &L->ffn_down), gate, Q4DF2_N_FF, norm_x, Q4DF2_N_EMBD, B);
        run_df2_conv(ctx, B, norm_x, ctx->vtcm_df2_dyn, &L->ffn_conv_base, 1, conv_x);
        for (uint32_t b = 0; b < B; ++b) {
            HVX_Vector * pc = (HVX_Vector *)(cur + b * Q4DF2_N_EMBD);
            const HVX_Vector * pf = (const HVX_Vector *)(conv_x + b * Q4DF2_N_EMBD);
            for (int v = 0; v < 64; ++v) pc[v] = Q6_Vsf_vadd_VsfVsf(pc[v], pf[v]);
        }
    }

    // 5. Final output_norm on positions 1..B-1 (n_pos = B - 1 <= 7)
    uint32_t n_pos = B - 1u;
    float * embd = ctx->vtcm_b_blk_out; // [n_pos][2048]
    dma_load_tref_f32(ctx, &D->output_norm, ctx->vtcm_norm_w);
    for (uint32_t i = 0; i < n_pos; ++i) {
        rms_norm_f32(embd + i * Q4DF2_N_EMBD, cur + (i + 1u) * Q4DF2_N_EMBD, ctx->vtcm_norm_w, Q4DF2_N_EMBD);
    }

    // 6. Chained selector_hidden [2048 -> 256] + Shared Target LM_Head (ZERO bubbles!)
    float * gate_out = ctx->vtcm_misc; // [7][256]
    if (ctx->hdr.output_lo.dtype >= Q4HEX_Q4_64_T) {
        for (uint32_t i = 0; i < n_pos; ++i) {
            for (int k = 0; k < 32; ++k) { ctx->b_lm_top_id[0][i][k] = 0; ctx->b_lm_top_val[0][i][k] = -1e30f; }
        }
        // 100% Lossless Self-Adaptive Draft-Only LM_Head Vocab Slicing:
        // Target verification ALWAYS scans full 248,320 vocab (exact target distribution!).
        // Draft skips unused multilingual/CJK/rare ranges until target ever emits a token there!
        uint32_t vmask = ctx->df2_vocab_mask;
        uint64_t va_lo = tref_va(ctx, &ctx->hdr.output_lo);
        uint64_t va_hi = tref_va(ctx, &ctx->hdr.output_hi);
        hmx_chain_mat_t out_ch[4];
        uint32_t n_ch = 0u;
        if (D->selector_hidden.dtype >= Q4HEX_Q4_64_T) {
            out_ch[n_ch++] = (hmx_chain_mat_t){ &D->selector_hidden, df2_tref_va(ctx, &D->selector_hidden), 0, gate_out, Q4DF2_SEL_RANK, 0, 0u, 0u };
        } else {
            dsp_matvec_batch(ctx, &D->selector_hidden, df2_tref_va(ctx, &D->selector_hidden), embd, Q4DF2_N_EMBD, gate_out, Q4DF2_SEL_RANK, n_pos);
        }
        if (vmask & 4u) {
            // Multilingual active -> full 248,320 vocab
            out_ch[n_ch++] = (hmx_chain_mat_t){ &ctx->hdr.output_lo, va_lo, 1, NULL, 0, 0,               0u, 0u };
            out_ch[n_ch++] = (hmx_chain_mat_t){ &ctx->hdr.output_hi, va_hi, 1, NULL, 0, Q4_N_VOCAB_HALF, 0u, 0u };
        } else if (vmask & 2u) {
            // CJK + English/Code + Special ([0..147455] + [245760..248319] = 60% of vocab -> -2.3 ms!)
            out_ch[n_ch++] = (hmx_chain_mat_t){ &ctx->hdr.output_lo, va_lo, 1, NULL, 0, 0,               0u,    0u };
            out_ch[n_ch++] = (hmx_chain_mat_t){ &ctx->hdr.output_hi, va_hi, 1, NULL, 0, Q4_N_VOCAB_HALF, 0u,  728u };
            out_ch[n_ch++] = (hmx_chain_mat_t){ &ctx->hdr.output_hi, va_hi, 1, NULL, 0, Q4_N_VOCAB_HALF, 3800u, 80u };
        } else if (vmask & 1u) {
            // Extended English/Code + Special ([0..98303] + [245760..248319] = 40.6% of vocab -> -3.4 ms!)
            out_ch[n_ch++] = (hmx_chain_mat_t){ &ctx->hdr.output_lo, va_lo, 1, NULL, 0, 0,               0u,  3072u };
            out_ch[n_ch++] = (hmx_chain_mat_t){ &ctx->hdr.output_hi, va_hi, 1, NULL, 0, Q4_N_VOCAB_HALF, 3800u, 80u };
        } else {
            // Core ASCII/Code/English + Special ([0..65535] + [245760..248319] = 27.4% of vocab -> -4.1 ms!)
            out_ch[n_ch++] = (hmx_chain_mat_t){ &ctx->hdr.output_lo, va_lo, 1, NULL, 0, 0,               0u,  2048u };
            out_ch[n_ch++] = (hmx_chain_mat_t){ &ctx->hdr.output_hi, va_hi, 1, NULL, 0, Q4_N_VOCAB_HALF, 3800u, 80u };
        }
        dsp_hmx_matvec_chain_pack(ctx, embd, Q4DF2_N_EMBD, Q4DF2_N_EMBD, out_ch, n_ch, n_pos, NULL);
        memcpy(ctx->io->df2_gate, gate_out, n_pos * Q4DF2_SEL_RANK * sizeof(float));
        for (uint32_t i = 0; i < n_pos; ++i) {
            memcpy(ctx->io->df2_cand_ids[i],   ctx->b_lm_top_id[0][i],  Q4DF2_SEL_TOPK * sizeof(int32_t));
            memcpy(ctx->io->df2_cand_unary[i], ctx->b_lm_top_val[0][i], Q4DF2_SEL_TOPK * sizeof(float));
        }
    } else {
        quantize_batch_blk64(ctx, embd, Q4DF2_N_EMBD, Q4DF2_N_EMBD, n_pos);
        dsp_matvec_batch_preq(ctx, &D->selector_hidden, df2_tref_va(ctx, &D->selector_hidden),
                              embd, Q4DF2_N_EMBD, gate_out, Q4DF2_SEL_RANK, n_pos);
        memcpy(ctx->io->df2_gate, gate_out, n_pos * Q4DF2_SEL_RANK * sizeof(float));

        for (int t = 0; t < NUM_THREADS; ++t) {
            for (uint32_t i = 0; i < n_pos; ++i) {
                for (int k = 0; k < 16; ++k) { ctx->b_lm_top_id[t][i][k] = 0; ctx->b_lm_top_val[t][i][k] = -1e30f; }
            }
        }
        mv_batch_arg_t lo = { &ctx->hdr.output_lo, tref_va(ctx, &ctx->hdr.output_lo), embd, Q4DF2_N_EMBD, NULL, 0, n_pos, 1, 0 };
        pool_run(ctx, mv_batch_parallel_fn, &lo);
        mv_batch_arg_t hi = { &ctx->hdr.output_hi, tref_va(ctx, &ctx->hdr.output_hi), embd, Q4DF2_N_EMBD, NULL, 0, n_pos, 1, Q4_N_VOCAB_HALF };
        pool_run(ctx, mv_batch_parallel_fn, &hi);

        for (uint32_t i = 0; i < n_pos; ++i) {
            int32_t top_ids[Q4DF2_SEL_TOPK];
            float   top_vals[Q4DF2_SEL_TOPK];
            for (int k = 0; k < Q4DF2_SEL_TOPK; ++k) { top_ids[k] = 0; top_vals[k] = -1e30f; }
            for (int t = 0; t < NUM_THREADS; ++t) {
                for (int k = 0; k < 16; ++k) {
                    float v = ctx->b_lm_top_val[t][i][k];
                    int32_t id = ctx->b_lm_top_id[t][i][k];
                    if (v > top_vals[Q4DF2_SEL_TOPK - 1]) {
                        int p = Q4DF2_SEL_TOPK - 1;
                        while (p > 0 && v > top_vals[p - 1]) { top_vals[p] = top_vals[p - 1]; top_ids[p] = top_ids[p - 1]; p--; }
                        top_vals[p] = v; top_ids[p] = id;
                    }
                }
            }
            memcpy(ctx->io->df2_cand_ids[i],   top_ids,  sizeof(top_ids));
            memcpy(ctx->io->df2_cand_unary[i], top_vals, sizeof(top_vals));
        }
    }
    ctx->io->us_df2_draft = HAP_perf_get_time_us() - t0;
}
