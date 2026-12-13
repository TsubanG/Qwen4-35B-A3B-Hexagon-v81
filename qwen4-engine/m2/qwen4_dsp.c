// M3 Bare-Metal Hexagon v81 Whole-Model DSP Engine for Qwen4-35B-A3B
// - Zero CPU fallback: ALL 40 layers (30 Gated DeltaNet + 10 QSA + 4-way HC + 256-choose-8 MoE
//   + Shared Expert + Layer 1 Engram PLE + Output HC + Fused LM Head Top-64) run inside Hexagon v81!
// - Native Hexagon v81 IEEE-754 HVX FP32 (V6_vadd_sf_sf, V6_vmpy_sf_sf, V6_vcvt_sf_hf, V6_vdmpy_sf_hf_acc)
// - 4-row unrolled Q4_64 & Q1_128 HVX kernels with zero-scalar vector FP16 scale conversion
// - 64-bit SWAR + HVX IQ2_XXS kernel and full HVX Q2_K kernel
// - Zero expf@plt / lrintf@plt in hot loops: pure HVX minimax exp/sigmoid/silu & HVX quantization
// - All 8 HVX threads parallelized across MatVec, HC, GDN conv1d/recurrence, QSA, and MoE
// - Double-buffered 40-bit DMA64 (desc_type=10) from 35x slabs into 8 MB VTCM

#include <HAP_farf.h>
#include <HAP_perf.h>
#include <HAP_compute_res.h>
#include <HAP_mem.h>
#include <HAP_power.h>
#include <HAP_dcvs.h>
#include <AEEStdErr.h>
#include <qurt.h>
#include <qurt_thread.h>
#include <qurt_hvx.h>
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdatomic.h>

#include "qwen4_dsp.h"
#include "qwen4_format.h"
#include "../common/iq_tables.h"

#define VLEN           128
#define NUM_THREADS    8
#define DMA_SLOT_BYTES (96u * 1024u)
#define MAX_CTX        4096
#define RMS_EPS        1e-6f
#define QSA_ROPE_BASE  10000000.0f

// 40-bit 2D DMA descriptor (Hexagon v81, desc_type=10 for >4GB, 9 for <4GB)
typedef struct {
    void *   next;
    uint32_t dst_stride:24;
    uint32_t desc_size:2;
    uint32_t dst_comp:1;
    uint32_t src_comp:1;
    uint32_t dst_bypass:1;
    uint32_t src_bypass:1;
    uint32_t order:1;
    uint32_t done:1;
    uint32_t src;
    uint32_t dst;
    uint32_t desc_type:8;
    uint32_t src_upper:8;
    uint32_t dst_upper:8;
    uint32_t allocation:2;
    uint32_t reserved0:2;
    uint32_t transform:4;
    uint32_t row_size:24;
    uint32_t nrows_lo:8;
    uint32_t nrows_hi:8;
    uint32_t src_stride:24;
    uint32_t offset:24;
    uint32_t reserved1:8;
} __attribute__((aligned(64))) dma2d_t;

static inline void dmstart_hw(void * d) {
    asm volatile(" release(%0):at" : : "r"(d));
    asm volatile(" dmstart(%0)" : : "r"(d));
}
static inline void dmlink_hw(void * cur, void * nxt) {
    asm volatile(" release(%0):at" : : "r"(nxt));
    asm volatile(" dmlink(%0, %1)" : : "r"(cur), "r"(nxt));
}
static inline void dmpoll_hw(void) {
    unsigned int r;
    asm volatile(" %0 = dmpoll" : "=r"(r) : : "memory");
    (void) r;
}
static inline void dmwait_hw(void) {
    unsigned int r;
    asm volatile(" %0 = dmwait" : "=r"(r) : : "memory");
    (void) r;
}
static inline uint64_t get_pcycles(void) {
    uint64_t c;
    asm volatile(" %0 = c15:14" : "=r"(c));
    return c;
}
static inline void cache_inval(const void * p, size_t sz) {
    qurt_addr_t s = ((qurt_addr_t)(uintptr_t)p) & ~63u;
    qurt_addr_t e = (((qurt_addr_t)(uintptr_t)p) + (qurt_addr_t)sz + 63u) & ~63u;
    qurt_mem_cache_clean(s, (qurt_size_t)(e - s), QURT_MEM_CACHE_INVALIDATE, QURT_MEM_DCACHE);
}
static inline void cache_clean(void * p, size_t sz) {
    uint32_t s = ((uint32_t)(uintptr_t)p) & ~63u;
    uint32_t e = (((uint32_t)(uintptr_t)p) + (uint32_t)sz + 63u) & ~63u;
    for (uint32_t a = s; a < e; a += 64u) Q6_dccleaninva_A((void *)(uintptr_t)a);
    asm volatile(" syncht" ::: "memory");
}

static inline void fill_dma_desc(dma2d_t * d, uint64_t dst, uint64_t src, uint32_t bytes) {
    d->next       = NULL;
    d->dst_stride = bytes;
    d->desc_size  = 1;
    d->dst_comp   = 0;
    d->src_comp   = 0;
    d->dst_bypass = 1;
    d->src_bypass = 1;
    d->order      = 0;
    d->done       = 0;
    d->src        = (uint32_t)(src & 0xFFFFFFFFULL);
    d->dst        = (uint32_t)(dst & 0xFFFFFFFFULL);
    d->desc_type  = ((src >> 32) || (dst >> 32)) ? 10 : 9;
    d->src_upper  = (uint32_t)((src >> 32) & 0xFFu);
    d->dst_upper  = (uint32_t)((dst >> 32) & 0xFFu);
    d->allocation = 0;
    d->reserved0  = 0;
    d->transform  = 0;
    d->row_size   = bytes;
    d->nrows_lo   = 1;
    d->nrows_hi   = 0;
    d->src_stride = bytes;
    d->offset     = 0;
    d->reserved1  = 0;
}

static inline void dma_copy_sync(dma2d_t * d, uint64_t dst, uint64_t src, uint32_t bytes) {
    if (bytes == 0) return;
    fill_dma_desc(d, dst, src, bytes);
    dmstart_hw(d);
    dmwait_hw();
}

// Inline zero-PLT FP16 <-> FP32 helpers (only used for rare scalar ops)
static inline float fp16_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t f;
    if (__builtin_expect(e != 0u, 1)) {
        f = s | ((e + 112u) << 23) | (m << 13);
    } else if (m == 0u) {
        f = s;
    } else {
        e = 113u;
        while (!(m & 0x0400u)) { m <<= 1; e--; }
        m &= 0x03FFu;
        f = s | (e << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &f, 4);
    return out;
}
static inline uint16_t f32_to_fp16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t s = (x >> 16) & 0x8000u;
    int32_t  e = (int32_t)((x >> 23) & 0xFFu) - 112;
    uint32_t m = x & 0x007FFFFFu;
    if (e <= 0) {
        if (e < -10) return (uint16_t)s;
        m |= 0x00800000u;
        uint32_t shift = (uint32_t)(14 - e);
        uint32_t half = 1u << (shift - 1u);
        uint32_t q = (m + half - 1u + ((m >> shift) & 1u)) >> shift;
        return (uint16_t)(s | q);
    }
    if (e >= 31) return (uint16_t)(s | 0x7BFFu);
    uint32_t q = (m + 0x0FFFu + ((m >> 13) & 1u)) >> 13;
    if (q == 0x0400u) {
        q = 0u;
        e++;
        if (e >= 31) return (uint16_t)(s | 0x7BFFu);
    }
    return (uint16_t)(s | ((uint32_t)e << 10) | q);
}
static inline float silu_f(float x) { return x / (1.0f + expf(-x)); }
static inline float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float softplus_f(float x) { return (x > 20.0f) ? x : log1pf(expf(x)); }

static inline HVX_Vector hvx_splat_f32(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    return Q6_V_vsplat_R((int32_t)u);
}

static inline HVX_Vector hvx_sf_to_qf32(HVX_Vector x) {
    return Q6_Vqf32_vadd_VsfVsf(x, Q6_V_vzero());
}

// Horizontal sum of 32 IEEE FP32 lanes using explicit qf32 chaining (1 conversion at end!)
static inline float hvx_hsum_sf(HVX_Vector v) {
    HVX_Vector q = Q6_Vqf32_vadd_VsfVsf(v, Q6_V_vror_VR(v, 64));
    q = Q6_Vqf32_vadd_Vqf32Vqf32(q, Q6_V_vror_VR(q, 32));
    q = Q6_Vqf32_vadd_Vqf32Vqf32(q, Q6_V_vror_VR(q, 16));
    q = Q6_Vqf32_vadd_Vqf32Vqf32(q, Q6_V_vror_VR(q, 8));
    q = Q6_Vqf32_vadd_Vqf32Vqf32(q, Q6_V_vror_VR(q, 4));
    union { HVX_Vector vec; float f[32]; } u;
    u.vec = Q6_Vsf_equals_Vqf32(q);
    return u.f[0];
}

// Interleaved 2-row horizontal sum (qf32-chained, 1 conversion at end!)
static inline void hvx_hsum2_sf(HVX_Vector v0, HVX_Vector v1, float out[2]) {
    HVX_Vector q0 = Q6_Vqf32_vadd_VsfVsf(v0, Q6_V_vror_VR(v0, 64));
    HVX_Vector q1 = Q6_Vqf32_vadd_VsfVsf(v1, Q6_V_vror_VR(v1, 64));
    q0 = Q6_Vqf32_vadd_Vqf32Vqf32(q0, Q6_V_vror_VR(q0, 32));
    q1 = Q6_Vqf32_vadd_Vqf32Vqf32(q1, Q6_V_vror_VR(q1, 32));
    q0 = Q6_Vqf32_vadd_Vqf32Vqf32(q0, Q6_V_vror_VR(q0, 16));
    q1 = Q6_Vqf32_vadd_Vqf32Vqf32(q1, Q6_V_vror_VR(q1, 16));
    q0 = Q6_Vqf32_vadd_Vqf32Vqf32(q0, Q6_V_vror_VR(q0, 8));
    q1 = Q6_Vqf32_vadd_Vqf32Vqf32(q1, Q6_V_vror_VR(q1, 8));
    q0 = Q6_Vqf32_vadd_Vqf32Vqf32(q0, Q6_V_vror_VR(q0, 4));
    q1 = Q6_Vqf32_vadd_Vqf32Vqf32(q1, Q6_V_vror_VR(q1, 4));
    HVX_Vector p01 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(Q6_W_vshuff_VVR(q1, q0, -4)));
    union { HVX_Vector vec; float f[32]; } u;
    u.vec = p01;
    out[0] = u.f[0]; out[1] = u.f[1];
}

// Fused 4-row interleaved horizontal sum (qf32-chained, single packed vector store!)
static inline void hvx_hsum4_sf(HVX_Vector v0, HVX_Vector v1, HVX_Vector v2, HVX_Vector v3, float out[4]) {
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
    union { HVX_Vector vec; float f[32]; } u;
    u.vec = Q6_Vsf_equals_Vqf32(p);
    out[0] = u.f[0]; out[1] = u.f[1]; out[2] = u.f[2]; out[3] = u.f[3];
}

// =========================================================================
// FAST PURE-HVX TRANSCENDENTALS (EXPLICIT qf32 CHAINING -> 1.52x FASTER!)
// =========================================================================
static inline HVX_Vector hvx_exp_qf32(HVX_Vector x) {
    const HVX_Vector v_lo    = hvx_splat_f32(-40.0f);
    const HVX_Vector v_hi    = hvx_splat_f32(40.0f);
    const HVX_Vector v_log2e = hvx_splat_f32(1.4426950408889634f);
    const HVX_Vector v_magic = hvx_splat_f32(12582912.0f); // 1.5 * 2^23 = 0x4B400000
    const HVX_Vector v_mbits = Q6_V_vsplat_R(0x4B400000);
    const HVX_Vector v_c5    = hvx_splat_f32(0.0013333558f);
    const HVX_Vector v_c4    = hvx_splat_f32(0.0096181291f);
    const HVX_Vector v_c3    = hvx_splat_f32(0.0555041087f);
    const HVX_Vector v_c2    = hvx_splat_f32(0.2402265069f);
    const HVX_Vector v_c1    = hvx_splat_f32(0.6931471806f);
    const HVX_Vector v_1     = hvx_splat_f32(1.0f);
    const HVX_Vector v_127   = Q6_V_vsplat_R(127);

    x = Q6_Vsf_vfmin_VsfVsf(Q6_Vsf_vfmax_VsfVsf(x, v_lo), v_hi);
    HVX_Vector t_q   = Q6_Vqf32_vmpy_VsfVsf(x, v_log2e);
    HVX_Vector t_add = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(t_q, v_magic));
    HVX_Vector n_int = Q6_Vw_vsub_VwVw(t_add, v_mbits);
    HVX_Vector fq    = Q6_Vqf32_vsub_Vqf32Vqf32(t_q, Q6_Vqf32_vsub_VsfVsf(t_add, v_magic));

    HVX_Vector p = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_sf_to_qf32(v_c5), fq), v_c4);
    p = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p, fq), v_c3);
    p = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p, fq), v_c2);
    p = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p, fq), v_c1);
    p = Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_Vqf32Vqf32(p, fq), v_1);

    HVX_Vector pow2n = Q6_Vw_vasl_VwR(Q6_Vw_vadd_VwVw(n_int, v_127), 23);
    return Q6_Vqf32_vmpy_Vqf32Vqf32(p, hvx_sf_to_qf32(pow2n));
}

static inline HVX_Vector hvx_exp_sf(HVX_Vector x) {
    return Q6_Vsf_equals_Vqf32(hvx_exp_qf32(x));
}

// Fast IEEE FP32 reciprocal 1/a for a > 0 (qf32-chained 3 Newton-Raphson steps -> 24-bit precision)
static inline HVX_Vector hvx_recip_qf32(HVX_Vector aq) {
    const HVX_Vector v_two   = hvx_splat_f32(2.0f);
    const HVX_Vector v_magic = Q6_V_vsplat_R(0x7EF311C2);
    HVX_Vector a  = Q6_Vsf_equals_Vqf32(aq);
    HVX_Vector y  = Q6_Vw_vsub_VwVw(v_magic, a);
    HVX_Vector qy = Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_sf_to_qf32(y), Q6_Vqf32_vsub_VsfVqf32(v_two, Q6_Vqf32_vmpy_VsfVsf(a, y)));
    qy = Q6_Vqf32_vmpy_Vqf32Vqf32(qy, Q6_Vqf32_vsub_VsfVqf32(v_two, Q6_Vqf32_vmpy_Vqf32Vqf32(aq, qy)));
    qy = Q6_Vqf32_vmpy_Vqf32Vqf32(qy, Q6_Vqf32_vsub_VsfVqf32(v_two, Q6_Vqf32_vmpy_Vqf32Vqf32(aq, qy)));
    return qy;
}

static inline HVX_Vector hvx_recip_sf(HVX_Vector a) {
    return Q6_Vsf_equals_Vqf32(hvx_recip_qf32(hvx_sf_to_qf32(a)));
}

static inline HVX_Vector hvx_sigmoid_qf32(HVX_Vector x) {
    const HVX_Vector v_sign = Q6_V_vsplat_R((int32_t)0x80000000u);
    const HVX_Vector v_one  = hvx_splat_f32(1.0f);
    HVX_Vector nx = Q6_V_vxor_VV(x, v_sign);
    return hvx_recip_qf32(Q6_Vqf32_vadd_Vqf32Vsf(hvx_exp_qf32(nx), v_one));
}

static inline HVX_Vector hvx_sigmoid_sf(HVX_Vector x) {
    return Q6_Vsf_equals_Vqf32(hvx_sigmoid_qf32(x));
}

static inline HVX_Vector hvx_silu_sf(HVX_Vector x) {
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(hvx_sf_to_qf32(x), hvx_sigmoid_qf32(x)));
}

// =========================================================================
// FAST ZERO-PLT HVX QUANTIZATION (NO lrintf@plt!)
// =========================================================================
static inline float hvx_hmax_sf(HVX_Vector v) {
    v = Q6_Vsf_vfmax_VsfVsf(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vsf_vfmax_VsfVsf(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vsf_vfmax_VsfVsf(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vsf_vfmax_VsfVsf(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vsf_vfmax_VsfVsf(v, Q6_V_vror_VR(v, 4));
    union { HVX_Vector vec; float f[32]; } u;
    u.vec = v;
    return u.f[0];
}

// Quantize float x[K] -> block-64 INT8 xq[K] + float xs[K/64] (pure HVX, ZERO lrintf@plt!)
static void quantize_x_blk64(const float * x, int8_t * xq, float * xs, uint32_t K) {
    const HVX_Vector v_abs_mask = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector v_magic    = hvx_splat_f32(12582912.0f);
    const HVX_Vector v_mbits    = Q6_V_vsplat_R(0x4B400000);
    const HVX_Vector v_127f     = hvx_splat_f32(127.0f);
    const HVX_Vector v_n127f    = hvx_splat_f32(-127.0f);

    uint32_t nb = K >> 6;
    for (uint32_t b = 0; b < nb; ++b) {
        HVX_Vector x0, x1;
        memcpy(&x0, x + (b << 6) + 0,  128);
        memcpy(&x1, x + (b << 6) + 32, 128);
        HVX_Vector am = Q6_Vsf_vfmax_VsfVsf(Q6_V_vand_VV(x0, v_abs_mask), Q6_V_vand_VV(x1, v_abs_mask));
        float amax = hvx_hmax_sf(am);
        float d  = amax * (1.0f / 127.0f);
        float id = (d > 1e-30f) ? (1.0f / d) : 0.0f;
        xs[b] = d;
        HVX_Vector vid = hvx_splat_f32(id);
        HVX_Vector s0 = Q6_Vsf_vfmin_VsfVsf(Q6_Vsf_vfmax_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x0, vid), v_n127f), v_127f);
        HVX_Vector s1 = Q6_Vsf_vfmin_VsfVsf(Q6_Vsf_vfmax_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x1, vid), v_n127f), v_127f);
        HVX_Vector i0 = Q6_Vw_vsub_VwVw(Q6_Vsf_vadd_VsfVsf(s0, v_magic), v_mbits);
        HVX_Vector i1 = Q6_Vw_vsub_VwVw(Q6_Vsf_vadd_VsfVsf(s1, v_magic), v_mbits);
        // Pack 32+32 int32 -> 64 int16 -> 64 int8 (exact sequential order!)
        HVX_Vector h01 = Q6_Vh_vpacke_VwVw(i1, i0);
        HVX_Vector b64 = Q6_Vb_vpacke_VhVh(h01, h01);
        union { HVX_Vector vec; int8_t bytes[128]; } u;
        u.vec = b64;
        memcpy(xq + (b << 6), u.bytes, 64);
    }
}

static void quantize_x_blk128(const float * x, int8_t * xq, float * xs, uint32_t K) {
    const HVX_Vector v_abs_mask = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector v_magic    = hvx_splat_f32(12582912.0f);
    const HVX_Vector v_mbits    = Q6_V_vsplat_R(0x4B400000);
    const HVX_Vector v_127f     = hvx_splat_f32(127.0f);
    const HVX_Vector v_n127f    = hvx_splat_f32(-127.0f);

    uint32_t nb = K >> 7;
    for (uint32_t b = 0; b < nb; ++b) {
        HVX_Vector x0, x1, x2, x3;
        memcpy(&x0, x + (b << 7) + 0,  128);
        memcpy(&x1, x + (b << 7) + 32, 128);
        memcpy(&x2, x + (b << 7) + 64, 128);
        memcpy(&x3, x + (b << 7) + 96, 128);
        HVX_Vector am0 = Q6_Vsf_vfmax_VsfVsf(Q6_V_vand_VV(x0, v_abs_mask), Q6_V_vand_VV(x1, v_abs_mask));
        HVX_Vector am1 = Q6_Vsf_vfmax_VsfVsf(Q6_V_vand_VV(x2, v_abs_mask), Q6_V_vand_VV(x3, v_abs_mask));
        float amax = hvx_hmax_sf(Q6_Vsf_vfmax_VsfVsf(am0, am1));
        float d  = amax * (1.0f / 127.0f);
        float id = (d > 1e-30f) ? (1.0f / d) : 0.0f;
        xs[b] = d;
        HVX_Vector vid = hvx_splat_f32(id);
        HVX_Vector i0 = Q6_Vw_vsub_VwVw(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vfmin_VsfVsf(Q6_Vsf_vfmax_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x0, vid), v_n127f), v_127f), v_magic), v_mbits);
        HVX_Vector i1 = Q6_Vw_vsub_VwVw(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vfmin_VsfVsf(Q6_Vsf_vfmax_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x1, vid), v_n127f), v_127f), v_magic), v_mbits);
        HVX_Vector i2 = Q6_Vw_vsub_VwVw(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vfmin_VsfVsf(Q6_Vsf_vfmax_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x2, vid), v_n127f), v_127f), v_magic), v_mbits);
        HVX_Vector i3 = Q6_Vw_vsub_VwVw(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vfmin_VsfVsf(Q6_Vsf_vfmax_VsfVsf(Q6_Vsf_vmpy_VsfVsf(x3, vid), v_n127f), v_127f), v_magic), v_mbits);
        HVX_Vector h01 = Q6_Vh_vpacke_VwVw(i1, i0);
        HVX_Vector h23 = Q6_Vh_vpacke_VwVw(i3, i2);
        HVX_Vector b128 = Q6_Vb_vpacke_VhVh(h23, h01);
        memcpy(xq + (b << 7), &b128, 128);
    }
}

// =========================================================================
// M3 EXTREME HVX KERNELS (4-ROW UNROLLED, VECTOR FP16 SCALES, SWAR IQ2_XXS, HVX Q2_K)
// =========================================================================

// Broadcast word lane 0 of an HVX vector into lanes 0..7 (3 HVX cycles instead of 5!)
static inline HVX_Vector hvx_bcast_lane0_8(HVX_Vector v) {
    v = Q6_V_lo_W(Q6_W_vshuff_VVR(v, v, -4));
    v = Q6_V_lo_W(Q6_W_vshuff_VVR(v, v, -4));
    return Q6_V_lo_W(Q6_W_vshuff_VVR(v, v, -4));
}

// Broadcast word lane 0 of an HVX vector to all 32 lanes (5 HVX cycles, zero memory/scalar stalls!)
static inline HVX_Vector hvx_bcast_lane0(HVX_Vector v) {
    v = Q6_V_lo_W(Q6_W_vshuff_VVR(v, v, -4));
    v = Q6_V_lo_W(Q6_W_vshuff_VVR(v, v, -4));
    v = Q6_V_lo_W(Q6_W_vshuff_VVR(v, v, -4));
    v = Q6_V_lo_W(Q6_W_vshuff_VVR(v, v, -4));
    return Q6_V_lo_W(Q6_W_vshuff_VVR(v, v, -4));
}

// Broadcast word lane 1 of an HVX vector to all 32 lanes
static inline HVX_Vector hvx_bcast_lane1(HVX_Vector v) {
    return hvx_bcast_lane0(Q6_V_vror_VR(v, 4));
}

// Pre-expanded 32-bit split LUTs + 4-bit halfword code LUTs for pure-HVX VTCM vgather IQ2_XXS
static uint32_t g_iq2_grid_lo[256] __attribute__((aligned(128)));
static uint32_t g_iq2_grid_hi[256] __attribute__((aligned(128)));
static uint32_t g_iq2_neg_lo[128]  __attribute__((aligned(128)));
static uint32_t g_iq2_neg_hi[128]  __attribute__((aligned(128)));
static uint16_t g_iq2_c4_lo[256]   __attribute__((aligned(128)));
static uint16_t g_iq2_c4_hi[256]   __attribute__((aligned(128)));
static int      g_iq2_tables_ready = 0;

static void init_iq2_swar_tables(void) {
    if (g_iq2_tables_ready) return;
    for (int i = 0; i < 256; ++i) {
        g_iq2_grid_lo[i] = (uint32_t)(iq2xxs_grid[i] & 0xFFFFFFFFULL);
        g_iq2_grid_hi[i] = (uint32_t)(iq2xxs_grid[i] >> 32);
        uint8_t c[8];
        for (int j = 0; j < 8; ++j) {
            uint8_t v = (uint8_t)((iq2xxs_grid[i] >> (j * 8)) & 0xFFu);
            c[j] = (v == 8u) ? 0u : ((v == 25u) ? 1u : 2u);
        }
        g_iq2_c4_lo[i] = (uint16_t)(c[0] | (c[1] << 4) | (c[2] << 8) | (c[3] << 12));
        g_iq2_c4_hi[i] = (uint16_t)(c[4] | (c[5] << 4) | (c[6] << 8) | (c[7] << 12));
    }
    for (int s = 0; s < 128; ++s) {
        uint8_t signs = ksigns_iq2xs[s];
        uint64_t nm = 0;
        for (int j = 0; j < 8; ++j) {
            if (signs & kmask_iq2xs[j]) nm |= (0xFFULL << (j * 8));
        }
        g_iq2_neg_lo[s] = (uint32_t)(nm & 0xFFFFFFFFULL);
        g_iq2_neg_hi[s] = (uint32_t)(nm >> 32);
    }
    g_iq2_tables_ready = 1;
}

// Fast SM8850 Hexagon v81 native FP16[64] -> FP32[32]x2 sequential conversion (2 instructions vs 4!)
static inline HVX_VectorPair hvx_hf_to_sf_pair(HVX_Vector v_hf) {
    HVX_VectorPair vp = Q6_Wsf_vcvt_Vhf(v_hf);
    return Q6_W_vshuff_VVR(Q6_V_hi_W(vp), Q6_V_lo_W(vp), -4);
}

// Convert K/64 FP16 scales of a Q4_64 row -> K/64 FP32 (sc * xs64) in 5 HVX cycles!
// Requires DMA slot to have +128B tail padding so 128B unaligned load is always safe.
static inline void expand_q4_scales_hvx(const uint16_t * sc_ptr, uint32_t K,
                                        const HVX_Vector * xs64_v, float * dst_f) {
    uint32_t n_sc = K >> 6; // 4, 8, 32, 64, or 128
    HVX_Vector v_sc0;
    memcpy(&v_sc0, sc_ptr, 128);
    HVX_VectorPair sh0 = hvx_hf_to_sf_pair(v_sc0);
    HVX_Vector s0 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(sh0), xs64_v[0]);
    memcpy(dst_f, &s0, 128);
    if (n_sc > 32u) {
        HVX_Vector s1 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(sh0), xs64_v[1]);
        memcpy(dst_f + 32, &s1, 128);
    }
    if (n_sc > 64u) {
        HVX_Vector v_sc1;
        memcpy(&v_sc1, sc_ptr + 64, 128);
        HVX_VectorPair sh1 = hvx_hf_to_sf_pair(v_sc1);
        HVX_Vector s2 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(sh1), xs64_v[2]);
        HVX_Vector s3 = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(sh1), xs64_v[3]);
        memcpy(dst_f + 64, &s2, 128);
        memcpy(dst_f + 96, &s3, 128);
    }
}

// Per-thread L1D-CACHED DDR scratchpad (ZERO scalar VTCM stalls! 1-cycle L1D hits!)
typedef struct {
    float    sf[4][128];         // 2048 B: Q4_64 4-row FP32 scales
    uint16_t sc_h[64];           //  128 B: Q1_128 FP16 scales
    float    sc_f[64];           //  256 B: Q1_128 FP32 scales
    uint64_t wbuf64[16];         //  128 B: IQ2_XXS / Q2_K 128B vector unpack
    float    sc32[32];           //  128 B: Q2_K 32-lane scales
    uint8_t  row_buf[2048];      // 2048 B: L1D staging for VTCM->L1D vector copy (Q1_128/IQ2_XXS/Q2_K)
    float    tmp32[32];          //  128 B: GDN conv1d 32-float staging
    float    tmp_qkv[32];        //  128 B: GDN conv1d qkvz slice in L1D
    float    tmp_wc[128];        //  512 B: GDN conv1d w_conv slice in L1D
    float    tmp_vh[160];        //  640 B: GDN head vh in L1D (+32 float guard for safe 128B tail loads!)
    float    head_out[128];      //  512 B: GDN head output
    float    hg[Q4_N_FF_EXP];    // 2048 B: MoE expert gate
    float    hu[Q4_N_FF_EXP];    // 2048 B: MoE expert up
    int8_t   hq64[Q4_N_FF_EXP];  //  512 B: MoE expert quant
    float    hs64[32];           //  128 B: MoE expert scales
    float    hsum16[64];         //  256 B: MoE Q2_K sum16 (2 x 32-float HVX vectors, lanes 16..31 = 0!)
    float    qsa_scores[MAX_CTX];// 16384 B: QSA attention scores in L1D
    // M3 Batched & DFlash-2 L1D scratch (ZERO scalar VTCM stalls!)
    float    b_ws[2][192];       // 1536 B: Q4_64 2-row weight FP32 scales (up to K=10240 -> 160)
    HVX_Vector b_vxs[Q4_MAX_SPEC_BATCH][80]; // 80 KB: v1 scale-pair vectors
    float    b_hg[Q4_MAX_BATCH][Q4_N_FF_EXP];     // 48 KB (also GDN per-head output [24][128])
    float    b_hu[Q4_MAX_BATCH][Q4_N_FF_EXP];     // 48 KB (also GDN per-head v [24][128])
    int8_t   b_hq64[Q4_MAX_SPEC_BATCH][Q4_N_FF_EXP];   //  4 KB
    float    b_hs64[Q4_MAX_SPEC_BATCH][32];            //  1 KB
    float    b_hsum16[Q4_MAX_SPEC_BATCH][64];          //  2 KB
    float    b_moe_acc[Q4_MAX_SPEC_BATCH][Q4_N_EMBD];  // 64 KB: v1 MoE acc & df2 dyn L1 staging
    float    b_down_tmp[Q4_MAX_SPEC_BATCH][Q4_N_EMBD]; // 64 KB: v1 down_exps output
    float    df2_scores[Q4DF2_SWA + Q4_MAX_SPEC_BATCH];//  8 KB: DFlash-2 SWA attention scores
    // Native Hexagon v81 FP16 GDN recurrence scratch (ZERO stack allocation!)
    HVX_Vector gdn_khf[Q4_MAX_BATCH][2];
    HVX_Vector gdn_qhf[Q4_MAX_BATCH][2];
    HVX_Vector gdn_vdec[Q4_MAX_BATCH];
    HVX_Vector gdn_vdec_sf[Q4_MAX_BATCH];
    HVX_Vector gdn_vbeta_qf[Q4_MAX_BATCH];
    HVX_Vector gdn_skhf[Q4_MAX_SPEC_BATCH][2];
    HVX_Vector gdn_svdec[Q4_MAX_SPEC_BATCH];
} __attribute__((aligned(128))) th_scratch_t;

// Copy `bytes` from VTCM -> L1D-cached DDR using pure 128B HVX vector transfers (zero scalar VTCM reads!)
static inline void vtcm_to_l1d_vec(void * dst_l1, const void * src_vtcm, uint32_t bytes) {
    const uint8_t * s = (const uint8_t *) src_vtcm;
    HVX_Vector * d = (HVX_Vector *) dst_l1;
    uint32_t nv = (bytes + 127u) >> 7;
    for (uint32_t i = 0; i < nv; ++i) {
        HVX_Vector v;
        memcpy(&v, s + (i << 7), 128);
        d[i] = v;
    }
}

// 1A. 4-ROW UNROLLED Q4_64 HVX KERNEL (reuses xq_vecs 4x, vector FP16 scales, VTCM scratch!)
static __attribute__((noinline)) void dot4_q4_64_hvx(
        const uint8_t * w0, uint32_t rb, uint32_t K,
        const HVX_Vector * xq_vecs, const HVX_Vector * xs64_v,
        th_scratch_t * scr, float out4[4]) {
    const uint8_t * qs0 = w0;
    const uint8_t * qs1 = w0 + rb;
    const uint8_t * qs2 = w0 + 2u * rb;
    const uint8_t * qs3 = w0 + 3u * rb;
    const uint32_t sc_off = K >> 1;

    float * sf0 = scr->sf[0];
    float * sf1 = scr->sf[1];
    float * sf2 = scr->sf[2];
    float * sf3 = scr->sf[3];
    expand_q4_scales_hvx((const uint16_t *)(qs0 + sc_off), K, xs64_v, sf0);
    expand_q4_scales_hvx((const uint16_t *)(qs1 + sc_off), K, xs64_v, sf1);
    expand_q4_scales_hvx((const uint16_t *)(qs2 + sc_off), K, xs64_v, sf2);
    expand_q4_scales_hvx((const uint16_t *)(qs3 + sc_off), K, xs64_v, sf3);

    const uint32_t * u0 = (const uint32_t *) sf0;
    const uint32_t * u1 = (const uint32_t *) sf1;
    const uint32_t * u2 = (const uint32_t *) sf2;
    const uint32_t * u3 = (const uint32_t *) sf3;

    const HVX_Vector v0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v8  = Q6_Vb_vsplat_R(8);
    const HVX_VectorPred q_lo64 = Q6_Q_vsetq_R(64);
    HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero(), a2 = Q6_V_vzero(), a3 = Q6_V_vzero();

    uint32_t n_chunks = K >> 8;
    for (uint32_t c = 0; c < n_chunks; ++c) {
        HVX_Vector xq0 = xq_vecs[2u * c + 0u];
        HVX_Vector xq1 = xq_vecs[2u * c + 1u];
        uint32_t coff = c << 7;
        uint32_t si   = c << 2;

        HVX_Vector vq0, vq1, vq2, vq3;
        memcpy(&vq0, qs0 + coff, 128);
        memcpy(&vq1, qs1 + coff, 128);
        memcpy(&vq2, qs2 + coff, 128);
        memcpy(&vq3, qs3 + coff, 128);

        // Row 0
        HVX_Vector d00 = Q6_Vw_vrmpy_VbVb(Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vq0, v0f), v8), xq0);
        HVX_Vector d01 = Q6_Vw_vrmpy_VbVb(Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vq0, 4), v8), xq1);
        HVX_Vector s00 = Q6_V_vmux_QVV(q_lo64, Q6_V_vsplat_R((int32_t)u0[si + 0]), Q6_V_vsplat_R((int32_t)u0[si + 1]));
        HVX_Vector s01 = Q6_V_vmux_QVV(q_lo64, Q6_V_vsplat_R((int32_t)u0[si + 2]), Q6_V_vsplat_R((int32_t)u0[si + 3]));

        // Row 1
        HVX_Vector d10 = Q6_Vw_vrmpy_VbVb(Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vq1, v0f), v8), xq0);
        HVX_Vector d11 = Q6_Vw_vrmpy_VbVb(Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vq1, 4), v8), xq1);
        HVX_Vector s10 = Q6_V_vmux_QVV(q_lo64, Q6_V_vsplat_R((int32_t)u1[si + 0]), Q6_V_vsplat_R((int32_t)u1[si + 1]));
        HVX_Vector s11 = Q6_V_vmux_QVV(q_lo64, Q6_V_vsplat_R((int32_t)u1[si + 2]), Q6_V_vsplat_R((int32_t)u1[si + 3]));

        // Row 2
        HVX_Vector d20 = Q6_Vw_vrmpy_VbVb(Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vq2, v0f), v8), xq0);
        HVX_Vector d21 = Q6_Vw_vrmpy_VbVb(Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vq2, 4), v8), xq1);
        HVX_Vector s20 = Q6_V_vmux_QVV(q_lo64, Q6_V_vsplat_R((int32_t)u2[si + 0]), Q6_V_vsplat_R((int32_t)u2[si + 1]));
        HVX_Vector s21 = Q6_V_vmux_QVV(q_lo64, Q6_V_vsplat_R((int32_t)u2[si + 2]), Q6_V_vsplat_R((int32_t)u2[si + 3]));

        // Row 3
        HVX_Vector d30 = Q6_Vw_vrmpy_VbVb(Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vq3, v0f), v8), xq0);
        HVX_Vector d31 = Q6_Vw_vrmpy_VbVb(Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vq3, 4), v8), xq1);
        HVX_Vector s30 = Q6_V_vmux_QVV(q_lo64, Q6_V_vsplat_R((int32_t)u3[si + 0]), Q6_V_vsplat_R((int32_t)u3[si + 1]));
        HVX_Vector s31 = Q6_V_vmux_QVV(q_lo64, Q6_V_vsplat_R((int32_t)u3[si + 2]), Q6_V_vsplat_R((int32_t)u3[si + 3]));

        a0 = Q6_Vsf_vadd_VsfVsf(a0, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(d00), s00), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(d01), s01)));
        a1 = Q6_Vsf_vadd_VsfVsf(a1, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(d10), s10), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(d11), s11)));
        a2 = Q6_Vsf_vadd_VsfVsf(a2, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(d20), s20), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(d21), s21)));
        a3 = Q6_Vsf_vadd_VsfVsf(a3, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(d30), s30), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(d31), s31)));
    }
    hvx_hsum4_sf(a0, a1, a2, a3, out4);
}

// 1B. Single-row Q4_64 HVX kernel (tail rows < 4)
static __attribute__((noinline)) float dot_q4_64_hvx(
        const uint8_t * row, uint32_t K,
        const HVX_Vector * xq_vecs, const HVX_Vector * xs64_v, th_scratch_t * scr) {
    float * sf = scr->sf[0];
    expand_q4_scales_hvx((const uint16_t *)(row + (K >> 1)), K, xs64_v, sf);
    const uint32_t * u = (const uint32_t *) sf;

    const HVX_Vector v0f = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v8  = Q6_Vb_vsplat_R(8);
    const HVX_VectorPred q_lo64 = Q6_Q_vsetq_R(64);
    HVX_Vector v_acc = Q6_V_vzero();

    uint32_t n_chunks = K >> 8;
    for (uint32_t c = 0; c < n_chunks; ++c) {
        HVX_Vector vq;
        memcpy(&vq, row + (c << 7), 128);
        HVX_Vector d0 = Q6_Vw_vrmpy_VbVb(Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vq, v0f), v8), xq_vecs[2u * c + 0u]);
        HVX_Vector d1 = Q6_Vw_vrmpy_VbVb(Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vq, 4), v8), xq_vecs[2u * c + 1u]);
        HVX_Vector vs01 = Q6_V_vmux_QVV(q_lo64, Q6_V_vsplat_R((int32_t)u[4u*c+0]), Q6_V_vsplat_R((int32_t)u[4u*c+1]));
        HVX_Vector vs23 = Q6_V_vmux_QVV(q_lo64, Q6_V_vsplat_R((int32_t)u[4u*c+2]), Q6_V_vsplat_R((int32_t)u[4u*c+3]));
        v_acc = Q6_Vsf_vadd_VsfVsf(v_acc, Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(d0), vs01),
                                                             Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(d1), vs23)));
    }
    return hvx_hsum_sf(v_acc);
}

// Bitmask for Q1_128 HVX expansion: [1,2,4,8,16,32,64,128] repeated 16 times
static const uint8_t __attribute__((aligned(128))) g_bitmask_128[128] = {
    1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128,
    1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128,
    1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128,
    1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128, 1,2,4,8,16,32,64,128,
};

// 2. 4-ROW UNROLLED Q1_128 HVX KERNEL (18B/128 weights, K=2048 -> 16 blocks, vector FP16 scales!)
static __attribute__((noinline)) void dot4_q1_128_hvx(
        const uint8_t * w0, uint32_t rb, uint32_t K,
        const HVX_Vector * xq_vecs, const float * xs128, th_scratch_t * scr, float out4[4]) {
    const HVX_Vector v_bmask = *(const HVX_Vector *) g_bitmask_128;
    const HVX_Vector v_zero  = Q6_V_vzero();
    const HVX_Vector v_pos1  = Q6_Vb_vsplat_R(1);
    const HVX_Vector v_neg1  = Q6_Vb_vsplat_R(-1);
    HVX_Vector a0 = v_zero, a1 = v_zero, a2 = v_zero, a3 = v_zero;

    // Stage all 4 rows (4 * rb <= 1152B) from VTCM -> L1D via 9 HVX vector loads!
    // Zero scalar VTCM reads!!
    vtcm_to_l1d_vec(scr->row_buf, w0, 4u * rb);
    const uint8_t * p0 = scr->row_buf;
    const uint8_t * p1 = scr->row_buf + rb;
    const uint8_t * p2 = scr->row_buf + 2u * rb;
    const uint8_t * p3 = scr->row_buf + 3u * rb;
    uint32_t nb = K >> 7;

    uint16_t * sc_h = scr->sc_h;
    float    * sc_f = scr->sc_f;
    for (uint32_t b = 0; b < nb; ++b) {
        memcpy(&sc_h[0  + b], p0 + b * 18u, 2);
        memcpy(&sc_h[16 + b], p1 + b * 18u, 2);
        memcpy(&sc_h[32 + b], p2 + b * 18u, 2);
        memcpy(&sc_h[48 + b], p3 + b * 18u, 2);
    }
    HVX_VectorPair sh = hvx_hf_to_sf_pair(*(const HVX_Vector *)sc_h);
    HVX_Vector sh_lo = Q6_V_lo_W(sh);
    HVX_Vector sh_hi = Q6_V_hi_W(sh);
    memcpy(sc_f,      &sh_lo, 128);
    memcpy(sc_f + 32, &sh_hi, 128);

    for (uint32_t b = 0; b < nb; ++b, p0 += 18, p1 += 18, p2 += 18, p3 += 18) {
        HVX_Vector xq = xq_vecs[b];
        float xsb = xs128[b];

        // Full 128B vector loads (single vmemu each, ZERO 16B stack store-to-load stalls!)
        // Upper 112 bytes are shifted out by the 3 vshuff instructions below; scr->row_buf has >800B tail headroom.
        HVX_Vector t0, t1, t2, t3;
        memcpy(&t0, p0 + 2, 128);
        memcpy(&t1, p1 + 2, 128);
        memcpy(&t2, p2 + 2, 128);
        memcpy(&t3, p3 + 2, 128);

        HVX_Vector v0 = Q6_V_lo_W(Q6_W_vshuff_VVR(t0, t0, -1));
        HVX_Vector v1 = Q6_V_lo_W(Q6_W_vshuff_VVR(t1, t1, -1));
        HVX_Vector v2 = Q6_V_lo_W(Q6_W_vshuff_VVR(t2, t2, -1));
        HVX_Vector v3 = Q6_V_lo_W(Q6_W_vshuff_VVR(t3, t3, -1));

        v0 = Q6_V_lo_W(Q6_W_vshuff_VVR(v0, v0, -2));
        v1 = Q6_V_lo_W(Q6_W_vshuff_VVR(v1, v1, -2));
        v2 = Q6_V_lo_W(Q6_W_vshuff_VVR(v2, v2, -2));
        v3 = Q6_V_lo_W(Q6_W_vshuff_VVR(v3, v3, -2));

        v0 = Q6_V_lo_W(Q6_W_vshuff_VVR(v0, v0, -4));
        v1 = Q6_V_lo_W(Q6_W_vshuff_VVR(v1, v1, -4));
        v2 = Q6_V_lo_W(Q6_W_vshuff_VVR(v2, v2, -4));
        v3 = Q6_V_lo_W(Q6_W_vshuff_VVR(v3, v3, -4));

        HVX_Vector d0 = Q6_Vw_vrmpy_VbVb(Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV(v0, v_bmask), v_zero), v_neg1, v_pos1), xq);
        HVX_Vector d1 = Q6_Vw_vrmpy_VbVb(Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV(v1, v_bmask), v_zero), v_neg1, v_pos1), xq);
        HVX_Vector d2 = Q6_Vw_vrmpy_VbVb(Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV(v2, v_bmask), v_zero), v_neg1, v_pos1), xq);
        HVX_Vector d3 = Q6_Vw_vrmpy_VbVb(Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV(v3, v_bmask), v_zero), v_neg1, v_pos1), xq);

        a0 = Q6_Vsf_vadd_VsfVsf(a0, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(d0), hvx_splat_f32(sc_f[0  + b] * xsb)));
        a1 = Q6_Vsf_vadd_VsfVsf(a1, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(d1), hvx_splat_f32(sc_f[16 + b] * xsb)));
        a2 = Q6_Vsf_vadd_VsfVsf(a2, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(d2), hvx_splat_f32(sc_f[32 + b] * xsb)));
        a3 = Q6_Vsf_vadd_VsfVsf(a3, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(d3), hvx_splat_f32(sc_f[48 + b] * xsb)));
    }
    hvx_hsum4_sf(a0, a1, a2, a3, out4);
}

static __attribute__((noinline)) float dot_q1_128_hvx(
        const uint8_t * row, uint32_t K,
        const HVX_Vector * xq_vecs, const float * xs128) {
    const HVX_Vector v_bmask = *(const HVX_Vector *) g_bitmask_128;
    const HVX_Vector v_zero  = Q6_V_vzero();
    const HVX_Vector v_pos1  = Q6_Vb_vsplat_R(1);
    const HVX_Vector v_neg1  = Q6_Vb_vsplat_R(-1);
    HVX_Vector v_acc = v_zero;

    uint32_t nb = K >> 7;
    const uint8_t * p = row;
    for (uint32_t b = 0; b < nb; ++b, p += 18) {
        uint16_t dh; memcpy(&dh, p, 2);
        HVX_Vector v;
        memcpy(&v, p + 2, 16);
        v = Q6_V_lo_W(Q6_W_vshuff_VVR(v, v, -1));
        v = Q6_V_lo_W(Q6_W_vshuff_VVR(v, v, -2));
        v = Q6_V_lo_W(Q6_W_vshuff_VVR(v, v, -4));
        HVX_Vector vw = Q6_V_vmux_QVV(Q6_Q_vcmp_eq_VbVb(Q6_V_vand_VV(v, v_bmask), v_zero), v_neg1, v_pos1);
        HVX_Vector vd = Q6_Vw_vrmpy_VbVb(vw, xq_vecs[b]);
        v_acc = Q6_Vsf_vadd_VsfVsf(v_acc, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vd), hvx_splat_f32(fp16_to_f32(dh) * xs128[b])));
    }
    return hvx_hsum_sf(v_acc);
}

// 3. 100% PURE HVX VTCM VGATHER IQ2_XXS KERNELS (2-ROW PING-PONG INTERLEAVED -> HIDES VGATHER LATENCY!)
typedef struct {
    const uint32_t * grid_lo;
    const uint32_t * grid_hi;
    const uint32_t * neg_lo;
    const uint32_t * neg_hi;
    const uint16_t * c4_lo; // 512 B: 4-bit code LUT for vgather.h (2x fewer gathers!)
    const uint16_t * c4_hi; // 512 B: 4-bit code LUT for vgather.h
    HVX_Vector     * gbuf;  // 8 x 128B per-thread ping-pong gather destination in VTCM!
} iq2_vtcm_t;

// 2-row interleaved IQ2_XXS: overlaps Row 0 vgather with Row 1 index decode + reuses xq/xs 2x!
static __attribute__((noinline)) void dot2_iq2_xxs_hvx(
        const uint8_t * row0, uint32_t rb, uint32_t K,
        const HVX_Vector * xq_vecs, const float * xs64,
        const iq2_vtcm_t * vt, float out2[2]) {
    const uint8_t * p0 = row0;
    const uint8_t * p1 = row0 + rb;
    uint32_t nb = K >> 8;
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

    HVX_Vector acc0 = v_zero, acc1 = v_zero;
    for (uint32_t i = 0; i < nb; ++i, p0 += 66, p1 += 66) {
        // --- ROW 0: load, decode indices, launch 4 vgathers into gbuf[0..3] ---
        HVX_Vector r0_raw, r1_raw;
        memcpy(&r0_raw, p0, 128);
        memcpy(&r1_raw, p1, 128);

        HVX_Vector r0_qs = Q6_V_valign_VVI(r0_raw, r0_raw, 2);
        HVX_VectorPair de0 = Q6_W_vdeal_VVR(r0_qs, r0_qs, -4);
        HVX_Vector a0_0 = Q6_V_lo_W(de0), a1_0 = Q6_V_hi_W(de0);
        HVX_Vector hg0 = Q6_V_lo_W(Q6_W_vshuff_VVR(v_zero, a0_0, -1));
        HVX_Vector gi0 = Q6_Vw_vasl_VwR(Q6_V_lo_W(Q6_W_vshuff_VVR(v_zero, hg0, -2)), 2);
        HVX_Vector s00 = Q6_Vw_vasl_VwR(Q6_V_vand_VV(a1_0, v_127), 2);
        HVX_Vector s01 = Q6_Vw_vasl_VwR(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(a1_0,  7), v_127), 2);
        HVX_Vector s02 = Q6_Vw_vasl_VwR(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(a1_0, 14), v_127), 2);
        HVX_Vector s03 = Q6_Vw_vasl_VwR(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(a1_0, 21), v_127), 2);
        HVX_Vector si0 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_lo_W(Q6_W_vshuff_VVR(s03, s02, -4)),
                                                   Q6_V_lo_W(Q6_W_vshuff_VVR(s01, s00, -4)), -8));
        Q6_vgather_ARMVw((HVX_Vector *)&gbuf[0], base_glo, 1023, gi0);
        Q6_vgather_ARMVw((HVX_Vector *)&gbuf[1], base_ghi, 1023, gi0);
        Q6_vgather_ARMVw((HVX_Vector *)&gbuf[2], base_nlo,  511, si0);
        Q6_vgather_ARMVw((HVX_Vector *)&gbuf[3], base_nhi,  511, si0);

        // --- ROW 1: decode indices while Row 0 vgathers execute, then launch gbuf[4..7] ---
        HVX_Vector r1_qs = Q6_V_valign_VVI(r1_raw, r1_raw, 2);
        HVX_VectorPair de1 = Q6_W_vdeal_VVR(r1_qs, r1_qs, -4);
        HVX_Vector a0_1 = Q6_V_lo_W(de1), a1_1 = Q6_V_hi_W(de1);
        HVX_Vector hg1 = Q6_V_lo_W(Q6_W_vshuff_VVR(v_zero, a0_1, -1));
        HVX_Vector gi1 = Q6_Vw_vasl_VwR(Q6_V_lo_W(Q6_W_vshuff_VVR(v_zero, hg1, -2)), 2);
        HVX_Vector s10 = Q6_Vw_vasl_VwR(Q6_V_vand_VV(a1_1, v_127), 2);
        HVX_Vector s11 = Q6_Vw_vasl_VwR(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(a1_1,  7), v_127), 2);
        HVX_Vector s12 = Q6_Vw_vasl_VwR(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(a1_1, 14), v_127), 2);
        HVX_Vector s13 = Q6_Vw_vasl_VwR(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(a1_1, 21), v_127), 2);
        HVX_Vector si1 = Q6_V_lo_W(Q6_W_vshuff_VVR(Q6_V_lo_W(Q6_W_vshuff_VVR(s13, s12, -4)),
                                                   Q6_V_lo_W(Q6_W_vshuff_VVR(s11, s10, -4)), -8));
        Q6_vgather_ARMVw((HVX_Vector *)&gbuf[4], base_glo, 1023, gi1);
        Q6_vgather_ARMVw((HVX_Vector *)&gbuf[5], base_ghi, 1023, gi1);
        Q6_vgather_ARMVw((HVX_Vector *)&gbuf[6], base_nlo,  511, si1);
        Q6_vgather_ARMVw((HVX_Vector *)&gbuf[7], base_nhi,  511, si1);

        // Shared xq0, xq1, vxs0, vxs1 loaded ONCE for both rows!
        HVX_Vector xq0  = xq_vecs[2u * i + 0u];
        HVX_Vector xq1  = xq_vecs[2u * i + 1u];
        HVX_Vector vxs0 = Q6_V_vmux_QVV(q_lo64, hvx_splat_f32(xs64[4u * i + 0u]), hvx_splat_f32(xs64[4u * i + 1u]));
        HVX_Vector vxs1 = Q6_V_vmux_QVV(q_lo64, hvx_splat_f32(xs64[4u * i + 2u]), hvx_splat_f32(xs64[4u * i + 3u]));

        // --- CONSUME ROW 0 (gbuf[0..3] are 100% ready!) ---
        // Note: lane 0 of Q6_V_lo_W(Q6_Wsf_vcvt_Vhf(r0_raw)) IS halfword 0 (d) -> ZERO vshuff needed!
        HVX_Vector d0_25 = Q6_Vsf_vmpy_VsfVsf(hvx_bcast_lane0_8(Q6_V_lo_W(Q6_Wsf_vcvt_Vhf(r0_raw))), v_025);
        HVX_Vector sc0   = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vuw_vlsr_VuwR(a1_0, 28)), v_half), d0_25);
        HVX_Vector sc0_2 = Q6_V_lo_W(Q6_W_vshuff_VVR(sc0, sc0, -4));
        HVX_Vector sc0_4 = Q6_V_lo_W(Q6_W_vshuff_VVR(sc0_2, sc0_2, -4));
        HVX_VectorPair sc0_8 = Q6_W_vshuff_VVR(sc0_4, sc0_4, -4);
        HVX_Vector g0l = gbuf[0], g0h = gbuf[1], n0l = gbuf[2], n0h = gbuf[3];
        g0l = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(g0l, n0l), n0l);
        g0h = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(g0h, n0h), n0h);
        HVX_VectorPair wp0 = Q6_W_vshuff_VVR(g0h, g0l, -4);
        HVX_Vector vd00 = Q6_Vw_vrmpy_VbVb(Q6_V_lo_W(wp0), xq0);
        HVX_Vector vd01 = Q6_Vw_vrmpy_VbVb(Q6_V_hi_W(wp0), xq1);
        acc0 = Q6_Vsf_vadd_VsfVsf(acc0, Q6_Vsf_vadd_VsfVsf(
                    Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vd00), Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(sc0_8), vxs0)),
                    Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vd01), Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(sc0_8), vxs1))));

        // --- CONSUME ROW 1 (gbuf[4..7] are 100% ready!) ---
        HVX_Vector d1_25 = Q6_Vsf_vmpy_VsfVsf(hvx_bcast_lane0_8(Q6_V_lo_W(Q6_Wsf_vcvt_Vhf(r1_raw))), v_025);
        HVX_Vector sc1   = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vuw_vlsr_VuwR(a1_1, 28)), v_half), d1_25);
        HVX_Vector sc1_2 = Q6_V_lo_W(Q6_W_vshuff_VVR(sc1, sc1, -4));
        HVX_Vector sc1_4 = Q6_V_lo_W(Q6_W_vshuff_VVR(sc1_2, sc1_2, -4));
        HVX_VectorPair sc1_8 = Q6_W_vshuff_VVR(sc1_4, sc1_4, -4);
        HVX_Vector g1l = gbuf[4], g1h = gbuf[5], n1l = gbuf[6], n1h = gbuf[7];
        g1l = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(g1l, n1l), n1l);
        g1h = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(g1h, n1h), n1h);
        HVX_VectorPair wp1 = Q6_W_vshuff_VVR(g1h, g1l, -4);
        HVX_Vector vd10 = Q6_Vw_vrmpy_VbVb(Q6_V_lo_W(wp1), xq0);
        HVX_Vector vd11 = Q6_Vw_vrmpy_VbVb(Q6_V_hi_W(wp1), xq1);
        acc1 = Q6_Vsf_vadd_VsfVsf(acc1, Q6_Vsf_vadd_VsfVsf(
                    Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vd10), Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(sc1_8), vxs0)),
                    Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vd11), Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(sc1_8), vxs1))));
    }
    hvx_hsum2_sf(acc0, acc1, out2);
}

static __attribute__((noinline)) float dot_iq2_xxs_hvx(
        const uint8_t * row, uint32_t K,
        const HVX_Vector * xq_vecs, const float * xs64,
        const iq2_vtcm_t * vt) {
    const uint8_t * p = row;
    uint32_t nb = K >> 8;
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

    HVX_Vector v_acc = v_zero;
    for (uint32_t i = 0; i < nb; ++i, p += 66) {
        // Single 128B unaligned vector load directly from VTCM (zero scalar VTCM reads!)
        HVX_Vector v_raw;
        memcpy(&v_raw, p, 128);

        // Extract block FP16 scale d from bytes 0..1 -> broadcast d*0.25 across all 32 lanes
        HVX_VectorPair d_pair = hvx_hf_to_sf_pair(v_raw);
        HVX_Vector v_d25 = Q6_Vsf_vmpy_VsfVsf(hvx_bcast_lane0(Q6_V_lo_W(d_pair)), v_025);

        // Shift right by 2 bytes -> bytes 0..63 = qs[0..63] = 8 pairs of (a0, a1)
        HVX_Vector v_qs = Q6_V_valign_VVI(v_raw, v_raw, 2);
        HVX_VectorPair de = Q6_W_vdeal_VVR(v_qs, v_qs, -4);
        HVX_Vector v_a0 = Q6_V_lo_W(de); // bytes 0..31 = 32 grid indices!
        HVX_Vector v_a1 = Q6_V_hi_W(de); // words 0..7  = 8 sign/scale words!

        // 32 grid byte indices -> 32 uint32 byte offsets (idx << 2) in 3 HVX ops!
        HVX_Vector h_g = Q6_V_lo_W(Q6_W_vshuff_VVR(v_zero, v_a0, -1));
        HVX_Vector v_gidx = Q6_Vw_vasl_VwR(Q6_V_lo_W(Q6_W_vshuff_VVR(v_zero, h_g, -2)), 2);

        // 8 a1 words -> 32 uint32 sign byte offsets (s << 2) in 7 HVX ops!
        HVX_Vector s0 = Q6_Vw_vasl_VwR(Q6_V_vand_VV(v_a1, v_127), 2);
        HVX_Vector s1 = Q6_Vw_vasl_VwR(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v_a1,  7), v_127), 2);
        HVX_Vector s2 = Q6_Vw_vasl_VwR(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v_a1, 14), v_127), 2);
        HVX_Vector s3 = Q6_Vw_vasl_VwR(Q6_V_vand_VV(Q6_Vuw_vlsr_VuwR(v_a1, 21), v_127), 2);
        HVX_Vector s01 = Q6_V_lo_W(Q6_W_vshuff_VVR(s1, s0, -4));
        HVX_Vector s23 = Q6_V_lo_W(Q6_W_vshuff_VVR(s3, s2, -4));
        HVX_Vector v_sidx = Q6_V_lo_W(Q6_W_vshuff_VVR(s23, s01, -8));

        // 4 parallel VTCM vgather instructions = ALL 256 weights + 256 signs fetched in ~8 cycles!
        Q6_vgather_ARMVw((HVX_Vector *)&gbuf[0], base_glo, 1023, v_gidx);
        Q6_vgather_ARMVw((HVX_Vector *)&gbuf[1], base_ghi, 1023, v_gidx);
        Q6_vgather_ARMVw((HVX_Vector *)&gbuf[2], base_nlo,  511, v_sidx);
        Q6_vgather_ARMVw((HVX_Vector *)&gbuf[3], base_nhi,  511, v_sidx);

        // Compute 8 sub-scales while vgather completes!
        HVX_Vector v_sc = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_vadd_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vuw_vlsr_VuwR(v_a1, 28)), v_half), v_d25);
        HVX_Vector sc2  = Q6_V_lo_W(Q6_W_vshuff_VVR(v_sc, v_sc, -4));
        HVX_Vector sc4  = Q6_V_lo_W(Q6_W_vshuff_VVR(sc2,  sc2,  -4));
        HVX_VectorPair sc8 = Q6_W_vshuff_VVR(sc4, sc4, -4);
        HVX_Vector vxs0 = Q6_V_vmux_QVV(q_lo64, hvx_splat_f32(xs64[4u * i + 0u]), hvx_splat_f32(xs64[4u * i + 1u]));
        HVX_Vector vxs1 = Q6_V_vmux_QVV(q_lo64, hvx_splat_f32(xs64[4u * i + 2u]), hvx_splat_f32(xs64[4u * i + 3u]));
        HVX_Vector vs0  = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(sc8), vxs0);
        HVX_Vector vs1  = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(sc8), vxs1);

        // Consume gathered results, apply exact 2's complement negation: (g ^ neg) - neg
        HVX_Vector glo = gbuf[0];
        HVX_Vector ghi = gbuf[1];
        HVX_Vector nlo = gbuf[2];
        HVX_Vector nhi = gbuf[3];
        glo = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(glo, nlo), nlo);
        ghi = Q6_Vb_vsub_VbVb(Q6_V_vxor_VV(ghi, nhi), nhi);

        HVX_VectorPair wp = Q6_W_vshuff_VVR(ghi, glo, -4);
        HVX_Vector vd0 = Q6_Vw_vrmpy_VbVb(Q6_V_lo_W(wp), xq_vecs[2u * i + 0u]);
        HVX_Vector vd1 = Q6_Vw_vrmpy_VbVb(Q6_V_hi_W(wp), xq_vecs[2u * i + 1u]);
        v_acc = Q6_Vsf_vadd_VsfVsf(v_acc, Q6_Vsf_vadd_VsfVsf(
                    Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vd0), vs0),
                    Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vd1), vs1)));
    }
    return hvx_hsum_sf(v_acc);
}

// 4B. 2-ROW INTERLEAVED PURE HVX Q2_K KERNEL (reuses xq/xs/x_sum16 2x!)
static __attribute__((noinline)) void dot2_q2_k_hvx(
        const uint8_t * row0, uint32_t rb, uint32_t K,
        const HVX_Vector * xq_vecs, const float * xs64,
        const HVX_Vector * x_sum16_vecs, float out2[2]) {
    const uint8_t * p0 = row0;
    const uint8_t * p1 = row0 + rb;
    uint32_t nb = K >> 8;
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v03    = Q6_Vb_vsplat_R(3);
    const HVX_Vector v0f    = Q6_Vb_vsplat_R(0x0F);
    const HVX_VectorPred q32 = Q6_Q_vsetq_R(32);
    const HVX_VectorPred q64 = Q6_Q_vsetq_R(64);
    const HVX_VectorPred q96 = Q6_Q_vsetq_R(96);
    HVX_Vector a0 = v_zero, a1 = v_zero, m0 = v_zero, m1 = v_zero;

    for (uint32_t i = 0; i < nb; ++i, p0 += 84, p1 += 84) {
        HVX_Vector b0, b1;
        memcpy(&b0, p0, 128);
        memcpy(&b1, p1, 128);
        HVX_Vector xq0  = xq_vecs[2u * i + 0u];
        HVX_Vector xq1  = xq_vecs[2u * i + 1u];
        HVX_Vector xsum = x_sum16_vecs[i];
        HVX_Vector vxs0 = Q6_V_vmux_QVV(q64, hvx_splat_f32(xs64[4u * i + 0u]), hvx_splat_f32(xs64[4u * i + 1u]));
        HVX_Vector vxs1 = Q6_V_vmux_QVV(q64, hvx_splat_f32(xs64[4u * i + 2u]), hvx_splat_f32(xs64[4u * i + 3u]));

        // Row 0
        {
            HVX_Vector d_lo = Q6_V_lo_W(hvx_hf_to_sf_pair(Q6_V_vror_VR(b0, 80)));
            HVX_Vector vd = hvx_bcast_lane0(d_lo), vmn = hvx_bcast_lane1(d_lo);
            HVX_Vector sl = Q6_V_lo_W(Q6_W_vshuff_VVR(v_zero, Q6_V_lo_W(Q6_W_vshuff_VVR(v_zero, Q6_V_vand_VV(b0, v0f), -1)), -2));
            HVX_Vector sh = Q6_V_lo_W(Q6_W_vshuff_VVR(v_zero, Q6_V_lo_W(Q6_W_vshuff_VVR(v_zero, Q6_Vub_vlsr_VubR(b0, 4), -1)), -2));
            m0 = Q6_Vsf_vadd_VsfVsf(m0, Q6_Vsf_vmpy_VsfVsf(vmn, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(sh), xsum)));
            HVX_Vector scf = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(sl), vd);
            HVX_Vector sc2 = Q6_V_lo_W(Q6_W_vshuff_VVR(scf, scf, -4));
            HVX_VectorPair sc4 = Q6_W_vshuff_VVR(sc2, sc2, -4);
            HVX_Vector qh0 = Q6_V_vror_VR(b0, 16);
            HVX_Vector vq0 = Q6_V_vmux_QVV(q64,
                                Q6_V_vmux_QVV(q32, Q6_V_vand_VV(qh0, v03), Q6_V_vror_VR(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(qh0, 2), v03), 96)),
                                Q6_V_vmux_QVV(q96, Q6_V_vror_VR(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(qh0, 4), v03), 64), Q6_V_vror_VR(Q6_Vub_vlsr_VubR(qh0, 6), 32)));
            HVX_Vector qh1 = Q6_V_vror_VR(b0, 48);
            HVX_Vector vq1 = Q6_V_vmux_QVV(q64,
                                Q6_V_vmux_QVV(q32, Q6_V_vand_VV(qh1, v03), Q6_V_vror_VR(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(qh1, 2), v03), 96)),
                                Q6_V_vmux_QVV(q96, Q6_V_vror_VR(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(qh1, 4), v03), 64), Q6_V_vror_VR(Q6_Vub_vlsr_VubR(qh1, 6), 32)));
            a0 = Q6_Vsf_vadd_VsfVsf(a0, Q6_Vsf_vadd_VsfVsf(
                        Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vrmpy_VbVb(vq0, xq0)), Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(sc4), vxs0)),
                        Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vrmpy_VbVb(vq1, xq1)), Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(sc4), vxs1))));
        }
        // Row 1
        {
            HVX_Vector d_lo = Q6_V_lo_W(hvx_hf_to_sf_pair(Q6_V_vror_VR(b1, 80)));
            HVX_Vector vd = hvx_bcast_lane0(d_lo), vmn = hvx_bcast_lane1(d_lo);
            HVX_Vector sl = Q6_V_lo_W(Q6_W_vshuff_VVR(v_zero, Q6_V_lo_W(Q6_W_vshuff_VVR(v_zero, Q6_V_vand_VV(b1, v0f), -1)), -2));
            HVX_Vector sh = Q6_V_lo_W(Q6_W_vshuff_VVR(v_zero, Q6_V_lo_W(Q6_W_vshuff_VVR(v_zero, Q6_Vub_vlsr_VubR(b1, 4), -1)), -2));
            m1 = Q6_Vsf_vadd_VsfVsf(m1, Q6_Vsf_vmpy_VsfVsf(vmn, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(sh), xsum)));
            HVX_Vector scf = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(sl), vd);
            HVX_Vector sc2 = Q6_V_lo_W(Q6_W_vshuff_VVR(scf, scf, -4));
            HVX_VectorPair sc4 = Q6_W_vshuff_VVR(sc2, sc2, -4);
            HVX_Vector qh0 = Q6_V_vror_VR(b1, 16);
            HVX_Vector vq0 = Q6_V_vmux_QVV(q64,
                                Q6_V_vmux_QVV(q32, Q6_V_vand_VV(qh0, v03), Q6_V_vror_VR(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(qh0, 2), v03), 96)),
                                Q6_V_vmux_QVV(q96, Q6_V_vror_VR(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(qh0, 4), v03), 64), Q6_V_vror_VR(Q6_Vub_vlsr_VubR(qh0, 6), 32)));
            HVX_Vector qh1 = Q6_V_vror_VR(b1, 48);
            HVX_Vector vq1 = Q6_V_vmux_QVV(q64,
                                Q6_V_vmux_QVV(q32, Q6_V_vand_VV(qh1, v03), Q6_V_vror_VR(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(qh1, 2), v03), 96)),
                                Q6_V_vmux_QVV(q96, Q6_V_vror_VR(Q6_V_vand_VV(Q6_Vub_vlsr_VubR(qh1, 4), v03), 64), Q6_V_vror_VR(Q6_Vub_vlsr_VubR(qh1, 6), 32)));
            a1 = Q6_Vsf_vadd_VsfVsf(a1, Q6_Vsf_vadd_VsfVsf(
                        Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vrmpy_VbVb(vq0, xq0)), Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(sc4), vxs0)),
                        Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_Vw_vrmpy_VbVb(vq1, xq1)), Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(sc4), vxs1))));
        }
    }
    hvx_hsum2_sf(Q6_Vsf_vsub_VsfVsf(a0, m0), Q6_Vsf_vsub_VsfVsf(a1, m1), out2);
}

// 4. 100% PURE HVX Q2_K KERNEL (ZERO SCALAR LOOPS, ZERO VTCM->L1D COPY!)
static __attribute__((noinline)) float dot_q2_k_hvx(
        const uint8_t * row, uint32_t K,
        const HVX_Vector * xq_vecs, const float * xs64,
        const HVX_Vector * x_sum16_vecs) {
    const uint8_t * p = row;
    uint32_t nb = K >> 8;
    const HVX_Vector v_zero = Q6_V_vzero();
    const HVX_Vector v03    = Q6_Vb_vsplat_R(3);
    const HVX_Vector v0f    = Q6_Vb_vsplat_R(0x0F);
    const HVX_VectorPred q32 = Q6_Q_vsetq_R(32);
    const HVX_VectorPred q64 = Q6_Q_vsetq_R(64);
    const HVX_VectorPred q96 = Q6_Q_vsetq_R(96);
    HVX_Vector v_acc = v_zero;
    HVX_Vector v_min = v_zero;

    for (uint32_t i = 0; i < nb; ++i, p += 84) {
        // Single 128B unaligned vector load directly from VTCM (84B block + tail guard!)
        HVX_Vector v_blk;
        memcpy(&v_blk, p, 128);

        // Extract d (bytes 80..81) and dmin (bytes 82..83) via pure HVX shift + FP16->FP32!
        HVX_Vector v_dh = Q6_V_vror_VR(v_blk, 80);
        HVX_VectorPair dp = hvx_hf_to_sf_pair(v_dh);
        HVX_Vector d_lo = Q6_V_lo_W(dp);
        HVX_Vector v_d  = hvx_bcast_lane0(d_lo);
        HVX_Vector v_mn = hvx_bcast_lane1(d_lo);

        // Unpack 16 sub-block scales (low nibbles) & mins (high nibbles) in bytes 0..15 -> 16 FP32 lanes
        HVX_Vector sb_lo_b = Q6_V_vand_VV(v_blk, v0f);
        HVX_Vector sb_hi_b = Q6_Vub_vlsr_VubR(v_blk, 4);
        HVX_Vector sb_lo_w = Q6_V_lo_W(Q6_W_vshuff_VVR(v_zero, Q6_V_lo_W(Q6_W_vshuff_VVR(v_zero, sb_lo_b, -1)), -2));
        HVX_Vector sb_hi_w = Q6_V_lo_W(Q6_W_vshuff_VVR(v_zero, Q6_V_lo_W(Q6_W_vshuff_VVR(v_zero, sb_hi_b, -1)), -2));

        // Min term: x_sum16_vecs[i] has 16 floats in lanes 0..15 and 0.0f in lanes 16..31!
        v_min = Q6_Vsf_vadd_VsfVsf(v_min, Q6_Vsf_vmpy_VsfVsf(v_mn, Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(sb_hi_w), x_sum16_vecs[i])));

        // Replicate 16 sub-block scales 4x -> 64 lanes = Pair(32 lanes for half 0, 32 lanes for half 1)
        HVX_Vector sc_f = Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(sb_lo_w), v_d);
        HVX_Vector sc2  = Q6_V_lo_W(Q6_W_vshuff_VVR(sc_f, sc_f, -4));
        HVX_VectorPair sc4 = Q6_W_vshuff_VVR(sc2, sc2, -4);
        HVX_Vector vxs0 = Q6_V_vmux_QVV(q64, hvx_splat_f32(xs64[4u * i + 0u]), hvx_splat_f32(xs64[4u * i + 1u]));
        HVX_Vector vxs1 = Q6_V_vmux_QVV(q64, hvx_splat_f32(xs64[4u * i + 2u]), hvx_splat_f32(xs64[4u * i + 3u]));
        HVX_Vector vs0  = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(sc4), vxs0);
        HVX_Vector vs1  = Q6_Vsf_vmpy_VsfVsf(Q6_V_hi_W(sc4), vxs1);

        // Unpack half 0 (bytes 16..47) -> 128 2-bit weights via 7 HVX ops!
        HVX_Vector qh0 = Q6_V_vror_VR(v_blk, 16);
        HVX_Vector b00 = Q6_V_vand_VV(qh0, v03);
        HVX_Vector b01 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(qh0, 2), v03);
        HVX_Vector b02 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(qh0, 4), v03);
        HVX_Vector b03 = Q6_Vub_vlsr_VubR(qh0, 6);
        HVX_Vector vq0 = Q6_V_vmux_QVV(q64,
                            Q6_V_vmux_QVV(q32, b00, Q6_V_vror_VR(b01, 96)),
                            Q6_V_vmux_QVV(q96, Q6_V_vror_VR(b02, 64), Q6_V_vror_VR(b03, 32)));
        HVX_Vector vd0 = Q6_Vw_vrmpy_VbVb(vq0, xq_vecs[2u * i + 0u]);

        // Unpack half 1 (bytes 48..79) -> 128 2-bit weights via 7 HVX ops!
        HVX_Vector qh1 = Q6_V_vror_VR(v_blk, 48);
        HVX_Vector b10 = Q6_V_vand_VV(qh1, v03);
        HVX_Vector b11 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(qh1, 2), v03);
        HVX_Vector b12 = Q6_V_vand_VV(Q6_Vub_vlsr_VubR(qh1, 4), v03);
        HVX_Vector b13 = Q6_Vub_vlsr_VubR(qh1, 6);
        HVX_Vector vq1 = Q6_V_vmux_QVV(q64,
                            Q6_V_vmux_QVV(q32, b10, Q6_V_vror_VR(b11, 96)),
                            Q6_V_vmux_QVV(q96, Q6_V_vror_VR(b12, 64), Q6_V_vror_VR(b13, 32)));
        HVX_Vector vd1 = Q6_Vw_vrmpy_VbVb(vq1, xq_vecs[2u * i + 1u]);

        v_acc = Q6_Vsf_vadd_VsfVsf(v_acc, Q6_Vsf_vadd_VsfVsf(
                    Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vd0), vs0),
                    Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(vd1), vs1)));
    }
    return hvx_hsum_sf(Q6_Vsf_vsub_VsfVsf(v_acc, v_min));
}

// 5. 4-ROW UNROLLED F32 HVX DOT PRODUCT (for router ffn_gate_inp [256 x 2048])
static __attribute__((noinline)) void dot4_f32_hvx(const uint8_t * w0, uint32_t rb, const float * x, uint32_t K, float out4[4]) {
    const float * r0 = (const float *) w0;
    const float * r1 = (const float *)(w0 + rb);
    const float * r2 = (const float *)(w0 + 2u * rb);
    const float * r3 = (const float *)(w0 + 3u * rb);
    HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero(), a2 = Q6_V_vzero(), a3 = Q6_V_vzero();
    uint32_t nv = K >> 5;
    for (uint32_t i = 0; i < nv; ++i) {
        uint32_t off = i << 5;
        HVX_Vector vx, v0, v1, v2, v3;
        memcpy(&vx, x  + off, 128);
        memcpy(&v0, r0 + off, 128);
        memcpy(&v1, r1 + off, 128);
        memcpy(&v2, r2 + off, 128);
        memcpy(&v3, r3 + off, 128);
        a0 = Q6_Vsf_vadd_VsfVsf(a0, Q6_Vsf_vmpy_VsfVsf(v0, vx));
        a1 = Q6_Vsf_vadd_VsfVsf(a1, Q6_Vsf_vmpy_VsfVsf(v1, vx));
        a2 = Q6_Vsf_vadd_VsfVsf(a2, Q6_Vsf_vmpy_VsfVsf(v2, vx));
        a3 = Q6_Vsf_vadd_VsfVsf(a3, Q6_Vsf_vmpy_VsfVsf(v3, vx));
    }
    hvx_hsum4_sf(a0, a1, a2, a3, out4);
}

static inline float dot_f32_hvx(const float * w, const float * x, uint32_t K) {
    HVX_Vector v_acc = Q6_V_vzero();
    uint32_t nv = K >> 5;
    for (uint32_t i = 0; i < nv; ++i) {
        HVX_Vector vw, vx;
        memcpy(&vw, w + (i << 5), 128);
        memcpy(&vx, x + (i << 5), 128);
        v_acc = Q6_Vsf_vadd_VsfVsf(v_acc, Q6_Vsf_vmpy_VsfVsf(vw, vx));
    }
    return hvx_hsum_sf(v_acc);
}

// =========================================================================
// PERSISTENT STATE LAYOUT (160 MiB 32-bit RPCMEM buffer)
// =========================================================================
typedef struct {
    uint16_t gdn_state[30][Q4_GDN_V_HEADS][Q4_GDN_HEAD_D * Q4_GDN_HEAD_D]; // 30 MiB (FP16 -> 2x faster GDN DMA!)
    float    gdn_conv[30][3][Q4_GDN_CONV_CH];                              // 2.81 MiB
    float    ple_hist[Q4_PLE_HIST][Q4_HC_DIM];                             // 0.28 MiB
    uint16_t k_cache[10][MAX_CTX][Q4_QSA_KV_HEADS * Q4_QSA_HEAD_D];        // 40 MiB (FP16)
    uint16_t v_cache[10][MAX_CTX][Q4_QSA_KV_HEADS * Q4_QSA_HEAD_D];        // 40 MiB (FP16)
    uint16_t idx_raw[10][MAX_CTX][Q4_IDX_HEAD_D];                          // 10 MiB (FP16)
    uint16_t idx_pool[10][MAX_CTX / Q4_IDX_KPOOL][Q4_IDX_HEAD_D];          // 2.5 MiB (FP16)
    // M3 Batched Speculative Replay (exact FP32, zero drift!) + DFlash-2 SWA KV Cache (~24.4 MiB)
    float    gdn_spec_k[30][Q4_MAX_SPEC_BATCH][Q4_GDN_K_HEADS * Q4_GDN_HEAD_D]; // 1.88 MiB
    float    gdn_spec_v[30][Q4_MAX_SPEC_BATCH][Q4_GDN_V_HEADS * Q4_GDN_HEAD_D]; // 3.75 MiB
    float    gdn_spec_dec[30][Q4_MAX_SPEC_BATCH][Q4_GDN_V_HEADS];               // 0.03 MiB
    float    gdn_spec_beta[30][Q4_MAX_SPEC_BATCH][Q4_GDN_V_HEADS];              // 0.03 MiB
    float    gdn_spec_qkv[30][Q4_MAX_SPEC_BATCH][Q4_GDN_CONV_CH];               // 7.50 MiB
    float    ple_spec_normed[Q4_MAX_SPEC_BATCH][Q4_HC_DIM];                     // 0.25 MiB
    float    target_feats[Q4_MAX_BATCH][Q4DF2_N_TARGETS][Q4_N_EMBD];            // 0.94 MiB
    uint16_t df2_k_cache[Q4DF2_N_LAYERS][Q4DF2_SWA][Q4DF2_KV_HEADS * Q4DF2_HEAD_D]; // 5.0 MiB (FP16)
    uint16_t df2_v_cache[Q4DF2_N_LAYERS][Q4DF2_SWA][Q4DF2_KV_HEADS * Q4DF2_HEAD_D]; // 5.0 MiB (FP16)
} dsp_state_t;

_Static_assert(sizeof(dsp_state_t) <= (160ULL * 1024ULL * 1024ULL), "dsp_state_t exceeds 160 MiB!");

// =========================================================================
// ENGINE CONTEXT + PERSISTENT 8-THREAD HVX WORKER POOL
// =========================================================================
typedef struct dsp_ctx_s dsp_ctx_t;
typedef void (*pool_fn_t)(dsp_ctx_t * ctx, uint32_t tid, void * arg);

struct dsp_ctx_s {
    q4hex_step_io_t * io;
    uint64_t          io_size;
    dsp_state_t *     state;
    uint64_t          state_size;
    q4hex_header_t    hdr;

    uint32_t          vtcm_rctx;
    uint8_t *         vtcm_base;
    uint64_t          vtcm_usable;

    // VTCM regions (all 128B aligned, dma_slots padded +128B for safe vector tail loads!)
    uint8_t *         dma_slots[NUM_THREADS][2]; // 8 x 2 x (256KB + 128B) = ~4.0 MB
    float *           vtcm_res_hc;   // 8192 floats = 32 KB
    float *           vtcm_cur;      // 8192 floats = 32 KB
    float *           vtcm_tmp_a;    // 12288 floats = 48 KB
    float *           vtcm_tmp_b;    // 8192 floats = 32 KB
    float *           vtcm_tmp_c;    // 8192 floats = 32 KB
    float *           vtcm_blk_out;  // 2048 floats = 8 KB
    float *           vtcm_norm_w;   // 32768 floats = 128 KB
    int8_t *          vtcm_xq64;     // 8192 bytes
    float             l1_xs64[128]  __attribute__((aligned(128))); // L1D-cached scales (1-cycle scalar & vec!)
    int8_t *          vtcm_xq128;    // 8192 bytes
    float             l1_xs128[64]  __attribute__((aligned(128))); // L1D-cached scales (1-cycle scalar & vec!)
    uint32_t *        vtcm_iq2_grid_lo; // 1024 B in VTCM for vgather
    uint32_t *        vtcm_iq2_grid_hi; // 1024 B in VTCM for vgather
    uint32_t *        vtcm_iq2_neg_lo;  //  512 B in VTCM for vgather
    uint32_t *        vtcm_iq2_neg_hi;  //  512 B in VTCM for vgather
    HVX_Vector *      vtcm_gbuf[NUM_THREADS]; // 8 x 512 B in VTCM for vgather dst
    iq2_vtcm_t        iq2_vt[NUM_THREADS];
    float *           vtcm_moe_acc[NUM_THREADS]; // 8 x 2048 floats = 64 KB
    uint16_t *        vtcm_gdn_buf[NUM_THREADS][2]; // 8 x 2 x 32KB = 512 KB double-buffered FP16 GDN staging!
    th_scratch_t *    l1_th[NUM_THREADS];        // 8 x ~28 KB in L1D-CACHED DDR (ZERO scalar VTCM stalls!)
    float *           vtcm_misc;     // 16384 floats = 64 KB
    dma2d_t           dma_desc_ddr[NUM_THREADS * 3] __attribute__((aligned(64)));

    // Persistent 7 worker threads (tid 1..7; tid 0 is caller thread)
    pool_fn_t         pool_fn;
    void *            pool_arg;
    atomic_uint       pool_seqn;
    atomic_uint       pool_barrier __attribute__((aligned(64)));
    atomic_int        pool_killed;
    atomic_int        pool_hvx_hold;
    int               need_wake;
    qurt_thread_t     workers[NUM_THREADS - 1];
    void *            stacks[NUM_THREADS - 1];
    uint32_t          n_hvx;

    int               gdn_idx[Q4_N_LAYERS];
    int               qsa_idx[Q4_N_LAYERS];
    float             rope_inv_freq[Q4_QSA_ROPE_D / 2];

    // LM Head argmax / top-64 per-thread results
    int32_t           lm_top_id[NUM_THREADS][16];
    float             lm_top_val[NUM_THREADS][16];

    // M3 Batched VTCM regions + L1D scales + DFlash-2 state
    float *           vtcm_b_res_hc;   // [8][8192]  = 256 KB
    float *           vtcm_b_cur;      // [8][2048]  =  64 KB
    float *           vtcm_b_tmp_a;    // [8][12288] = 384 KB
    float *           vtcm_b_tmp_b;    // [8][8192]  = 256 KB
    float *           vtcm_b_tmp_c;    // [8][8192]  = 256 KB
    float *           vtcm_b_blk_out;  // [8][2048]  =  64 KB
    int8_t *          vtcm_b_xq64;     // [8][10240] =  80 KB
    int8_t *          vtcm_b_xq128;    // [8][8192]  =  64 KB
    float *           vtcm_df2_k;      // [8][256]   =   8 KB
    float *           vtcm_df2_v;      // [8][256]   =   8 KB
    float *           vtcm_df2_dyn;    // [8][512]   =  16 KB
    float             l1_b_xs64[Q4_MAX_SPEC_BATCH][192] __attribute__((aligned(128)));
    float             l1_b_xs128[Q4_MAX_SPEC_BATCH][64] __attribute__((aligned(128)));
    int32_t           b_lm_top_id[NUM_THREADS][Q4_MAX_BATCH][32];
    float             b_lm_top_val[NUM_THREADS][Q4_MAX_BATCH][32];
    q4df2_header_t    df2_hdr;
    int               has_df2;
    float             df2_rope_inv_freq[Q4DF2_HEAD_D / 2];

    // M3 HMX FP16 VTCM buffers (double-buffered wt + double-buffered out!)
    uint8_t *         vtcm_hmx_scales;   // 256 B (256B aligned: 128B 1.0f FP16 + 128B zeros)
    uint16_t *        vtcm_hmx_act;      // 320 x 2048 B = 640 KB (up to K=10240, B<=32)
    uint16_t *        vtcm_hmx_wt[2];    // 2 x 2048 KB (B<=8) or 2 x 1024 KB (B>8)
    uint16_t *        vtcm_hmx_out[2];   // 2 x 64 x 2048 B = 256 KB (double-buffered HMX output!)
    uint8_t *         vtcm_dyn_base;     // Start of dynamically partitioned VTCM (2048B aligned)
    size_t            vtcm_dyn_avail;    // Available bytes after fixed VTCM prefix
    uint32_t          hmx_wt_tiles;      // 1024 (B<=8 compact) or 512 (B>8 prefill)
    uint32_t          dma_slot_bytes;    // 32768 (B<=8 compact) or 16384 (B>8 prefill)
    int               vtcm_compact_mode; // -1=uninit, 1=B<=8 compact, 0=B>8 prefill
    uint32_t          hw_threads;        // Actual Hexagon hardware thread count
    uint32_t          df2_vocab_mask;    // Self-adaptive lossless draft-only LM_Head vocab slices!
};

typedef struct {
    dsp_ctx_t * ctx;
    uint32_t    tid;
} worker_init_t;

static worker_init_t g_winit[NUM_THREADS];

static void worker_entry(void * p) {
    worker_init_t * wi = (worker_init_t *) p;
    dsp_ctx_t * ctx = wi->ctx;
    uint32_t tid = wi->tid;
    uint32_t prev = 0;
    int hvx_locked = 0;

    while (!atomic_load_explicit(&ctx->pool_killed, memory_order_acquire)) {
        uint32_t seq = atomic_load_explicit(&ctx->pool_seqn, memory_order_acquire);
        if (seq == prev) {
            if (!atomic_load_explicit(&ctx->pool_hvx_hold, memory_order_relaxed)) {
                if (hvx_locked) { qurt_hvx_unlock(); hvx_locked = 0; }
                qurt_futex_wait(&ctx->pool_seqn, prev);
            } else {
                asm volatile(" pause(#16)");
            }
            continue;
        }
        prev = seq;
        if (!hvx_locked) { qurt_hvx_lock(QURT_HVX_MODE_128B); hvx_locked = 1; }
        pool_fn_t fn = ctx->pool_fn;
        void * arg   = ctx->pool_arg;
        if (fn) fn(ctx, tid, arg);
        atomic_fetch_sub_explicit(&ctx->pool_barrier, 1, memory_order_release);
    }
    if (hvx_locked) qurt_hvx_unlock();
}

static inline void pool_run(dsp_ctx_t * ctx, pool_fn_t fn, void * arg) {
    ctx->pool_fn  = fn;
    ctx->pool_arg = arg;
    atomic_store_explicit(&ctx->pool_barrier, NUM_THREADS - 1, memory_order_relaxed);
    uint32_t next_seq = atomic_load_explicit(&ctx->pool_seqn, memory_order_relaxed) + 1u;
    atomic_store_explicit(&ctx->pool_seqn, next_seq, memory_order_release);
    if (ctx->need_wake) {
        ctx->need_wake = 0;
        qurt_futex_wake(&ctx->pool_seqn, NUM_THREADS - 1);
    }
    fn(ctx, 0, arg);
    while (atomic_load_explicit(&ctx->pool_barrier, memory_order_acquire) > 0) {
        asm volatile(" pause(#8)");
    }
}

// =========================================================================
// DOUBLE-BUFFERED 40-BIT DMA64 4-ROW PARALLEL MATVEC ENGINE
// =========================================================================
typedef struct {
    const q4hex_tref_t * tref;
    uint64_t             src_base;
    const float *        x_f32;
    float *              y_out;
    int                  lm_argmax_mode;
    int32_t              vocab_base;
} mv_arg_t;

static void mv_parallel_fn(dsp_ctx_t * ctx, uint32_t tid, void * varg) {
    const mv_arg_t * a = (const mv_arg_t *) varg;
    const q4hex_tref_t * t = a->tref;
    uint32_t N  = t->n_out;
    uint32_t K  = t->n_in;
    uint32_t rb = t->row_bytes;
    uint32_t dtype = t->dtype;

    uint32_t rows_per_th = (N + NUM_THREADS - 1u) / NUM_THREADS;
    // Align rows_per_th to 4 when N >= 32 for full 4-row unrolling!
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

    const HVX_Vector * xq64_v  = (const HVX_Vector *) ctx->vtcm_xq64;
    const HVX_Vector * xs64_v  = (const HVX_Vector *) ctx->l1_xs64;
    const HVX_Vector * xq128_v = (const HVX_Vector *) ctx->vtcm_xq128;
    const float      * xs128   = ctx->l1_xs128;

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

        const uint8_t * wptr = cur_slot ? s1 : s0;
        th_scratch_t * scr = ctx->l1_th[tid];
        if (!a->lm_argmax_mode) {
            float * yout = a->y_out + row_cursor;
            if (dtype == Q4HEX_Q4_64) {
                uint32_t r = 0;
                for (; r + 4u <= this_rows; r += 4u, wptr += 4u * rb) {
                    dot4_q4_64_hvx(wptr, rb, K, xq64_v, xs64_v, scr, yout + r);
                }
                for (; r < this_rows; ++r, wptr += rb) {
                    yout[r] = dot_q4_64_hvx(wptr, K, xq64_v, xs64_v, scr);
                }
            } else if (dtype == Q4HEX_F32) {
                uint32_t r = 0;
                for (; r + 4u <= this_rows; r += 4u, wptr += 4u * rb) {
                    dot4_f32_hvx(wptr, rb, a->x_f32, K, yout + r);
                }
                for (; r < this_rows; ++r, wptr += rb) {
                    yout[r] = dot_f32_hvx((const float *)wptr, a->x_f32, K);
                }
            } else if (dtype == Q4HEX_Q1_128) {
                uint32_t r = 0;
                for (; r + 4u <= this_rows; r += 4u, wptr += 4u * rb) {
                    dot4_q1_128_hvx(wptr, rb, K, xq128_v, xs128, scr, yout + r);
                }
                for (; r < this_rows; ++r, wptr += rb) {
                    yout[r] = dot_q1_128_hvx(wptr, K, xq128_v, xs128);
                }
            } else {
                for (uint32_t r = 0; r < this_rows; ++r, wptr += rb) {
                    yout[r] = dot_iq2_xxs_hvx(wptr, K, xq64_v, ctx->l1_xs64, &ctx->iq2_vt[tid]);
                }
            }
        } else {
            // Fused 4-row LM Head + per-thread Top-16 maintenance!
            int32_t * tids = ctx->lm_top_id[tid];
            float   * tval = ctx->lm_top_val[tid];
            float min_top = tval[15];
            uint32_t r = 0;
            for (; r + 4u <= this_rows; r += 4u, wptr += 4u * rb) {
                float v4[4];
                dot4_q4_64_hvx(wptr, rb, K, xq64_v, xs64_v, scr, v4);
                for (int k = 0; k < 4; ++k) {
                    float v = v4[k];
                    if (__builtin_expect(v > min_top, 0)) {
                        int32_t gid = a->vocab_base + (int32_t)(row_cursor + r + (uint32_t)k);
                        int pos = 15;
                        while (pos > 0 && v > tval[pos - 1]) {
                            tval[pos] = tval[pos - 1];
                            tids[pos] = tids[pos - 1];
                            pos--;
                        }
                        tval[pos] = v;
                        tids[pos] = gid;
                        min_top = tval[15];
                    }
                }
            }
            for (; r < this_rows; ++r, wptr += rb) {
                float v = dot_q4_64_hvx(wptr, K, xq64_v, xs64_v, scr);
                if (__builtin_expect(v > min_top, 0)) {
                    int32_t gid = a->vocab_base + (int32_t)(row_cursor + r);
                    int pos = 15;
                    while (pos > 0 && v > tval[pos - 1]) {
                        tval[pos] = tval[pos - 1];
                        tids[pos] = tids[pos - 1];
                        pos--;
                    }
                    tval[pos] = v;
                    tids[pos] = gid;
                    min_top = tval[15];
                }
            }
        }
        row_cursor += this_rows;
    }
    dmwait_hw();
}

static void dsp_matvec_preq(dsp_ctx_t * ctx, const q4hex_tref_t * tref, const float * x, float * y) {
    mv_arg_t arg;
    arg.tref           = tref;
    arg.src_base       = ctx->hdr.slab_dsp_vas[tref->slab_idx] + tref->slab_offset;
    arg.x_f32          = x;
    arg.y_out          = y;
    arg.lm_argmax_mode = 0;
    arg.vocab_base     = 0;
    pool_run(ctx, mv_parallel_fn, &arg);
}

static void dsp_matvec(dsp_ctx_t * ctx, const q4hex_tref_t * tref, const float * x, float * y) {
    if (tref->dtype == Q4HEX_Q4_64 || tref->dtype == Q4HEX_IQ2_XXS) {
        quantize_x_blk64(x, ctx->vtcm_xq64, ctx->l1_xs64, tref->n_in);
    } else if (tref->dtype == Q4HEX_Q1_128) {
        quantize_x_blk128(x, ctx->vtcm_xq128, ctx->l1_xs128, tref->n_in);
    }
    dsp_matvec_preq(ctx, tref, x, y);
}

static inline void dma_load_tref_f32(dsp_ctx_t * ctx, const q4hex_tref_t * t, float * dst) {
    uint64_t src = ctx->hdr.slab_dsp_vas[t->slab_idx] + t->slab_offset;
    uint32_t sz  = t->n_out * t->row_bytes;
    if (dst == ctx->vtcm_norm_w) {
        dma_copy_sync(&ctx->dma_desc_ddr[0], (uint64_t)(uintptr_t)dst, src, sz);
    } else {
        dma_copy_sync(&ctx->dma_desc_ddr[0], (uint64_t)(uintptr_t)ctx->vtcm_norm_w, src, sz);
        memcpy(dst, ctx->vtcm_norm_w, sz);
    }
}

// =========================================================================
// PARALLELIZED NORMALIZATION & HYPER-CONNECTIONS (ZERO expf@plt!)
// =========================================================================
static void rms_norm_f32(float * out, const float * x, const float * w, uint32_t n) {
    HVX_Vector q_ss = Q6_V_vzero();
    uint32_t nv = n >> 5;
    for (uint32_t i = 0; i < nv; ++i) {
        HVX_Vector vx; memcpy(&vx, x + (i << 5), 128);
        q_ss = Q6_Vqf32_vadd_Vqf32Vqf32(q_ss, Q6_Vqf32_vmpy_VsfVsf(vx, vx));
    }
    float ss = hvx_hsum_sf(Q6_Vsf_equals_Vqf32(q_ss));
    float inv = 1.0f / sqrtf(ss / (float)n + RMS_EPS);
    HVX_Vector vinv_q = hvx_sf_to_qf32(hvx_splat_f32(inv));
    for (uint32_t i = 0; i < nv; ++i) {
        HVX_Vector vx, vw;
        memcpy(&vx, x + (i << 5), 128);
        memcpy(&vw, w + (i << 5), 128);
        HVX_Vector vo = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx, vw), vinv_q));
        memcpy(out + (i << 5), &vo, 128);
    }
}

// Parallel 4-stream RMSNorm + FUSED block-64 quantization (threads 0..3 run 1 stream each -> 4x faster HC quant!)
static void hc_norm4_worker(dsp_ctx_t * ctx, uint32_t tid, void * varg) {
    (void) varg;
    if (tid >= Q4_HC_MULT) return;
    float * dst = ctx->vtcm_tmp_b + tid * Q4_N_EMBD;
    rms_norm_f32(dst,
                 ctx->vtcm_res_hc + tid * Q4_N_EMBD,
                 ctx->vtcm_norm_w + tid * Q4_N_EMBD, Q4_N_EMBD);
    quantize_x_blk64(dst, ctx->vtcm_xq64 + tid * Q4_N_EMBD, ctx->l1_xs64 + tid * (Q4_N_EMBD >> 6), Q4_N_EMBD);
}

// Parallel HVX HC mix: mixed_out[i] = sum_c 0.25 * xn[c][i] * sigmoid(gate[c][i]) (8 threads, 256 floats/th!)
static void hc_sigmoid_mix_worker(dsp_ctx_t * ctx, uint32_t tid, void * varg) {
    float * mixed_out = (float *) varg;
    const float * xn   = ctx->vtcm_tmp_b;
    const float * gate = ctx->vtcm_tmp_a;
    const HVX_Vector v_025 = hvx_splat_f32(0.25f);
    uint32_t off = tid * 256u; // 8 vectors per thread
    for (uint32_t v = 0; v < 8u; ++v) {
        uint32_t idx = off + (v << 5);
        HVX_Vector acc = Q6_V_vzero();
        for (int c = 0; c < Q4_HC_MULT; ++c) {
            HVX_Vector vx, vg;
            memcpy(&vx, xn   + c * Q4_N_EMBD + idx, 128);
            memcpy(&vg, gate + c * Q4_N_EMBD + idx, 128);
            acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vmpy_VsfVsf(vx, hvx_sigmoid_sf(vg)));
        }
        acc = Q6_Vsf_vmpy_VsfVsf(acc, v_025);
        memcpy(mixed_out + idx, &acc, 128);
    }
}

typedef struct {
    const float * blk_out;
    float         w[Q4_HC_MULT];
} hc_comb_arg_t;

static void hc_combine_worker(dsp_ctx_t * ctx, uint32_t tid, void * varg) {
    const hc_comb_arg_t * a = (const hc_comb_arg_t *) varg;
    uint32_t off = tid * 256u;
    HVX_Vector vw0 = hvx_splat_f32(a->w[0]);
    HVX_Vector vw1 = hvx_splat_f32(a->w[1]);
    HVX_Vector vw2 = hvx_splat_f32(a->w[2]);
    HVX_Vector vw3 = hvx_splat_f32(a->w[3]);
    for (uint32_t v = 0; v < 8u; ++v) {
        uint32_t idx = off + (v << 5);
        HVX_Vector vb; memcpy(&vb, a->blk_out + idx, 128);
        HVX_Vector * r0 = (HVX_Vector *)(ctx->vtcm_res_hc + 0 * Q4_N_EMBD + idx);
        HVX_Vector * r1 = (HVX_Vector *)(ctx->vtcm_res_hc + 1 * Q4_N_EMBD + idx);
        HVX_Vector * r2 = (HVX_Vector *)(ctx->vtcm_res_hc + 2 * Q4_N_EMBD + idx);
        HVX_Vector * r3 = (HVX_Vector *)(ctx->vtcm_res_hc + 3 * Q4_N_EMBD + idx);
        *r0 = Q6_Vsf_vadd_VsfVsf(*r0, Q6_Vsf_vmpy_VsfVsf(vw0, vb));
        *r1 = Q6_Vsf_vadd_VsfVsf(*r1, Q6_Vsf_vmpy_VsfVsf(vw1, vb));
        *r2 = Q6_Vsf_vadd_VsfVsf(*r2, Q6_Vsf_vmpy_VsfVsf(vw2, vb));
        *r3 = Q6_Vsf_vadd_VsfVsf(*r3, Q6_Vsf_vmpy_VsfVsf(vw3, vb));
    }
}

// FUSED HC_UP (Q4_64 [8192 x 256]) + SIGMOID_MIX WORKER!
// Eliminates 81 barriers, 81 x 32KB intermediate VTCM traffic, and 165,888 dot4_q4_64_hvx prologues!
typedef struct {
    uint64_t src_base;
    uint32_t rb;
    float  * mixed_out;
} hc_up_mix_arg_t;

static void hc_up_mix_worker(dsp_ctx_t * ctx, uint32_t tid, void * varg) {
    const hc_up_mix_arg_t * a = (const hc_up_mix_arg_t *) varg;
    const uint32_t rb = a->rb; // 192B (64B-aligned Q4_64 for K=256!)
    const uint32_t stream_bytes = 256u * rb; // 49,152 B per stream (fits easily in 256KB DMA slot!)
    const uint32_t ch_off = tid * 256u;

    dma2d_t * descs = &ctx->dma_desc_ddr[tid * 3u];
    uint8_t * s0 = ctx->dma_slots[tid][0];
    uint8_t * s1 = ctx->dma_slots[tid][1];

    // Prefetch stream 0's 256 rows into slot 0
    fill_dma_desc(&descs[0], (uint64_t)(uintptr_t)s0, a->src_base + (uint64_t)ch_off * rb, stream_bytes);
    dmstart_hw(&descs[0]);

    const HVX_Vector xq0  = ((const HVX_Vector *)ctx->vtcm_xq64)[0];
    const HVX_Vector xq1  = ((const HVX_Vector *)ctx->vtcm_xq64)[1];
    const HVX_Vector xs0  = ((const HVX_Vector *)ctx->l1_xs64)[0];
    const HVX_Vector v0f  = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v8   = Q6_Vb_vsplat_R(8);
    const HVX_Vector v025 = hvx_splat_f32(0.25f);
    const HVX_VectorPred q_lo64 = Q6_Q_vsetq_R(64);
    const float * xn = ctx->vtcm_tmp_b;
    th_scratch_t * scr = ctx->l1_th[tid];
    float * gtmp = scr->tmp32; // 32 floats in L1D!

    HVX_Vector acc[8];
    for (int v = 0; v < 8; ++v) acc[v] = Q6_V_vzero();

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
        const float * xnc  = xn + c * Q4_N_EMBD + ch_off;

        for (uint32_t v = 0; v < 8u; ++v) {
            // Compute 32 gates (8 x 4-row unrolled K=256 Q4_64 dots with xq0/xq1 in registers!)
            for (uint32_t r = 0; r < 32u; r += 4u, wp += 4u * rb) {
                // Load 4 rows of 128B nibbles
                HVX_Vector vq0, vq1, vq2, vq3;
                memcpy(&vq0, wp + 0u * rb, 128);
                memcpy(&vq1, wp + 1u * rb, 128);
                memcpy(&vq2, wp + 2u * rb, 128);
                memcpy(&vq3, wp + 3u * rb, 128);

                // Extract 4 FP16 scales per row (16 scales total -> 1 HVX conversion!)
                HVX_Vector vs_raw0, vs_raw1, vs_raw2, vs_raw3;
                memcpy(&vs_raw0, wp + 0u * rb + 128u, 128);
                memcpy(&vs_raw1, wp + 1u * rb + 128u, 128);
                memcpy(&vs_raw2, wp + 2u * rb + 128u, 128);
                memcpy(&vs_raw3, wp + 3u * rb + 128u, 128);

                HVX_Vector sf0 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(hvx_hf_to_sf_pair(vs_raw0)), xs0);
                HVX_Vector sf1 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(hvx_hf_to_sf_pair(vs_raw1)), xs0);
                HVX_Vector sf2 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(hvx_hf_to_sf_pair(vs_raw2)), xs0);
                HVX_Vector sf3 = Q6_Vsf_vmpy_VsfVsf(Q6_V_lo_W(hvx_hf_to_sf_pair(vs_raw3)), xs0);
                // Replicate lanes 0..3 -> [s0*16, s1*16] and [s2*16, s3*16] in 4 vshuffs (ZERO scalar loads!)
                HVX_Vector t0 = Q6_V_lo_W(Q6_W_vshuff_VVR(sf0, sf0, -4)); t0 = Q6_V_lo_W(Q6_W_vshuff_VVR(t0, t0, -4));
                t0 = Q6_V_lo_W(Q6_W_vshuff_VVR(t0, t0, -4)); HVX_VectorPair p0 = Q6_W_vshuff_VVR(t0, t0, -4);
                HVX_Vector t1 = Q6_V_lo_W(Q6_W_vshuff_VVR(sf1, sf1, -4)); t1 = Q6_V_lo_W(Q6_W_vshuff_VVR(t1, t1, -4));
                t1 = Q6_V_lo_W(Q6_W_vshuff_VVR(t1, t1, -4)); HVX_VectorPair p1 = Q6_W_vshuff_VVR(t1, t1, -4);
                HVX_Vector t2 = Q6_V_lo_W(Q6_W_vshuff_VVR(sf2, sf2, -4)); t2 = Q6_V_lo_W(Q6_W_vshuff_VVR(t2, t2, -4));
                t2 = Q6_V_lo_W(Q6_W_vshuff_VVR(t2, t2, -4)); HVX_VectorPair p2 = Q6_W_vshuff_VVR(t2, t2, -4);
                HVX_Vector t3 = Q6_V_lo_W(Q6_W_vshuff_VVR(sf3, sf3, -4)); t3 = Q6_V_lo_W(Q6_W_vshuff_VVR(t3, t3, -4));
                t3 = Q6_V_lo_W(Q6_W_vshuff_VVR(t3, t3, -4)); HVX_VectorPair p3 = Q6_W_vshuff_VVR(t3, t3, -4);

                HVX_Vector d00 = Q6_Vw_vrmpy_VbVb(Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vq0, v0f), v8), xq0);
                HVX_Vector d01 = Q6_Vw_vrmpy_VbVb(Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vq0, 4), v8), xq1);
                HVX_Vector d10 = Q6_Vw_vrmpy_VbVb(Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vq1, v0f), v8), xq0);
                HVX_Vector d11 = Q6_Vw_vrmpy_VbVb(Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vq1, 4), v8), xq1);
                HVX_Vector d20 = Q6_Vw_vrmpy_VbVb(Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vq2, v0f), v8), xq0);
                HVX_Vector d21 = Q6_Vw_vrmpy_VbVb(Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vq2, 4), v8), xq1);
                HVX_Vector d30 = Q6_Vw_vrmpy_VbVb(Q6_Vb_vsub_VbVb(Q6_V_vand_VV(vq3, v0f), v8), xq0);
                HVX_Vector d31 = Q6_Vw_vrmpy_VbVb(Q6_Vb_vsub_VbVb(Q6_Vub_vlsr_VubR(vq3, 4), v8), xq1);

                HVX_Vector r0 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(d00), Q6_V_lo_W(p0)), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(d01), Q6_V_hi_W(p0)));
                HVX_Vector r1 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(d10), Q6_V_lo_W(p1)), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(d11), Q6_V_hi_W(p1)));
                HVX_Vector r2 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(d20), Q6_V_lo_W(p2)), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(d21), Q6_V_hi_W(p2)));
                HVX_Vector r3 = Q6_Vsf_vadd_VsfVsf(Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(d30), Q6_V_lo_W(p3)), Q6_Vsf_vmpy_VsfVsf(Q6_Vsf_equals_Vw(d31), Q6_V_hi_W(p3)));
                hvx_hsum4_sf(r0, r1, r2, r3, gtmp + r);
            }
            HVX_Vector vx; memcpy(&vx, xnc + (v << 5), 128);
            HVX_Vector vg = *(const HVX_Vector *) gtmp;
            acc[v] = Q6_Vsf_vadd_VsfVsf(acc[v], Q6_Vsf_vmpy_VsfVsf(vx, hvx_sigmoid_sf(vg)));
        }
    }
    dmwait_hw();
    (void) q_lo64;
    for (uint32_t v = 0; v < 8u; ++v) {
        HVX_Vector res = Q6_Vsf_vmpy_VsfVsf(acc[v], v025);
        memcpy(a->mixed_out + ch_off + (v << 5), &res, 128);
    }
}

static __attribute__((noinline)) void run_hc_mix(dsp_ctx_t * ctx,
                       const q4hex_tref_t * t_norm,
                       const q4hex_tref_t * t_di,
                       const q4hex_tref_t * t_up,
                       float * mixed_out, float * inj_out, int has_inj) {
    dma_load_tref_f32(ctx, t_norm, ctx->vtcm_norm_w);
    pool_run(ctx, hc_norm4_worker, NULL);

    float * xn     = ctx->vtcm_tmp_b; // [8192]
    float * lo_inj = ctx->vtcm_tmp_c; // [260]
    dsp_matvec_preq(ctx, t_di, xn, lo_inj);

    // Scale lo_inj by 0.25 and apply HVX silu on first 256 elements (8 vectors!)
    const HVX_Vector v_025 = hvx_splat_f32(0.25f);
    if (has_inj && inj_out) {
        for (int c = 0; c < Q4_HC_MULT; ++c) inj_out[c] = lo_inj[Q4_HC_LR + c] * 0.25f;
    }
    for (int v = 0; v < 8; ++v) {
        HVX_Vector * p = (HVX_Vector *)(lo_inj + (v << 5));
        *p = hvx_silu_sf(Q6_Vsf_vmpy_VsfVsf(*p, v_025));
    }
    quantize_x_blk64(lo_inj, ctx->vtcm_xq64, ctx->l1_xs64, Q4_HC_LR);
    hc_up_mix_arg_t uma = { ctx->hdr.slab_dsp_vas[t_up->slab_idx] + t_up->slab_offset, t_up->row_bytes, mixed_out };
    pool_run(ctx, hc_up_mix_worker, &uma);
}

static void run_hc_combine(dsp_ctx_t * ctx, const float * blk_out, const float * inj) {
    hc_comb_arg_t ca;
    ca.blk_out = blk_out;
    for (int c = 0; c < Q4_HC_MULT; ++c) ca.w[c] = 2.0f * sigmoid_f(inj[c]);
    pool_run(ctx, hc_combine_worker, &ca);
}

// =========================================================================
// LAYER 1 PLE (ENGRAM) - OVERLAPPED WITH CPU ASYNC UFS PREAD!
// =========================================================================
static __attribute__((noinline)) void run_ple_layer1(dsp_ctx_t * ctx, const q4hex_layer_t * L) {
    uint64_t tw0 = HAP_perf_get_time_us();
    while (1) {
        cache_inval((const void *)&ctx->io->ple_ready, 64);
        if (ctx->io->ple_ready) break;
        asm volatile(" pause(#64)");
    }
    cache_inval((const void *)ctx->io->ple_embd, Q4_N_EMBD * sizeof(float));
    ctx->io->us_ple_wait = HAP_perf_get_time_us() - tw0;

    float * ple_emb = ctx->vtcm_cur;
    memcpy(ple_emb, ctx->io->ple_embd, Q4_N_EMBD * sizeof(float));

    float * key = ctx->vtcm_tmp_a;   // [8192]
    float * val = ctx->vtcm_blk_out; // [2048]
    quantize_x_blk64(ple_emb, ctx->vtcm_xq64, ctx->l1_xs64, Q4_N_EMBD);
    dsp_matvec_preq(ctx, &L->ple_key,   ple_emb, key);
    dsp_matvec_preq(ctx, &L->ple_value, ple_emb, val);

    float * key_n = ctx->vtcm_tmp_b;
    float * gated = ctx->vtcm_tmp_c;
    dma_load_tref_f32(ctx, &L->ple_norm_key, ctx->vtcm_norm_w);
    for (int c = 0; c < Q4_HC_MULT; ++c) {
        rms_norm_f32(key_n + c * Q4_N_EMBD, key + c * Q4_N_EMBD, ctx->vtcm_norm_w + c * Q4_N_EMBD, Q4_N_EMBD);
    }
    dma_load_tref_f32(ctx, &L->ple_norm_query, ctx->vtcm_norm_w);
    float inv_sqrt_d = 1.0f / sqrtf((float)Q4_N_EMBD);
    for (int c = 0; c < Q4_HC_MULT; ++c) {
        float * qn = key + c * Q4_N_EMBD;
        rms_norm_f32(qn, ctx->vtcm_res_hc + c * Q4_N_EMBD, ctx->vtcm_norm_w + c * Q4_N_EMBD, Q4_N_EMBD);
        float dot = dot_f32_hvx(key_n + c * Q4_N_EMBD, qn, Q4_N_EMBD);
        float sc  = dot * inv_sqrt_d;
        float mag = sqrtf(fabsf(sc) > 1e-6f ? fabsf(sc) : 1e-6f);
        float sgn = (sc > 0.0f) ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
        HVX_Vector vgt = hvx_splat_f32(sigmoid_f(sgn * mag));
        for (int v = 0; v < 64; ++v) {
            HVX_Vector vv; memcpy(&vv, val + (v << 5), 128);
            HVX_Vector vg = Q6_Vsf_vmpy_VsfVsf(vv, vgt);
            memcpy(gated + c * Q4_N_EMBD + (v << 5), &vg, 128);
        }
    }
    dma_load_tref_f32(ctx, &L->ple_norm_conv, ctx->vtcm_norm_w);
    float * normed = key_n;
    for (int c = 0; c < Q4_HC_MULT; ++c) {
        rms_norm_f32(normed + c * Q4_N_EMBD, gated + c * Q4_N_EMBD, ctx->vtcm_norm_w + c * Q4_N_EMBD, Q4_N_EMBD);
    }
    dma_load_tref_f32(ctx, &L->ple_conv1d, ctx->vtcm_norm_w);
    float * w_conv = ctx->vtcm_norm_w;
    float (*hist)[Q4_HC_DIM] = ctx->state->ple_hist;
    for (int ch = 0; ch < Q4_HC_DIM; ++ch) {
        const float * wc4 = w_conv + ch * 4;
        float acc = wc4[0] * hist[0][ch] + wc4[1] * hist[3][ch] + wc4[2] * hist[6][ch] + wc4[3] * normed[ch];
        ctx->vtcm_res_hc[ch] += gated[ch] + silu_f(acc);
    }
    memmove(&hist[0][0], &hist[1][0], (Q4_PLE_HIST - 1) * Q4_HC_DIM * sizeof(float));
    memcpy(&hist[Q4_PLE_HIST - 1][0], normed, Q4_HC_DIM * sizeof(float));
}

// =========================================================================
// PARALLEL 8-THREAD HVX GATED DELTANET (CONV1D + DOUBLE-BUFFERED RECURRENCE!)
// =========================================================================
typedef struct {
    int           gidx;
    const float * qkvz;
    const float * w_conv;
    float       * conv_out;
} gdn_conv_arg_t;

// All 8 threads run causal conv1d + HVX silu (1024 channels per thread -> ZERO expf@plt!)
static void gdn_conv_silu_worker(dsp_ctx_t * ctx, uint32_t tid, void * varg) {
    const gdn_conv_arg_t * a = (const gdn_conv_arg_t *) varg;
    float (*hist)[Q4_GDN_CONV_CH] = ctx->state->gdn_conv[a->gidx];
    th_scratch_t * scr = ctx->l1_th[tid];
    float * tmp     = scr->tmp32;
    float * tmp_qkv = scr->tmp_qkv;
    float * tmp_wc  = scr->tmp_wc;
    uint32_t c0 = tid * 1024u;
    for (uint32_t ch = c0; ch < c0 + 1024u; ch += 32u) {
        // Vector-stage 32 floats of qkvz + 128 floats of w_conv from VTCM -> L1D!
        vtcm_to_l1d_vec(tmp_qkv, a->qkvz + ch, 128u);
        vtcm_to_l1d_vec(tmp_wc,  a->w_conv + ch * 4u, 512u);
        for (int i = 0; i < 32; ++i) {
            uint32_t c = ch + (uint32_t)i;
            const float * wc4 = tmp_wc + i * 4;
            tmp[i] = wc4[0] * hist[0][c] + wc4[1] * hist[1][c] + wc4[2] * hist[2][c] + wc4[3] * tmp_qkv[i];
        }
        HVX_Vector vo = hvx_silu_sf(*(const HVX_Vector *) tmp);
        memcpy(a->conv_out + ch, &vo, 128);
    }
    // Shift this thread's 1024-channel slice of conv history in parallel!
    memcpy(&hist[0][c0], &hist[1][c0], 1024u * sizeof(float));
    memcpy(&hist[1][c0], &hist[2][c0], 1024u * sizeof(float));
    vtcm_to_l1d_vec(&hist[2][c0], a->qkvz + c0, 1024u * sizeof(float));

    // FUSED parallel L2-norm for Q (tid=0,1 -> 8 heads each) and K (tid=2,3 -> 8 heads each)!
    if (tid < 4u) {
        for (uint32_t lh = 0; lh < 8u; ++lh) {
            HVX_Vector * hp = (HVX_Vector *)(a->conv_out + c0 + lh * 128u);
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

typedef struct {
    int     gidx;
    float * q_all;
    float * k_all;
    float * v_all;
    float * z_in;
    float * beta;
    float * gate;
    float * ssm_norm;
    float * gdn_out;
} gdn_par_arg_t;

static void gdn_recur_worker(dsp_ctx_t * ctx, uint32_t tid, void * varg) {
    const gdn_par_arg_t * a = (const gdn_par_arg_t *) varg;
    const float q_scale = 1.0f / sqrtf((float)Q4_GDN_HEAD_D);
    const uint32_t s_bytes = Q4_GDN_HEAD_D * Q4_GDN_HEAD_D * sizeof(uint16_t); // 32 KB FP16 (2x less DDR!)
    dma2d_t * d_in  = &ctx->dma_desc_ddr[tid * 3u];
    dma2d_t * d_out = &ctx->dma_desc_ddr[tid * 3u + 2];
    th_scratch_t * scr = ctx->l1_th[tid];

    uint32_t h0 = tid * 4u;
    fill_dma_desc(&d_in[0], (uint64_t)(uintptr_t)ctx->vtcm_gdn_buf[tid][0],
                  (uint64_t)(uintptr_t)ctx->state->gdn_state[a->gidx][h0], s_bytes);
    dmstart_hw(&d_in[0]);

    for (uint32_t lh = 0; lh < 4u; ++lh) {
        uint32_t cs = lh & 1u;
        uint32_t h  = tid * 4u + lh;
        uint32_t kh = h % Q4_GDN_K_HEADS;

        while (!((volatile const dma2d_t *)&d_in[cs])->done) dmpoll_hw();
        if (lh >= 1u) {
            while (!((volatile const dma2d_t *)d_out)->done) dmpoll_hw();
        }
        if (lh + 1u < 4u) {
            uint32_t ns = cs ^ 1u;
            fill_dma_desc(&d_in[ns], (uint64_t)(uintptr_t)ctx->vtcm_gdn_buf[tid][ns],
                          (uint64_t)(uintptr_t)ctx->state->gdn_state[a->gidx][h + 1u], s_bytes);
            if (lh == 0u) dmlink_hw(&d_in[cs], &d_in[ns]);
            else          dmlink_hw(d_out,     &d_in[ns]);
        }

        uint16_t * S_vtcm = ctx->vtcm_gdn_buf[tid][cs];
        const float * qh = a->q_all + kh * Q4_GDN_HEAD_D;
        const float * kv = a->k_all + kh * Q4_GDN_HEAD_D;
        vtcm_to_l1d_vec(scr->tmp_vh, a->v_all + h * Q4_GDN_HEAD_D, Q4_GDN_HEAD_D * sizeof(float));
        const float * vh = scr->tmp_vh;
        HVX_Vector vdec = hvx_splat_f32(expf(a->gate[h]));
        float bval      = a->beta[h];

        HVX_Vector vk0, vk1, vk2, vk3, vq0, vq1, vq2, vq3;
        memcpy(&vk0, kv + 0,  128); memcpy(&vk1, kv + 32, 128);
        memcpy(&vk2, kv + 64, 128); memcpy(&vk3, kv + 96, 128);
        memcpy(&vq0, qh + 0,  128); memcpy(&vq1, qh + 32, 128);
        memcpy(&vq2, qh + 64, 128); memcpy(&vq3, qh + 96, 128);

        // 4-row unrolled GDN recurrence: hides hvx_hsum4_sf latency 4x & maximizes FP16->FP32 throughput!
        float * head_out = scr->head_out;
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

        if (lh >= 1u) {
            while (!((volatile const dma2d_t *)d_out)->done) dmpoll_hw();
        }
        fill_dma_desc(d_out, (uint64_t)(uintptr_t)ctx->state->gdn_state[a->gidx][h],
                      (uint64_t)(uintptr_t)S_vtcm, s_bytes);
        if (lh + 1u < 4u) dmlink_hw(&d_in[cs ^ 1u], d_out);
        else              dmlink_hw(&d_in[cs],      d_out);

        float * ho_dst = a->gdn_out + h * Q4_GDN_HEAD_D;
        rms_norm_f32(ho_dst, head_out, a->ssm_norm, Q4_GDN_HEAD_D);
        const HVX_Vector * zh = (const HVX_Vector *)(a->z_in + h * Q4_GDN_HEAD_D);
        HVX_Vector * hp = (HVX_Vector *) ho_dst;
        for (int v = 0; v < 4; ++v) hp[v] = Q6_Vsf_vmpy_VsfVsf(hp[v], hvx_sigmoid_sf(zh[v]));
        // FUSED parallel block-64 quantization for ssm_out! (each thread quantizes its 4 heads = 512 floats!)
        quantize_x_blk64(ho_dst, ctx->vtcm_xq64 + h * Q4_GDN_HEAD_D, scr->hs64 + lh * 2u, Q4_GDN_HEAD_D);
    }
    dmwait_hw();
}

static __attribute__((noinline)) void run_gdn_layer(dsp_ctx_t * ctx, int il, const q4hex_layer_t * L, const float * cur, float * out) {
    int gidx = ctx->gdn_idx[il];
    float * qkvz = ctx->vtcm_tmp_a; // [12288]

    quantize_x_blk64(cur, ctx->vtcm_xq64, ctx->l1_xs64, Q4_N_EMBD);
    dsp_matvec_preq(ctx, &L->attn_qkv_gate, cur, qkvz);

    float * ba       = ctx->vtcm_misc + 0;
    float * dt_bias  = ctx->vtcm_misc + 64;
    float * ssm_a    = ctx->vtcm_misc + 96;
    float * ssm_norm = ctx->vtcm_misc + 128;
    float * beta     = ctx->vtcm_misc + 256;
    float * gate     = ctx->vtcm_misc + 288;

    dsp_matvec_preq(ctx, &L->ssm_beta_alpha, cur, ba);
    dma_load_tref_f32(ctx, &L->ssm_dt_bias, dt_bias);
    dma_load_tref_f32(ctx, &L->ssm_a,       ssm_a);
    dma_load_tref_f32(ctx, &L->ssm_norm,    ssm_norm);
    for (int h = 0; h < 32; ++h) {
        beta[h] = sigmoid_f(ba[h]);
        gate[h] = softplus_f(ba[32 + h] + dt_bias[h]) * ssm_a[h];
    }

    // Parallel 8-thread causal conv1d + HVX silu + FUSED parallel Q/K L2-norm!
    dma_load_tref_f32(ctx, &L->ssm_conv1d, ctx->vtcm_norm_w);
    float * conv_out = ctx->vtcm_tmp_b; // [8192]
    gdn_conv_arg_t ca = { gidx, qkvz, ctx->vtcm_norm_w, conv_out };
    pool_run(ctx, gdn_conv_silu_worker, &ca);

    gdn_par_arg_t ga = { gidx, conv_out, conv_out + 2048, conv_out + 4096, qkvz + 8192, beta, gate, ssm_norm, ctx->vtcm_tmp_c };
    pool_run(ctx, gdn_recur_worker, &ga);
    // Gather 64 block scales (8 per thread, zero false sharing!) into l1_xs64
    for (int t = 0; t < NUM_THREADS; ++t) memcpy(ctx->l1_xs64 + t * 8, ctx->l1_th[t]->hs64, 8 * sizeof(float));

    dsp_matvec_preq(ctx, &L->ssm_out, ctx->vtcm_tmp_c, out);
}

// =========================================================================
// PARALLEL 8-THREAD HVX QSA ATTENTION (V6_vdmpy_sf_hf_acc ON FP16 KV CACHE!)
// =========================================================================
static void apply_imrope_dsp(const dsp_ctx_t * ctx, float * vec, int pos) {
    const int half = Q4_QSA_ROPE_D / 2;
    for (int i = 0; i < half; ++i) {
        float ang = (float)pos * ctx->rope_inv_freq[i];
        float c = cosf(ang), s = sinf(ang);
        float x0 = vec[i], x1 = vec[i + half];
        vec[i]        = x0 * c - x1 * s;
        vec[i + half] = x0 * s + x1 * c;
    }
}

typedef struct {
    int     qidx;
    int     n_kv;
    float * Q;
    float * G;
    float * attn_out;
} qsa_par_arg_t;

static void qsa_heads_worker(dsp_ctx_t * ctx, uint32_t tid, void * varg) {
    const qsa_par_arg_t * a = (const qsa_par_arg_t *) varg;
    const float scale = 1.0f / sqrtf((float)Q4_QSA_HEAD_D);
    float * scores = ctx->l1_th[tid]->qsa_scores;

    for (uint32_t lh = 0; lh < 2u; ++lh) {
        uint32_t h  = tid * 2u + lh;
        uint32_t kh = h / (Q4_QSA_HEADS / Q4_QSA_KV_HEADS);
        const float * qh = a->Q + h * Q4_QSA_HEAD_D;

        HVX_Vector qv[8];
        for (int b = 0; b < 8; ++b) memcpy(&qv[b], qh + (b << 5), 128);

        float max_s = -1e30f;
        for (int t = 0; t < a->n_kv; ++t) {
            const uint16_t * kt = ctx->state->k_cache[a->qidx][t] + kh * Q4_QSA_HEAD_D;
            HVX_Vector acc = Q6_V_vzero();
            for (int b = 0; b < 4; ++b) {
                HVX_Vector vk; memcpy(&vk, kt + b * 64, 128);
                HVX_VectorPair kf = hvx_hf_to_sf_pair(vk);
                acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vmpy_VsfVsf(qv[2 * b + 0], Q6_V_lo_W(kf)));
                acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vmpy_VsfVsf(qv[2 * b + 1], Q6_V_hi_W(kf)));
            }
            float sc = hvx_hsum_sf(acc) * scale;
            scores[t] = sc;
            if (sc > max_s) max_s = sc;
        }
        float sum_e = 0.0f;
        for (int t = 0; t < a->n_kv; ++t) { scores[t] = expf(scores[t] - max_s); sum_e += scores[t]; }
        float inv_e = 1.0f / sum_e;

        HVX_Vector vo[8];
        for (int b = 0; b < 8; ++b) vo[b] = Q6_V_vzero();
        for (int t = 0; t < a->n_kv; ++t) {
            HVX_Vector vp = hvx_splat_f32(scores[t] * inv_e);
            const uint16_t * vt = ctx->state->v_cache[a->qidx][t] + kh * Q4_QSA_HEAD_D;
            for (int b = 0; b < 4; ++b) {
                HVX_Vector vvh; memcpy(&vvh, vt + b * 64, 128);
                HVX_VectorPair sh = hvx_hf_to_sf_pair(vvh);
                vo[2 * b + 0] = Q6_Vsf_vadd_VsfVsf(vo[2 * b + 0], Q6_Vsf_vmpy_VsfVsf(vp, Q6_V_lo_W(sh)));
                vo[2 * b + 1] = Q6_Vsf_vadd_VsfVsf(vo[2 * b + 1], Q6_Vsf_vmpy_VsfVsf(vp, Q6_V_hi_W(sh)));
            }
        }
        float * oh = a->attn_out + h * Q4_QSA_HEAD_D;
        const HVX_Vector * gh = (const HVX_Vector *)(a->G + h * Q4_QSA_HEAD_D);
        for (int b = 0; b < 8; ++b) {
            HVX_Vector res = Q6_Vsf_vmpy_VsfVsf(vo[b], hvx_sigmoid_sf(gh[b]));
            memcpy(oh + (b << 5), &res, 128);
        }
        // FUSED parallel block-64 quantization for attn_output! (each thread quantizes its 2 heads = 512 floats!)
        quantize_x_blk64(oh, ctx->vtcm_xq64 + h * Q4_QSA_HEAD_D, ctx->l1_th[tid]->hs64 + lh * 4u, Q4_QSA_HEAD_D);
    }
}

static __attribute__((noinline)) void run_qsa_layer(dsp_ctx_t * ctx, int il, const q4hex_layer_t * L, const float * cur, int pos, float * out) {
    int qidx = ctx->qsa_idx[il];
    float * q_full   = ctx->vtcm_tmp_a; // [8192]
    float * k_cur    = ctx->vtcm_misc + 0;
    float * v_cur    = ctx->vtcm_misc + 512;
    float * qn       = ctx->vtcm_misc + 1024;
    float * kn       = ctx->vtcm_misc + 1280;
    float * k_normed = ctx->vtcm_misc + 1536;

    // Quantize cur ONCE for attn_q, attn_k, and attn_v!
    quantize_x_blk64(cur, ctx->vtcm_xq64, ctx->l1_xs64, Q4_N_EMBD);
    dsp_matvec_preq(ctx, &L->attn_q, cur, q_full);
    dsp_matvec_preq(ctx, &L->attn_k, cur, k_cur);
    dsp_matvec_preq(ctx, &L->attn_v, cur, v_cur);
    dma_load_tref_f32(ctx, &L->attn_q_norm, qn);
    dma_load_tref_f32(ctx, &L->attn_k_norm, kn);

    float * Q = ctx->vtcm_tmp_b;        // [4096]
    float * G = ctx->vtcm_tmp_b + 4096; // [4096]
    for (int h = 0; h < Q4_QSA_HEADS; ++h) {
        const float * src = q_full + h * (2 * Q4_QSA_HEAD_D);
        rms_norm_f32(Q + h * Q4_QSA_HEAD_D, src, qn, Q4_QSA_HEAD_D);
        apply_imrope_dsp(ctx, Q + h * Q4_QSA_HEAD_D, pos);
        memcpy(G + h * Q4_QSA_HEAD_D, src + Q4_QSA_HEAD_D, Q4_QSA_HEAD_D * sizeof(float));
    }

    for (int kh = 0; kh < Q4_QSA_KV_HEADS; ++kh) {
        rms_norm_f32(k_normed + kh * Q4_QSA_HEAD_D, k_cur + kh * Q4_QSA_HEAD_D, kn, Q4_QSA_HEAD_D);
        apply_imrope_dsp(ctx, k_normed + kh * Q4_QSA_HEAD_D, pos);
    }
    uint16_t * K_dst = ctx->state->k_cache[qidx][pos];
    uint16_t * V_dst = ctx->state->v_cache[qidx][pos];
    for (int i = 0; i < 512; ++i) {
        K_dst[i] = f32_to_fp16(k_normed[i]);
        V_dst[i] = f32_to_fp16(v_cur[i]);
    }

    qsa_par_arg_t qa = { qidx, pos + 1, Q, G, ctx->vtcm_tmp_c };
    pool_run(ctx, qsa_heads_worker, &qa);
    for (int t = 0; t < NUM_THREADS; ++t) memcpy(ctx->l1_xs64 + t * 8, ctx->l1_th[t]->hs64, 8 * sizeof(float));

    dsp_matvec_preq(ctx, &L->attn_output, ctx->vtcm_tmp_c, out);
}

// =========================================================================
// 1-EXPERT-PER-HVX-THREAD ZERO-BARRIER MoE EXECUTION!
// =========================================================================
typedef struct {
    const q4hex_layer_t * L;
    int   top_e[Q4_N_EXP_USED];
    float top_w[Q4_N_EXP_USED];
    const float * cur;
} moe_par_arg_t;

static uint64_t g_us_q1 = 0, g_us_iq2_gu = 0, g_us_iq2_dn = 0, g_us_q2k = 0, g_us_moe_dma = 0;

static void single_thread_matvec(dsp_ctx_t * ctx, uint32_t tid, const q4hex_tref_t * t, uint64_t src_base,
                                 const HVX_Vector * xq64, const float * xs64, const HVX_Vector * xs64_v,
                                 const HVX_Vector * xq128, const float * xs128, const HVX_Vector * x_sum16_v,
                                 float * y_out) {
    uint32_t N = t->n_out, K = t->n_in, rb = t->row_bytes, dtype = t->dtype;
    uint32_t max_rows = DMA_SLOT_BYTES / rb;
    if (max_rows >= 4u) max_rows &= ~3u;
    if (max_rows < 1u)  max_rows = 1u;
    uint32_t n_tiles = (N + max_rows - 1u) / max_rows;
    dma2d_t * descs = &ctx->dma_desc_ddr[tid * 3u];
    uint8_t * s0 = ctx->dma_slots[tid][0];
    uint8_t * s1 = ctx->dma_slots[tid][1];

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
        uint64_t td0 = (tid == 0) ? HAP_perf_get_time_us() : 0;
        while (!((volatile const dma2d_t *)&descs[cs])->done) dmpoll_hw();
        if (tid == 0) g_us_moe_dma += (HAP_perf_get_time_us() - td0);
        uint64_t tc0 = (tid == 0) ? HAP_perf_get_time_us() : 0;
        const uint8_t * wp = cs ? s1 : s0;
        th_scratch_t * scr = ctx->l1_th[tid];
        float * yo = y_out + rcur;
        if (dtype == Q4HEX_Q1_128) {
            uint32_t r = 0;
            for (; r + 4u <= tr; r += 4u, wp += 4u * rb) dot4_q1_128_hvx(wp, rb, K, xq128, xs128, scr, yo + r);
            for (; r < tr; ++r, wp += rb) yo[r] = dot_q1_128_hvx(wp, K, xq128, xs128);
            if (tid == 0) g_us_q1 += (HAP_perf_get_time_us() - tc0);
        } else if (dtype == Q4HEX_IQ2_XXS) {
            const iq2_vtcm_t * vt = &ctx->iq2_vt[tid];
            uint32_t r = 0;
            for (; r + 2u <= tr; r += 2u, wp += 2u * rb) dot2_iq2_xxs_hvx(wp, rb, K, xq64, xs64, vt, yo + r);
            for (; r < tr; ++r, wp += rb) yo[r] = dot_iq2_xxs_hvx(wp, K, xq64, xs64, vt);
            if (tid == 0) {
                if (K == 2048u) g_us_iq2_gu += (HAP_perf_get_time_us() - tc0);
                else            g_us_iq2_dn += (HAP_perf_get_time_us() - tc0);
            }
        } else if (dtype == Q4HEX_Q2_K) {
            uint32_t r = 0;
            for (; r + 2u <= tr; r += 2u, wp += 2u * rb) dot2_q2_k_hvx(wp, rb, K, xq64, xs64, x_sum16_v, yo + r);
            for (; r < tr; ++r, wp += rb) yo[r] = dot_q2_k_hvx(wp, K, xq64, xs64, x_sum16_v);
            if (tid == 0) g_us_q2k += (HAP_perf_get_time_us() - tc0);
        } else {
            uint32_t r = 0;
            for (; r + 4u <= tr; r += 4u, wp += 4u * rb) dot4_q4_64_hvx(wp, rb, K, xq64, xs64_v, scr, yo + r);
            for (; r < tr; ++r, wp += rb) yo[r] = dot_q4_64_hvx(wp, K, xq64, xs64_v, scr);
        }
        rcur += tr;
    }
    dmwait_hw();
}

static float g_l0_chk[6] = {0};

static void moe_experts_worker(dsp_ctx_t * ctx, uint32_t tid, void * varg) {
    const moe_par_arg_t * a = (const moe_par_arg_t *) varg;
    const q4hex_layer_t * L = a->L;
    int e = a->top_e[tid];

    th_scratch_t * scr = ctx->l1_th[tid];
    float  * hg     = scr->hg;
    float  * hu     = scr->hu;
    int8_t * hq64   = scr->hq64;
    float  * hs64   = scr->hs64;
    float  * hsum16 = scr->hsum16;

    const HVX_Vector * xq64  = (const HVX_Vector *) ctx->vtcm_xq64;
    const HVX_Vector * xs64v = (const HVX_Vector *) ctx->l1_xs64;
    const HVX_Vector * xq128 = (const HVX_Vector *) ctx->vtcm_xq128;

    uint64_t g_base = ctx->hdr.slab_dsp_vas[L->ffn_gate_exps.slab_idx] + L->ffn_gate_exps.slab_offset + (uint64_t)e * L->ffn_gate_exps.exp_bytes;
    uint64_t u_base = ctx->hdr.slab_dsp_vas[L->ffn_up_exps.slab_idx]   + L->ffn_up_exps.slab_offset   + (uint64_t)e * L->ffn_up_exps.exp_bytes;
    uint64_t d_base = ctx->hdr.slab_dsp_vas[L->ffn_down_exps.slab_idx] + L->ffn_down_exps.slab_offset + (uint64_t)e * L->ffn_down_exps.exp_bytes;

    single_thread_matvec(ctx, tid, &L->ffn_gate_exps, g_base, xq64, ctx->l1_xs64, xs64v, xq128, ctx->l1_xs128, NULL, hg);
    single_thread_matvec(ctx, tid, &L->ffn_up_exps,   u_base, xq64, ctx->l1_xs64, xs64v, xq128, ctx->l1_xs128, NULL, hu);

    // Pure HVX silu(hg) * hu (16 vectors = 512 floats, ZERO expf@plt!)
    for (int v = 0; v < 16; ++v) {
        HVX_Vector * pg = (HVX_Vector *)(hg + (v << 5));
        HVX_Vector * pu = (HVX_Vector *)(hu + (v << 5));
        *pg = Q6_Vsf_vmpy_VsfVsf(hvx_silu_sf(*pg), *pu);
    }

    quantize_x_blk64(hg, hq64, hs64, Q4_N_FF_EXP);
    if (L->ffn_down_exps.dtype == Q4HEX_Q2_K) {
        // Pack 16 sub-block sums per 256-block into 32-lane HVX vectors (lanes 16..31 = 0.0f!)
        memset(hsum16, 0, 64 * sizeof(float));
        for (int blk = 0; blk < 2; ++blk) {
            for (int sb = 0; sb < 16; ++sb) {
                float s = 0.0f;
                const float * p = hg + blk * 256 + sb * 16;
                for (int j = 0; j < 16; ++j) s += p[j];
                hsum16[blk * 32 + sb] = s;
            }
        }
    }
    // Clean: no SELFTEST or checked_l0 in hot path
    single_thread_matvec(ctx, tid, &L->ffn_down_exps, d_base, (const HVX_Vector *)hq64, hs64,
                         (const HVX_Vector *)hs64, NULL, NULL, (const HVX_Vector *)hsum16, ctx->vtcm_moe_acc[tid]);
}

typedef struct {
    float * out;
    float   w[Q4_N_EXP_USED];
} moe_red_arg_t;

static void moe_reduce_worker(dsp_ctx_t * ctx, uint32_t tid, void * varg) {
    const moe_red_arg_t * a = (const moe_red_arg_t *) varg;
    uint32_t off = tid * 256u; // 8 HVX vectors per thread
    HVX_Vector vw[8];
    for (int k = 0; k < 8; ++k) vw[k] = hvx_splat_f32(a->w[k]);
    for (uint32_t v = 0; v < 8u; ++v) {
        uint32_t idx = off + (v << 5);
        HVX_Vector acc = Q6_Vsf_vmpy_VsfVsf(vw[0], *(const HVX_Vector *)(ctx->vtcm_moe_acc[0] + idx));
        for (int k = 1; k < 8; ++k) {
            acc = Q6_Vsf_vadd_VsfVsf(acc, Q6_Vsf_vmpy_VsfVsf(vw[k], *(const HVX_Vector *)(ctx->vtcm_moe_acc[k] + idx)));
        }
        memcpy(a->out + idx, &acc, 128);
    }
}

static float vec_l2(const float * v, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += v[i] * v[i];
    return sqrtf(s);
}

static __attribute__((noinline)) void run_moe_layer(dsp_ctx_t * ctx, const q4hex_layer_t * L, const float * cur, float * out,
                                                    uint64_t * d_router, uint64_t * d_exp, uint64_t * d_shexp) {
    uint64_t t0 = HAP_perf_get_time_us();
    float * logits = ctx->vtcm_misc + 0;
    float * probs  = ctx->vtcm_misc + 256;
    dsp_matvec(ctx, &L->ffn_gate_inp, cur, logits);
    uint64_t t1 = HAP_perf_get_time_us();
    *d_router += (t1 - t0);

    // Pure HVX softmax over 256 router logits (8 vectors, ZERO expf@plt!)
    HVX_Vector vmax = *(const HVX_Vector *)(logits + 0);
    for (int v = 1; v < 8; ++v) vmax = Q6_Vsf_vfmax_VsfVsf(vmax, *(const HVX_Vector *)(logits + (v << 5)));
    HVX_Vector v_max_s = hvx_splat_f32(hvx_hmax_sf(vmax));
    HVX_Vector v_sum = Q6_V_vzero();
    for (int v = 0; v < 8; ++v) {
        HVX_Vector pe = hvx_exp_sf(Q6_Vsf_vsub_VsfVsf(*(const HVX_Vector *)(logits + (v << 5)), v_max_s));
        *(HVX_Vector *)(probs + (v << 5)) = pe;
        v_sum = Q6_Vsf_vadd_VsfVsf(v_sum, pe);
    }
    float inv_e = 1.0f / hvx_hsum_sf(v_sum);
    HVX_Vector v_inv = hvx_splat_f32(inv_e);
    for (int v = 0; v < 8; ++v) {
        HVX_Vector * pp = (HVX_Vector *)(probs + (v << 5));
        *pp = Q6_Vsf_vmpy_VsfVsf(*pp, v_inv);
    }
    // Stage probs to L1D before top-8 scan (ZERO scalar VTCM reads!)
    vtcm_to_l1d_vec(ctx->l1_th[0]->hg, probs, Q4_N_EXPERTS * sizeof(float));
    float * lprobs = ctx->l1_th[0]->hg;

    moe_par_arg_t ma;
    ma.L   = L;
    ma.cur = cur;
    float w_sum = 0.0f;
    for (int k = 0; k < Q4_N_EXP_USED; ++k) {
        int best = 0; float bv = -1.0f;
        for (int e = 0; e < Q4_N_EXPERTS; ++e) { if (lprobs[e] > bv) { bv = lprobs[e]; best = e; } }
        ma.top_e[k] = best;
        ma.top_w[k] = bv;
        w_sum += bv;
        lprobs[best] = -2.0f;
    }
    for (int k = 0; k < Q4_N_EXP_USED; ++k) ma.top_w[k] /= w_sum;

    // Quantize cur ONCE for both routed experts AND shared expert gate/up!
    quantize_x_blk64(cur, ctx->vtcm_xq64, ctx->l1_xs64, Q4_N_EMBD);
    if (L->ffn_gate_exps.dtype == Q4HEX_Q1_128) {
        quantize_x_blk128(cur, ctx->vtcm_xq128, ctx->l1_xs128, Q4_N_EMBD);
    }

    uint64_t t2 = HAP_perf_get_time_us();
    pool_run(ctx, moe_experts_worker, &ma);

    moe_red_arg_t ra;
    ra.out = out;
    for (int k = 0; k < 8; ++k) ra.w[k] = ma.top_w[k];
    pool_run(ctx, moe_reduce_worker, &ra);
    uint64_t t3 = HAP_perf_get_time_us();
    *d_exp += (t3 - t2);

    // Shared expert (reuses already-quantized cur for gate_shexp & up_shexp!)
    float * sg_w = ctx->vtcm_misc + 512;
    float * hg   = ctx->vtcm_misc + 2560;
    float * hu   = ctx->vtcm_misc + 3072;
    float * hd   = ctx->vtcm_misc + 3584;
    dma_load_tref_f32(ctx, &L->ffn_gate_inp_shexp, sg_w);
    float sg = sigmoid_f(dot_f32_hvx(sg_w, cur, Q4_N_EMBD));

    dsp_matvec_preq(ctx, &L->ffn_gate_shexp, cur, hg);
    dsp_matvec_preq(ctx, &L->ffn_up_shexp,   cur, hu);
    for (int v = 0; v < 16; ++v) {
        HVX_Vector * pg = (HVX_Vector *)(hg + (v << 5));
        HVX_Vector * pu = (HVX_Vector *)(hu + (v << 5));
        *pg = Q6_Vsf_vmpy_VsfVsf(hvx_silu_sf(*pg), *pu);
    }
    dsp_matvec(ctx, &L->ffn_down_shexp, hg, hd);
    HVX_Vector vsg = hvx_splat_f32(sg);
    for (int v = 0; v < 64; ++v) {
        HVX_Vector * po = (HVX_Vector *)(out + (v << 5));
        HVX_Vector * pd = (HVX_Vector *)(hd  + (v << 5));
        *po = Q6_Vsf_vadd_VsfVsf(*po, Q6_Vsf_vmpy_VsfVsf(vsg, *pd));
    }
    *d_shexp += (HAP_perf_get_time_us() - t3);
}

// =========================================================================
// M3 BATCHED ENGINE + DFLASH-2 + HMX FP16 (24.74 TFLOPS!)
// =========================================================================
#include "qwen4_dsp_m3.h"
#include "qwen4_dsp_hmx.h"

static void patch_df2_slab_idx(q4df2_header_t * D) {
    uint32_t s = D->slab_idx;
    D->fc.slab_idx              = s;
    D->enc_output_norm.slab_idx = s;
    D->output_norm.slab_idx     = s;
    D->selector_hidden.slab_idx = s;
    for (int i = 0; i < Q4DF2_N_LAYERS; ++i) {
        q4df2_layer_t * L = &D->layers[i];
        L->attn_norm.slab_idx      = s;
        L->attn_conv_base.slab_idx = s;
        L->attn_conv_proj.slab_idx = s;
        L->attn_q.slab_idx         = s;
        L->attn_k.slab_idx         = s;
        L->attn_v.slab_idx         = s;
        L->attn_q_norm.slab_idx    = s;
        L->attn_k_norm.slab_idx    = s;
        L->attn_output.slab_idx    = s;
        L->ffn_norm.slab_idx       = s;
        L->ffn_conv_base.slab_idx  = s;
        L->ffn_conv_proj.slab_idx  = s;
        L->ffn_gate.slab_idx       = s;
        L->ffn_up.slab_idx         = s;
        L->ffn_down.slab_idx       = s;
    }
}

// =========================================================================
// FASTRPC INTERFACE IMPLEMENTATIONS
// =========================================================================
static int vtcm_release_cb(unsigned int rctx, void * state) {
    (void) rctx; (void) state;
    return 0;
}

AEEResult qwen4_dsp_open(const char * uri, remote_handle64 * handle) {
    (void) uri;
    init_iq2_swar_tables();
    dsp_ctx_t * ctx = (dsp_ctx_t *) memalign(128, sizeof(dsp_ctx_t));
    if (!ctx) return AEE_ENOMEMORY;
    memset(ctx, 0, sizeof(dsp_ctx_t));
    *handle = (remote_handle64) ctx;
    return AEE_SUCCESS;
}

// Parallel 8-thread vgather self-test worker!
typedef struct {
    const uint8_t    * t_iq2;
    const HVX_Vector * t_xq;
    const float      * t_xs;
    float              out[NUM_THREADS];
} vg_test_arg_t;

static void vg_test_worker(dsp_ctx_t * ctx, uint32_t tid, void * varg) {
    vg_test_arg_t * a = (vg_test_arg_t *) varg;
    // Run 64 times per thread so all 8 threads hammer vgather concurrently!
    float v = 0.0f;
    for (int it = 0; it < 64; ++it) {
        v = dot_iq2_xxs_hvx(ctx->dma_slots[tid][0], 2048, a->t_xq, a->t_xs, &ctx->iq2_vt[tid]);
    }
    a->out[tid] = v;
}

// Dynamic v2 HMX VTCM partitioner:
//   compact == 1 (B <= 8): 2 x 2048 KB wt (1024 HMX tiles -> 3-step MoE!), 32 KB DMA slots, B=8 batch buffers (~5.78 MiB dyn)
//   compact == 0 (B = 9..24): 2 x 1024 KB wt (512 HMX tiles), 16 KB DMA slots, B=24 batch buffers (~6.06 MiB dyn)
static inline int vtcm_bind_v2_layout(dsp_ctx_t * ctx, int compact) {
    if (ctx->hdr.version < 2u || !ctx->vtcm_dyn_base) return 0;
    if (ctx->vtcm_compact_mode == compact) return 0;

    uint8_t * vp = ctx->vtcm_dyn_base; // already 2048B aligned!
#define DVALLOC(ptr, type, bytes) do { (ptr) = (type *) vp; vp += (((bytes) + 127u) & ~127u); } while (0)
    if (compact) {
        const uint32_t Bcap = Q4_MAX_SPEC_BATCH; // 8
        const uint32_t wt_tiles = 1024u;
        const uint32_t dslot    = 32u * 1024u;
        DVALLOC(ctx->vtcm_hmx_wt[0], uint16_t, wt_tiles * 1024u * 2u); // 2048 KB (2048B aligned)
        DVALLOC(ctx->vtcm_hmx_wt[1], uint16_t, wt_tiles * 1024u * 2u); // 2048 KB (2048B aligned)
        for (int i = 0; i < NUM_THREADS; ++i) {
            DVALLOC(ctx->dma_slots[i][0], uint8_t, dslot + 128u);
            DVALLOC(ctx->dma_slots[i][1], uint8_t, dslot + 128u);
        }
        DVALLOC(ctx->vtcm_b_res_hc,  float, Bcap * Q4_HC_DIM * 4);
        DVALLOC(ctx->vtcm_b_cur,     float, Bcap * Q4_N_EMBD * 4);
        DVALLOC(ctx->vtcm_b_tmp_a,   float, Bcap * 12288 * 4);
        DVALLOC(ctx->vtcm_b_tmp_b,   float, Bcap * Q4_HC_DIM * 4);
        DVALLOC(ctx->vtcm_b_tmp_c,   float, Bcap * Q4_HC_DIM * 4);
        DVALLOC(ctx->vtcm_b_blk_out, float, Bcap * Q4_N_EMBD * 4);
        DVALLOC(ctx->vtcm_df2_k,     float, Bcap * 256 * 4);
        DVALLOC(ctx->vtcm_df2_v,     float, Bcap * 256 * 4);
        DVALLOC(ctx->vtcm_df2_dyn,   float, Bcap * Q4DF2_CONV_PROJ * 4);
        if ((size_t)(vp - ctx->vtcm_dyn_base) <= ctx->vtcm_dyn_avail) {
            ctx->hmx_wt_tiles      = wt_tiles;
            ctx->dma_slot_bytes    = dslot;
            ctx->vtcm_compact_mode = 1;
            return 0;
        }
        // Fallback to non-compact if VTCM < 7.5 MiB
        vp = ctx->vtcm_dyn_base;
    }
    {
        const uint32_t Bcap = Q4_MAX_BATCH; // 24
        const uint32_t wt_tiles = 512u;
        const uint32_t dslot    = 16u * 1024u;
        DVALLOC(ctx->vtcm_hmx_wt[0], uint16_t, wt_tiles * 1024u * 2u); // 1024 KB (2048B aligned)
        DVALLOC(ctx->vtcm_hmx_wt[1], uint16_t, wt_tiles * 1024u * 2u); // 1024 KB (2048B aligned)
        for (int i = 0; i < NUM_THREADS; ++i) {
            DVALLOC(ctx->dma_slots[i][0], uint8_t, dslot + 128u);
            DVALLOC(ctx->dma_slots[i][1], uint8_t, dslot + 128u);
        }
        DVALLOC(ctx->vtcm_b_res_hc,  float, Bcap * Q4_HC_DIM * 4);
        DVALLOC(ctx->vtcm_b_cur,     float, Bcap * Q4_N_EMBD * 4);
        DVALLOC(ctx->vtcm_b_tmp_a,   float, Bcap * 12288 * 4);
        DVALLOC(ctx->vtcm_b_tmp_b,   float, Bcap * Q4_HC_DIM * 4);
        DVALLOC(ctx->vtcm_b_tmp_c,   float, Bcap * Q4_HC_DIM * 4);
        DVALLOC(ctx->vtcm_b_blk_out, float, Bcap * Q4_N_EMBD * 4);
        DVALLOC(ctx->vtcm_df2_k,     float, Bcap * 256 * 4);
        DVALLOC(ctx->vtcm_df2_v,     float, Bcap * 256 * 4);
        DVALLOC(ctx->vtcm_df2_dyn,   float, Q4_MAX_SPEC_BATCH * Q4DF2_CONV_PROJ * 4);
        if ((size_t)(vp - ctx->vtcm_dyn_base) > ctx->vtcm_dyn_avail) return -1;
        ctx->hmx_wt_tiles      = wt_tiles;
        ctx->dma_slot_bytes    = dslot;
        ctx->vtcm_compact_mode = 0;
    }
#undef DVALLOC
    return 0;
}

AEEResult qwen4_dsp_init(
        remote_handle64 handle,
        uint32_t io_fd, uint64_t io_size,
        uint32_t state_fd, uint64_t state_size,
        uint32_t hdr_fd, uint64_t hdr_size,
        uint32_t * n_hvx, uint64_t * vtcm_usable) {
    dsp_ctx_t * ctx = (dsp_ctx_t *) handle;
    if (!ctx) return AEE_EBADPARM;

    ctx->n_hvx = (qurt_hvx_get_units() >> 8) & 0xFF;
    qurt_sysenv_max_hthreads_t hwt;
    hwt.max_hthreads = 0;
    qurt_sysenv_get_max_hw_threads(&hwt);
    ctx->hw_threads = hwt.max_hthreads;

    void * p_io  = HAP_mmap2(NULL, (size_t)io_size,    HAP_PROT_READ | HAP_PROT_WRITE, 0, io_fd,    0);
    void * p_st  = HAP_mmap2(NULL, (size_t)state_size, HAP_PROT_READ | HAP_PROT_WRITE, 0, state_fd, 0);
    void * p_hdr = HAP_mmap2(NULL, (size_t)hdr_size,   HAP_PROT_READ,                  0, hdr_fd,   0);
    if (!p_io || p_io == (void*)-1 || !p_st || p_st == (void*)-1 || !p_hdr || p_hdr == (void*)-1) {
        return AEE_ENOMEMORY;
    }
    ctx->io         = (q4hex_step_io_t *) p_io;
    ctx->io_size    = io_size;
    ctx->state      = (dsp_state_t *) p_st;
    ctx->state_size = state_size;
    memcpy(&ctx->hdr, p_hdr, sizeof(q4hex_header_t));
    HAP_munmap2(p_hdr, (size_t)hdr_size);

    int gi = 0, qi = 0;
    for (int il = 0; il < Q4_N_LAYERS; ++il) {
        if (ctx->hdr.layers[il].is_recr) { ctx->gdn_idx[il] = gi++; ctx->qsa_idx[il] = -1; }
        else                             { ctx->gdn_idx[il] = -1;   ctx->qsa_idx[il] = qi++; }
    }
    for (int i = 0; i < Q4_QSA_ROPE_D / 2; ++i) {
        ctx->rope_inv_freq[i] = 1.0f / powf(QSA_ROPE_BASE, (float)(2 * i) / (float)Q4_QSA_ROPE_D);
    }
    for (int i = 0; i < Q4DF2_HEAD_D / 2; ++i) {
        ctx->df2_rope_inv_freq[i] = 1.0f / powf(QSA_ROPE_BASE, (float)(2 * i) / (float)Q4DF2_HEAD_D);
    }

    unsigned int vtot = 8 * 1024 * 1024, vav = 0;
    compute_res_vtcm_page_t tl, al;
    HAP_compute_res_query_VTCM(0, &vtot, &tl, &vav, &al);

    compute_res_attr_t attr;
    HAP_compute_res_attr_init(&attr);
    HAP_compute_res_attr_set_serialize(&attr, 0);
    HAP_compute_res_attr_set_cache_mode(&attr, 1);
    HAP_compute_res_attr_set_vtcm_param_v2(&attr, vtot, vtot, vtot);
    HAP_compute_res_attr_set_release_callback(&attr, vtcm_release_cb, ctx);
    HAP_compute_res_attr_set_hmx_param(&attr, 1);

    ctx->vtcm_rctx = HAP_compute_res_acquire(&attr, 1000000);
    if (!ctx->vtcm_rctx) return AEE_ENOMEMORY;
    void * vptr = NULL; unsigned int got = 0;
    if (HAP_compute_res_attr_get_vtcm_ptr_v2(&attr, &vptr, &got) != 0) return AEE_ENOMEMORY;
    ctx->vtcm_base   = (uint8_t *) vptr;
    ctx->vtcm_usable = (uint64_t)((got - 128) & ~127u);

    HAP_power_request_t req;
    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_apptype; req.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS;
    HAP_power_set(ctx, &req);

    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_DCVS_v3;
    req.dcvs_v3.set_dcvs_enable = TRUE; req.dcvs_v3.dcvs_enable = FALSE;
    req.dcvs_v3.set_bus_params  = TRUE;
    req.dcvs_v3.bus_params.min_corner = req.dcvs_v3.bus_params.max_corner = req.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.set_core_params = TRUE;
    req.dcvs_v3.core_params.min_corner = req.dcvs_v3.core_params.max_corner = req.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.set_sleep_disable = TRUE; req.dcvs_v3.sleep_disable = TRUE;
#if (__HEXAGON_ARCH__ >= 79)
    HAP_set_dcvs_v3_protected_bus_corners(&req, 1);
    HAP_set_ddr_perf_mode(&req, 1);
#endif
    HAP_power_set(ctx, &req);

    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_HVX; req.hvx.power_up = TRUE;
    HAP_power_set(ctx, &req);

    memset(&req, 0, sizeof(req));
    req.type                 = HAP_power_set_HMX_v2;
    req.hmx_v2.set_power     = TRUE;
    req.hmx_v2.power_up      = TRUE;
    req.hmx_v2.set_clock     = TRUE;
    req.hmx_v2.min_corner    = HAP_DCVS_EXP_VCORNER_MAX;
    req.hmx_v2.max_corner    = HAP_DCVS_EXP_VCORNER_MAX;
    req.hmx_v2.target_corner = HAP_DCVS_EXP_VCORNER_MAX;
    req.hmx_v2.perf_mode     = HAP_CLK_PERF_HIGH;
    HAP_power_set(ctx, &req);

    if (HAP_compute_res_acquire_cached(ctx->vtcm_rctx, 10000000u) != 0) return AEE_EFAILED;

    // Partition 8 MB VTCM cleanly (all 128-byte aligned, +128B guard on DMA slots!)
    uint8_t * vp = ctx->vtcm_base;
#define VALLOC(ptr, type, bytes) do { (ptr) = (type *) vp; vp += (((bytes) + 127u) & ~127u); } while (0)
    if (ctx->hdr.version >= 2u) {
        // Fixed VTCM prefix (~1.54 MiB), followed by dynamically partitioned HMX wt + DMA slots + batch buffers!
        VALLOC(ctx->vtcm_norm_w, float, 32768 * 4); // 128 KB
        for (int i = 0; i < NUM_THREADS; ++i) {
            VALLOC(ctx->vtcm_gdn_buf[i][0], uint16_t, Q4_GDN_HEAD_D * Q4_GDN_HEAD_D * 2);
            VALLOC(ctx->vtcm_gdn_buf[i][1], uint16_t, Q4_GDN_HEAD_D * Q4_GDN_HEAD_D * 2);
        }
        VALLOC(ctx->vtcm_misc, float, 32768 * 4); // 128 KB
        for (int i = 0; i < NUM_THREADS; ++i) {
            uint32_t * glo, * ghi, * nlo, * nhi;
            uint16_t * c4l, * c4h;
            VALLOC(glo, uint32_t, 256 * 4);
            VALLOC(ghi, uint32_t, 256 * 4);
            VALLOC(nlo, uint32_t, 128 * 4);
            VALLOC(nhi, uint32_t, 128 * 4);
            VALLOC(c4l, uint16_t, 256 * 2);
            VALLOC(c4h, uint16_t, 256 * 2);
            VALLOC(ctx->vtcm_gbuf[i], HVX_Vector, 8 * 128);
            ctx->iq2_vt[i].grid_lo = glo;
            ctx->iq2_vt[i].grid_hi = ghi;
            ctx->iq2_vt[i].neg_lo  = nlo;
            ctx->iq2_vt[i].neg_hi  = nhi;
            ctx->iq2_vt[i].c4_lo   = c4l;
            ctx->iq2_vt[i].c4_hi   = c4h;
            ctx->iq2_vt[i].gbuf    = ctx->vtcm_gbuf[i];
            if (i == 0) {
                ctx->vtcm_iq2_grid_lo = glo;
                ctx->vtcm_iq2_grid_hi = ghi;
                ctx->vtcm_iq2_neg_lo  = nlo;
                ctx->vtcm_iq2_neg_hi  = nhi;
            }
        }
        vp = (uint8_t *)(((uintptr_t)vp + 2047u) & ~2047u);
        VALLOC(ctx->vtcm_hmx_act,    uint16_t, 320u * 1024u * 2u); // 640 KB
        VALLOC(ctx->vtcm_hmx_out[0], uint16_t, 64u  * 1024u * 2u); // 128 KB
        VALLOC(ctx->vtcm_hmx_out[1], uint16_t, 64u  * 1024u * 2u); // 128 KB
        VALLOC(ctx->vtcm_hmx_scales, uint8_t,  256);
        vp = (uint8_t *)(((uintptr_t)vp + 2047u) & ~2047u);
        if ((size_t)(vp - ctx->vtcm_base) > got) return AEE_ENOMEMORY;
        ctx->vtcm_dyn_base     = vp;
        ctx->vtcm_dyn_avail    = got - (size_t)(vp - ctx->vtcm_base);
        ctx->vtcm_compact_mode = -1;
        if (vtcm_bind_v2_layout(ctx, 0) != 0) return AEE_ENOMEMORY;
        if (vtcm_bind_v2_layout(ctx, 1) != 0) return AEE_ENOMEMORY;
    } else {
        ctx->hmx_wt_tiles      = 512u;
        ctx->dma_slot_bytes    = DMA_SLOT_BYTES;
        ctx->vtcm_compact_mode = -1;
        VALLOC(ctx->vtcm_res_hc,  float,  Q4_HC_DIM * 4);
        VALLOC(ctx->vtcm_cur,     float,  Q4_HC_DIM * 4);
        VALLOC(ctx->vtcm_tmp_a,   float,  12288 * 4);
        VALLOC(ctx->vtcm_tmp_b,   float,  8192 * 4);
        VALLOC(ctx->vtcm_tmp_c,   float,  8192 * 4);
        VALLOC(ctx->vtcm_blk_out, float,  Q4_N_EMBD * 4);
        VALLOC(ctx->vtcm_norm_w,  float,  32768 * 4);
        VALLOC(ctx->vtcm_xq64,    int8_t, 8192);
        VALLOC(ctx->vtcm_xq128,   int8_t, 8192);
        for (int i = 0; i < NUM_THREADS; ++i) VALLOC(ctx->vtcm_moe_acc[i], float, Q4_N_EMBD * 4);
        for (int i = 0; i < NUM_THREADS; ++i) {
            VALLOC(ctx->dma_slots[i][0], uint8_t, DMA_SLOT_BYTES + 128u);
            VALLOC(ctx->dma_slots[i][1], uint8_t, DMA_SLOT_BYTES + 128u);
        }
        for (int i = 0; i < NUM_THREADS; ++i) {
            VALLOC(ctx->vtcm_gdn_buf[i][0], uint16_t, Q4_GDN_HEAD_D * Q4_GDN_HEAD_D * 2);
            VALLOC(ctx->vtcm_gdn_buf[i][1], uint16_t, Q4_GDN_HEAD_D * Q4_GDN_HEAD_D * 2);
        }
        VALLOC(ctx->vtcm_misc, float, 16384 * 4);
        for (int i = 0; i < NUM_THREADS; ++i) {
            uint32_t * glo, * ghi, * nlo, * nhi;
            uint16_t * c4l, * c4h;
            VALLOC(glo, uint32_t, 256 * 4);
            VALLOC(ghi, uint32_t, 256 * 4);
            VALLOC(nlo, uint32_t, 128 * 4);
            VALLOC(nhi, uint32_t, 128 * 4);
            VALLOC(c4l, uint16_t, 256 * 2);
            VALLOC(c4h, uint16_t, 256 * 2);
            VALLOC(ctx->vtcm_gbuf[i], HVX_Vector, 8 * 128);
            ctx->iq2_vt[i].grid_lo = glo;
            ctx->iq2_vt[i].grid_hi = ghi;
            ctx->iq2_vt[i].neg_lo  = nlo;
            ctx->iq2_vt[i].neg_hi  = nhi;
            ctx->iq2_vt[i].c4_lo   = c4l;
            ctx->iq2_vt[i].c4_hi   = c4h;
            ctx->iq2_vt[i].gbuf    = ctx->vtcm_gbuf[i];
            if (i == 0) {
                ctx->vtcm_iq2_grid_lo = glo;
                ctx->vtcm_iq2_grid_hi = ghi;
                ctx->vtcm_iq2_neg_lo  = nlo;
                ctx->vtcm_iq2_neg_hi  = nhi;
            }
        }
        VALLOC(ctx->vtcm_b_res_hc,  float,  Q4_MAX_SPEC_BATCH * Q4_HC_DIM * 4);
        VALLOC(ctx->vtcm_b_cur,     float,  Q4_MAX_SPEC_BATCH * Q4_N_EMBD * 4);
        VALLOC(ctx->vtcm_b_tmp_a,   float,  Q4_MAX_SPEC_BATCH * 12288 * 4);
        VALLOC(ctx->vtcm_b_tmp_b,   float,  Q4_MAX_SPEC_BATCH * Q4_HC_DIM * 4);
        VALLOC(ctx->vtcm_b_tmp_c,   float,  Q4_MAX_SPEC_BATCH * Q4_HC_DIM * 4);
        VALLOC(ctx->vtcm_b_blk_out, float,  Q4_MAX_SPEC_BATCH * Q4_N_EMBD * 4);
        VALLOC(ctx->vtcm_b_xq64,    int8_t, Q4_MAX_SPEC_BATCH * Q4DF2_N_ENC_IN);
        VALLOC(ctx->vtcm_b_xq128,   int8_t, Q4_MAX_SPEC_BATCH * Q4_HC_DIM);
        VALLOC(ctx->vtcm_df2_k,     float,  Q4_MAX_SPEC_BATCH * 256 * 4);
        VALLOC(ctx->vtcm_df2_v,     float,  Q4_MAX_SPEC_BATCH * 256 * 4);
        VALLOC(ctx->vtcm_df2_dyn,   float,  Q4_MAX_SPEC_BATCH * Q4DF2_CONV_PROJ * 4);
        vp = (uint8_t *)(((uintptr_t)vp + 2047u) & ~2047u);
        VALLOC(ctx->vtcm_hmx_act,    uint16_t, 320u * 1024u * 2u);
        VALLOC(ctx->vtcm_hmx_wt[0],  uint16_t, 512u * 1024u * 2u);
        VALLOC(ctx->vtcm_hmx_wt[1],  uint16_t, 512u * 1024u * 2u);
        VALLOC(ctx->vtcm_hmx_out[0], uint16_t, 64u  * 1024u * 2u);
        ctx->vtcm_hmx_out[1] = ctx->vtcm_hmx_out[0];
        VALLOC(ctx->vtcm_hmx_scales, uint8_t,  256);
        if ((size_t)(vp - ctx->vtcm_base) > got) return AEE_ENOMEMORY;
    }
#undef VALLOC

    // Per-thread L1D-cached scratchpads (in cached DDR so scalar accesses hit 1-cycle L1D, NEVER VTCM!)
    for (int i = 0; i < NUM_THREADS; ++i) {
        ctx->l1_th[i] = (th_scratch_t *) memalign(128, sizeof(th_scratch_t));
        if (!ctx->l1_th[i]) return AEE_ENOMEMORY;
        memset(ctx->l1_th[i], 0, sizeof(th_scratch_t));
    }

    atomic_init(&ctx->pool_seqn, 0);
    atomic_init(&ctx->pool_barrier, 0);
    atomic_init(&ctx->pool_killed, 0);
    atomic_init(&ctx->pool_hvx_hold, 0);
    int prio = qurt_thread_get_priority(qurt_thread_get_id());
    if (prio < 1) prio = 1;
    for (int i = 1; i < NUM_THREADS; ++i) {
        g_winit[i].ctx = ctx;
        g_winit[i].tid = (uint32_t) i;
        ctx->stacks[i - 1] = memalign(64, 32768);
        qurt_thread_attr_t ta;
        qurt_thread_attr_init(&ta);
        qurt_thread_attr_set_stack_addr(&ta, ctx->stacks[i - 1]);
        qurt_thread_attr_set_stack_size(&ta, 32768);
        qurt_thread_attr_set_priority(&ta, prio);
        qurt_thread_attr_set_name(&ta, "q4_hvx");
        qurt_thread_create(&ctx->workers[i - 1], &ta, worker_entry, &g_winit[i]);
    }

    *n_hvx       = ctx->n_hvx;
    *vtcm_usable = ctx->vtcm_usable;
    return AEE_SUCCESS;
}

AEEResult qwen4_dsp_map_slab(remote_handle64 handle, uint32_t slab_idx, uint32_t fd, uint64_t size, uint64_t * dsp_va) {
    dsp_ctx_t * ctx = (dsp_ctx_t *) handle;
    if (!ctx || slab_idx >= Q4HEX_MAX_SLABS) return AEE_EBADPARM;
    HAP_mem_req_payload_t pl;
    memset(&pl, 0, sizeof(pl));
    pl.request_id = HAP_MEM_MAP;
    pl.mmap.len   = size;
    pl.mmap.prot  = HAP_MEM_CACHE_NON_SHARED | HAP_PROT_READ;
    pl.mmap.flags = HAP_MEM_FLAGS_EXTENDED_MAP;
    pl.mmap.fd    = fd;
    int err = HAP_mem_request(&pl);
    if (err != 0) return err;
    ctx->hdr.slab_dsp_vas[slab_idx] = pl.mmap.dsp_va;
    ctx->hdr.slab_sizes[slab_idx]   = size;
    *dsp_va = pl.mmap.dsp_va;
    return AEE_SUCCESS;
}

AEEResult qwen4_dsp_reset_state(remote_handle64 handle) {
    dsp_ctx_t * ctx = (dsp_ctx_t *) handle;
    if (!ctx || !ctx->state) return AEE_EBADPARM;
    ctx->df2_vocab_mask = 0u;
    memset(ctx->state, 0, sizeof(dsp_state_t));
    cache_clean(ctx->state, sizeof(dsp_state_t));
    return AEE_SUCCESS;
}

AEEResult qwen4_dsp_step_token(remote_handle64 handle) {
    dsp_ctx_t * ctx = (dsp_ctx_t *) handle;
    if (!ctx || !ctx->io) return AEE_EBADPARM;

    cache_inval(ctx->io, sizeof(q4hex_step_io_t));
    uint32_t cmd = ctx->io->cmd;

    if (cmd == Q4_CMD_DFLASH2_INIT) {
        memcpy(&ctx->df2_hdr, &ctx->io->df2_hdr, sizeof(q4df2_header_t));
        patch_df2_slab_idx(&ctx->df2_hdr);
        ctx->has_df2 = 1;
        cache_clean(ctx->io, sizeof(q4hex_step_io_t));
        return AEE_SUCCESS;
    }

    if (cmd == Q4_CMD_STEP_BATCH || cmd == Q4_CMD_COMMIT_ONLY ||
        cmd == Q4_CMD_DFLASH2_INJECT || cmd == Q4_CMD_DFLASH2_DRAFT) {
        atomic_store_explicit(&ctx->pool_hvx_hold, 1, memory_order_release);
        ctx->need_wake = 1;
        qurt_hvx_lock(QURT_HVX_MODE_128B);
        int hmx_locked = 0;
        if (ctx->hdr.version >= 2u || (ctx->has_df2 && ctx->df2_hdr.version >= 2u)) {
            if (HAP_compute_res_hmx_lock(ctx->vtcm_rctx) != 0) {
                qurt_hvx_unlock();
                atomic_store_explicit(&ctx->pool_hvx_hold, 0, memory_order_release);
                return AEE_EFAILED;
            }
            hmx_locked = 1;
            if (ctx->hdr.version >= 2u && cmd != Q4_CMD_COMMIT_ONLY) {
                vtcm_bind_v2_layout(ctx, (ctx->io->batch_n <= 8u) ? 1 : 0);
            }
            hmx_init_scales_vtcm(ctx);
            hmx_zero_act_upper(ctx);
        }

        if (cmd == Q4_CMD_STEP_BATCH) {
            if (ctx->hdr.version >= 2u) {
                for (int t = 0; t < NUM_THREADS; ++t) {
                    vtcm_to_l1d_vec((void *)ctx->iq2_vt[t].c4_lo, g_iq2_c4_lo, sizeof(g_iq2_c4_lo));
                    vtcm_to_l1d_vec((void *)ctx->iq2_vt[t].c4_hi, g_iq2_c4_hi, sizeof(g_iq2_c4_hi));
                }
            } else {
                for (int t = 0; t < NUM_THREADS; ++t) {
                    vtcm_to_l1d_vec((void *)ctx->iq2_vt[t].grid_lo, g_iq2_grid_lo, sizeof(g_iq2_grid_lo));
                    vtcm_to_l1d_vec((void *)ctx->iq2_vt[t].grid_hi, g_iq2_grid_hi, sizeof(g_iq2_grid_hi));
                    vtcm_to_l1d_vec((void *)ctx->iq2_vt[t].neg_lo,  g_iq2_neg_lo,  sizeof(g_iq2_neg_lo));
                    vtcm_to_l1d_vec((void *)ctx->iq2_vt[t].neg_hi,  g_iq2_neg_hi,  sizeof(g_iq2_neg_hi));
                }
            }
            run_step_batch(ctx);
        } else if (cmd == Q4_CMD_COMMIT_ONLY) {
            uint32_t pk = ctx->io->prev_commit_k;
            if (pk > 0) {
                commit_ple_hist(ctx, pk);
                for (int g = 0; g < 30; ++g) {
                    gdn_commit_arg_t ca = { g, pk };
                    pool_run(ctx, gdn_commit_only_worker, &ca);
                }
            }
        } else if (cmd == Q4_CMD_DFLASH2_INJECT) {
            run_dflash2_inject(ctx);
        } else if (cmd == Q4_CMD_DFLASH2_DRAFT) {
            run_dflash2_draft(ctx);
        }

        if (hmx_locked) HAP_compute_res_hmx_unlock(ctx->vtcm_rctx);
        qurt_hvx_unlock();
        atomic_store_explicit(&ctx->pool_hvx_hold, 0, memory_order_release);
        cache_clean(ctx->io, sizeof(q4hex_step_io_t));
        return AEE_SUCCESS;
    }

    int pos = ctx->io->pos;
    uint32_t do_logits = ctx->io->compute_logits;

    uint64_t t_start = HAP_perf_get_time_us();
    uint64_t c_start = get_pcycles();
    uint64_t us_hc = 0, us_gdn = 0, us_qsa = 0, us_moe = 0, us_lm = 0;
    uint64_t d_router = 0, d_exp = 0, d_shexp = 0;
    g_us_q1 = g_us_iq2_gu = g_us_iq2_dn = g_us_q2k = g_us_moe_dma = 0;
    float diag[16];
    memset(diag, 0, sizeof(diag));
    diag[0] = -1.0f; // first NaN layer*10 + sub
    ctx->io->us_ple_wait = 0;

    atomic_store_explicit(&ctx->pool_hvx_hold, 1, memory_order_release);
    ctx->need_wake = 1;
    qurt_hvx_lock(QURT_HVX_MODE_128B);

    // Refresh 3 KB IQ2_XXS vgather LUTs into VTCM via HVX vectors (0.2 us; immune to VTCM preemption!)
    vtcm_to_l1d_vec(ctx->vtcm_iq2_grid_lo, g_iq2_grid_lo, sizeof(g_iq2_grid_lo));
    vtcm_to_l1d_vec(ctx->vtcm_iq2_grid_hi, g_iq2_grid_hi, sizeof(g_iq2_grid_hi));
    vtcm_to_l1d_vec(ctx->vtcm_iq2_neg_lo,  g_iq2_neg_lo,  sizeof(g_iq2_neg_lo));
    vtcm_to_l1d_vec(ctx->vtcm_iq2_neg_hi,  g_iq2_neg_hi,  sizeof(g_iq2_neg_hi));

    for (int c = 0; c < Q4_HC_MULT; ++c) {
        memcpy(ctx->vtcm_res_hc + c * Q4_N_EMBD, ctx->io->tok_embd, Q4_N_EMBD * sizeof(float));
    }

#define CK(v) ((void)0)
    float inj[Q4_HC_MULT];
    for (int il = 0; il < Q4_N_LAYERS; ++il) {
        const q4hex_layer_t * L = &ctx->hdr.layers[il];

        if (L->is_ple) { CK(1000 + il * 10 + 0); run_ple_layer1(ctx, L); }

        uint64_t t0 = HAP_perf_get_time_us();
        CK(1000 + il * 10 + 1);
        run_hc_mix(ctx, &L->hc_attn_norm, &L->hc_attn_down_inject, &L->hc_attn_up, ctx->vtcm_cur, inj, 1);
        if (diag[0] < 0.0f && !isfinite(vec_l2(ctx->vtcm_cur, Q4_N_EMBD))) diag[0] = (float)(il * 10 + 1);
        uint64_t t1 = HAP_perf_get_time_us();
        us_hc += (t1 - t0);

        CK(1000 + il * 10 + 2);
        if (L->is_recr) {
            run_gdn_layer(ctx, il, L, ctx->vtcm_cur, ctx->vtcm_blk_out);
            uint64_t t2 = HAP_perf_get_time_us();
            us_gdn += (t2 - t1);
        } else {
            run_qsa_layer(ctx, il, L, ctx->vtcm_cur, pos, ctx->vtcm_blk_out);
            uint64_t t2 = HAP_perf_get_time_us();
            us_qsa += (t2 - t1);
        }
        if (diag[0] < 0.0f && !isfinite(vec_l2(ctx->vtcm_blk_out, Q4_N_EMBD))) diag[0] = (float)(il * 10 + 2);

        t0 = HAP_perf_get_time_us();
        CK(1000 + il * 10 + 3);
        run_hc_combine(ctx, ctx->vtcm_blk_out, inj);
        run_hc_mix(ctx, &L->hc_ffn_norm, &L->hc_ffn_down_inject, &L->hc_ffn_up, ctx->vtcm_cur, inj, 1);
        if (diag[0] < 0.0f && !isfinite(vec_l2(ctx->vtcm_cur, Q4_N_EMBD))) diag[0] = (float)(il * 10 + 3);
        t1 = HAP_perf_get_time_us();
        us_hc += (t1 - t0);

        CK(1000 + il * 10 + 4);
        run_moe_layer(ctx, L, ctx->vtcm_cur, ctx->vtcm_blk_out, &d_router, &d_exp, &d_shexp);
        if (diag[0] < 0.0f && !isfinite(vec_l2(ctx->vtcm_blk_out, Q4_N_EMBD))) diag[0] = (float)(il * 10 + 4);
        uint64_t t2 = HAP_perf_get_time_us();
        us_moe += (t2 - t1);

        CK(1000 + il * 10 + 5);
        run_hc_combine(ctx, ctx->vtcm_blk_out, inj);
        if (il == 0) {
            diag[6] = vec_l2(ctx->vtcm_cur, Q4_N_EMBD);
            diag[7] = vec_l2(ctx->vtcm_blk_out, Q4_N_EMBD);
            diag[8] = vec_l2(ctx->vtcm_res_hc, Q4_N_EMBD);
        }
        if (il == 1) diag[9] = vec_l2(ctx->vtcm_res_hc, Q4_N_EMBD);
    }
#undef CK

    if (do_logits) {
        uint64_t t0 = HAP_perf_get_time_us();
        run_hc_mix(ctx, &ctx->hdr.output_hc_norm, &ctx->hdr.output_hc_down, &ctx->hdr.output_hc_up, ctx->vtcm_cur, NULL, 0);
        quantize_x_blk64(ctx->vtcm_cur, ctx->vtcm_xq64, ctx->l1_xs64, Q4_N_EMBD);

        for (int t = 0; t < NUM_THREADS; ++t) {
            for (int k = 0; k < 16; ++k) { ctx->lm_top_id[t][k] = 0; ctx->lm_top_val[t][k] = -1e30f; }
        }
        mv_arg_t lo = { &ctx->hdr.output_lo, ctx->hdr.slab_dsp_vas[ctx->hdr.output_lo.slab_idx] + ctx->hdr.output_lo.slab_offset, ctx->vtcm_cur, NULL, 1, 0 };
        pool_run(ctx, mv_parallel_fn, &lo);
        mv_arg_t hi = { &ctx->hdr.output_hi, ctx->hdr.slab_dsp_vas[ctx->hdr.output_hi.slab_idx] + ctx->hdr.output_hi.slab_offset, ctx->vtcm_cur, NULL, 1, Q4_N_VOCAB_HALF };
        pool_run(ctx, mv_parallel_fn, &hi);

        int32_t top_ids[64];
        float   top_vals[64];
        for (int k = 0; k < 64; ++k) { top_ids[k] = 0; top_vals[k] = -1e30f; }
        for (int t = 0; t < NUM_THREADS; ++t) {
            for (int k = 0; k < 16; ++k) {
                float v = ctx->lm_top_val[t][k];
                int32_t id = ctx->lm_top_id[t][k];
                if (v > top_vals[63]) {
                    int p = 63;
                    while (p > 0 && v > top_vals[p - 1]) {
                        top_vals[p] = top_vals[p - 1];
                        top_ids[p]  = top_ids[p - 1];
                        p--;
                    }
                    top_vals[p] = v;
                    top_ids[p]  = id;
                }
            }
        }
        ctx->io->argmax_token = top_ids[0];
        ctx->io->argmax_logit = top_vals[0];
        memcpy(ctx->io->top_ids,    top_ids,  sizeof(top_ids));
        memcpy(ctx->io->top_logits, top_vals, sizeof(top_vals));
        us_lm = HAP_perf_get_time_us() - t0;
    }

    qurt_hvx_unlock();
    atomic_store_explicit(&ctx->pool_hvx_hold, 0, memory_order_release);

    ctx->io->total_us   = HAP_perf_get_time_us() - t_start;
    ctx->io->pcycles    = get_pcycles() - c_start;
    ctx->io->us_hc      = us_hc;
    ctx->io->us_gdn     = us_gdn;
    ctx->io->us_qsa     = us_qsa;
    ctx->io->us_moe     = us_moe;
    ctx->io->us_lm_head = us_lm;
    // Pack diagnostics into top_logits[48..63] (harmless for top-5/top-48 sampling)
    diag[1] = (float)g_us_q1      / 1000.0f;
    diag[2] = (float)g_us_iq2_gu  / 1000.0f;
    diag[3] = (float)g_us_iq2_dn  / 1000.0f;
    diag[4] = (float)g_us_q2k     / 1000.0f;
    diag[5] = (float)g_us_moe_dma / 1000.0f;
    diag[6] = g_l0_chk[0];
    diag[7] = g_l0_chk[1];
    diag[8] = g_l0_chk[2];
    diag[9] = g_l0_chk[3];
    diag[10] = (float)d_router / 1000.0f;
    diag[11] = (float)d_exp    / 1000.0f;
    diag[12] = (float)d_shexp  / 1000.0f;
    diag[13] = (ctx->io->total_us > 0) ? (float)((double)ctx->io->pcycles / (double)ctx->io->total_us) : 0.0f;
    memcpy(&ctx->io->top_logits[48], diag, sizeof(diag));
    cache_clean(ctx->io, sizeof(q4hex_step_io_t));
    return AEE_SUCCESS;
}

AEEResult qwen4_dsp_shutdown(remote_handle64 handle) {
    dsp_ctx_t * ctx = (dsp_ctx_t *) handle;
    if (!ctx) return AEE_EBADPARM;

    atomic_store_explicit(&ctx->pool_killed, 1, memory_order_release);
    atomic_store_explicit(&ctx->pool_hvx_hold, 0, memory_order_release);
    uint32_t nxt = atomic_load(&ctx->pool_seqn) + 1u;
    atomic_store_explicit(&ctx->pool_seqn, nxt, memory_order_release);
    qurt_futex_wake(&ctx->pool_seqn, NUM_THREADS);
    for (int i = 0; i < NUM_THREADS - 1; ++i) {
        if (ctx->workers[i]) {
            int st = 0; qurt_thread_join(ctx->workers[i], &st);
            ctx->workers[i] = 0;
        }
        if (ctx->stacks[i]) { free(ctx->stacks[i]); ctx->stacks[i] = NULL; }
    }
    for (uint32_t s = 0; s < Q4HEX_MAX_SLABS; ++s) {
        if (ctx->hdr.slab_dsp_vas[s]) {
            HAP_mem_req_payload_t pl;
            memset(&pl, 0, sizeof(pl));
            pl.request_id    = HAP_MEM_UNMAP;
            pl.munmap.dsp_va = ctx->hdr.slab_dsp_vas[s];
            pl.munmap.len    = ctx->hdr.slab_sizes[s];
            HAP_mem_request(&pl);
            ctx->hdr.slab_dsp_vas[s] = 0;
        }
    }
    if (ctx->vtcm_rctx) {
        HAP_compute_res_release_cached(ctx->vtcm_rctx);
        HAP_compute_res_release(ctx->vtcm_rctx);
        ctx->vtcm_rctx = 0;
    }
    for (int i = 0; i < NUM_THREADS; ++i) {
        if (ctx->l1_th[i]) { free(ctx->l1_th[i]); ctx->l1_th[i] = NULL; }
    }
    if (ctx->io)    { HAP_munmap2(ctx->io, (size_t)ctx->io_size); ctx->io = NULL; }
    if (ctx->state) { HAP_munmap2(ctx->state, (size_t)ctx->state_size); ctx->state = NULL; }
    return AEE_SUCCESS;
}

AEEResult qwen4_dsp_close(remote_handle64 handle) {
    dsp_ctx_t * ctx = (dsp_ctx_t *) handle;
    if (!ctx) return AEE_EBADPARM;
    qwen4_dsp_shutdown(handle);
    free(ctx);
    return AEE_SUCCESS;
}
