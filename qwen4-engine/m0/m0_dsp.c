// Bare-metal Hexagon v81 M0 DSP Skel:
// - 8 MB VTCM single-page allocation + HMX ownership
// - Full DCVS v3 BURST + DDR perf mode + HVX + HMX v2 MAX clock
// - 40-bit Extended Mmap (HAP_MEM_FLAGS_EXTENDED_MAP)
// - Multi-threaded 40-bit DMA64 (dma_descriptor_2d with src_upper) DDR -> VTCM bandwidth bench
// - Multi-threaded HVX vrmpy (INT8 dot-product) throughput bench
// - HMX 32x32 FP16 matrix tile throughput bench
// - PMU hardware cycle & event counter readout (c15:14 + upmucnt0..3)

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
#include <stdatomic.h>

#include "qwen4_m0.h"

#define VLEN 128
#define HMX_TILE_BYTES 2048
#define MAX_THREADS 8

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
} __attribute__((aligned(64))) m0_dma_desc_2d;

static inline void m0_dmstart(void * desc) {
    asm volatile(" release(%0):at" : : "r"(desc));
    asm volatile(" dmstart(%0)" : : "r"(desc));
}

static inline void m0_dmlink(void * cur, void * next) {
    asm volatile(" release(%0):at" : : "r"(next));
    asm volatile(" dmlink(%0, %1)" : : "r"(cur), "r"(next));
}

static inline unsigned int m0_dmwait(void) {
    unsigned int ret = 0;
    asm volatile(" %0 = dmwait" : "=r"(ret) : : "memory");
    return ret;
}

static inline uint64_t m0_get_pcycles(void) {
    uint64_t c = 0;
    asm volatile(" %0 = c15:14" : "=r"(c));
    return c;
}

static inline void m0_read_pmu4(uint32_t out[4]) {
    asm volatile("%0 = upmucnt0" : "=r"(out[0]));
    asm volatile("%0 = upmucnt1" : "=r"(out[1]));
    asm volatile("%0 = upmucnt2" : "=r"(out[2]));
    asm volatile("%0 = upmucnt3" : "=r"(out[3]));
}

typedef struct {
    uint8_t * vtcm_base;
    uint64_t  vtcm_usable;
    uint32_t  vtcm_rctx;
    uint32_t  hw_threads;
    uint32_t  hw_nhvx;
    int       burst_set;
} m0_ctx_t;

AEEResult qwen4_m0_open(const char * uri, remote_handle64 * handle) {
    (void) uri;
    m0_ctx_t * ctx = (m0_ctx_t *) calloc(1, sizeof(m0_ctx_t));
    if (!ctx) return AEE_ENOMEMORY;
    *handle = (remote_handle64) ctx;
    return AEE_SUCCESS;
}

AEEResult qwen4_m0_shutdown(remote_handle64 handle) {
    m0_ctx_t * ctx = (m0_ctx_t *) handle;
    if (!ctx) return AEE_EBADPARM;
    if (ctx->vtcm_rctx) {
        HAP_compute_res_release_cached(ctx->vtcm_rctx);
        HAP_compute_res_release(ctx->vtcm_rctx);
        ctx->vtcm_rctx = 0;
        ctx->vtcm_base = NULL;
    }
    return AEE_SUCCESS;
}

AEEResult qwen4_m0_close(remote_handle64 handle) {
    m0_ctx_t * ctx = (m0_ctx_t *) handle;
    if (!ctx) return AEE_EBADPARM;
    qwen4_m0_shutdown(handle);
    free(ctx);
    return AEE_SUCCESS;
}

static int m0_vtcm_release_cb(unsigned int rctx, void * state) {
    (void) rctx; (void) state;
    return 0;
}

AEEResult qwen4_m0_init_burst(
        remote_handle64 handle,
        uint32_t * n_threads,
        uint32_t * n_hvx,
        uint64_t * vtcm_total,
        uint64_t * vtcm_avail,
        uint64_t * vtcm_usable,
        uint64_t * vtcm_ptr_lo) {
    m0_ctx_t * ctx = (m0_ctx_t *) handle;
    if (!ctx) return AEE_EBADPARM;

    qurt_sysenv_max_hthreads_t hw_th;
    qurt_sysenv_get_max_hw_threads(&hw_th);
    ctx->hw_threads = hw_th.max_hthreads;
    ctx->hw_nhvx = (qurt_hvx_get_units() >> 8) & 0xFF;

    unsigned int vtot = 8 * 1024 * 1024;
    unsigned int vav  = 0;
    compute_res_vtcm_page_t tot_lay, av_lay;
    HAP_compute_res_query_VTCM(0, &vtot, &tot_lay, &vav, &av_lay);

    // Acquire full VTCM + HMX (with release callback, cache_mode=1)
    compute_res_attr_t attr;
    HAP_compute_res_attr_init(&attr);
    HAP_compute_res_attr_set_serialize(&attr, 0);
    HAP_compute_res_attr_set_cache_mode(&attr, 1);
    HAP_compute_res_attr_set_vtcm_param_v2(&attr, vtot, vtot, vtot);
    HAP_compute_res_attr_set_release_callback(&attr, m0_vtcm_release_cb, (void *) ctx);
    HAP_compute_res_attr_set_hmx_param(&attr, 1);

    uint32_t rctx = HAP_compute_res_acquire(&attr, 1000000);
    if (!rctx) {
        FARF(ERROR, "m0: HAP_compute_res_acquire failed for %u bytes VTCM", vtot);
        return AEE_ENOMEMORY;
    }
    void * vptr = NULL;
    unsigned int got_sz = 0;
    if (HAP_compute_res_attr_get_vtcm_ptr_v2(&attr, &vptr, &got_sz) != 0 || got_sz < 4096) {
        HAP_compute_res_release(rctx);
        return AEE_ENOMEMORY;
    }
    ctx->vtcm_rctx   = rctx;
    ctx->vtcm_base   = (uint8_t *) vptr;
    ctx->vtcm_usable = (uint64_t)((got_sz - 128) & ~127u);

    // Power burst mode
    HAP_power_request_t req;
    memset(&req, 0, sizeof(req));
    req.type    = HAP_power_set_apptype;
    req.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS;
    HAP_power_set((void *) ctx, &req);

    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_DCVS_v3;
    req.dcvs_v3.set_dcvs_enable           = TRUE;
    req.dcvs_v3.dcvs_enable               = FALSE;
    req.dcvs_v3.set_bus_params            = TRUE;
    req.dcvs_v3.bus_params.min_corner     = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.bus_params.max_corner     = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.bus_params.target_corner  = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.set_core_params           = TRUE;
    req.dcvs_v3.core_params.min_corner    = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.core_params.max_corner    = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.set_sleep_disable         = TRUE;
    req.dcvs_v3.sleep_disable             = TRUE;
#if (__HEXAGON_ARCH__ >= 79)
    HAP_set_dcvs_v3_protected_bus_corners(&req, 1);
    HAP_set_ddr_perf_mode(&req, 1);
#endif
    HAP_power_set((void *) ctx, &req);

    memset(&req, 0, sizeof(req));
    req.type         = HAP_power_set_HVX;
    req.hvx.power_up = TRUE;
    HAP_power_set((void *) ctx, &req);

    memset(&req, 0, sizeof(req));
    req.type                 = HAP_power_set_HMX_v2;
    req.hmx_v2.set_power     = TRUE;
    req.hmx_v2.power_up      = TRUE;
    req.hmx_v2.set_clock     = TRUE;
    req.hmx_v2.min_corner    = HAP_DCVS_EXP_VCORNER_MAX;
    req.hmx_v2.max_corner    = HAP_DCVS_EXP_VCORNER_MAX;
    req.hmx_v2.target_corner = HAP_DCVS_EXP_VCORNER_MAX;
    req.hmx_v2.perf_mode     = HAP_CLK_PERF_HIGH;
    HAP_power_set((void *) ctx, &req);

    // Acquire cached VTCM+HMX AFTER HMX power-up
    int cerr = HAP_compute_res_acquire_cached(ctx->vtcm_rctx, 10000000u);
    if (cerr != 0) {
        FARF(ERROR, "m0: HAP_compute_res_acquire_cached failed err=0x%x", (unsigned) cerr);
        return cerr;
    }

    // Configure PMU counters: 0x03 (committed pkt), 0x05 (HVX pkt), 0x26 (L2 miss), 0x45 (DMA/axi)
    uint32_t evtcfg = (0x03u) | (0x05u << 8) | (0x26u << 16) | (0x45u << 24);
    qurt_pmu_set(QURT_PMUCFG, 0);
    qurt_pmu_set(QURT_PMUEVTCFG, evtcfg);
    qurt_pmu_set(QURT_PMUEVTCFG1, 0);
    qurt_pmu_enable(1);

    ctx->burst_set = 1;
    *n_threads   = ctx->hw_threads;
    *n_hvx       = ctx->hw_nhvx;
    *vtcm_total  = vtot;
    *vtcm_avail  = vav;
    *vtcm_usable = ctx->vtcm_usable;
    *vtcm_ptr_lo = (uint64_t)(uintptr_t) ctx->vtcm_base;
    return AEE_SUCCESS;
}

AEEResult qwen4_m0_map_ext(remote_handle64 handle, uint32_t fd, uint64_t size, uint32_t extended, uint64_t * dsp_va) {
    (void) handle;
    *dsp_va = 0;
    if (extended) {
        HAP_mem_req_payload_t payload;
        memset(&payload, 0, sizeof(payload));
        payload.request_id = HAP_MEM_MAP;
        payload.mmap.len   = size;
        payload.mmap.prot  = HAP_MEM_CACHE_NON_SHARED | HAP_PROT_READ;
        payload.mmap.flags = HAP_MEM_FLAGS_EXTENDED_MAP;
        payload.mmap.fd    = fd;
        int err = HAP_mem_request(&payload);
        if (err != 0) {
            FARF(ERROR, "m0: HAP_mem_request EXTENDED_MAP failed err=0x%x fd=%u size=%llu", err, fd, (unsigned long long)size);
            return err;
        }
        *dsp_va = payload.mmap.dsp_va;
        return AEE_SUCCESS;
    }
    void * va = HAP_mmap2(NULL, (size_t) size, HAP_PROT_READ | HAP_PROT_WRITE, 0, fd, 0);
    if (va == NULL || va == (void *)-1) {
        return AEE_EFAILED;
    }
    *dsp_va = (uint64_t)(uintptr_t) va;
    return AEE_SUCCESS;
}

AEEResult qwen4_m0_unmap_ext(remote_handle64 handle, uint64_t dsp_va, uint64_t size, uint32_t extended) {
    (void) handle;
    if (extended) {
        HAP_mem_req_payload_t payload;
        memset(&payload, 0, sizeof(payload));
        payload.request_id    = HAP_MEM_UNMAP;
        payload.munmap.dsp_va = dsp_va;
        payload.munmap.len    = size;
        return HAP_mem_request(&payload);
    }
    HAP_munmap2((void *)(uintptr_t) dsp_va, (size_t) size);
    return AEE_SUCCESS;
}

// --- Multi-threaded DMA64 worker ---
typedef struct {
    uint64_t src_base;
    uint64_t buf_size;
    uint8_t * vtcm_slot;
    uint32_t chunk_bytes;
    uint32_t iters;
    uint32_t tid;
    uint32_t n_threads;
    uint32_t checksum;
    atomic_uint * start_barrier;
} dma_worker_arg_t;

static void dma_worker_fn(void * arg) {
    dma_worker_arg_t * a = (dma_worker_arg_t *) arg;
    // Double-buffered 2D descriptors in stack/aligned memory (64-byte aligned)
    m0_dma_desc_2d descs[2] __attribute__((aligned(64)));
    memset(descs, 0, sizeof(descs));

    uint64_t slice_size = (a->buf_size / a->n_threads) & ~((uint64_t) a->chunk_bytes - 1);
    if (slice_size < a->chunk_bytes) slice_size = a->chunk_bytes;
    uint64_t my_src_base = a->src_base + a->tid * slice_size;
    uint32_t n_chunks = (uint32_t)(slice_size / a->chunk_bytes);

    // Split chunk into rows of 65536 bytes (or chunk_bytes if <= 65536) for 2D DMA64
    uint32_t row_sz = (a->chunk_bytes >= 65536) ? 65536 : a->chunk_bytes;
    uint32_t nrows  = a->chunk_bytes / row_sz;

    atomic_fetch_add(a->start_barrier, 1);
    while (atomic_load(a->start_barrier) < a->n_threads) {
        asm volatile(" pause(#64)");
    }

    uint32_t sum = 0;
    for (uint32_t it = 0; it < a->iters; ++it) {
        int started = 0;
        for (uint32_t c = 0; c < n_chunks; ++c) {
            uint32_t slot = c & 1u;
            uint64_t saddr = my_src_base + (uint64_t) c * a->chunk_bytes;
            uint64_t daddr = (uint64_t)(uintptr_t)(a->vtcm_slot + slot * a->chunk_bytes);

            m0_dma_desc_2d * d = &descs[slot];
            d->next       = NULL;
            d->dst_stride = row_sz;
            d->desc_size  = 1; // 2D
            d->dst_comp   = 0;
            d->src_comp   = 0;
            d->dst_bypass = 1;
            d->src_bypass = 1;
            d->order      = 0;
            d->done       = 0;
            d->src        = (uint32_t)(saddr & 0xFFFFFFFFULL);
            d->dst        = (uint32_t)(daddr & 0xFFFFFFFFULL);
            d->desc_type  = ((saddr >> 32) || (daddr >> 32)) ? 10 : 9; // v81: 10 = 2D 40-bit, 9 = 2D 24-bit
            d->src_upper  = (uint32_t)((saddr >> 32) & 0xFFu);
            d->dst_upper  = (uint32_t)((daddr >> 32) & 0xFFu);
            d->allocation = 0;
            d->reserved0  = 0;
            d->transform  = 0;
            d->row_size   = row_sz;
            d->nrows_lo   = nrows & 0xFFu;
            d->nrows_hi   = (nrows >> 8) & 0xFFu;
            d->src_stride = row_sz;
            d->offset     = 0;
            d->reserved1  = 0;

            if (!started) {
                m0_dmstart(d);
                started = 1;
            } else {
                m0_dmlink(&descs[slot ^ 1u], d);
                // Wait for previous descriptor before reusing its slot next loop
                while (!descs[slot ^ 1u].done) {
                    unsigned int st;
                    asm volatile(" %0 = dmpoll" : "=r"(st) : : "memory");
                    (void) st;
                }
            }
        }
        m0_dmwait();
        sum += ((volatile uint32_t *) a->vtcm_slot)[0];
    }
    a->checksum = sum;
}

AEEResult qwen4_m0_bench_dma(
        remote_handle64 handle,
        uint64_t dsp_va,
        uint64_t buf_size,
        uint32_t chunk_bytes,
        uint32_t iters,
        uint32_t n_threads,
        uint64_t * time_us,
        uint64_t * pcycles,
        uint32_t * pmu0,
        uint32_t * pmu1,
        uint32_t * pmu2,
        uint32_t * pmu3,
        uint32_t * checksum) {
    m0_ctx_t * ctx = (m0_ctx_t *) handle;
    if (!ctx || !ctx->vtcm_base || dsp_va == 0) return AEE_EBADPARM;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > MAX_THREADS) n_threads = MAX_THREADS;
    if (n_threads > ctx->hw_threads) n_threads = ctx->hw_threads;

    // Ensure 2*chunk_bytes per thread fits in VTCM
    while ((uint64_t) n_threads * 2ULL * chunk_bytes > ctx->vtcm_usable && chunk_bytes > 4096) {
        chunk_bytes >>= 1;
    }

    dma_worker_arg_t args[MAX_THREADS];
    qurt_thread_t ths[MAX_THREADS];
    void * stacks[MAX_THREADS];
    atomic_uint barrier = 0;

    int prio = qurt_thread_get_priority(qurt_thread_get_id());
    if (prio < 1) prio = 1;

    uint32_t p_before[4], p_after[4];
    m0_read_pmu4(p_before);
    uint64_t t0 = HAP_perf_get_time_us();
    uint64_t c0 = m0_get_pcycles();

    for (uint32_t i = 0; i < n_threads; ++i) {
        args[i].src_base      = dsp_va;
        args[i].buf_size      = buf_size;
        args[i].vtcm_slot     = ctx->vtcm_base + (size_t) i * 2u * chunk_bytes;
        args[i].chunk_bytes   = chunk_bytes;
        args[i].iters         = iters;
        args[i].tid           = i;
        args[i].n_threads     = n_threads;
        args[i].checksum      = 0;
        args[i].start_barrier = &barrier;
        stacks[i] = NULL;
    }

    for (uint32_t i = 1; i < n_threads; ++i) {
        stacks[i] = memalign(64, 16384);
        qurt_thread_attr_t attr;
        qurt_thread_attr_init(&attr);
        qurt_thread_attr_set_stack_addr(&attr, stacks[i]);
        qurt_thread_attr_set_stack_size(&attr, 16384);
        qurt_thread_attr_set_priority(&attr, prio);
        qurt_thread_attr_set_name(&attr, "m0_dma");
        qurt_thread_create(&ths[i], &attr, dma_worker_fn, &args[i]);
    }

    dma_worker_fn(&args[0]);

    for (uint32_t i = 1; i < n_threads; ++i) {
        int st = 0;
        qurt_thread_join(ths[i], &st);
        free(stacks[i]);
    }

    uint64_t c1 = m0_get_pcycles();
    uint64_t t1 = HAP_perf_get_time_us();
    m0_read_pmu4(p_after);

    uint32_t csum = 0;
    for (uint32_t i = 0; i < n_threads; ++i) csum ^= args[i].checksum;

    *time_us  = t1 - t0;
    *pcycles  = c1 - c0;
    *pmu0     = p_after[0] - p_before[0];
    *pmu1     = p_after[1] - p_before[1];
    *pmu2     = p_after[2] - p_before[2];
    *pmu3     = p_after[3] - p_before[3];
    *checksum = csum;
    return AEE_SUCCESS;
}

// --- Multi-threaded HVX INT8 vrmpy throughput bench ---
typedef struct {
    uint8_t * vtcm_slot;
    uint32_t vecs;
    uint32_t iters;
    uint32_t tid;
    uint32_t n_threads;
    uint32_t checksum;
    uint64_t t_us;
    uint64_t pcyc;
    atomic_uint * barrier;
} hvx_worker_arg_t;

static void hvx_worker_fn(void * arg) {
    hvx_worker_arg_t * a = (hvx_worker_arg_t *) arg;
    qurt_hvx_lock(QURT_HVX_MODE_128B);

    HVX_Vector * buf_a = (HVX_Vector *) a->vtcm_slot;
    HVX_Vector * buf_b = buf_a + a->vecs;
    HVX_Vector acc0 = Q6_V_vzero();
    HVX_Vector acc1 = Q6_V_vzero();
    HVX_Vector acc2 = Q6_V_vzero();
    HVX_Vector acc3 = Q6_V_vzero();

    HVX_Vector seed = Q6_Vb_vsplat_R((int8_t)(a->tid + 3));
    for (uint32_t i = 0; i < a->vecs; ++i) {
        buf_a[i] = seed;
        buf_b[i] = Q6_Vb_vsplat_R((int8_t)((i & 7) + 1));
    }

    atomic_fetch_add(a->barrier, 1);
    while (atomic_load(a->barrier) < a->n_threads) {
        asm volatile(" pause(#64)");
    }

    uint64_t t0 = HAP_perf_get_time_us();
    uint64_t c0 = m0_get_pcycles();
    for (uint32_t it = 0; it < a->iters; ++it) {
        for (uint32_t i = 0; i + 3 < a->vecs; i += 4) {
            acc0 = Q6_Vw_vrmpyacc_VwVbVb(acc0, buf_a[i + 0], buf_b[i + 0]);
            acc1 = Q6_Vw_vrmpyacc_VwVbVb(acc1, buf_a[i + 1], buf_b[i + 1]);
            acc2 = Q6_Vw_vrmpyacc_VwVbVb(acc2, buf_a[i + 2], buf_b[i + 2]);
            acc3 = Q6_Vw_vrmpyacc_VwVbVb(acc3, buf_a[i + 3], buf_b[i + 3]);
        }
    }
    uint64_t c1 = m0_get_pcycles();
    uint64_t t1 = HAP_perf_get_time_us();
    a->t_us = t1 - t0;
    a->pcyc = c1 - c0;

    HVX_Vector tot = Q6_Vw_vadd_VwVw(Q6_Vw_vadd_VwVw(acc0, acc1), Q6_Vw_vadd_VwVw(acc2, acc3));
    buf_a[0] = tot;
    a->checksum = ((volatile uint32_t *) buf_a)[0];
    qurt_hvx_unlock();
}

AEEResult qwen4_m0_bench_hvx(
        remote_handle64 handle,
        uint32_t n_threads,
        uint32_t vecs_per_thread,
        uint32_t iters,
        uint64_t * time_us,
        uint64_t * pcycles,
        uint32_t * checksum) {
    m0_ctx_t * ctx = (m0_ctx_t *) handle;
    if (!ctx || !ctx->vtcm_base) return AEE_EBADPARM;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > ctx->hw_nhvx) n_threads = ctx->hw_nhvx;
    if (n_threads > MAX_THREADS) n_threads = MAX_THREADS;

    hvx_worker_arg_t args[MAX_THREADS];
    qurt_thread_t ths[MAX_THREADS];
    void * stacks[MAX_THREADS];
    atomic_uint barrier = 0;
    size_t slot_bytes = (size_t) vecs_per_thread * 2u * VLEN;

    int prio = qurt_thread_get_priority(qurt_thread_get_id());
    if (prio < 1) prio = 1;

    uint64_t t0 = HAP_perf_get_time_us();
    uint64_t c0 = m0_get_pcycles();

    for (uint32_t i = 0; i < n_threads; ++i) {
        args[i].vtcm_slot = ctx->vtcm_base + i * slot_bytes;
        args[i].vecs      = vecs_per_thread;
        args[i].iters     = iters;
        args[i].tid       = i;
        args[i].n_threads = n_threads;
        args[i].checksum  = 0;
        args[i].barrier   = &barrier;
    }

    for (uint32_t i = 1; i < n_threads; ++i) {
        stacks[i] = memalign(64, 16384);
        qurt_thread_attr_t attr;
        qurt_thread_attr_init(&attr);
        qurt_thread_attr_set_stack_addr(&attr, stacks[i]);
        qurt_thread_attr_set_stack_size(&attr, 16384);
        qurt_thread_attr_set_priority(&attr, prio);
        qurt_thread_attr_set_name(&attr, "m0_hvx");
        qurt_thread_create(&ths[i], &attr, hvx_worker_fn, &args[i]);
    }
    hvx_worker_fn(&args[0]);
    for (uint32_t i = 1; i < n_threads; ++i) {
        int st = 0;
        qurt_thread_join(ths[i], &st);
        free(stacks[i]);
    }

    uint64_t c1 = m0_get_pcycles();
    uint64_t t1 = HAP_perf_get_time_us();

    uint32_t csum = 0;
    uint64_t max_t = 0, max_c = 0;
    for (uint32_t i = 0; i < n_threads; ++i) {
        csum ^= args[i].checksum;
        if (args[i].t_us > max_t) max_t = args[i].t_us;
        if (args[i].pcyc > max_c) max_c = args[i].pcyc;
    }
    (void) t0; (void) t1; (void) c0; (void) c1;
    *time_us  = max_t;
    *pcycles  = max_c;
    *checksum = csum;
    return AEE_SUCCESS;
}

// --- HMX 32x32 FP16 matrix tile throughput bench ---
AEEResult qwen4_m0_bench_hmx(
        remote_handle64 handle,
        uint32_t n_k_tiles,
        uint32_t iters,
        uint64_t * time_us,
        uint64_t * pcycles,
        uint32_t * checksum) {
    m0_ctx_t * ctx = (m0_ctx_t *) handle;
    if (!ctx || !ctx->vtcm_base) return AEE_EBADPARM;

    if (HAP_compute_res_hmx_lock(ctx->vtcm_rctx) != 0) {
        // Fallback: try acquiring without cache_mode or on dedicated HMX thread
        FARF(ERROR, "m0: HAP_compute_res_hmx_lock failed");
        return AEE_EFAILED;
    }
    qurt_hvx_lock(QURT_HVX_MODE_128B);

    // VTCM layout (all 2048-byte aligned):
    // act_tiles: n_k_tiles * 2048
    // wt_tiles:  n_k_tiles * 2048
    // out_tile:  2048
    // scales:    256 (aligned 256)
    uint8_t * act_base = ctx->vtcm_base;
    uint8_t * wt_base  = act_base + (size_t) n_k_tiles * HMX_TILE_BYTES;
    uint8_t * out_tile = wt_base  + (size_t) n_k_tiles * HMX_TILE_BYTES;
    uint8_t * scales   = out_tile + HMX_TILE_BYTES;

    // Fill act & wt with fp16 0.25 (0x3400), scale = 1.0 (0x3C00)
    HVX_Vector v_val = Q6_Vh_vsplat_R(0x3400);
    HVX_Vector * pa = (HVX_Vector *) act_base;
    HVX_Vector * pw = (HVX_Vector *) wt_base;
    uint32_t n_vecs = (n_k_tiles * HMX_TILE_BYTES) / VLEN;
    for (uint32_t i = 0; i < n_vecs; ++i) {
        pa[i] = v_val;
        pw[i] = v_val;
    }
    ((volatile HVX_Vector *) scales)[0] = Q6_Vh_vsplat_R(0x3C00);
    ((volatile HVX_Vector *) scales)[1] = Q6_V_vzero();
    asm volatile("syncht" ::: "memory");

    uint32_t n_loops = n_k_tiles / 32;
    uint32_t rem     = n_k_tiles % 32;
    uint32_t rem_rng = (rem > 0) ? (2048u * rem - 1u) : 0;

    asm volatile("bias = mxmem2(%0)\n" :: "r"((uint32_t)(uintptr_t) scales) : "memory");

    uint64_t t0 = HAP_perf_get_time_us();
    uint64_t c0 = m0_get_pcycles();

    for (uint32_t it = 0; it < iters; ++it) {
        uint8_t * a_ptr = act_base;
        uint8_t * w_ptr = wt_base;
        asm volatile("mxclracc.hf\n" ::: "memory");
        for (uint32_t l = 0; l < n_loops; ++l) {
            asm volatile(
                "{\n"
                "    activation.hf = mxmem(%1, %0):deep\n"
                "    weight.hf = mxmem(%2, %0)\n"
                "}\n"
                :
                : "r"(65535u), "r"(a_ptr), "r"(w_ptr)
                : "memory");
            a_ptr += 32u * HMX_TILE_BYTES;
            w_ptr += 32u * HMX_TILE_BYTES;
        }
        if (rem > 0) {
            asm volatile(
                "{\n"
                "    activation.hf = mxmem(%1, %0):deep\n"
                "    weight.hf = mxmem(%2, %0)\n"
                "}\n"
                :
                : "r"(rem_rng), "r"(a_ptr), "r"(w_ptr)
                : "memory");
        }
        asm volatile(
            "mxmem(%0, %1):after.hf = acc\n"
            :
            : "r"(out_tile), "r"(0u)
            : "memory");
    }
    asm volatile("syncht" ::: "memory");

    uint64_t c1 = m0_get_pcycles();
    uint64_t t1 = HAP_perf_get_time_us();

    *checksum = ((volatile uint32_t *) out_tile)[0];
    *time_us  = t1 - t0;
    *pcycles  = c1 - c0;

    qurt_hvx_unlock();
    HAP_compute_res_hmx_unlock(ctx->vtcm_rctx);
    return AEE_SUCCESS;
}
