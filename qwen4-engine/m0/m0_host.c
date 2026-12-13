// Bare-metal Hexagon v81 M0 Host Benchmark (zero llama.cpp dependencies!)
// Dynamically loads /vendor/lib64/libcdsprpc.so, opens unsigned PD on nsp1000/CDSP,
// verifies:
//   1. 8 MB VTCM single-page allocation + hwinfo
//   2. 40-bit Extended Mmap (HAP_MEM_FLAGS_EXTENDED_MAP) up to multi-GB buffers (probing 1GB..8GB!)
//   3. Multi-threaded DMA64 DDR -> VTCM sustained bandwidth + PMU counters
//   4. Multi-threaded HVX INT8 vrmpy GOPS
//   5. HMX 32x32 FP16 matrix TFLOPS

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <dlfcn.h>
#include <unistd.h>
#include <time.h>

#include <remote.h>
#include <rpcmem.h>
#include <AEEStdErr.h>
#include "qwen4_m0.h"

// Dynamically resolved libcdsprpc.so symbols (also linked by qwen4_m0_stub.c!)
typedef void * (*rpcmem_alloc_fn)(int, uint32_t, int);
typedef void * (*rpcmem_alloc2_fn)(int, uint32_t, size_t);
typedef void   (*rpcmem_free_fn)(void *);
typedef int    (*rpcmem_to_fd_fn)(void *);
typedef int    (*fastrpc_mmap_fn)(int, int, void *, int, size_t, enum fastrpc_map_flags);
typedef int    (*fastrpc_munmap_fn)(int, int, void *, size_t);
typedef int    (*remote_handle64_open_fn)(const char *, remote_handle64 *);
typedef int    (*remote_handle64_invoke_fn)(remote_handle64, uint32_t, remote_arg *);
typedef int    (*remote_handle64_close_fn)(remote_handle64);
typedef int    (*remote_handle_control_fn)(uint32_t, void *, uint32_t);
typedef int    (*remote_session_control_fn)(uint32_t, void *, uint32_t);
typedef int    (*remote_system_request_fn)(system_req_payload *);

static rpcmem_alloc_fn           p_rpcmem_alloc;
static rpcmem_alloc2_fn          p_rpcmem_alloc2;
static rpcmem_free_fn            p_rpcmem_free;
static rpcmem_to_fd_fn           p_rpcmem_to_fd;
static fastrpc_mmap_fn           p_fastrpc_mmap;
static fastrpc_munmap_fn         p_fastrpc_munmap;
static remote_handle64_open_fn   p_rh64_open;
static remote_handle64_invoke_fn p_rh64_invoke;
static remote_handle64_close_fn  p_rh64_close;
static remote_handle_control_fn  p_rh_ctrl;
static remote_session_control_fn p_rs_ctrl;
static remote_system_request_fn  p_rsys_req;

// Export symbols expected by qwen4_m0_stub.c
int remote_handle64_open(const char * name, remote_handle64 * ph) { return p_rh64_open(name, ph); }
int remote_handle64_invoke(remote_handle64 h, uint32_t s, remote_arg * a) { return p_rh64_invoke(h, s, a); }
int remote_handle64_close(remote_handle64 h) { return p_rh64_close(h); }

static int load_cdsprpc(void) {
    void * h = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_GLOBAL);
    if (!h) h = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW | RTLD_GLOBAL);
    if (!h) {
        fprintf(stderr, "FATAL: dlopen(libcdsprpc.so): %s\n", dlerror());
        return -1;
    }
#define LOAD_SYM(var, name, req) do { \
    var = dlsym(h, #name); \
    if ((req) && !var) { fprintf(stderr, "FATAL: missing symbol %s\n", #name); return -1; } \
} while (0)
    LOAD_SYM(p_rpcmem_alloc,   rpcmem_alloc,   1);
    LOAD_SYM(p_rpcmem_alloc2,  rpcmem_alloc2,  0);
    LOAD_SYM(p_rpcmem_free,    rpcmem_free,    1);
    LOAD_SYM(p_rpcmem_to_fd,   rpcmem_to_fd,   1);
    LOAD_SYM(p_fastrpc_mmap,   fastrpc_mmap,   1);
    LOAD_SYM(p_fastrpc_munmap, fastrpc_munmap, 1);
    LOAD_SYM(p_rh64_open,      remote_handle64_open,   1);
    LOAD_SYM(p_rh64_invoke,    remote_handle64_invoke, 1);
    LOAD_SYM(p_rh64_close,     remote_handle64_close,  1);
    LOAD_SYM(p_rh_ctrl,        remote_handle_control,  1);
    LOAD_SYM(p_rs_ctrl,        remote_session_control, 1);
    LOAD_SYM(p_rsys_req,       remote_system_request,  0);
#undef LOAD_SYM
    return 0;
}

static void * alloc_rpc(size_t sz) {
    if (p_rpcmem_alloc2) return p_rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, sz);
    return p_rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int) sz);
}

int main(int argc, char ** argv) {
    const char * skel_dir = (argc > 1) ? argv[1] : "/data/local/tmp/qwen4_m0";
    printf("=== M0 Bare-Metal Hexagon v81 Benchmark ===\n");
    printf("skel_dir = %s\n", skel_dir);

    if (load_cdsprpc() != 0) return 1;

    // Discover CDSP/NSP domain
    int domain_id = CDSP_DOMAIN_ID;
    char dom_name[64] = "cdsp";
    if (p_rsys_req) {
        system_req_payload req;
        memset(&req, 0, sizeof(req));
        req.id = FASTRPC_GET_DOMAINS;
        req.sys.flags = DOMAINS_LIST_FLAGS_SET_TYPE(0, FASTRPC_NSP);
        if (p_rsys_req(&req) == AEE_SUCCESS && req.sys.num_domains > 0) {
            fastrpc_domain * doms = (fastrpc_domain *) calloc(req.sys.num_domains, sizeof(fastrpc_domain));
            req.sys.domains = doms;
            req.sys.max_domains = req.sys.num_domains;
            if (p_rsys_req(&req) == AEE_SUCCESS) {
                for (int i = 0; i < req.sys.num_domains; ++i) {
                    printf("Domain[%d]: type=%d id=%d name='%s' status=%d\n",
                           i, (int)doms[i].type, doms[i].id, doms[i].name, doms[i].status);
                    if (doms[i].type == FASTRPC_NSP && doms[i].status) {
                        domain_id = doms[i].id;
                        snprintf(dom_name, sizeof(dom_name), "%s", doms[i].name);
                        break;
                    }
                }
            }
            free(doms);
        }
    }
    // Resolve effective domain ID for SM8850 (nsp1000 -> effective_domain_id)
    {
        struct remote_rpc_effective_domain_id eff;
        memset(&eff, 0, sizeof(eff));
        eff.domain_name     = dom_name;
        eff.domain_name_len = strlen(dom_name);
        eff.session_id      = 0;
        int e = p_rs_ctrl(FASTRPC_GET_EFFECTIVE_DOMAIN_ID, &eff, sizeof(eff));
        if (e == AEE_SUCCESS) {
            domain_id = eff.effective_domain_id;
            printf("Effective domain_id = %d (from '%s')\n", domain_id, dom_name);
        } else {
            printf("FASTRPC_GET_EFFECTIVE_DOMAIN_ID err=0x%x, keeping domain_id=%d\n", (unsigned)e, domain_id);
        }
    }
    printf("Selected domain: id=%d name='%s'\n", domain_id, dom_name);

    // Query DSP arch
    struct remote_dsp_capability cap;
    memset(&cap, 0, sizeof(cap));
    cap.domain = (uint32_t) domain_id;
    cap.attribute_ID = ARCH_VER;
    if (p_rh_ctrl(DSPRPC_GET_DSP_INFO, &cap, sizeof(cap)) == AEE_SUCCESS) {
        uint32_t v = cap.capability & 0xff;
        printf("DSP Arch: v%u\n", (v >> 4) * 10 + (v & 0xf));
    }

    // Set DSP library search path + enable unsigned PD
    setenv("ADSP_LIBRARY_PATH", skel_dir, 1);
    setenv("CDSP_LIBRARY_PATH", skel_dir, 1);
    {
        fastrpc_manage_dsp_lib_path lp;
        memset(&lp, 0, sizeof(lp));
        lp.effec_domain_id = domain_id;
        lp.type = FASTRPC_SET_PATH;
        lp.path = (char *) skel_dir;
        lp.pathlen = strlen(skel_dir) + 1;
        p_rs_ctrl(FASTRPC_MANAGE_DSP_LIBRARY_PATH, &lp, sizeof(lp));
    }
    {
        struct remote_rpc_control_unsigned_module u;
        memset(&u, 0, sizeof(u));
        u.domain = domain_id;
        u.enable = 1;
        int err = p_rs_ctrl(DSPRPC_CONTROL_UNSIGNED_MODULE, &u, sizeof(u));
        printf("Unsigned PD control: err=0x%x\n", (unsigned) err);
    }

    // Open DSP session
    char mod_uri[512];
    char sess_uri[768];
    snprintf(mod_uri, sizeof(mod_uri), "file:///%s/libqwen4_m0_v81.so?qwen4_m0_skel_handle_invoke&_modver=1.0", skel_dir);
    struct remote_rpc_get_uri gu;
    memset(&gu, 0, sizeof(gu));
    gu.session_id      = 0;
    gu.domain_name     = dom_name;
    gu.domain_name_len = strlen(dom_name);
    gu.module_uri      = mod_uri;
    gu.module_uri_len  = strlen(mod_uri);
    gu.uri             = sess_uri;
    gu.uri_len         = sizeof(sess_uri);
    if (p_rs_ctrl(FASTRPC_GET_URI, &gu, sizeof(gu)) != AEE_SUCCESS) {
        snprintf(sess_uri, sizeof(sess_uri), "%s&_dom=%s", mod_uri, dom_name);
    }
    printf("Opening URI: %s\n", sess_uri);

    remote_handle64 h = 0;
    int err = qwen4_m0_open(sess_uri, &h);
    if (err != AEE_SUCCESS) {
        // Fallback to relative library name
        snprintf(sess_uri, sizeof(sess_uri), "file:///libqwen4_m0_v81.so?qwen4_m0_skel_handle_invoke&_modver=1.0&_dom=%s", dom_name);
        printf("Retry URI: %s\n", sess_uri);
        err = qwen4_m0_open(sess_uri, &h);
    }
    if (err != AEE_SUCCESS) {
        fprintf(stderr, "FATAL: qwen4_m0_open failed: 0x%x\n", (unsigned) err);
        return 2;
    }
    printf("SUCCESS: DSP session opened (handle=0x%llx)\n", (unsigned long long) h);

    // 1. Init burst + 8 MB VTCM
    uint32_t n_threads = 0, n_hvx = 0;
    uint64_t vtcm_tot = 0, vtcm_av = 0, vtcm_use = 0, vtcm_lo = 0;
    err = qwen4_m0_init_burst(h, &n_threads, &n_hvx, &vtcm_tot, &vtcm_av, &vtcm_use, &vtcm_lo);
    if (err != AEE_SUCCESS) {
        fprintf(stderr, "FATAL: init_burst failed: 0x%x\n", (unsigned) err);
        qwen4_m0_close(h);
        return 3;
    }
    printf("[1. HWINFO & VTCM] hw_threads=%u n_hvx=%u vtcm_total=%llu KB vtcm_avail=%llu KB vtcm_usable=%llu KB vtcm_ptr=0x%llx\n",
           n_threads, n_hvx,
           (unsigned long long)(vtcm_tot / 1024),
           (unsigned long long)(vtcm_av / 1024),
           (unsigned long long)(vtcm_use / 1024),
           (unsigned long long) vtcm_lo);

    // 2. DMA64 DDR -> VTCM bandwidth test (256 MB buffer, 40-bit extended map!)
    const size_t dma_buf_sz = 256ULL * 1024 * 1024;
    void * dma_buf = alloc_rpc(dma_buf_sz);
    if (!dma_buf) {
        fprintf(stderr, "FATAL: rpcmem_alloc(256MB) failed\n");
        qwen4_m0_close(h);
        return 4;
    }
    memset(dma_buf, 0x5A, dma_buf_sz);
    int dma_fd = p_rpcmem_to_fd(dma_buf);
    int ext_mode = 1;
    err = p_fastrpc_mmap(domain_id, dma_fd, dma_buf, 0, dma_buf_sz, FASTRPC_MAP_FD_DELAYED_EXTENDED);
    if (err != 0) {
        printf("FASTRPC_MAP_FD_DELAYED_EXTENDED failed (0x%x), trying FASTRPC_MAP_FD_EXTENDED...\n", (unsigned) err);
        err = p_fastrpc_mmap(domain_id, dma_fd, dma_buf, 0, dma_buf_sz, FASTRPC_MAP_FD_EXTENDED);
    }
    if (err != 0) {
        printf("EXTENDED mmap failed (0x%x), falling back to FASTRPC_MAP_FD_DELAYED...\n", (unsigned) err);
        ext_mode = 0;
        err = p_fastrpc_mmap(domain_id, dma_fd, dma_buf, 0, dma_buf_sz, FASTRPC_MAP_FD_DELAYED);
    }
    uint64_t dsp_va = 0;
    err = qwen4_m0_map_ext(h, (uint32_t) dma_fd, dma_buf_sz, (uint32_t) ext_mode, &dsp_va);
    printf("[2. DMA64 MAP] ext_mode=%d fd=%d dsp_va=0x%llx err=0x%x\n", ext_mode, dma_fd, (unsigned long long) dsp_va, (unsigned) err);

    if (err == AEE_SUCCESS && dsp_va != 0) {
        uint32_t th_list[] = {1, 2, 4, 6};
        for (int ti = 0; ti < 4; ++ti) {
            uint32_t nt = th_list[ti];
            if (nt > n_threads) continue;
            uint64_t tus = 0, pcyc = 0;
            uint32_t p0 = 0, p1 = 0, p2 = 0, p3 = 0, csum = 0;
            uint32_t iters = 8;
            uint32_t chunk = 256 * 1024; // 256 KB per buffer x 2 double-buffer = 512 KB/thread
            err = qwen4_m0_bench_dma(h, dsp_va, dma_buf_sz, chunk, iters, nt, &tus, &pcyc, &p0, &p1, &p2, &p3, &csum);
            double total_gb = (double) dma_buf_sz * iters / 1e9;
            double bw_gbs = (tus > 0) ? total_gb / ((double) tus * 1e-6) : 0.0;
            double mhz = (tus > 0) ? (double) pcyc / (double) tus : 0.0;
            printf("[2. DMA64 BW] threads=%u chunk=%uKB iters=%u time=%llu us BW=%.2f GB/s clk~%.0f MHz pmu=[%u,%u,%u,%u] csum=0x%08x\n",
                   nt, chunk/1024, iters, (unsigned long long) tus, bw_gbs, mhz, p0, p1, p2, p3, csum);
        }
        qwen4_m0_unmap_ext(h, dsp_va, dma_buf_sz, (uint32_t) ext_mode);
    }
    p_fastrpc_munmap(domain_id, dma_fd, dma_buf, dma_buf_sz);
    p_rpcmem_free(dma_buf);

    // 3. HVX INT8 vrmpy throughput bench
    {
        uint64_t tus = 0, pcyc = 0;
        uint32_t csum = 0;
        uint32_t vecs = 2048; // 256 KB * 2 = 512 KB per HVX thread
        uint32_t iters = 400;
        err = qwen4_m0_bench_hvx(h, n_hvx, vecs, iters, &tus, &pcyc, &csum);
        // Each vrmpy_acc does 128 MACs (256 INT8 ops) per HVX vector
        double ops = (double) n_hvx * vecs * iters * 256.0;
        double tops = (tus > 0) ? ops / ((double) tus * 1e6) : 0.0;
        printf("[3. HVX INT8] threads=%u vecs=%u iters=%u time=%llu us throughput=%.2f TOPS pcycles=%llu csum=0x%08x err=0x%x\n",
               n_hvx, vecs, iters, (unsigned long long) tus, tops, (unsigned long long) pcyc, csum, (unsigned) err);
    }

    // 4. HMX 32x32 FP16 matrix tile throughput bench
    {
        uint64_t tus = 0, pcyc = 0;
        uint32_t csum = 0;
        uint32_t n_k_tiles = 64;   // K = 2048 (64 tiles of 32x32 FP16 = 128 KB act + 128 KB wt)
        uint32_t iters = 20000;
        err = qwen4_m0_bench_hmx(h, n_k_tiles, iters, &tus, &pcyc, &csum);
        // Each 32x32x32 tile = 2 * 32 * 32 * 32 = 65536 FLOPs
        double flops = (double) n_k_tiles * iters * 65536.0;
        double tflops = (tus > 0) ? flops / ((double) tus * 1e6) : 0.0;
        printf("[4. HMX FP16] k_tiles=%u iters=%u time=%llu us throughput=%.2f TFLOPS pcycles=%llu csum=0x%08x err=0x%x\n",
               n_k_tiles, iters, (unsigned long long) tus, tflops, (unsigned long long) pcyc, csum, (unsigned) err);
    }

    // 5. Probe 40-bit Extended Mmap total capacity (allocate 256MB slabs up to 9GB!)
    printf("[5. 40-BIT EXTENDED MMAP CAPACITY PROBE (256MB slabs)]\n");
    void * chunks[36] = {0};
    int    fds[36]    = {0};
    uint64_t vas[36]  = {0};
    for (int i = 0; i < 36; ++i) fds[i] = -1;
    const size_t slab_sz = 256ULL * 1024 * 1024;
    int max_slabs = 0;
    for (int i = 0; i < 36; ++i) {
        chunks[i] = alloc_rpc(slab_sz);
        if (!chunks[i]) {
            printf("  slab[%d] (total %.2f GB): rpcmem_alloc failed\n", i, (i * 0.25));
            break;
        }
        ((volatile uint8_t *)chunks[i])[0] = (uint8_t)(i + 1);
        ((volatile uint8_t *)chunks[i])[slab_sz - 1] = (uint8_t)(i + 1);
        fds[i] = p_rpcmem_to_fd(chunks[i]);
        int e1 = p_fastrpc_mmap(domain_id, fds[i], chunks[i], 0, slab_sz, FASTRPC_MAP_FD_DELAYED_EXTENDED);
        if (e1 != 0) e1 = p_fastrpc_mmap(domain_id, fds[i], chunks[i], 0, slab_sz, FASTRPC_MAP_FD_EXTENDED);
        int e2 = (e1 == 0) ? qwen4_m0_map_ext(h, (uint32_t) fds[i], slab_sz, 1, &vas[i]) : e1;
        if (e1 != 0 || e2 != 0 || ((i + 1) % 4 == 0) || i >= 32) {
            printf("  slab[%02d] (total %4.2f GB): host_mmap=0x%x dsp_map=0x%x dsp_va=0x%llx\n",
                   i, (i + 1) * 0.25, (unsigned) e1, (unsigned) e2, (unsigned long long) vas[i]);
        }
        if (e1 != 0 || e2 != 0) break;
        max_slabs = i + 1;
    }
    printf("  => MAX MAPPED 40-BIT EXTENDED WEIGHT CAPACITY = %.2f GB (%d x 256MB slabs)\n", max_slabs * 0.25, max_slabs);
    for (int i = 0; i < 36; ++i) {
        if (vas[i]) qwen4_m0_unmap_ext(h, vas[i], slab_sz, 1);
        if (fds[i] >= 0) p_fastrpc_munmap(domain_id, fds[i], chunks[i], slab_sz);
        if (chunks[i]) p_rpcmem_free(chunks[i]);
    }

    qwen4_m0_shutdown(h);
    qwen4_m0_close(h);
    printf("=== M0 COMPLETE ===\n");
    return 0;
}
