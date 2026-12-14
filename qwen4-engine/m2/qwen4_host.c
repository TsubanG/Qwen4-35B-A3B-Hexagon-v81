// M2/M3 Bare-Metal ARM64 Android Host Engine for Qwen4-35B-A3B (Zero llama.cpp!)
// - Loads .q4hex (35x 256MiB 40-bit extended DMA64 slabs -> Hexagon v81 DSP)
// - Streams 20.5B Engram (PLE) from UFS 4.1 asynchronously on a dedicated CPU thread
//   OVERLAPPED with Hexagon v81 Layer 0 compute (zero UFS stall!)
// - Streams token_embd (IQ4_NL, 1152B/tok) via pread (zero RAM!)
// - Zero-dependency Qwen4 BPE tokenizer + ChatML formatter + temperature/top-p/top-k/repeat-penalty sampler
// - Supports BOTH CLI benchmark mode (`--cli` / `-p` / `--verify-batch`) AND direct zero-HTTP Android JNI library mode (`-DQWEN4_AS_LIB`)!

#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <dlfcn.h>
#include <pthread.h>
#include <time.h>
#include <errno.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <linux/dma-buf.h>
#ifdef __aarch64__
#include <arm_neon.h>
#endif

#include <remote.h>
#include <rpcmem.h>
#include <AEEStdErr.h>

#include "build/qwen4_dsp.h"
#include "qwen4_format.h"
#include "../common/qwen4_quants.h"
#include "../common/qwen4_gguf.h"
#include "qwen4_bpe.h"

// Dynamically loaded libcdsprpc.so functions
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

int remote_handle64_open(const char * n, remote_handle64 * ph) { return p_rh64_open(n, ph); }
int remote_handle64_invoke(remote_handle64 h, uint32_t s, remote_arg * a) { return p_rh64_invoke(h, s, a); }
int remote_handle64_close(remote_handle64 h) { return p_rh64_close(h); }

static int load_cdsprpc(void) {
    static int loaded = 0;
    if (loaded) return 0;
    void * h = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_GLOBAL);
    if (!h) h = dlopen("/vendor/lib64/libcdsprpc.so", RTLD_NOW | RTLD_GLOBAL);
    if (!h) { fprintf(stderr, "FATAL: dlopen(libcdsprpc.so): %s\n", dlerror()); return -1; }
#define LSYM(v, n, req) do { v = dlsym(h, #n); if ((req) && !v) { fprintf(stderr, "missing %s\n", #n); return -1; } } while (0)
    LSYM(p_rpcmem_alloc,   rpcmem_alloc,   1);
    LSYM(p_rpcmem_alloc2,  rpcmem_alloc2,  0);
    LSYM(p_rpcmem_free,    rpcmem_free,    1);
    LSYM(p_rpcmem_to_fd,   rpcmem_to_fd,   1);
    LSYM(p_fastrpc_mmap,   fastrpc_mmap,   1);
    LSYM(p_fastrpc_munmap, fastrpc_munmap, 1);
    LSYM(p_rh64_open,      remote_handle64_open,   1);
    LSYM(p_rh64_invoke,    remote_handle64_invoke, 1);
    LSYM(p_rh64_close,     remote_handle64_close,  1);
    LSYM(p_rh_ctrl,        remote_handle_control,  1);
    LSYM(p_rs_ctrl,        remote_session_control, 1);
    LSYM(p_rsys_req,       remote_system_request,  0);
#undef LSYM
    loaded = 1;
    return 0;
}

static void * rpc_alloc(size_t sz) {
    if (p_rpcmem_alloc2) return p_rpcmem_alloc2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, sz);
    return p_rpcmem_alloc(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, (int) sz);
}

static void dmabuf_sync(int fd, uint64_t flags) {
    struct dma_buf_sync s;
    s.flags = flags;
    ioctl(fd, DMA_BUF_IOCTL_SYNC, &s);
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

// =========================================================================
// ENGINE STATE
// =========================================================================
#define PLE_N_WORKERS 8

typedef struct q4_engine_s q4_engine_t;
typedef struct {
    q4_engine_t * e;
    int           wid;
} ple_worker_arg_t;

struct q4_engine_s {
    int             domain_id;
    remote_handle64 dsp_h;
    q4hex_header_t  hdr;
    q4_bpe_t        bpe;

    int             fd_q4hex;
    int             fd_ple;
    int             fd_df2;
    const uint8_t * df2_mmap;
    size_t          df2_mmap_sz;
    int             has_df2;
    int             n_draft; // 1..7 (0 = disable speculative decoding)
    q4df2_header_t  df2_hdr;
    float           mask_embd[Q4_N_EMBD];
    uint32_t        pending_commit_k;
    uint64_t        ple_data_offset;
    int32_t         ple_type;

    q4hex_step_io_t * io;
    int             io_fd;
    size_t          io_sz;

    void *          state_buf;
    int             state_fd;
    size_t          state_sz;

    void *          slabs[Q4HEX_MAX_SLABS];
    int             slab_fds[Q4HEX_MAX_SLABS];
    size_t          slab_szs[Q4HEX_MAX_SLABS];
    uint32_t        n_mapped_slabs;

    // Parallel UFS 4.1 Engram prefetcher pool (supports both B=1 and B=1..8 batches!)
    pthread_t        ple_th[PLE_N_WORKERS];
    ple_worker_arg_t ple_warg[PLE_N_WORKERS];
    pthread_mutex_t  ple_mtx;
    pthread_cond_t   ple_cv;
    int              ple_quit;
    int              ple_req_seq;
    int              ple_req_batch_n; // 0 -> single token (io->ple_embd), >0 -> batch (io->batch_ple_embd)
    volatile int     ple_done_cnt;
    uint32_t         ple_rows[16];
    uint32_t         ple_batch_rows[Q4_MAX_BATCH][16];
    int32_t          tok_hist[4096];
    int              cur_pos;
    uint16_t *       pen_counts; // [Q4_N_VOCAB] fast O(1) presence/frequency penalty table
    uint64_t         last_seed;
    int              last_df2_steps;
    int              last_df2_total_acc;

    pthread_mutex_t gen_mtx;
    volatile int    ready;
    volatile int    stop_flag;
    volatile int    gen_abort;
};

// Parallel UFS 4.1 worker: prefetches 16 Engram rows (single) or B*16 rows (batch) concurrently!
static void * ple_prefetch_thread(void * arg) {
    ple_worker_arg_t * wa = (ple_worker_arg_t *) arg;
    q4_engine_t * e = wa->e;
    int wid = wa->wid;
    int last_seq = 0;
    size_t row_bytes = q4_ggml_row_bytes(e->ple_type, Q4_PLE_HEAD_D); // 72B IQ4_NL
    uint8_t raw[128];

    for (;;) {
        pthread_mutex_lock(&e->ple_mtx);
        while (!e->ple_quit && e->ple_req_seq == last_seq) {
            pthread_cond_wait(&e->ple_cv, &e->ple_mtx);
        }
        if (e->ple_quit) { pthread_mutex_unlock(&e->ple_mtx); break; }
        last_seq = e->ple_req_seq;
        int bn = e->ple_req_batch_n;
        pthread_mutex_unlock(&e->ple_mtx);

        int h0 = wid * (16 / PLE_N_WORKERS);
        int h_cnt = 16 / PLE_N_WORKERS;
        if (bn <= 0) {
            for (int k = 0; k < h_cnt; ++k) {
                int h = h0 + k;
                uint32_t row = e->ple_rows[h];
                ssize_t got = pread(e->fd_ple, raw, row_bytes, (off_t)(e->ple_data_offset + (uint64_t)row * row_bytes));
                if (got == (ssize_t)row_bytes) {
                    q4_dequant_row(e->ple_type, raw, e->io->ple_embd + h * Q4_PLE_HEAD_D, Q4_PLE_HEAD_D);
                } else {
                    memset(e->io->ple_embd + h * Q4_PLE_HEAD_D, 0, Q4_PLE_HEAD_D * sizeof(float));
                }
            }
        } else {
            for (int b = 0; b < bn; ++b) {
                for (int k = 0; k < h_cnt; ++k) {
                    int h = h0 + k;
                    uint32_t row = e->ple_batch_rows[b][h];
                    ssize_t got = pread(e->fd_ple, raw, row_bytes, (off_t)(e->ple_data_offset + (uint64_t)row * row_bytes));
                    if (got == (ssize_t)row_bytes) {
                        q4_dequant_row(e->ple_type, raw, e->io->batch_ple_embd[b] + h * Q4_PLE_HEAD_D, Q4_PLE_HEAD_D);
                    } else {
                        memset(e->io->batch_ple_embd[b] + h * Q4_PLE_HEAD_D, 0, Q4_PLE_HEAD_D * sizeof(float));
                    }
                }
            }
        }
        if (__sync_add_and_fetch(&e->ple_done_cnt, 1) == PLE_N_WORKERS) {
            __sync_synchronize();
            e->io->ple_ready = 1;
            __sync_synchronize();
            dmabuf_sync(e->io_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
        }
    }
    return NULL;
}

static int engine_load_df2(q4_engine_t * e, const char * df2_path) {
    if (!df2_path || !df2_path[0]) return 0;
    int fd = open(df2_path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "[Qwen4-Hex81] DFlash-2 file not found (%s) — running without speculative draft\n", df2_path);
        return 0;
    }
    if (pread(fd, &e->df2_hdr, sizeof(e->df2_hdr), 0) != (ssize_t)sizeof(e->df2_hdr) || e->df2_hdr.magic != Q4DF2_MAGIC) {
        fprintf(stderr, "[Qwen4-Hex81] Bad .q4df2 header in %s\n", df2_path);
        close(fd);
        return -1;
    }
    uint32_t s = e->n_mapped_slabs;
    if (s >= Q4HEX_MAX_SLABS) { fprintf(stderr, "FATAL: no free slab for DFlash-2\n"); close(fd); return -2; }
    size_t sz = (size_t) e->df2_hdr.slab_size;
    size_t map_sz = (sz + (2ULL * 1024 * 1024) - 1) & ~((2ULL * 1024 * 1024) - 1);
    void * buf = rpc_alloc(map_sz);
    if (!buf) { fprintf(stderr, "FATAL: rpc_alloc DFlash-2 slab failed\n"); close(fd); return -3; }
    off_t foff = (off_t) e->df2_hdr.slab_file_offset;
    size_t done = 0;
    while (done < sz) {
        size_t chunk = (sz - done > 4 * 1024 * 1024) ? (4 * 1024 * 1024) : (sz - done);
        ssize_t r = pread(fd, (uint8_t *)buf + done, chunk, foff + (off_t)done);
        if (r <= 0) { fprintf(stderr, "FATAL: pread DFlash-2 slab failed\n"); p_rpcmem_free(buf); close(fd); return -4; }
        done += (size_t)r;
    }
    posix_fadvise(fd, foff, (off_t)sz, POSIX_FADV_DONTNEED);
    int rfd = p_rpcmem_to_fd(buf);
    dmabuf_sync(rfd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
    dmabuf_sync(rfd, DMA_BUF_SYNC_END   | DMA_BUF_SYNC_WRITE);
    int e1 = p_fastrpc_mmap(e->domain_id, rfd, buf, 0, map_sz, FASTRPC_MAP_FD_DELAYED_EXTENDED);
    if (e1 != 0) e1 = p_fastrpc_mmap(e->domain_id, rfd, buf, 0, map_sz, FASTRPC_MAP_FD_EXTENDED);
    uint64_t dsp_va = 0;
    int e2 = (e1 == 0) ? qwen4_dsp_map_slab(e->dsp_h, s, (uint32_t)rfd, map_sz, (uint64 *)&dsp_va) : e1;
    if (e1 != 0 || e2 != 0) {
        fprintf(stderr, "FATAL: map DFlash-2 slab[%u] failed host=0x%x dsp=0x%x\n", s, (unsigned)e1, (unsigned)e2);
        p_rpcmem_free(buf); close(fd); return -5;
    }
    e->slabs[s]    = buf;
    e->slab_fds[s] = rfd;
    e->slab_szs[s] = map_sz;
    e->hdr.slab_dsp_vas[s] = dsp_va;
    e->n_mapped_slabs = s + 1;
    e->df2_hdr.slab_idx = s;
    e->fd_df2 = fd;
    struct stat st;
    if (fstat(fd, &st) == 0 && st.st_size > 0) {
        void * mp = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
        if (mp != MAP_FAILED) {
            e->df2_mmap    = (const uint8_t *) mp;
            e->df2_mmap_sz = (size_t) st.st_size;
            madvise(mp, (size_t)st.st_size, MADV_RANDOM);
            size_t sel_off = (size_t)(e->df2_hdr.sel_prev_file_offset & ~4095ULL);
            if (sel_off < (size_t)st.st_size) {
                madvise((uint8_t *)mp + sel_off, (size_t)st.st_size - sel_off, MADV_WILLNEED);
            }
        }
    }

    // Cache mask token embedding (248077) once!
    uint8_t emb_raw[1152];
    off_t mask_off = (off_t)(e->hdr.tok_embd_file_offset + (uint64_t)e->df2_hdr.mask_token_id * 1152ULL);
    if (pread(e->fd_q4hex, emb_raw, 1152, mask_off) == 1152) {
        q4_dequant_row(Q4_GGML_IQ4_NL, emb_raw, e->mask_embd, Q4_N_EMBD);
    }

    // Send DFlash-2 header to DSP!
    e->io->cmd = Q4_CMD_DFLASH2_INIT;
    memcpy(&e->io->df2_hdr, &e->df2_hdr, sizeof(e->df2_hdr));
    __sync_synchronize();
    dmabuf_sync(e->io_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
    int err = qwen4_dsp_step_token(e->dsp_h);
    dmabuf_sync(e->io_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
    if (err != AEE_SUCCESS) {
        fprintf(stderr, "FATAL: Q4_CMD_DFLASH2_INIT err=0x%x\n", (unsigned)err);
        return -6;
    }
    e->has_df2 = 1;
    fprintf(stderr, "[Qwen4-Hex81] DFlash-2 loaded into slab[%u] (%.2f MiB, dsp_va=0x%llx, mask_tok=%u, block=%u)\n",
            s, (double)sz / 1048576.0, (unsigned long long)dsp_va, e->df2_hdr.mask_token_id, e->df2_hdr.block_size);
    return 0;
}

static int engine_load(q4_engine_t * e, const char * q4hex_path, const char * ple_gguf_path, const char * skel_dir, const char * df2_path) {
    memset(e, 0, sizeof(*e));
    e->fd_q4hex  = -1;
    e->fd_ple    = -1;
    e->fd_df2    = -1;
    e->n_draft   = 5; // optimal speed/acceptance balance for Hexagon v81 HMX + DFlash-2
    e->pen_counts = (uint16_t *) calloc(Q4_N_VOCAB, sizeof(uint16_t));
    pthread_mutex_init(&e->ple_mtx, NULL);
    pthread_cond_init(&e->ple_cv, NULL);
    pthread_mutex_init(&e->gen_mtx, NULL);

    double t0 = now_sec();
    fprintf(stderr, "[Qwen4-Hex81] Loading %s ...\n", q4hex_path);
    if (load_cdsprpc() != 0) return -1;

    // 1. Open .q4hex & read header + vocab
    e->fd_q4hex = open(q4hex_path, O_RDONLY);
    if (e->fd_q4hex < 0) { fprintf(stderr, "FATAL: open %s: %s\n", q4hex_path, strerror(errno)); return -2; }
    if (pread(e->fd_q4hex, &e->hdr, sizeof(e->hdr), 0) != (ssize_t)sizeof(e->hdr) || e->hdr.magic != Q4HEX_MAGIC) {
        fprintf(stderr, "FATAL: bad .q4hex header\n"); return -3;
    }
    fprintf(stderr, "[Qwen4-Hex81] Header OK: %u slabs, Heretic-v3=%u\n", e->hdr.n_slabs, e->hdr.abliterated_heretic_v3);

    uint8_t * vblob = (uint8_t *) malloc((size_t)e->hdr.vocab_bytes);
    if (pread(e->fd_q4hex, vblob, (size_t)e->hdr.vocab_bytes, (off_t)e->hdr.vocab_file_offset) != (ssize_t)e->hdr.vocab_bytes) {
        fprintf(stderr, "FATAL: read vocab failed\n"); free(vblob); return -4;
    }
    q4_bpe_load(&e->bpe, vblob, (size_t)e->hdr.vocab_bytes);
    free(vblob);
    fprintf(stderr, "[Qwen4-Hex81] BPE tokenizer loaded: %u tokens, %u merges\n", e->bpe.n_vocab, e->bpe.n_merges);

    // 2. Open Shard 2 GGUF for UFS 4.1 20.5B Engram streaming (ZERO RAM!)
    q4_gguf_file_t g2;
    if (q4_gguf_open(&g2, ple_gguf_path, 0) != 0) {
        fprintf(stderr, "FATAL: open PLE shard2 %s failed\n", ple_gguf_path); return -5;
    }
    const q4_gguf_tensor_t * tple = q4_gguf_find(&g2, "per_layer_token_embd.weight");
    if (!tple) { fprintf(stderr, "FATAL: missing per_layer_token_embd.weight in shard2\n"); q4_gguf_close(&g2); return -6; }
    e->ple_data_offset = tple->offset;
    e->ple_type        = tple->type;
    q4_gguf_close(&g2);
    e->fd_ple = open(ple_gguf_path, O_RDONLY);
    if (e->fd_ple < 0) { fprintf(stderr, "FATAL: open fd_ple failed\n"); return -7; }
    posix_fadvise(e->fd_ple, 0, 0, POSIX_FADV_RANDOM);
    posix_fadvise(e->fd_q4hex, (off_t)e->hdr.tok_embd_file_offset, (off_t)((uint64_t)e->bpe.n_vocab * 1152ULL), POSIX_FADV_RANDOM);
    fprintf(stderr, "[Qwen4-Hex81] 20.5B Engram UFS 4.1 stream ready (offset=%llu, type=%d, ZERO RAM)\n",
            (unsigned long long)e->ple_data_offset, e->ple_type);

    // 3. Discover SM8850 nsp1000 domain & set DSP lib path ONCE per process
    // (Qualcomm libcdsprpc.so FASTRPC_SET_PATH aborts in scudo_realloc if called twice!)
    static int s_dsp_env_ready = 0;
    static int s_domain_id = CDSP_DOMAIN_ID;
    static char s_dom_name[64] = "cdsp";
    if (!s_dsp_env_ready) {
        if (p_rsys_req) {
            system_req_payload req; memset(&req, 0, sizeof(req));
            req.id = FASTRPC_GET_DOMAINS;
            req.sys.flags = DOMAINS_LIST_FLAGS_SET_TYPE(0, FASTRPC_NSP);
            if (p_rsys_req(&req) == AEE_SUCCESS && req.sys.num_domains > 0) {
                fastrpc_domain * doms = (fastrpc_domain *) calloc(req.sys.num_domains, sizeof(fastrpc_domain));
                req.sys.domains = doms; req.sys.max_domains = req.sys.num_domains;
                if (p_rsys_req(&req) == AEE_SUCCESS) {
                    for (int i = 0; i < req.sys.num_domains; ++i) {
                        if (doms[i].type == FASTRPC_NSP && doms[i].status) {
                            s_domain_id = doms[i].id;
                            snprintf(s_dom_name, sizeof(s_dom_name), "%s", doms[i].name);
                            break;
                        }
                    }
                }
                free(doms);
            }
        }
        {
            struct remote_rpc_effective_domain_id eff; memset(&eff, 0, sizeof(eff));
            eff.domain_name = s_dom_name; eff.domain_name_len = strlen(s_dom_name); eff.session_id = 0;
            if (p_rs_ctrl(FASTRPC_GET_EFFECTIVE_DOMAIN_ID, &eff, sizeof(eff)) == AEE_SUCCESS) {
                s_domain_id = eff.effective_domain_id;
            }
        }
        {
            char full_dsp_path[1024];
            snprintf(full_dsp_path, sizeof(full_dsp_path),
                     "%s;/vendor/lib/rfsa/adsp;/vendor/dsp/cdsp;/system/lib/rfsa/adsp;/dsp", skel_dir);
            setenv("ADSP_LIBRARY_PATH", full_dsp_path, 1);
            setenv("CDSP_LIBRARY_PATH", full_dsp_path, 1);
            /* Note: Do NOT call FASTRPC_MANAGE_DSP_LIBRARY_PATH (FASTRPC_SET_PATH); on SM8850
             * libcdsprpc.so!domain_deinit frees its internal path pointer without nulling it,
             * causing scudo double-free/realloc SIGABRT on reload or second close. ADSP_LIBRARY_PATH
             * + absolute file:/// URI works cleanly across unlimited reloads. */
        }
        {
            struct remote_rpc_control_unsigned_module u; memset(&u, 0, sizeof(u));
            u.domain = s_domain_id; u.enable = 1;
            p_rs_ctrl(DSPRPC_CONTROL_UNSIGNED_MODULE, &u, sizeof(u));
        }
        s_dsp_env_ready = 1;
    }
    e->domain_id = s_domain_id;
    char dom_name[64];
    snprintf(dom_name, sizeof(dom_name), "%s", s_dom_name);

    // 4. Open Hexagon v81 DSP session
    char mod_uri[512], sess_uri[768];
    snprintf(mod_uri, sizeof(mod_uri), "file:///%s/libqwen4_dsp_v81.so?qwen4_dsp_skel_handle_invoke&_modver=1.0", skel_dir);
    struct remote_rpc_get_uri gu; memset(&gu, 0, sizeof(gu));
    gu.session_id = 0; gu.domain_name = dom_name; gu.domain_name_len = strlen(dom_name);
    gu.module_uri = mod_uri; gu.module_uri_len = strlen(mod_uri);
    gu.uri = sess_uri; gu.uri_len = sizeof(sess_uri);
    if (p_rs_ctrl(FASTRPC_GET_URI, &gu, sizeof(gu)) != AEE_SUCCESS) {
        snprintf(sess_uri, sizeof(sess_uri), "%s&_dom=%s", mod_uri, dom_name);
    }
    int err = qwen4_dsp_open(sess_uri, &e->dsp_h);
    if (err != AEE_SUCCESS) {
        snprintf(sess_uri, sizeof(sess_uri), "file:///libqwen4_dsp_v81.so?qwen4_dsp_skel_handle_invoke&_modver=1.0&_dom=%s", dom_name);
        err = qwen4_dsp_open(sess_uri, &e->dsp_h);
    }
    if (err != AEE_SUCCESS) { fprintf(stderr, "FATAL: qwen4_dsp_open err=0x%x\n", (unsigned)err); return -8; }

    // 5. Allocate 32-bit RPCMEM buffers: IO packet, 192 MiB State buffer, Header copy
    e->io_sz    = (sizeof(q4hex_step_io_t) + 4095u) & ~4095u;
    e->state_sz = 192ULL * 1024ULL * 1024ULL;
    size_t hdr_sz = (sizeof(q4hex_header_t) + 4095u) & ~4095u;

    e->io        = (q4hex_step_io_t *) rpc_alloc(e->io_sz);
    e->state_buf = rpc_alloc(e->state_sz);
    void * hbuf  = rpc_alloc(hdr_sz);
    if (!e->io || !e->state_buf || !hbuf) { fprintf(stderr, "FATAL: rpc_alloc ctrl/state failed\n"); return -9; }
    memset(e->io, 0, e->io_sz);
    memset(e->state_buf, 0, e->state_sz);
    memcpy(hbuf, &e->hdr, sizeof(e->hdr));

    e->io_fd    = p_rpcmem_to_fd(e->io);
    e->state_fd = p_rpcmem_to_fd(e->state_buf);
    int hdr_fd  = p_rpcmem_to_fd(hbuf);
    dmabuf_sync(e->io_fd,    DMA_BUF_SYNC_END | DMA_BUF_SYNC_RW);
    dmabuf_sync(e->state_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_RW);
    dmabuf_sync(hdr_fd,      DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);

    p_fastrpc_mmap(e->domain_id, e->io_fd,    e->io,        0, e->io_sz,    FASTRPC_MAP_FD_DELAYED);
    p_fastrpc_mmap(e->domain_id, e->state_fd, e->state_buf, 0, e->state_sz, FASTRPC_MAP_FD_DELAYED);
    p_fastrpc_mmap(e->domain_id, hdr_fd,      hbuf,         0, hdr_sz,      FASTRPC_MAP_FD_DELAYED);

    uint32_t n_hvx = 0; uint64_t vtcm_use = 0;
    err = qwen4_dsp_init(e->dsp_h, (uint32_t)e->io_fd, e->io_sz,
                         (uint32_t)e->state_fd, e->state_sz,
                         (uint32_t)hdr_fd, hdr_sz,
                         &n_hvx, (uint64 *)&vtcm_use);
    p_fastrpc_munmap(e->domain_id, hdr_fd, hbuf, hdr_sz);
    p_rpcmem_free(hbuf);
    if (err != AEE_SUCCESS) { fprintf(stderr, "FATAL: qwen4_dsp_init err=0x%x\n", (unsigned)err); return -10; }
    fprintf(stderr, "[Qwen4-Hex81] DSP initialized: n_hvx=%u, VTCM=%llu KB\n", n_hvx, (unsigned long long)(vtcm_use / 1024));

    // 6. Stream all 35x 256MiB slabs from UFS 4.1 into 40-bit extended DSP memory!
    //    Includes 1x transient ENOMEM retry (gives Android time to reclaim background cache) + clean leak-free error path!
    uint64_t total_loaded = 0;
    for (uint32_t s = 0; s < e->hdr.n_slabs; ++s) {
        if (e->gen_abort || e->stop_flag) {
            fprintf(stderr, "[Qwen4-Hex81] Load aborted at slab %u/%u\n", s, e->hdr.n_slabs);
            return -14;
        }
        size_t sz = (size_t) e->hdr.slab_sizes[s];
        off_t foff = (off_t) e->hdr.slab_file_offsets[s];
        void * buf = NULL;
        int fd = -1, e1 = -1, e2 = -1;
        size_t map_sz = 0;
        uint64_t dsp_va = 0;

        for (int attempt = 0; attempt < 2; ++attempt) {
            if (attempt > 0) {
                fprintf(stderr, "[Qwen4-Hex81] Retrying slab[%u] after brief memory reclaim...\n", s);
                usleep(350000);
            }
            map_sz = (sz + (2ULL * 1024 * 1024) - 1) & ~((2ULL * 1024 * 1024) - 1);
            buf = rpc_alloc(map_sz);
            if (!buf) continue;
            size_t done = 0;
            int read_ok = 1;
            while (done < sz) {
                size_t chunk = (sz - done > 4 * 1024 * 1024) ? (4 * 1024 * 1024) : (sz - done);
                ssize_t r = pread(e->fd_q4hex, (uint8_t *)buf + done, chunk, foff + (off_t)done);
                if (r <= 0) { read_ok = 0; break; }
                done += (size_t) r;
            }
            if (!read_ok) { p_rpcmem_free(buf); buf = NULL; fprintf(stderr, "FATAL: pread slab[%u] failed\n", s); return -12; }
            fd = p_rpcmem_to_fd(buf);
            dmabuf_sync(fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
            dmabuf_sync(fd, DMA_BUF_SYNC_END   | DMA_BUF_SYNC_WRITE);
            e1 = p_fastrpc_mmap(e->domain_id, fd, buf, 0, map_sz, FASTRPC_MAP_FD_DELAYED_EXTENDED);
            if (e1 != 0) e1 = p_fastrpc_mmap(e->domain_id, fd, buf, 0, map_sz, FASTRPC_MAP_FD_EXTENDED);
            if (e1 != 0) {
                p_rpcmem_free(buf);
                map_sz = 256ULL * 1024 * 1024;
                buf = rpc_alloc(map_sz);
                if (!buf) continue;
                done = 0;
                while (done < sz) {
                    size_t chunk = (sz - done > 4 * 1024 * 1024) ? (4 * 1024 * 1024) : (sz - done);
                    ssize_t r = pread(e->fd_q4hex, (uint8_t *)buf + done, chunk, foff + (off_t)done);
                    if (r <= 0) { read_ok = 0; break; }
                    done += (size_t) r;
                }
                if (!read_ok) { p_rpcmem_free(buf); buf = NULL; fprintf(stderr, "FATAL: pread slab[%u] failed\n", s); return -12; }
                fd = p_rpcmem_to_fd(buf);
                // Flush ARM64 CPU cache to DRAM on fallback path too!
                dmabuf_sync(fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_WRITE);
                dmabuf_sync(fd, DMA_BUF_SYNC_END   | DMA_BUF_SYNC_WRITE);
                e1 = p_fastrpc_mmap(e->domain_id, fd, buf, 0, map_sz, FASTRPC_MAP_FD_DELAYED_EXTENDED);
                if (e1 != 0) e1 = p_fastrpc_mmap(e->domain_id, fd, buf, 0, map_sz, FASTRPC_MAP_FD_EXTENDED);
            }
            dsp_va = 0;
            e2 = (e1 == 0) ? qwen4_dsp_map_slab(e->dsp_h, s, (uint32_t)fd, map_sz, (uint64 *)&dsp_va) : e1;
            if (e1 == 0 && e2 == 0) break;
            if (e1 == 0) p_fastrpc_munmap(e->domain_id, fd, buf, map_sz);
            p_rpcmem_free(buf);
            buf = NULL;
        }
        if (!buf || e1 != 0 || e2 != 0) {
            fprintf(stderr, "FATAL: map_slab[%u] dom=%d sz=%zu map_sz=%zu fd=%d buf=%p host=0x%x dsp=0x%x\n",
                    s, e->domain_id, sz, map_sz, fd, buf, (unsigned)e1, (unsigned)e2);
            return -13;
        }
        e->slabs[s]    = buf;
        e->slab_fds[s] = fd;
        e->slab_szs[s] = map_sz;
        e->hdr.slab_dsp_vas[s] = dsp_va;
        e->n_mapped_slabs = s + 1;
        posix_fadvise(e->fd_q4hex, foff, (off_t)sz, POSIX_FADV_DONTNEED);
        total_loaded += sz;
        if (s < 10 || (s + 1) % 5 == 0 || (s + 1) % 7 == 0 || s + 1 == e->hdr.n_slabs) {
            fprintf(stderr, "[Qwen4-Hex81] Mapped %u/%u slabs (%.2f GiB, map_sz=%zu, dsp_va=0x%llx)\n",
                    s + 1, e->hdr.n_slabs, (double)total_loaded / (1024.0*1024.0*1024.0), map_sz, (unsigned long long)dsp_va);
        }
    }

    // 6B. Optional DFlash-2 speculative draft model into slab #35!
    if (df2_path && df2_path[0]) {
        engine_load_df2(e, df2_path);
    }

    // 7. Launch parallel UFS 4.1 Engram prefetcher pool
    for (int i = 0; i < PLE_N_WORKERS; ++i) {
        e->ple_warg[i].e   = e;
        e->ple_warg[i].wid = i;
        pthread_create(&e->ple_th[i], NULL, ple_prefetch_thread, &e->ple_warg[i]);
    }
    e->ready = 1;
    fprintf(stderr, "[Qwen4-Hex81] READY in %.2fs! (%.2f GiB in Hexagon v81 40-bit VA, DFlash-2=%s)\n",
            now_sec() - t0, (double)total_loaded / (1024.0*1024.0*1024.0), e->has_df2 ? "ON" : "OFF");
    return 0;
}

static void engine_unload(q4_engine_t * e) {
    if (!e) return;
    e->ready = 0;
    pthread_mutex_lock(&e->ple_mtx);
    e->ple_quit = 1;
    pthread_cond_broadcast(&e->ple_cv);
    pthread_mutex_unlock(&e->ple_mtx);
    for (int i = 0; i < PLE_N_WORKERS; ++i) {
        if (e->ple_th[i]) { pthread_join(e->ple_th[i], NULL); e->ple_th[i] = 0; }
    }
    if (e->dsp_h) {
        qwen4_dsp_shutdown(e->dsp_h);
    }
    for (uint32_t s = 0; s < e->n_mapped_slabs; ++s) {
        if (e->slabs[s]) {
            int uerr = p_fastrpc_munmap(e->domain_id, e->slab_fds[s], e->slabs[s], e->slab_szs[s]);
            if (uerr != 0) {
                fprintf(stderr, "[Qwen4-Hex81] warn: fastrpc_munmap slab[%u] err=0x%x\n", s, (unsigned)uerr);
            }
            p_rpcmem_free(e->slabs[s]);
            e->slabs[s] = NULL;
        }
    }
    e->n_mapped_slabs = 0;
    if (e->state_buf) {
        int uerr = p_fastrpc_munmap(e->domain_id, e->state_fd, e->state_buf, e->state_sz);
        if (uerr != 0) {
            fprintf(stderr, "[Qwen4-Hex81] warn: fastrpc_munmap state_buf err=0x%x\n", (unsigned)uerr);
        }
        p_rpcmem_free(e->state_buf);
        e->state_buf = NULL;
    }
    if (e->io) {
        int uerr = p_fastrpc_munmap(e->domain_id, e->io_fd, e->io, e->io_sz);
        if (uerr != 0) {
            fprintf(stderr, "[Qwen4-Hex81] warn: fastrpc_munmap io err=0x%x\n", (unsigned)uerr);
        }
        p_rpcmem_free(e->io);
        e->io = NULL;
    }
    if (e->dsp_h) {
        qwen4_dsp_close(e->dsp_h);
        e->dsp_h = 0;
    }
    if (e->df2_mmap)      { munmap((void *)e->df2_mmap, e->df2_mmap_sz); e->df2_mmap = NULL; e->df2_mmap_sz = 0; }
    if (e->fd_df2 >= 0)   { close(e->fd_df2);   e->fd_df2   = -1; }
    if (e->fd_ple >= 0)   { close(e->fd_ple);   e->fd_ple   = -1; }
    if (e->fd_q4hex >= 0) { close(e->fd_q4hex); e->fd_q4hex = -1; }
    free(e->pen_counts);
    e->pen_counts = NULL;
    q4_bpe_free(&e->bpe);
    fprintf(stderr, "\n[Qwen4-Hex81] Engine unloaded & all Hexagon v81 RAM freed!\n");
}

static void engine_reset(q4_engine_t * e) {
    e->cur_pos = 0;
    e->pending_commit_k = 0;
    qwen4_dsp_reset_state(e->dsp_h);
}

static inline void compute_ple_rows_at(const q4_engine_t * e, int pos, int32_t tok, uint32_t out_rows[16]) {
    int64_t ctx[Q4_PLE_NGRAM];
    int64_t eos = (int64_t) e->hdr.ple_eos_token_id;
    ctx[0] = tok;
    int cut = 0;
    for (int k = 1; k < Q4_PLE_NGRAM; ++k) {
        int32_t pt = (pos - k >= 0) ? e->tok_hist[pos - k] : -1;
        if (cut || pt < 0 || pt == eos) { cut = 1; ctx[k] = eos; }
        else ctx[k] = pt;
    }
    for (int n = 2; n <= Q4_PLE_NGRAM; ++n) {
        uint64_t mixed = (uint64_t)ctx[0] * e->hdr.ple_multipliers[0];
        for (int j = 1; j < n; ++j) mixed ^= (uint64_t)ctx[j] * e->hdr.ple_multipliers[j];
        int base = (n - 2) * 8;
        for (int g = 0; g < 8; ++g) {
            int h = base + g;
            out_rows[h] = (uint32_t)(mixed % e->hdr.ple_head_vocab_sizes[h] + e->hdr.ple_head_offsets[h]);
        }
    }
}

static inline int pread_tok_embd(const q4_engine_t * e, int32_t tok, float * dst) {
    uint8_t emb_raw[1152];
    off_t emb_off = (off_t)(e->hdr.tok_embd_file_offset + (uint64_t)tok * 1152ULL);
    if (pread(e->fd_q4hex, emb_raw, 1152, emb_off) != 1152) return -1;
    q4_dequant_row(Q4_GGML_IQ4_NL, emb_raw, dst, Q4_N_EMBD);
    return 0;
}

static int engine_commit_pending(q4_engine_t * e) {
    if (e->pending_commit_k == 0) return 0;
    e->io->cmd           = Q4_CMD_COMMIT_ONLY;
    e->io->prev_commit_k = e->pending_commit_k;
    __sync_synchronize();
    dmabuf_sync(e->io_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
    int err = qwen4_dsp_step_token(e->dsp_h);
    dmabuf_sync(e->io_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
    e->pending_commit_k = 0;
    return (err == AEE_SUCCESS) ? 0 : -1;
}

// Execute ONE token step on Hexagon v81 DSP while overlapping UFS 4.1 Engram pread with Layer 0!
static int engine_step_batch(q4_engine_t * e, const int32_t * toks, int B,
                             int commit_now, int capture_feats, uint32_t logits_mask);

static int engine_step(q4_engine_t * e, int32_t tok, int compute_logits) {
    if (e->hdr.version >= 2u) {
        if (e->pending_commit_k > 0) engine_commit_pending(e);
        if (engine_step_batch(e, &tok, 1, 1, 0, compute_logits ? 1u : 0u) != 0) return -3;
        if (compute_logits) {
            e->io->argmax_token = e->io->batch_argmax_token[0];
            e->io->argmax_logit = e->io->batch_argmax_logit[0];
            memcpy(e->io->top_ids,    e->io->batch_top_ids[0],    sizeof(e->io->top_ids));
            memcpy(e->io->top_logits, e->io->batch_top_logits[0], sizeof(e->io->top_logits));
        }
        return 0;
    }
    if (e->pending_commit_k > 0) engine_commit_pending(e);
    int pos = e->cur_pos;
    if (pos >= 4095) return -1;
    e->tok_hist[pos] = tok;

    if (pread_tok_embd(e, tok, e->io->tok_embd) != 0) return -2;
    e->io->cmd            = Q4_CMD_STEP_ONE;
    e->io->pos            = pos;
    e->io->compute_logits = (uint32_t) compute_logits;
    e->io->ple_ready      = 0;
    __sync_synchronize();
    dmabuf_sync(e->io_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);

    compute_ple_rows_at(e, pos, tok, e->ple_rows);
    pthread_mutex_lock(&e->ple_mtx);
    e->ple_done_cnt = 0;
    e->ple_req_batch_n = 0;
    e->ple_req_seq++;
    pthread_cond_broadcast(&e->ple_cv);
    pthread_mutex_unlock(&e->ple_mtx);

    int err = qwen4_dsp_step_token(e->dsp_h);
    dmabuf_sync(e->io_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
    if (err != AEE_SUCCESS) {
        fprintf(stderr, "[Qwen4-Hex81] step_token error 0x%x at pos=%d\n", (unsigned)err, pos);
        return -3;
    }
    e->cur_pos++;
    return 0;
}

// Execute BATCH of B tokens [1..8] on Hexagon v81 DSP (shared dense weights + deduplicated MoE!)
// Note: for speculative verify (commit_now=0), caller updates e->cur_pos += accepted_k and e->pending_commit_k = accepted_k!
static int engine_step_batch(q4_engine_t * e, const int32_t * toks, int B,
                             int commit_now, int capture_feats, uint32_t logits_mask) {
    int pos0 = e->cur_pos;
    if (pos0 + B >= 4096) return -1;
    for (int b = 0; b < B; ++b) {
        e->tok_hist[pos0 + b] = toks[b];
        if (pread_tok_embd(e, toks[b], e->io->batch_tok_embd[b]) != 0) return -2;
        compute_ple_rows_at(e, pos0 + b, toks[b], e->ple_batch_rows[b]);
    }
    e->io->cmd                  = Q4_CMD_STEP_BATCH;
    e->io->pos                  = pos0;
    e->io->batch_n              = (uint32_t) B;
    e->io->commit_now           = (uint32_t) commit_now;
    e->io->prev_commit_k        = e->pending_commit_k;
    e->io->capture_target_feats = (uint32_t) capture_feats;
    e->io->logits_mask          = logits_mask;
    e->io->ple_ready            = 0;
    __sync_synchronize();
    dmabuf_sync(e->io_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);

    pthread_mutex_lock(&e->ple_mtx);
    e->ple_done_cnt = 0;
    e->ple_req_batch_n = B;
    e->ple_req_seq++;
    pthread_cond_broadcast(&e->ple_cv);
    pthread_mutex_unlock(&e->ple_mtx);

    int err = qwen4_dsp_step_token(e->dsp_h);
    dmabuf_sync(e->io_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
    if (err != AEE_SUCCESS) {
        fprintf(stderr, "[Qwen4-Hex81] step_batch(B=%d) error 0x%x at pos0=%d\n", B, (unsigned)err, pos0);
        return -3;
    }
    e->pending_commit_k = 0;
    if (commit_now) e->cur_pos += B;
    return 0;
}

static int engine_df2_inject(q4_engine_t * e, int pos0, int n) {
    if (!e->has_df2 || n <= 0) return 0;
    e->io->cmd     = Q4_CMD_DFLASH2_INJECT;
    e->io->pos     = pos0;
    e->io->batch_n = (uint32_t) n;
    __sync_synchronize();
    dmabuf_sync(e->io_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
    int err = qwen4_dsp_step_token(e->dsp_h);
    dmabuf_sync(e->io_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
    return (err == AEE_SUCCESS) ? 0 : -1;
}

// Q8_0 dot product of one 256-dim selector row (8 blocks x 34 bytes = 272 bytes) with float[256]
static inline float q8_0_dot_256(const uint8_t * raw, const float * v) {
#ifdef __aarch64__
    float32x4_t v_acc = vdupq_n_f32(0.0f);
    for (int blk = 0; blk < 8; ++blk) {
        const uint8_t * bp = raw + blk * 34;
        uint16_t dh; memcpy(&dh, bp, 2);
        float d = q4_fp16_to_f32(dh);
        const int8_t * qs = (const int8_t *)(bp + 2);
        const float * vp = v + blk * 32;
        int8x16_t q0 = vld1q_s8(qs);
        int8x16_t q1 = vld1q_s8(qs + 16);
        int16x8_t q0l = vmovl_s8(vget_low_s8(q0)),  q0h = vmovl_s8(vget_high_s8(q0));
        int16x8_t q1l = vmovl_s8(vget_low_s8(q1)),  q1h = vmovl_s8(vget_high_s8(q1));
        float32x4_t s0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0l))),  vld1q_f32(vp + 0));
        float32x4_t s1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(q0l))), vld1q_f32(vp + 4));
        s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0h))),  vld1q_f32(vp + 8));
        s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q0h))), vld1q_f32(vp + 12));
        s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1l))),  vld1q_f32(vp + 16));
        s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1l))), vld1q_f32(vp + 20));
        s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1h))),  vld1q_f32(vp + 24));
        s1 = vfmaq_f32(s1, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1h))), vld1q_f32(vp + 28));
        v_acc = vfmaq_n_f32(v_acc, vaddq_f32(s0, s1), d);
    }
    return vaddvq_f32(v_acc);
#else
    float acc = 0.0f;
    for (int blk = 0; blk < 8; ++blk) {
        const uint8_t * bp = raw + blk * 34;
        uint16_t dh; memcpy(&dh, bp, 2);
        float d = q4_fp16_to_f32(dh);
        const int8_t * qs = (const int8_t *)(bp + 2);
        const float * vp = v + blk * 32;
        float bsum = 0.0f;
        for (int j = 0; j < 32; ++j) bsum += (float)qs[j] * vp[j];
        acc += d * bsum;
    }
    return acc;
#endif
}

static inline void q8_0_dequant_256(const uint8_t * raw, float * out) {
    for (int blk = 0; blk < 8; ++blk) {
        const uint8_t * bp = raw + blk * 34;
        uint16_t dh; memcpy(&dh, bp, 2);
        float d = q4_fp16_to_f32(dh);
        const int8_t * qs = (const int8_t *)(bp + 2);
        float * op = out + blk * 32;
        for (int j = 0; j < 32; ++j) op[j] = (float)qs[j] * d;
    }
}

static uint64_t g_rng = 0x9E3779B97F4A7C15ULL;
static inline uint64_t splitmix64(uint64_t z) {
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z ^= (z >> 31);
    return z ? z : 0x9E3779B97F4A7C15ULL;
}
static inline float rand_u01(void) {
    g_rng ^= g_rng >> 12; g_rng ^= g_rng << 25; g_rng ^= g_rng >> 27;
    return (float)((g_rng * 2685821657736338717ULL) >> 40) * (1.0f / 16777216.0f);
}

// =========================================================================
// GENERATION PARAMETERS, PENALTIES & SPECULATIVE SAMPLING
// =========================================================================
#define Q4_DRY_BASE         1.75f
#define Q4_DRY_ALLOWED_LEN  8
#define Q4_DRY_LAST_N       512
#define Q4_DRY_MAX_MATCH    64
#define Q4_DRY_MAX_PENALTY  12.0f
#define Q4_THINK_GRACE_TOKS 48

typedef struct {
    float    temp;
    float    top_p;
    int      top_k;
    float    min_p;
    float    presence_penalty;
    float    repeat_penalty;
    float    frequency_penalty;
    float    dry_multiplier;
    uint64_t seed;
    int      reasoning_budget; // 0 = off, >0 = soft cap (+48 tok grace) inside <think>, -1 = unlimited
    char     reasoning_effort[16]; // "off" | "low" | "high" | "xhigh"
    int      max_toks;
    int      stream;
} q4_gen_params_t;

// Stop/anomaly diagnostic bitmask passed in timings callback
#define Q4_FLAG_THINK_FORCED      1
#define Q4_FLAG_THINK_LOOP_CLOSED 2 // advisory: repetition detected while in thinking (non-blocking)
#define Q4_FLAG_LOOP_ABORTED      4 // advisory: repetition detected while in answer (non-blocking)
#define Q4_FLAG_HIT_MAX_TOKENS    8
#define Q4_FLAG_HIT_CTX_LIMIT     16
#define Q4_FLAG_UNCLOSED_THINK    32

typedef struct {
    uint16_t * counts;        // [Q4_N_VOCAB], backed by e->pen_counts
    int32_t    hist[4096];    // generated tokens in current completion
    int        n_hist;
    int        dry_base;      // DRY history floor (reset on </think> so answers can reuse <think> drafts!)
    int32_t    think_end_tok; // </think> token ID (for speculative extra_toks boundary reset)
    int32_t    exempt[4];     // eos, pad, </think>
    int        n_exempt;
    int32_t    ban_tok;       // optional suppressed token (e.g. <think> after force-close)
} q4_pen_ctx_t;

static inline void pen_init(q4_pen_ctx_t * p, uint16_t * counts_buf, int32_t eos_id, int32_t pad_id, int32_t think_end_id) {
    p->counts        = counts_buf;
    p->n_hist        = 0;
    p->dry_base      = 0;
    p->think_end_tok = think_end_id;
    p->n_exempt      = 0;
    p->ban_tok       = -1;
    if (eos_id >= 0)       p->exempt[p->n_exempt++] = eos_id;
    if (pad_id >= 0)       p->exempt[p->n_exempt++] = pad_id;
    if (think_end_id >= 0) p->exempt[p->n_exempt++] = think_end_id;
}

// Fast O(period) tail repetition + short-window duplicate n-gram loop detector over generated token IDs (zero heap alloc).
// Triggers ONLY on unmistakable degenerate repetition (never on normal prose/code/tables).
static inline int pen_detect_loop(const q4_pen_ctx_t * p, int min_pos) {
    if (!p) return 0;
    int len = p->n_hist - min_pos;
    if (len < 24) return 0;
    int max_p = len / 3;
    if (max_p > 192) max_p = 192;
    for (int period = 1; period <= max_p; ++period) {
        int m = 0;
        int max_m = len - period;
        if (max_m > 384) max_m = 384;
        while (m < max_m && p->hist[p->n_hist - 1 - m] == p->hist[p->n_hist - 1 - m - period]) {
            m++;
        }
        if (period == 1 && m >= 24) return 1;
        if (period >= 2 && period <= 4 && m >= 28) return 1;
        if (period >= 5 && m >= period * 2 && m >= 24) return 1;
    }
    // Catch slightly-mutating formula/phrase loops where exact periodicity breaks on 1-2 mutated tokens:
    // 1) 8-token n-gram near the tail appearing >= 4 non-overlapping times within the last 256 tokens
    if (len >= 32) {
        int win = len < 256 ? len : 256;
        int w_start = p->n_hist - win;
        for (int off = 0; off <= 16; off += 8) {
            int needle = p->n_hist - 8 - off;
            if (needle < w_start) break;
            int hits = 0;
            for (int pos = w_start; pos <= p->n_hist - 8; ) {
                int eq = 1;
                for (int k = 0; k < 8; ++k) {
                    if (p->hist[pos + k] != p->hist[needle + k]) { eq = 0; break; }
                }
                if (eq) {
                    hits++;
                    if (hits >= 4) return 1;
                    pos += 8;
                } else {
                    pos++;
                }
            }
        }
    }
    // 2) Tail 6-token n-gram appearing >= 5 non-overlapping times within the last 128 tokens
    if (len >= 30) {
        int win = len < 128 ? len : 128;
        int w_start = p->n_hist - win;
        int needle = p->n_hist - 6;
        int hits = 0;
        for (int pos = w_start; pos <= p->n_hist - 6; ) {
            int eq = 1;
            for (int k = 0; k < 6; ++k) {
                if (p->hist[pos + k] != p->hist[needle + k]) { eq = 0; break; }
            }
            if (eq) {
                hits++;
                if (hits >= 5) return 1;
                pos += 6;
            } else {
                pos++;
            }
        }
    }
    return 0;
}

static inline void pen_reset(q4_pen_ctx_t * p) {
    if (p->counts) {
        for (int i = 0; i < p->n_hist; ++i) {
            int32_t t = p->hist[i];
            if (t >= 0 && t < Q4_N_VOCAB) p->counts[t] = 0;
        }
    }
    p->n_hist = 0;
    p->dry_base = 0;
}

static inline void pen_add(q4_pen_ctx_t * p, int32_t tok) {
    if (!p || tok < 0 || tok >= Q4_N_VOCAB) return;
    if (p->n_hist < 4096) p->hist[p->n_hist++] = tok;
    if (p->counts && p->counts[tok] < 65535u) p->counts[tok]++;
}

static inline int pen_is_exempt(const q4_pen_ctx_t * p, int32_t tok) {
    for (int i = 0; i < p->n_exempt; ++i) {
        if (p->exempt[i] == tok) return 1;
    }
    return 0;
}

static inline int pen_count_all(const q4_pen_ctx_t * p, int32_t tok, const int32_t * extra, int n_extra) {
    if (!p || tok < 0 || tok >= Q4_N_VOCAB) return 0;
    int c = p->counts ? (int)p->counts[tok] : 0;
    for (int i = 0; i < n_extra; ++i) {
        if (extra[i] == tok) c++;
    }
    return c;
}

static inline int pen_count_recent(const q4_pen_ctx_t * p, int32_t tok, const int32_t * extra, int n_extra, int window) {
    if (!p) return 0;
    int c = 0;
    for (int i = 0; i < n_extra; ++i) {
        if (extra[i] == tok) c++;
    }
    int rem = window - n_extra;
    if (rem > 0) {
        int start = p->n_hist - rem;
        if (start < 0) start = 0;
        for (int i = start; i < p->n_hist; ++i) {
            if (p->hist[i] == tok) c++;
        }
    }
    return c;
}

static inline int gp_has_tok_penalties(const q4_gen_params_t * gp) {
    return gp && (gp->repeat_penalty > 1.0001f ||
                  fabsf(gp->presence_penalty) > 1e-4f ||
                  fabsf(gp->frequency_penalty) > 1e-4f);
}

static inline int gp_has_dry(const q4_gen_params_t * gp) {
    return gp && gp->dry_multiplier > 1e-4f;
}

static inline int gp_has_penalties(const q4_gen_params_t * gp) {
    return gp_has_tok_penalties(gp) || gp_has_dry(gp);
}

static inline int32_t pen_seq_at(const q4_pen_ctx_t * p, const int32_t * extra, int n_extra, int idx) {
    (void)n_extra;
    return (idx < p->n_hist) ? p->hist[idx] : extra[idx - p->n_hist];
}

// Lightweight DRY (Don't Repeat Yourself) sequence-level repetition penalty over the last <=512 generated tokens.
// Penalizes candidates extending an exact suffix of length L >= 8 (leaves 3-7 tok XML/SVG/code syntax untouched while
// crushing >=8-tok multi-line/prose loops up to -12.0 logits). Respects pen->dry_base so answers never clash with <think>.
static void apply_dry_penalties(const int32_t * cand_ids, float * cand_logits, int n_cand,
                                const q4_gen_params_t * gp, const q4_pen_ctx_t * pen,
                                const int32_t * extra, int n_extra) {
    if (!pen || !gp_has_dry(gp) || n_cand <= 0) return;
    int total_len = pen->n_hist + n_extra;
    int dry_base = pen->dry_base;
    if (pen->think_end_tok >= 0 && extra && n_extra > 0) {
        for (int k = 0; k < n_extra; ++k) {
            if (extra[k] == pen->think_end_tok) dry_base = pen->n_hist + k + 1;
        }
    }
    int win_start = total_len - Q4_DRY_LAST_N;
    if (win_start < dry_base) win_start = dry_base;
    if (total_len - win_start < Q4_DRY_ALLOWED_LEN + 1) return;
    int last_idx = total_len - 1;
    int32_t last_tok = pen_seq_at(pen, extra, n_extra, last_idx);

    int max_l[Q4_LM_TOP_K];
    int n_cap = (n_cand <= Q4_LM_TOP_K) ? n_cand : Q4_LM_TOP_K;
    memset(max_l, 0, (size_t)n_cap * sizeof(int));

    for (int j = win_start; j < last_idx; ++j) {
        if (pen_seq_at(pen, extra, n_extra, j) != last_tok) continue;
        int L = 1;
        int max_back = j - win_start + 1;
        if (max_back > Q4_DRY_MAX_MATCH) max_back = Q4_DRY_MAX_MATCH;
        while (L < max_back &&
               pen_seq_at(pen, extra, n_extra, j - L) == pen_seq_at(pen, extra, n_extra, last_idx - L)) {
            L++;
        }
        if (L < Q4_DRY_ALLOWED_LEN) continue;
        int32_t next_tok = pen_seq_at(pen, extra, n_extra, j + 1);
        for (int i = 0; i < n_cap; ++i) {
            if (cand_ids[i] == next_tok) {
                if (L > max_l[i]) max_l[i] = L;
                break;
            }
        }
    }
    for (int i = 0; i < n_cap; ++i) {
        if (max_l[i] >= Q4_DRY_ALLOWED_LEN && !pen_is_exempt(pen, cand_ids[i])) {
            int excess = max_l[i] - Q4_DRY_ALLOWED_LEN;
            if (excess > 16) excess = 16;
            float dpen = gp->dry_multiplier * powf(Q4_DRY_BASE, (float)excess);
            if (dpen > Q4_DRY_MAX_PENALTY) dpen = Q4_DRY_MAX_PENALTY;
            cand_logits[i] -= dpen;
        }
    }
}

static inline float apply_pen_logit(float l, int32_t tok, const q4_gen_params_t * gp,
                                    const q4_pen_ctx_t * pen, const int32_t * extra, int n_extra) {
    if (!pen || !gp || pen_is_exempt(pen, tok)) return l;
    int cnt_all = pen_count_all(pen, tok, extra, n_extra);
    if (cnt_all <= 0) return l;
    if (gp->repeat_penalty > 1.0001f) {
        int cnt_rec = pen_count_recent(pen, tok, extra, n_extra, 128);
        if (cnt_rec > 0) {
            if (l <= 0.0f) l *= gp->repeat_penalty;
            else           l /= gp->repeat_penalty;
        }
    }
    if (fabsf(gp->presence_penalty) > 1e-4f)  l -= gp->presence_penalty;
    if (fabsf(gp->frequency_penalty) > 1e-4f) l -= gp->frequency_penalty * (float)cnt_all;
    return l;
}

// Run DFlash-2 5-layer DSP draft + CPU selector lattice walk -> returns n_draft tokens!
// Applies the same presence/repeat/frequency/DRY penalties so draft proposals stay aligned with penalized target!
// If temp > 1e-4 and top_k != 1, fills draft_q[i] = Q_i(draft[i]) AND optional draft_q_all[i][0..15] for exact lossless rejection sampling!
static int engine_df2_draft_ex(q4_engine_t * e, int pos0, int32_t anchor, int n_draft,
                               const q4_gen_params_t * gp, const q4_pen_ctx_t * pen,
                               int32_t * out_draft, float * out_q,
                               float (*out_q_all)[Q4DF2_SEL_TOPK], double * out_sel_us) {
    if (!e->has_df2 || n_draft < 1) return 0;
    if (n_draft > Q4DF2_BLOCK_SIZE - 1) n_draft = Q4DF2_BLOCK_SIZE - 1;
    int B = n_draft + 1;
    float temp = gp ? gp->temp : 0.0f;
    int   top_k = gp ? gp->top_k : 1;
    int   has_tok_pen = (pen != NULL) && gp_has_tok_penalties(gp);
    int   has_dry = (pen != NULL) && gp_has_dry(gp);

    if (pread_tok_embd(e, anchor, e->io->batch_tok_embd[0]) != 0) return -1;
    for (int i = 1; i < B; ++i) {
        memcpy(e->io->batch_tok_embd[i], e->mask_embd, Q4_N_EMBD * sizeof(float));
    }
    e->io->cmd     = Q4_CMD_DFLASH2_DRAFT;
    e->io->pos     = pos0;
    e->io->batch_n = (uint32_t) B;
    __sync_synchronize();
    dmabuf_sync(e->io_fd, DMA_BUF_SYNC_END | DMA_BUF_SYNC_WRITE);
    int err = qwen4_dsp_step_token(e->dsp_h);
    dmabuf_sync(e->io_fd, DMA_BUF_SYNC_START | DMA_BUF_SYNC_READ);
    if (err != AEE_SUCCESS) return -2;

    // CPU Selector Lattice Walk (only n_draft * 17 rows = ~32 KB pread -> < 0.2 ms!)
    double ts0 = now_sec();
    uint32_t rb = e->df2_hdr.sel_row_bytes; // 272 bytes
    uint8_t raw_prev[304], raw_next[304];
    float prev_f[Q4DF2_SEL_RANK], cond[Q4DF2_SEL_RANK];

    int32_t pred_tok = anchor;
    for (int i = 0; i < n_draft; ++i) {
        uint64_t poff = e->df2_hdr.sel_prev_file_offset + (uint64_t)pred_tok * rb;
        const uint8_t * prev_ptr = raw_prev;
        if (e->df2_mmap && poff + rb <= e->df2_mmap_sz) {
            prev_ptr = e->df2_mmap + poff;
        } else {
            if (pread(e->fd_df2, raw_prev, rb, (off_t)poff) != (ssize_t)rb) return -3;
        }
        q8_0_dequant_256(prev_ptr, prev_f);
        const float * g = e->io->df2_gate[i];
        for (int r = 0; r < Q4DF2_SEL_RANK; ++r) cond[r] = prev_f[r] * g[r];

        float scores[Q4DF2_SEL_TOPK];
        for (int c = 0; c < Q4DF2_SEL_TOPK; ++c) {
            int32_t cid = e->io->df2_cand_ids[i][c];
            uint64_t noff = e->df2_hdr.sel_next_file_offset + (uint64_t)cid * rb;
            float pair_s = 0.0f;
            if (e->df2_mmap && noff + rb <= e->df2_mmap_sz) {
                pair_s = q8_0_dot_256(e->df2_mmap + noff, cond);
            } else if (pread(e->fd_df2, raw_next, rb, (off_t)noff) == (ssize_t)rb) {
                pair_s = q8_0_dot_256(raw_next, cond);
            }
            float sc = pair_s + e->io->df2_cand_unary[i][c];
            if (pen && pen->ban_tok >= 0 && cid == pen->ban_tok) sc = -1e30f;
            else if (has_tok_pen) sc = apply_pen_logit(sc, cid, gp, pen, out_draft, i);
            scores[c] = sc;
        }
        if (has_dry) {
            apply_dry_penalties(e->io->df2_cand_ids[i], scores, Q4DF2_SEL_TOPK, gp, pen, out_draft, i);
        }
        int best_c = 0;
        float best_s = -1e30f;
        for (int c = 0; c < Q4DF2_SEL_TOPK; ++c) {
            if (scores[c] > best_s) { best_s = scores[c]; best_c = c; }
        }

        if (temp > 1e-4f && top_k != 1 && out_q) {
            float probs[Q4DF2_SEL_TOPK], sum = 0.0f;
            for (int c = 0; c < Q4DF2_SEL_TOPK; ++c) {
                probs[c] = (scores[c] <= -1e20f) ? 0.0f : expf((scores[c] - best_s) / temp);
                sum += probs[c];
            }
            if (sum <= 0.0f) {
                for (int c = 0; c < Q4DF2_SEL_TOPK; ++c) probs[c] = (c == best_c) ? 1.0f : 0.0f;
            } else {
                for (int c = 0; c < Q4DF2_SEL_TOPK; ++c) probs[c] /= sum;
                if (gp && gp->min_p > 0.0f) {
                    float p_thresh = probs[best_c] * gp->min_p;
                    float sum2 = 0.0f;
                    for (int c = 0; c < Q4DF2_SEL_TOPK; ++c) {
                        if (c != best_c && probs[c] < p_thresh) probs[c] = 0.0f;
                        sum2 += probs[c];
                    }
                    if (sum2 > 0.0f) {
                        for (int c = 0; c < Q4DF2_SEL_TOPK; ++c) probs[c] /= sum2;
                    }
                }
            }
            for (int c = 0; c < Q4DF2_SEL_TOPK; ++c) {
                if (out_q_all) out_q_all[i][c] = probs[c];
            }
            float r = rand_u01();
            float acc = 0.0f;
            int pick = best_c;
            for (int c = 0; c < Q4DF2_SEL_TOPK; ++c) {
                if (probs[c] <= 0.0f) continue;
                acc += probs[c];
                if (r < acc) { pick = c; break; }
            }
            best_c = pick;
            out_q[i] = probs[best_c];
        } else {
            if (out_q) out_q[i] = 1.0f;
            if (out_q_all) {
                for (int c = 0; c < Q4DF2_SEL_TOPK; ++c) out_q_all[i][c] = (c == best_c) ? 1.0f : 0.0f;
            }
        }
        pred_tok = e->io->df2_cand_ids[i][best_c];
        out_draft[i] = pred_tok;
    }
    if (out_sel_us) *out_sel_us = (now_sec() - ts0) * 1e6;
    return n_draft;
}

static int engine_df2_draft(q4_engine_t * e, int pos0, int32_t anchor, int n_draft,
                            float temp, int32_t * out_draft, float * out_q, double * out_sel_us) {
    q4_gen_params_t gp;
    memset(&gp, 0, sizeof(gp));
    gp.temp = temp;
    gp.top_p = 1.0f;
    gp.top_k = (temp > 1e-4f ? Q4_LM_TOP_K : 1);
    gp.repeat_penalty = 1.0f;
    snprintf(gp.reasoning_effort, sizeof(gp.reasoning_effort), "off");
    return engine_df2_draft_ex(e, pos0, anchor, n_draft, &gp, NULL, out_draft, out_q, NULL, out_sel_us);
}

typedef void (*q4_prefill_cb_t)(int done_toks, int total_toks, double elapsed_ms, double pp_s, void * ctx);

// Batched prefill (chunks of up to Q4_MAX_BATCH=24 on v2 HMX, 8 on v1) + DFlash-2 injection!
// Calls optional on_prefill before chunk 0 and after every chunk so long prefills show live elapsed time & tok/s!
static int engine_prefill_ex(q4_engine_t * e, const int32_t * toks, int n_prompt, int32_t * out_first_tok,
                             float temp, float top_p, int top_k,
                             q4_prefill_cb_t on_prefill, void * cb_ctx) {
    (void)temp; (void)top_p; (void)top_k;
    if (n_prompt <= 0) return -1;
    int max_chunk = (e->hdr.version >= 2u) ? Q4_MAX_BATCH : Q4_MAX_SPEC_BATCH;
    double tp0 = now_sec();
    if (on_prefill) on_prefill(0, n_prompt, 0.0, 0.0, cb_ctx);
    int i = 0;
    while (i < n_prompt) {
        if (e->gen_abort || e->stop_flag) return -3;
        int chunk = n_prompt - i;
        if (chunk > max_chunk) chunk = max_chunk;
        int is_last = (i + chunk == n_prompt);
        int pos0 = e->cur_pos;
        uint32_t lmask = is_last ? (1u << (chunk - 1)) : 0u;
        if (engine_step_batch(e, toks + i, chunk, 1, e->has_df2 ? 1 : 0, lmask) != 0) return -1;
        if (e->has_df2) {
            if (engine_df2_inject(e, pos0, chunk) != 0) return -2;
        }
        if (is_last) {
            int lb = chunk - 1;
            e->io->argmax_token = e->io->batch_argmax_token[lb];
            e->io->argmax_logit = e->io->batch_argmax_logit[lb];
            memcpy(e->io->top_ids,    e->io->batch_top_ids[lb],    sizeof(e->io->top_ids));
            memcpy(e->io->top_logits, e->io->batch_top_logits[lb], sizeof(e->io->top_logits));
            if (out_first_tok) *out_first_tok = e->io->argmax_token;
        }
        i += chunk;
        if (on_prefill) {
            double ms = (now_sec() - tp0) * 1000.0;
            double pps = (ms > 0.5) ? ((double)i * 1000.0 / ms) : 0.0;
            on_prefill(i, n_prompt, ms, pps, cb_ctx);
        }
    }
    return 0;
}

static int engine_prefill(q4_engine_t * e, const int32_t * toks, int n_prompt, int32_t * out_first_tok,
                          float temp, float top_p, int top_k) {
    return engine_prefill_ex(e, toks, n_prompt, out_first_tok, temp, top_p, top_k, NULL, NULL);
}

// Prepare penalized + re-sorted top-k/min-p/top-p probability distribution over DSP's valid Top-K (256) logits
// Guards against padded sentinel entries (id < 0 or logit <= -1e20f) so -1 can never be sampled!
static int prepare_topk_dist(const int32_t * raw_ids, const float * raw_logits,
                             const q4_gen_params_t * gp, const q4_pen_ctx_t * pen,
                             const int32_t * extra_toks, int n_extra,
                             int32_t out_ids[Q4_LM_TOP_K], float out_probs[Q4_LM_TOP_K]) {
    float adj[Q4_LM_TOP_K];
    int has_ban     = (pen != NULL && pen->ban_tok >= 0);
    int has_tok_pen = (pen != NULL) && gp_has_tok_penalties(gp);
    int has_dry     = (pen != NULL) && gp_has_dry(gp);
    int has_pen     = has_tok_pen || has_dry;
    int n_valid = 0;
    for (int i = 0; i < Q4_LM_TOP_K; ++i) {
        int32_t id = raw_ids[i];
        float   lg = raw_logits[i];
        if (id < 0 || id >= Q4_N_VOCAB || lg <= -1e20f) continue;
        if (has_ban && id == pen->ban_tok) continue;
        out_ids[n_valid] = id;
        adj[n_valid]     = has_tok_pen ? apply_pen_logit(lg, id, gp, pen, extra_toks, n_extra) : lg;
        n_valid++;
    }
    if (n_valid == 0) {
        out_ids[0] = (raw_ids[0] >= 0) ? raw_ids[0] : 0;
        out_probs[0] = 1.0f;
        return 1;
    }
    if (has_dry) {
        apply_dry_penalties(out_ids, adj, n_valid, gp, pen, extra_toks, n_extra);
    }
    if (has_pen) {
        // Re-sort descending so top-k / min-p / top-p / argmax operate on penalized logits!
        for (int i = 1; i < n_valid; ++i) {
            int32_t kid = out_ids[i];
            float   kl  = adj[i];
            int j = i - 1;
            while (j >= 0 && adj[j] < kl) {
                adj[j + 1]     = adj[j];
                out_ids[j + 1] = out_ids[j];
                j--;
            }
            adj[j + 1]     = kl;
            out_ids[j + 1] = kid;
        }
    }
    if (gp->temp <= 1e-4f || gp->top_k == 1) {
        out_probs[0] = 1.0f;
        return 1;
    }
    int n = (gp->top_k > 0 && gp->top_k < n_valid) ? gp->top_k : n_valid;
    float max_l = adj[0];
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) {
        out_probs[i] = expf((adj[i] - max_l) / gp->temp);
        sum += out_probs[i];
    }
    if (sum <= 0.0f) { out_probs[0] = 1.0f; return 1; }
    for (int i = 0; i < n; ++i) out_probs[i] /= sum;

    // Min-P truncation (llama.cpp semantics: keep tokens with p >= p_max * min_p, always keep index 0)
    if (gp->min_p > 0.0f && n > 1) {
        float p_thresh = out_probs[0] * gp->min_p;
        int n_mp = 1;
        float sum_mp = out_probs[0];
        while (n_mp < n && out_probs[n_mp] >= p_thresh) {
            sum_mp += out_probs[n_mp];
            n_mp++;
        }
        n = n_mp;
        if (sum_mp > 0.0f) {
            for (int i = 0; i < n; ++i) out_probs[i] /= sum_mp;
        }
    }

    float cum = 0.0f;
    int cut = n;
    for (int i = 0; i < n; ++i) {
        cum += out_probs[i];
        if (cum >= gp->top_p) { cut = i + 1; break; }
    }
    if (cut < 1) cut = 1;
    if (cum > 0.0f) {
        for (int i = 0; i < cut; ++i) out_probs[i] /= cum;
    }
    return cut;
}

static int32_t sample_topk_ex(const int32_t * ids, const float * logits,
                              const q4_gen_params_t * gp, const q4_pen_ctx_t * pen,
                              const int32_t * extra_toks, int n_extra) {
    int32_t p_ids[Q4_LM_TOP_K];
    float   p_probs[Q4_LM_TOP_K];
    int cut = prepare_topk_dist(ids, logits, gp, pen, extra_toks, n_extra, p_ids, p_probs);
    if (cut <= 1) return p_ids[0];
    float r = rand_u01(), acc = 0.0f;
    for (int i = 0; i < cut; ++i) {
        if (p_probs[i] <= 0.0f) continue;
        acc += p_probs[i];
        if (r < acc) return p_ids[i];
    }
    return p_ids[0];
}

// Exact lossless verification of n_draft tokens against penalized target batch_top_ids[0..n_draft]
// Subtracts full Q_i(x) across all 16 draft candidates on rejection -> exact max(0, P - Q) residual!
// Returns k = m + 1 accepted tokens in out_emitted[0..k-1] (last one is the new anchor!).
static int verify_spec_batch_ex(const q4hex_step_io_t * io, const int32_t * draft,
                                const float * draft_q, const float (*draft_q_all)[Q4DF2_SEL_TOPK],
                                int n_draft, const q4_gen_params_t * gp, const q4_pen_ctx_t * pen,
                                int32_t * out_emitted) {
    int greedy = (gp->temp <= 1e-4f || gp->top_k == 1);
    int m = 0;
    for (int i = 0; i < n_draft; ++i) {
        int32_t p_ids[Q4_LM_TOP_K];
        float   p_probs[Q4_LM_TOP_K];
        int cut = prepare_topk_dist(io->batch_top_ids[i], io->batch_top_logits[i], gp, pen, out_emitted, m, p_ids, p_probs);
        if (greedy) {
            int32_t tgt = p_ids[0];
            if (draft[i] == tgt) {
                out_emitted[m++] = draft[i];
            } else {
                out_emitted[m++] = tgt;
                return m;
            }
        } else {
            float p_d = 0.0f;
            int d_idx = -1;
            for (int j = 0; j < cut; ++j) {
                if (p_ids[j] == draft[i]) { p_d = p_probs[j]; d_idx = j; break; }
            }
            float q_d = (draft_q && draft_q[i] > 1e-6f) ? draft_q[i] : 1.0f;
            if (p_d > 0.0f && (p_d >= q_d || rand_u01() < (p_d / q_d))) {
                out_emitted[m++] = draft[i];
            } else {
                float rsum = 0.0f;
                for (int j = 0; j < cut; ++j) {
                    float q_j = 0.0f;
                    if (draft_q_all) {
                        for (int c = 0; c < Q4DF2_SEL_TOPK; ++c) {
                            if (io->df2_cand_ids[i][c] == p_ids[j]) { q_j = draft_q_all[i][c]; break; }
                        }
                    } else if (j == d_idx) {
                        q_j = q_d;
                    }
                    float w = p_probs[j] - q_j;
                    p_probs[j] = (w > 0.0f) ? w : 0.0f;
                    rsum += p_probs[j];
                }
                int32_t pick = p_ids[0];
                if (rsum > 1e-7f) {
                    float r = rand_u01() * rsum, acc = 0.0f;
                    for (int j = 0; j < cut; ++j) {
                        if (p_probs[j] <= 0.0f) continue;
                        acc += p_probs[j];
                        if (r < acc) { pick = p_ids[j]; break; }
                    }
                }
                out_emitted[m++] = pick;
                return m;
            }
        }
    }
    // All n_draft matched! Emit bonus token from position n_draft!
    int32_t bonus = sample_topk_ex(io->batch_top_ids[n_draft], io->batch_top_logits[n_draft], gp, pen, out_emitted, m);
    out_emitted[m++] = bonus;
    return m;
}

static int verify_spec_batch(const q4hex_step_io_t * io, const int32_t * draft, const float * draft_q,
                             int n_draft, float temp, float top_p, int top_k, int32_t * out_emitted) {
    q4_gen_params_t gp;
    memset(&gp, 0, sizeof(gp));
    gp.temp = temp;
    gp.top_p = top_p;
    gp.top_k = top_k;
    gp.repeat_penalty = 1.0f;
    snprintf(gp.reasoning_effort, sizeof(gp.reasoning_effort), "off");
    return verify_spec_batch_ex(io, draft, draft_q, NULL, n_draft, &gp, NULL, out_emitted);
}

static void safe_append(char * out, size_t cap, size_t * off, const char * s) {
    if (*off + 1 >= cap) return;
    size_t rem = cap - 1 - *off;
    size_t n = strlen(s);
    if (n > rem) n = rem;
    memcpy(out + *off, s, n);
    *off += n;
    out[*off] = '\0';
}

// Strip <think>...</think> blocks (and stray leading ...</think>) from prior assistant turns per Qwen4 ChatML spec
static void strip_think_blocks(char * s) {
    if (!s || !s[0]) return;
    // 1. Remove paired <think>...</think> blocks
    for (;;) {
        char * open = strstr(s, "<think>");
        if (!open) break;
        char * close = strstr(open + 7, "</think>");
        if (close) {
            char * after = close + 8;
            while (*after == '\r' || *after == '\n') after++;
            memmove(open, after, strlen(after) + 1);
        } else {
            // Unclosed <think>: strip from <think> to end
            *open = '\0';
            break;
        }
    }
    // 2. If assistant turn came from raw thinking-mode stream (no opening <think>, only ...</think>), strip prefix through </think>
    char * close = strstr(s, "</think>");
    if (close) {
        char * after = close + 8;
        while (*after == '\r' || *after == '\n') after++;
        memmove(s, after, strlen(after) + 1);
    }
    // Trim leading/trailing newlines
    char * start = s;
    while (*start == '\r' || *start == '\n') start++;
    if (start != s) memmove(s, start, strlen(start) + 1);
    size_t len = strlen(s);
    while (len > 0 && (s[len - 1] == '\r' || s[len - 1] == '\n')) s[--len] = '\0';
}

static int is_all_whitespace(const char * s) {
    if (!s) return 1;
    while (*s) {
        if (*s != ' ' && *s != '\t' && *s != '\r' && *s != '\n') return 0;
        s++;
    }
    return 1;
}

// Compute length of complete valid UTF-8 prefix in buf[0..len-1] (buffers trailing incomplete multi-byte seq!)
static size_t utf8_complete_prefix(const unsigned char * buf, size_t len) {
    size_t i = 0;
    while (i < len) {
        unsigned char c = buf[i];
        size_t need = 1;
        if (c < 0x80u) need = 1;
        else if ((c & 0xE0u) == 0xC0u) need = 2;
        else if ((c & 0xF0u) == 0xE0u) need = 3;
        else if ((c & 0xF8u) == 0xF0u) need = 4;
        else { i++; continue; } // stray continuation byte -> emit as-is
        if (i + need > len) break; // incomplete trailing sequence -> hold in buffer!
        i += need;
    }
    return i;
}

static inline int adapt_ndraft(int cur_nd, int accepted_m, int max_nd) {
    if (accepted_m >= cur_nd) {
        cur_nd += 2;
    } else if (accepted_m >= 2 && accepted_m >= cur_nd - 1) {
        cur_nd += 1;
    } else if (accepted_m == 0) {
        cur_nd -= 1;
    } else if (accepted_m == 1 && cur_nd > 3) {
        cur_nd -= 1;
    }
    if (cur_nd < 2) cur_nd = 2;
    if (cur_nd > max_nd) cur_nd = max_nd;
    return cur_nd;
}

// =========================================================================
// DIRECT ZERO-HTTP NATIVE GENERATION CORE (Used by Android JNI/Binder & CLI)
// =========================================================================
typedef void (*q4_chunk_cb_t)(const char * utf8, size_t len, void * ctx);
typedef void (*q4_timings_cb_t)(int prompt_n, double prompt_ms, double pp_s,
                                int pred_n, double pred_ms, double tg_s,
                                int think_toks, int stop_flags, void * ctx);

static void build_chatml_from_arrays(const char * const * roles, const char * const * contents, int n_msgs,
                                     int reasoning_budget, char * out, size_t cap) {
    size_t off = 0;
    out[0] = '\0';
    const char * effort = "off";
    if (reasoning_budget > 0 && reasoning_budget <= 512) effort = "low";
    else if (reasoning_budget > 512) effort = "high";
    else if (reasoning_budget < 0) effort = "xhigh";

    // 1. Mandatory verbatim Qwen4 GGUF Reasoning effort system header
    safe_append(out, cap, &off, "<|im_start|>system\nReasoning effort is set to ");
    safe_append(out, cap, &off, effort);
    safe_append(out, cap, &off, ".<|im_end|>\n");

    // 2. Conversation messages (skip empty system; strip <think> & wrap prior assistant turns)
    char * tmp = (char *) malloc(65536);
    for (int i = 0; i < n_msgs; ++i) {
        const char * role = roles[i] ? roles[i] : "user";
        const char * body = contents[i] ? contents[i] : "";
        if (strcmp(role, "system") == 0 && is_all_whitespace(body)) continue;
        if (strcmp(role, "assistant") == 0) {
            if (tmp) {
                snprintf(tmp, 65536, "%s", body);
                strip_think_blocks(tmp);
                safe_append(out, cap, &off, "<|im_start|>assistant\n<think></think>");
                safe_append(out, cap, &off, tmp);
                safe_append(out, cap, &off, "<|im_end|>\n");
            }
        } else {
            safe_append(out, cap, &off, "<|im_start|>");
            safe_append(out, cap, &off, role);
            safe_append(out, cap, &off, "\n");
            safe_append(out, cap, &off, body);
            safe_append(out, cap, &off, "<|im_end|>\n");
        }
    }
    free(tmp);

    // 3. Exact verbatim Qwen4 GGUF assistant prefix
    if (reasoning_budget != 0) {
        safe_append(out, cap, &off, "<|im_start|>assistant\n<think>");
    } else {
        safe_append(out, cap, &off, "<|im_start|>assistant\n<think></think>");
    }
}

// Track unclosed '<' tags and triple-backtick code fences inside <think>, and detect clean
// sentence/newline boundaries during the soft think-budget grace window so forced </think>
// never cuts mid-word, mid-tag, or leaves an unclosed code fence bleeding into the answer.
typedef struct {
    int open_lt;
    int in_fence;
    int at_line_start;
    int bt_run;
} q4_think_track_t;

static inline void think_track_reset(q4_think_track_t * st) {
    st->open_lt       = 0;
    st->in_fence      = 0;
    st->at_line_start = 1;
    st->bt_run        = 0;
}

static int piece_is_clean_think_boundary(const char * piece, size_t plen, q4_think_track_t * st) {
    int open_lt       = st ? st->open_lt       : 0;
    int in_fence      = st ? st->in_fence      : 0;
    int at_line_start = st ? st->at_line_start : 1;
    int bt_run        = st ? st->bt_run        : 0;
    int clean_nl = 0;
    for (size_t i = 0; i < plen; ++i) {
        unsigned char c = (unsigned char)piece[i];
        if (c == '\n') {
            if (!open_lt) clean_nl = 1;
            open_lt = 0;
            at_line_start = 1;
            bt_run = 0;
        } else if (c == '\r') {
            continue;
        } else if (at_line_start) {
            if (c == '`') {
                bt_run++;
                if (bt_run == 3) {
                    in_fence ^= 1;
                    at_line_start = 0;
                    bt_run = 0;
                }
            } else if ((c == ' ' || c == '\t') && bt_run == 0) {
                continue;
            } else {
                at_line_start = 0;
                bt_run = 0;
                if (c == '<') open_lt = 1;
                else if (c == '>') open_lt = 0;
            }
        } else {
            if (c == '<') open_lt = 1;
            else if (c == '>') open_lt = 0;
        }
    }
    if (st) {
        st->open_lt       = open_lt;
        st->in_fence      = in_fence;
        st->at_line_start = at_line_start;
        st->bt_run        = bt_run;
    }
    if (open_lt) return 0; // never close while '<' tag is unclosed on current line
    if (clean_nl) return 1;
    size_t end = plen;
    while (end > 0 && (piece[end - 1] == ' ' || piece[end - 1] == '\t' || piece[end - 1] == '\r')) end--;
    if (end == 0) return 0;
    unsigned char last = (unsigned char)piece[end - 1];
    if (last == '.' || last == '!' || last == '?' || last == ';') return 1;
    if (end >= 3) {
        unsigned char b0 = (unsigned char)piece[end - 3];
        unsigned char b1 = (unsigned char)piece[end - 2];
        unsigned char b2 = (unsigned char)piece[end - 1];
        if (b0 == 0xE3 && b1 == 0x80 && b2 == 0x82) return 1; // 。
        if (b0 == 0xEF && b1 == 0xBC && (b2 == 0x81 || b2 == 0x9F || b2 == 0x9B)) return 1; // ！ ？ ；
    }
    return 0;
}

static int engine_generate_direct(q4_engine_t * e, const char * prompt, const q4_gen_params_t * gp_in,
                                  q4_prefill_cb_t on_prefill,
                                  q4_chunk_cb_t on_chunk, q4_timings_cb_t on_timings, void * ctx) {
    if (!e || !e->ready || !prompt) return -1;
    q4_gen_params_t gp = *gp_in;
    if (gp.max_toks < 1) gp.max_toks = 1;
    if (gp.max_toks > 3584) gp.max_toks = 3584;
    if (gp.temp < 0.0f) gp.temp = 0.0f;
    if (gp.top_p < 0.01f) gp.top_p = 0.01f;
    if (gp.top_p > 1.0f)  gp.top_p = 1.0f;
    if (gp.top_k <= 0 || gp.top_k > Q4_LM_TOP_K) gp.top_k = Q4_LM_TOP_K;
    if (gp.min_p < 0.0f) gp.min_p = 0.0f;
    if (gp.min_p > 1.0f) gp.min_p = 1.0f;
    if (gp.repeat_penalty < 1.0f) gp.repeat_penalty = 1.0f;
    if (gp.repeat_penalty > 3.0f) gp.repeat_penalty = 3.0f;
    if (gp.frequency_penalty < -2.0f) gp.frequency_penalty = -2.0f;
    if (gp.frequency_penalty > 4.0f)  gp.frequency_penalty = 4.0f;
    if (gp.dry_multiplier < 0.0f)  gp.dry_multiplier = 0.0f;
    if (gp.dry_multiplier > 10.0f) gp.dry_multiplier = 10.0f;

    int32_t * toks = (int32_t *) malloc(4096 * sizeof(int32_t));
    if (!toks) return -2;
    int n_prompt = q4_bpe_encode(&e->bpe, prompt, toks, 3584);

    int32_t think_start_id = bpe_find_tok(&e->bpe, "<think>", 7);
    int32_t think_end_id   = bpe_find_tok(&e->bpe, "</think>", 8);
    const char * close_clean_str       = "\n</think>\n\n";
    const char * close_hard_str        = "\n\nConsidering the limited time, I will give the final answer now.\n</think>\n\n";
    const char * close_fence_clean_str = "\n```\n</think>\n\n";
    const char * close_fence_hard_str  = "\n```\n\nConsidering the limited time, I will give the final answer now.\n</think>\n\n";
    int32_t close_clean_toks[8];
    int32_t close_hard_toks[32];
    int32_t close_fence_clean_toks[12];
    int32_t close_fence_hard_toks[40];
    int n_close_clean = q4_bpe_encode(&e->bpe, close_clean_str, close_clean_toks, 7);
    if (n_close_clean <= 0 && think_end_id >= 0) {
        close_clean_toks[0] = think_end_id;
        n_close_clean = 1;
    }
    int n_close_hard = q4_bpe_encode(&e->bpe, close_hard_str, close_hard_toks, 30);
    if (n_close_hard <= 0) {
        for (int ci = 0; ci < n_close_clean; ++ci) close_hard_toks[ci] = close_clean_toks[ci];
        n_close_hard = n_close_clean;
        close_hard_str = close_clean_str;
    }
    int n_close_fence_clean = q4_bpe_encode(&e->bpe, close_fence_clean_str, close_fence_clean_toks, 11);
    if (n_close_fence_clean <= 0) {
        for (int ci = 0; ci < n_close_clean; ++ci) close_fence_clean_toks[ci] = close_clean_toks[ci];
        n_close_fence_clean = n_close_clean;
        close_fence_clean_str = close_clean_str;
    }
    int n_close_fence_hard = q4_bpe_encode(&e->bpe, close_fence_hard_str, close_fence_hard_toks, 38);
    if (n_close_fence_hard <= 0) {
        for (int ci = 0; ci < n_close_fence_clean; ++ci) close_fence_hard_toks[ci] = close_fence_clean_toks[ci];
        n_close_fence_hard = n_close_fence_clean;
        close_fence_hard_str = close_fence_clean_str;
    }

    pthread_mutex_lock(&e->gen_mtx);
    e->gen_abort = 0;
    e->last_df2_steps = 0;
    e->last_df2_total_acc = 0;

    static uint64_t s_rng_nonce = 0;
    uint64_t actual_seed = gp.seed;
    if (actual_seed == 0ULL) {
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        uint64_t t = ((uint64_t)ts.tv_sec * 1000000007ULL) ^ (uint64_t)ts.tv_nsec;
        uint64_t p = (uint64_t)getpid();
        uint64_t c = __sync_add_and_fetch(&s_rng_nonce, 1ULL);
        actual_seed = splitmix64(t ^ (p << 32) ^ (c * 0x9E3779B97F4A7C15ULL));
    }
    e->last_seed = actual_seed;
    g_rng = splitmix64(actual_seed);

    engine_reset(e);

    q4_pen_ctx_t * pen = (q4_pen_ctx_t *) calloc(1, sizeof(q4_pen_ctx_t));
    pen_init(pen, e->pen_counts, (int32_t)e->hdr.eos_token_id, (int32_t)e->hdr.pad_token_id, think_end_id);

    double tp0 = now_sec();
    int32_t cur_tok = (int32_t)e->hdr.eos_token_id;
    int prefill_ok = (n_prompt > 0 && engine_prefill_ex(e, toks, n_prompt, &cur_tok, gp.temp, gp.top_p, gp.top_k, on_prefill, ctx) == 0);
    free(toks);
    if (prefill_ok) {
        cur_tok = sample_topk_ex(e->io->top_ids, e->io->top_logits, &gp, pen, NULL, 0);
    }
    double tp_ms = (now_sec() - tp0) * 1000.0;

    double tg0 = now_sec();
    int n_gen = 0;
    int stopped = !prefill_ok;
    unsigned char u8buf[16];
    size_t u8len = 0;

    int in_think         = (gp.reasoning_budget != 0);
    int think_toks       = 0;
    q4_think_track_t think_st;
    think_track_reset(&think_st);
    int think_last_clean = 0;
    int stop_flags       = 0;
    int loop_base        = 0;
    char think_tail[24] = {0};
    size_t think_tail_len = 0;

    #define D_EMIT_BYTES(bptr, blen) do { \
        if ((blen) > 0 && on_chunk) { on_chunk((const char *)(bptr), (blen), ctx); } \
    } while (0)

    #define D_EMIT_TOK(tk) do { \
        if ((tk) == (int32_t)e->hdr.eos_token_id || (tk) == (int32_t)e->hdr.pad_token_id) { stopped = 1; break; } \
        pen_add(pen, (tk)); \
        char piece[256]; \
        size_t plen = q4_bpe_decode_tok(&e->bpe, (tk), piece, sizeof(piece)); \
        n_gen++; \
        if (in_think) { \
            if ((tk) == think_end_id) { \
                in_think = 0; \
                think_track_reset(&think_st); \
                think_last_clean = 0; \
                loop_base = pen->n_hist; \
                pen->dry_base = pen->n_hist; \
            } else { \
                if (plen > 0) { \
                    size_t take = plen < 16 ? plen : 16; \
                    const char * srcp = piece + (plen - take); \
                    if (think_tail_len + take >= sizeof(think_tail)) { \
                        size_t keep = (sizeof(think_tail) - 1) - take; \
                        memmove(think_tail, think_tail + (think_tail_len - keep), keep); \
                        think_tail_len = keep; \
                    } \
                    memcpy(think_tail + think_tail_len, srcp, take); \
                    think_tail_len += take; \
                    think_tail[think_tail_len] = '\0'; \
                } \
                if (strstr(think_tail, "</think>") != NULL) { \
                    in_think = 0; \
                    think_track_reset(&think_st); \
                    think_last_clean = 0; \
                    loop_base = pen->n_hist; \
                    pen->dry_base = pen->n_hist; \
                } else { \
                    think_toks++; \
                    think_last_clean = piece_is_clean_think_boundary(piece, plen, &think_st); \
                } \
            } \
        } else if (think_start_id >= 0 && (tk) == think_start_id) { \
            in_think = 1; \
            think_track_reset(&think_st); \
            think_last_clean = 0; \
            think_tail_len = 0; \
            think_tail[0] = '\0'; \
        } \
        if (plen > 0) { \
            unsigned char comb[280]; \
            size_t cl = u8len + plen; \
            if (cl > sizeof(comb)) cl = sizeof(comb); \
            if (u8len > 0) memcpy(comb, u8buf, u8len); \
            memcpy(comb + u8len, piece, cl - u8len); \
            size_t emit_n = utf8_complete_prefix(comb, cl); \
            size_t rem_n  = cl - emit_n; \
            if (rem_n > sizeof(u8buf)) { emit_n = cl; rem_n = 0; } \
            if (rem_n > 0) memcpy(u8buf, comb + emit_n, rem_n); \
            u8len = rem_n; \
            if (emit_n > 0) { D_EMIT_BYTES(comb, emit_n); } \
        } \
    } while (0)

    // Graceful soft think-budget close: clean "\n</think>\n\n" on sentence/newline boundary,
    // or smooth transition when the 48-token grace window expires. Closes any open ``` code fence
    // inside <think> before </think> so post-</think> answers never inherit an unclosed fence!
    #define D_FORCE_CLOSE(reason_flag, is_hard) do { \
        int _cfence = think_st.in_fence; \
        const char * _cstr = _cfence ? ((is_hard) ? close_fence_hard_str  : close_fence_clean_str) \
                                     : ((is_hard) ? close_hard_str        : close_clean_str); \
        const int32_t * _ctoks = _cfence ? ((is_hard) ? close_fence_hard_toks : close_fence_clean_toks) \
                                         : ((is_hard) ? close_hard_toks       : close_clean_toks); \
        int _cn = _cfence ? ((is_hard) ? n_close_fence_hard : n_close_fence_clean) \
                          : ((is_hard) ? n_close_hard       : n_close_clean); \
        if (_cn <= 0 || (n_gen + _cn >= gp.max_toks) || (e->cur_pos + 1 + _cn >= 4094)) { \
            if (_cfence) { _cstr = close_fence_clean_str; _ctoks = close_fence_clean_toks; _cn = n_close_fence_clean; } \
            if (_cn <= 0 || (n_gen + _cn >= gp.max_toks) || (e->cur_pos + 1 + _cn >= 4094)) { \
                _cstr = close_clean_str; _ctoks = close_clean_toks; _cn = n_close_clean; \
            } \
        } \
        if (!stopped && !e->stop_flag && !e->gen_abort && _cn > 0 && (1 + _cn <= 44) && (n_gen + _cn < gp.max_toks) && (e->cur_pos + 1 + _cn < 4094)) { \
            u8len = 0; \
            D_EMIT_BYTES(_cstr, strlen(_cstr)); \
            in_think = 0; \
            think_track_reset(&think_st); \
            think_last_clean = 0; \
            stop_flags |= (reason_flag); \
            if (think_start_id >= 0) pen->ban_tok = think_start_id; \
            for (int _ci = 0; _ci < _cn; ++_ci) pen_add(pen, _ctoks[_ci]); \
            loop_base = pen->n_hist; \
            pen->dry_base = pen->n_hist; \
            n_gen += _cn; \
            int32_t _inj[48]; \
            _inj[0] = cur_tok; \
            for (int _ci = 0; _ci < _cn; ++_ci) _inj[1 + _ci] = _ctoks[_ci]; \
            int _in_n = 1 + _cn; \
            int _max_ch = (e->hdr.version >= 2u) ? Q4_MAX_BATCH : Q4_MAX_SPEC_BATCH; \
            int _off = 0, _last_lb = 0; \
            while (_off < _in_n) { \
                int _ch = _in_n - _off; \
                if (_ch > _max_ch) _ch = _max_ch; \
                int _is_last = (_off + _ch == _in_n); \
                int _pos_inj = e->cur_pos; \
                uint32_t _lm = _is_last ? (1u << (_ch - 1)) : 0u; \
                if (engine_step_batch(e, _inj + _off, _ch, 1, e->has_df2 ? 1 : 0, _lm) != 0) { \
                    stopped = 1; break; \
                } \
                if (e->has_df2) engine_df2_inject(e, _pos_inj, _ch); \
                _last_lb = _ch - 1; \
                _off += _ch; \
            } \
            if (!stopped) { \
                cur_tok = sample_topk_ex(e->io->batch_top_ids[_last_lb], e->io->batch_top_logits[_last_lb], &gp, pen, NULL, 0); \
                D_EMIT_TOK(cur_tok); \
            } \
        } else { \
            stopped = 1; \
        } \
    } while (0)

    #define D_CHECK_THINK_BUDGET() do { \
        if (!stopped && !e->stop_flag && !e->gen_abort && in_think && gp.reasoning_budget > 0) { \
            if (think_toks >= gp.reasoning_budget + Q4_THINK_GRACE_TOKS) { \
                D_FORCE_CLOSE(Q4_FLAG_THINK_FORCED, 1); \
            } else if (think_toks >= gp.reasoning_budget && think_last_clean) { \
                D_FORCE_CLOSE(Q4_FLAG_THINK_FORCED, 0); \
            } \
        } \
    } while (0)

    // Non-blocking loop detector: record advisory flag only — never abort generation or
    // prematurely close thinking (reasoning_budget still controls thinking budget cleanly).
    #define D_CHECK_LOOP() do { \
        if (!stopped && !e->stop_flag && !e->gen_abort) { \
            int _lflag = in_think ? Q4_FLAG_THINK_LOOP_CLOSED : Q4_FLAG_LOOP_ABORTED; \
            if (!(stop_flags & _lflag) && pen_detect_loop(pen, loop_base)) { \
                stop_flags |= _lflag; \
            } \
        } \
    } while (0)

    if (!stopped && !e->gen_abort) D_EMIT_TOK(cur_tok);
    D_CHECK_THINK_BUDGET();

    if (e->has_df2 && e->n_draft != 0) {
        int adaptive = (e->n_draft < 0);
        int cur_nd = adaptive ? 4 : e->n_draft;
        if (cur_nd > Q4DF2_BLOCK_SIZE - 1) cur_nd = Q4DF2_BLOCK_SIZE - 1;
        int bypass_rem = 0;
        float acc_ema = 2.0f;
        while (!stopped && !e->stop_flag && !e->gen_abort && n_gen < gp.max_toks && e->cur_pos < 4094) {
            if (bypass_rem > 0 || e->cur_pos + 3 >= 4096) {
                if (e->pending_commit_k > 0) engine_commit_pending(e);
                int pos0 = e->cur_pos;
                if (engine_step_batch(e, &cur_tok, 1, 1, 1, 1u) != 0) break;
                engine_df2_inject(e, pos0, 1);
                cur_tok = sample_topk_ex(e->io->batch_top_ids[0], e->io->batch_top_logits[0], &gp, pen, NULL, 0);
                D_EMIT_TOK(cur_tok);
                D_CHECK_THINK_BUDGET();
                D_CHECK_LOOP();
                if (bypass_rem > 0) bypass_rem--;
                continue;
            }
            int nd = cur_nd;
            if (n_gen + nd > gp.max_toks) nd = gp.max_toks - n_gen;
            if (e->cur_pos + nd + 2 >= 4096) nd = 4095 - e->cur_pos - 1;
            if (nd < 1) break;
            int32_t draft[Q4_MAX_SPEC_BATCH], ver_in[Q4_MAX_SPEC_BATCH], emitted[Q4_MAX_SPEC_BATCH];
            float draft_q[Q4_MAX_SPEC_BATCH];
            float draft_q_all[Q4_MAX_SPEC_BATCH][Q4DF2_SEL_TOPK];
            if (engine_df2_draft_ex(e, e->cur_pos, cur_tok, nd, &gp, pen, draft, draft_q, draft_q_all, NULL) != nd) break;

            ver_in[0] = cur_tok;
            for (int j = 0; j < nd; ++j) ver_in[1 + j] = draft[j];
            uint32_t lmask = (1u << (nd + 1)) - 1u;
            int pos0 = e->cur_pos;
            if (engine_step_batch(e, ver_in, nd + 1, 0, 1, lmask) != 0) break;

            int k = verify_spec_batch_ex(e->io, draft, draft_q, draft_q_all, nd, &gp, pen, emitted);
            e->last_df2_steps++;
            e->last_df2_total_acc += k;
            int k_use = 0, hit_budget = 0;
            int tmp_in_think = in_think, tmp_think_toks = think_toks;
            q4_think_track_t tmp_st = think_st;
            char tmp_tail[24];
            size_t tmp_tail_len = think_tail_len;
            memcpy(tmp_tail, think_tail, sizeof(tmp_tail));
            for (int j = 0; j < k; ++j) {
                int32_t tk = emitted[j];
                k_use = j + 1;
                if (tk == (int32_t)e->hdr.eos_token_id || tk == (int32_t)e->hdr.pad_token_id) break;
                if (tmp_in_think) {
                    if (tk == think_end_id) {
                        tmp_in_think = 0;
                        think_track_reset(&tmp_st);
                    } else {
                        char tpiece[256];
                        size_t tplen = q4_bpe_decode_tok(&e->bpe, tk, tpiece, sizeof(tpiece));
                        if (tplen > 0) {
                            size_t take = tplen < 16 ? tplen : 16;
                            const char * srcp = tpiece + (tplen - take);
                            if (tmp_tail_len + take >= sizeof(tmp_tail)) {
                                size_t keep = (sizeof(tmp_tail) - 1) - take;
                                memmove(tmp_tail, tmp_tail + (tmp_tail_len - keep), keep);
                                tmp_tail_len = keep;
                            }
                            memcpy(tmp_tail + tmp_tail_len, srcp, take);
                            tmp_tail_len += take;
                            tmp_tail[tmp_tail_len] = '\0';
                        }
                        if (strstr(tmp_tail, "</think>") != NULL) {
                            tmp_in_think = 0;
                            think_track_reset(&tmp_st);
                        } else {
                            tmp_think_toks++;
                            int tmp_clean = piece_is_clean_think_boundary(tpiece, tplen, &tmp_st);
                            if (gp.reasoning_budget > 0) {
                                if (tmp_think_toks >= gp.reasoning_budget + Q4_THINK_GRACE_TOKS) {
                                    hit_budget = 2;
                                    break;
                                } else if (tmp_think_toks >= gp.reasoning_budget && tmp_clean) {
                                    hit_budget = 1;
                                    break;
                                }
                            }
                        }
                    }
                } else if (think_start_id >= 0 && tk == think_start_id) {
                    tmp_in_think = 1;
                    think_track_reset(&tmp_st);
                    tmp_tail_len = 0;
                    tmp_tail[0] = '\0';
                }
                if (n_gen + k_use >= gp.max_toks) break;
            }
            e->cur_pos += k_use;
            e->pending_commit_k = (uint32_t)(k_use - 1);
            engine_df2_inject(e, pos0, k_use);
            if (adaptive) {
                acc_ema = 0.65f * acc_ema + 0.35f * (float)(k - 1);
                cur_nd = adapt_ndraft(cur_nd, k - 1, Q4DF2_BLOCK_SIZE - 1);
                if ((k == 1 && acc_ema < 0.90f) || (k <= 2 && acc_ema < 0.65f)) {
                    bypass_rem = 4;
                    acc_ema = 1.05f;
                }
            }
            for (int j = 0; j < k_use && !stopped && !e->stop_flag && !e->gen_abort && n_gen < gp.max_toks; ++j) {
                D_EMIT_TOK(emitted[j]);
                cur_tok = emitted[j];
            }
            if (hit_budget && in_think && !stopped && !e->stop_flag && !e->gen_abort) {
                D_FORCE_CLOSE(Q4_FLAG_THINK_FORCED, hit_budget == 2);
            }
            D_CHECK_LOOP();
        }
    } else {
        while (!stopped && !e->stop_flag && !e->gen_abort && n_gen < gp.max_toks && e->cur_pos < 4094) {
            if (engine_step(e, cur_tok, 1) != 0) break;
            cur_tok = sample_topk_ex(e->io->top_ids, e->io->top_logits, &gp, pen, NULL, 0);
            D_EMIT_TOK(cur_tok);
            D_CHECK_THINK_BUDGET();
            D_CHECK_LOOP();
        }
    }
    if (u8len > 0 && !e->stop_flag && !e->gen_abort && !stopped) {
        D_EMIT_BYTES(u8buf, u8len);
        u8len = 0;
    }
    if (!e->stop_flag && !e->gen_abort) {
        if (n_gen >= gp.max_toks) stop_flags |= Q4_FLAG_HIT_MAX_TOKENS;
        if (e->cur_pos >= 4094)   stop_flags |= Q4_FLAG_HIT_CTX_LIMIT;
        if (in_think)             stop_flags |= Q4_FLAG_UNCLOSED_THINK;
    }
    #undef D_CHECK_LOOP
    #undef D_CHECK_THINK_BUDGET
    #undef D_FORCE_CLOSE
    #undef D_EMIT_TOK
    #undef D_EMIT_BYTES

    double tg_ms = (now_sec() - tg0) * 1000.0;
    double pp_s = (tp_ms > 0) ? (double)n_prompt / (tp_ms * 1e-3) : 0.0;
    double tg_s = (tg_ms > 0 && n_gen > 1) ? (double)(n_gen - 1) / (tg_ms * 1e-3) : 0.0;
    pen_reset(pen);
    free(pen);
    pthread_mutex_unlock(&e->gen_mtx);

    if (on_timings && !e->gen_abort && !e->stop_flag) {
        on_timings(n_prompt, tp_ms, pp_s, n_gen, tg_ms, tg_s, think_toks, stop_flags, ctx);
    }
    return 0;
}

// Global engine instance for Android JNI start/stop lifecycle
static q4_engine_t g_srv_eng;
static volatile int g_srv_running = 0;

int qwen4_native_load(const char * q4hex_path, const char * ple_path,
                      const char * df2_path, const char * skel_dir, int n_draft) {
    if (g_srv_running && g_srv_eng.ready) return 0;
    if (engine_load(&g_srv_eng, q4hex_path, ple_path, skel_dir, (n_draft != 0 ? df2_path : NULL)) != 0) {
        engine_unload(&g_srv_eng);
        return -1;
    }
    g_srv_eng.n_draft = g_srv_eng.has_df2 ? n_draft : 0;
    g_srv_eng.stop_flag = 0;
    g_srv_eng.gen_abort = 0;
    g_srv_running = 1;
    fprintf(stderr, "[Qwen4-Hex81] Direct Native JNI Engine READY (ZERO HTTP, ZERO WebView, DFlash-2=%s, ndraft=%d)\n",
            g_srv_eng.has_df2 ? "ON" : "OFF", g_srv_eng.n_draft);
    return 0;
}

void qwen4_native_abort(void) {
    g_srv_eng.gen_abort = 1;
}

void qwen4_native_unload(void) {
    g_srv_eng.stop_flag = 1;
    g_srv_eng.gen_abort = 1;
    if (!g_srv_running) return;
    pthread_mutex_lock(&g_srv_eng.gen_mtx);
    g_srv_running = 0;
    engine_unload(&g_srv_eng);
    pthread_mutex_unlock(&g_srv_eng.gen_mtx);
}

int qwen4_native_generate(const char * const * roles, const char * const * contents, int n_msgs,
                          float temp, float top_p, int top_k, float min_p,
                          float presence_penalty, float frequency_penalty,
                          float repeat_penalty, float dry_multiplier,
                          int max_toks, int reasoning_budget,
                          q4_prefill_cb_t on_prefill,
                          q4_chunk_cb_t on_chunk, q4_timings_cb_t on_timings, void * ctx) {
    if (!g_srv_running || !g_srv_eng.ready) return -1;
    char * prompt = (char *) calloc(1, 131072);
    if (!prompt) return -2;
    build_chatml_from_arrays(roles, contents, n_msgs, reasoning_budget, prompt, 131071);

    q4_gen_params_t gp;
    memset(&gp, 0, sizeof(gp));
    gp.temp              = temp;
    gp.top_p             = top_p;
    gp.top_k             = top_k;
    gp.min_p             = min_p;
    gp.presence_penalty  = presence_penalty;
    gp.frequency_penalty = frequency_penalty;
    gp.repeat_penalty    = repeat_penalty;
    gp.dry_multiplier    = dry_multiplier;
    gp.seed              = 0ULL;
    gp.max_toks          = max_toks;
    gp.reasoning_budget  = reasoning_budget;

    int rc = engine_generate_direct(&g_srv_eng, prompt, &gp, on_prefill, on_chunk, on_timings, ctx);
    free(prompt);
    return rc;
}

#ifndef QWEN4_AS_LIB
typedef struct {
    q4_engine_t *           eng;
    const char *            model_path;
    const q4_gen_params_t * gp;
    FILE *                  out_fp;
    const char *            json_summary_path;
} cli_gen_ctx_t;

static void json_write_escaped(FILE * f, const char * s) {
    fputc('"', f);
    if (s) {
        for (const unsigned char * p = (const unsigned char *)s; *p; ++p) {
            if (*p == '"')       fputs("\\\"", f);
            else if (*p == '\\') fputs("\\\\", f);
            else if (*p == '\n') fputs("\\n", f);
            else if (*p == '\r') fputs("\\r", f);
            else if (*p == '\t') fputs("\\t", f);
            else if (*p < 0x20)  fprintf(f, "\\u%04x", (unsigned)*p);
            else                 fputc((int)*p, f);
        }
    }
    fputc('"', f);
}

static void cli_chunk_cb(const char * utf8, size_t len, void * ctx) {
    cli_gen_ctx_t * c = (cli_gen_ctx_t *)ctx;
    if (c && c->out_fp && len > 0) {
        fwrite(utf8, 1, len, c->out_fp);
    }
    fwrite(utf8, 1, len, stdout);
    fflush(stdout);
}

static void cli_timings_cb(int prompt_n, double prompt_ms, double pp_s,
                           int pred_n, double pred_ms, double tg_s,
                           int think_toks, int stop_flags, void * ctx) {
    cli_gen_ctx_t * c = (cli_gen_ctx_t *)ctx;
    int forced = (stop_flags & Q4_FLAG_THINK_FORCED) != 0;
    int df2_on = (c && c->eng && c->eng->has_df2 && c->eng->n_draft != 0) ? 1 : 0;
    double df2_acc = (c && c->eng && c->eng->last_df2_steps > 0)
            ? ((double)c->eng->last_df2_total_acc / (double)c->eng->last_df2_steps) : 0.0;
    uint64_t seed = (c && c->eng) ? c->eng->last_seed : 0ULL;

    printf("\n\n=== M3 HEXAGON v81 DIRECT TELEMETRY ===\n");
    printf("Prefill: %d tok in %.1f ms (%.2f tok/s)\n", prompt_n, prompt_ms, pp_s);
    printf("Decode:  %d tok in %.1f ms => %.2f tok/s | reasoning_tokens=%d reasoning_forced=%s stop_flags=0x%x seed=%llu df2=%s df2_acc=%.2f\n",
           pred_n, pred_ms, tg_s, think_toks, forced ? "true" : "false", stop_flags,
           (unsigned long long)seed, df2_on ? "true" : "false", df2_acc);
    fflush(stdout);

    if (c && c->json_summary_path && c->json_summary_path[0]) {
        FILE * jf = fopen(c->json_summary_path, "wb");
        if (jf) {
            const q4_gen_params_t * gp = c->gp;
            fprintf(jf, "{\n");
            fprintf(jf, "  \"model\": "); json_write_escaped(jf, c->model_path ? c->model_path : ""); fprintf(jf, ",\n");
            fprintf(jf, "  \"seed\": %llu,\n", (unsigned long long)seed);
            fprintf(jf, "  \"prefill_toks\": %d,\n", prompt_n);
            fprintf(jf, "  \"prefill_ms\": %.2f,\n", prompt_ms);
            fprintf(jf, "  \"prefill_tps\": %.2f,\n", pp_s);
            fprintf(jf, "  \"decode_toks\": %d,\n", pred_n);
            fprintf(jf, "  \"decode_ms\": %.2f,\n", pred_ms);
            fprintf(jf, "  \"decode_tps\": %.2f,\n", tg_s);
            fprintf(jf, "  \"reasoning_tokens\": %d,\n", think_toks);
            fprintf(jf, "  \"reasoning_forced\": %s,\n", forced ? "true" : "false");
            fprintf(jf, "  \"stop_flags\": %d,\n", stop_flags);
            fprintf(jf, "  \"temp\": %.4f,\n", gp ? gp->temp : 0.0f);
            fprintf(jf, "  \"top_p\": %.4f,\n", gp ? gp->top_p : 0.0f);
            fprintf(jf, "  \"top_k\": %d,\n", gp ? gp->top_k : 0);
            fprintf(jf, "  \"min_p\": %.4f,\n", gp ? gp->min_p : 0.0f);
            fprintf(jf, "  \"presence_penalty\": %.4f,\n", gp ? gp->presence_penalty : 0.0f);
            fprintf(jf, "  \"frequency_penalty\": %.4f,\n", gp ? gp->frequency_penalty : 0.0f);
            fprintf(jf, "  \"repeat_penalty\": %.4f,\n", gp ? gp->repeat_penalty : 1.0f);
            fprintf(jf, "  \"dry_multiplier\": %.4f,\n", gp ? gp->dry_multiplier : 0.0f);
            fprintf(jf, "  \"df2_enabled\": %s,\n", df2_on ? "true" : "false");
            fprintf(jf, "  \"df2_accept_avg\": %.3f\n", df2_acc);
            fprintf(jf, "}\n");
            fclose(jf);
        } else {
            fprintf(stderr, "[Qwen4-Hex81] warn: failed to write --json-summary %s: %s\n",
                    c->json_summary_path, strerror(errno));
        }
    }
}

int main(int argc, char ** argv) {
    const char * q4hex = "/sdcard/Models/Qwen4/Qwen4-35B-A3B-Heretic-v3-HMX.q4hex";
    const char * ple   = "/sdcard/Models/Qwen4/Qwen4-35B-A3B-Full40-HMX-Compact-00002-of-00002.gguf";
    const char * df2   = "/sdcard/Models/Qwen4/Qwen4-35B-A3B-Dflash2-HMX.q4df2";
    const char * skel  = "/data/local/tmp/qwen4_m2";
    int cli_mode = 0;
    int verify_batch = 0;
    int n_gen = 64;
    int n_draft = 5;
    int use_direct_gen = 0;
    int reasoning_budget = 0;
    float cli_temp = 0.0f, cli_top_p = 0.9f, cli_min_p = -1.0f;
    float cli_pres_pen = 0.0f, cli_freq_pen = 0.0f, cli_rep_pen = 1.0f, cli_dry_mult = 0.80f;
    int cli_top_k = 20;
    uint64_t cli_seed = 0ULL;
    const char * sys_prompt = NULL;
    const char * prompt = NULL;
    const char * prompt_file = NULL;
    const char * out_file = NULL;
    const char * json_summary = NULL;
    const char * raw_toks = NULL;
    char * prompt_buf = NULL;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-m") == 0 && i + 1 < argc) q4hex = argv[++i];
        else if (strcmp(argv[i], "-ple") == 0 && i + 1 < argc) ple = argv[++i];
        else if (strcmp(argv[i], "-df2") == 0 && i + 1 < argc) df2 = argv[++i];
        else if (strcmp(argv[i], "--no-df2") == 0) { df2 = NULL; n_draft = 0; }
        else if (strcmp(argv[i], "--ndraft") == 0 && i + 1 < argc) n_draft = atoi(argv[++i]);
        else if (strcmp(argv[i], "-skel") == 0 && i + 1 < argc) skel = argv[++i];
        else if (strcmp(argv[i], "--cli") == 0) cli_mode = 1;
        else if (strcmp(argv[i], "--verify-batch") == 0) { verify_batch = 1; cli_mode = 1; }
        else if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) n_gen = atoi(argv[++i]);
        else if (strcmp(argv[i], "-p") == 0 && i + 1 < argc) { prompt = argv[++i]; cli_mode = 1; }
        else if (strcmp(argv[i], "--prompt-file") == 0 && i + 1 < argc) { prompt_file = argv[++i]; use_direct_gen = 1; cli_mode = 1; }
        else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) { raw_toks = argv[++i]; cli_mode = 1; }
        else if (strcmp(argv[i], "--reasoning-budget") == 0 && i + 1 < argc) { reasoning_budget = atoi(argv[++i]); use_direct_gen = 1; cli_mode = 1; }
        else if (strcmp(argv[i], "--think") == 0) { reasoning_budget = -1; use_direct_gen = 1; cli_mode = 1; }
        else if (strcmp(argv[i], "--presence-penalty") == 0 && i + 1 < argc) { cli_pres_pen = (float)atof(argv[++i]); use_direct_gen = 1; cli_mode = 1; }
        else if (strcmp(argv[i], "--frequency-penalty") == 0 && i + 1 < argc) { cli_freq_pen = (float)atof(argv[++i]); use_direct_gen = 1; cli_mode = 1; }
        else if (strcmp(argv[i], "--repeat-penalty") == 0 && i + 1 < argc) { cli_rep_pen = (float)atof(argv[++i]); use_direct_gen = 1; cli_mode = 1; }
        else if (strcmp(argv[i], "--dry-multiplier") == 0 && i + 1 < argc) { cli_dry_mult = (float)atof(argv[++i]); use_direct_gen = 1; cli_mode = 1; }
        else if (strcmp(argv[i], "--temp") == 0 && i + 1 < argc) { cli_temp = (float)atof(argv[++i]); use_direct_gen = 1; cli_mode = 1; }
        else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) { cli_top_p = (float)atof(argv[++i]); use_direct_gen = 1; cli_mode = 1; }
        else if (strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) { cli_top_k = atoi(argv[++i]); use_direct_gen = 1; cli_mode = 1; }
        else if (strcmp(argv[i], "--min-p") == 0 && i + 1 < argc) { cli_min_p = (float)atof(argv[++i]); use_direct_gen = 1; cli_mode = 1; }
        else if (strcmp(argv[i], "--seed") == 0 && i + 1 < argc) { cli_seed = strtoull(argv[++i], NULL, 0); use_direct_gen = 1; cli_mode = 1; }
        else if (strcmp(argv[i], "--out-file") == 0 && i + 1 < argc) { out_file = argv[++i]; use_direct_gen = 1; cli_mode = 1; }
        else if (strcmp(argv[i], "--json-summary") == 0 && i + 1 < argc) { json_summary = argv[++i]; use_direct_gen = 1; cli_mode = 1; }
        else if (strcmp(argv[i], "--system") == 0 && i + 1 < argc) { sys_prompt = argv[++i]; use_direct_gen = 1; cli_mode = 1; }
    }

    if (!cli_mode) {
        fprintf(stderr, "Usage: qwen4_host --cli [-p <prompt>|--prompt-file <path>] [-n <tokens>] [--reasoning-budget <N>|--think]\n"
                        "                  [--temp <F>] [--top-p <F>] [--top-k <K>] [--min-p <F>] [--seed <U64>]\n"
                        "                  [--presence-penalty <F>] [--frequency-penalty <F>] [--repeat-penalty <F>] [--dry-multiplier <F>]\n"
                        "                  [--out-file <path>] [--json-summary <path>] [--verify-batch] [--no-df2|--ndraft <N>]\n");
        return 1;
    }

    if (prompt_file && prompt_file[0]) {
        FILE * pf = fopen(prompt_file, "rb");
        if (!pf) { fprintf(stderr, "FATAL: open --prompt-file %s: %s\n", prompt_file, strerror(errno)); return 1; }
        fseek(pf, 0, SEEK_END);
        long psz = ftell(pf);
        fseek(pf, 0, SEEK_SET);
        if (psz < 0) psz = 0;
        if (psz > 65535) psz = 65535;
        prompt_buf = (char *) calloc(1, (size_t)psz + 1);
        if (prompt_buf && psz > 0) {
            size_t got = fread(prompt_buf, 1, (size_t)psz, pf);
            prompt_buf[got] = '\0';
        }
        fclose(pf);
        prompt = prompt_buf ? prompt_buf : "";
    }

    q4_engine_t eng;
    if (engine_load(&eng, q4hex, ple, skel, df2) != 0) { free(prompt_buf); return 1; }
    eng.n_draft = n_draft;

    if (use_direct_gen && !verify_batch && !raw_toks) {
        const char * roles[2];
        const char * contents[2];
        int nm = 0;
        if (sys_prompt && sys_prompt[0]) { roles[nm] = "system"; contents[nm] = sys_prompt; nm++; }
        roles[nm] = "user"; contents[nm] = prompt ? prompt : "Hello!"; nm++;
        char * chatml = (char *) calloc(1, 131072);
        build_chatml_from_arrays(roles, contents, nm, reasoning_budget, chatml, 131071);
        q4_gen_params_t gp;
        memset(&gp, 0, sizeof(gp));
        gp.temp              = cli_temp;
        gp.top_p             = cli_top_p;
        gp.top_k             = cli_top_k;
        gp.min_p             = (cli_min_p >= 0.0f) ? cli_min_p : (cli_temp > 1e-4f ? 0.05f : 0.0f);
        gp.presence_penalty  = cli_pres_pen;
        gp.frequency_penalty = cli_freq_pen;
        gp.repeat_penalty    = cli_rep_pen;
        gp.dry_multiplier    = cli_dry_mult;
        gp.seed              = cli_seed;
        gp.max_toks          = n_gen;
        gp.reasoning_budget  = reasoning_budget;

        cli_gen_ctx_t cctx;
        memset(&cctx, 0, sizeof(cctx));
        cctx.eng               = &eng;
        cctx.model_path        = q4hex;
        cctx.gp                = &gp;
        cctx.json_summary_path = json_summary;
        if (out_file && out_file[0]) {
            cctx.out_fp = fopen(out_file, "wb");
            if (!cctx.out_fp) {
                fprintf(stderr, "[Qwen4-Hex81] warn: failed to open --out-file %s: %s\n", out_file, strerror(errno));
            }
        }
        printf("Output: "); fflush(stdout);
        engine_generate_direct(&eng, chatml, &gp, NULL, cli_chunk_cb, cli_timings_cb, &cctx);
        if (cctx.out_fp) {
            fflush(cctx.out_fp);
            fclose(cctx.out_fp);
        }
        fflush(stdout);
        free(chatml);
        free(prompt_buf);
        engine_unload(&eng);
        return 0;
    }
    free(prompt_buf);

    int32_t toks[4096];
    int n_prompt = 0;
    if (raw_toks) {
        char * dup = strdup(raw_toks);
        char * sp = NULL;
        char * tk = strtok_r(dup, ",", &sp);
        while (tk && n_prompt < 4096) { toks[n_prompt++] = atoi(tk); tk = strtok_r(NULL, ",", &sp); }
        free(dup);
    } else {
        char chatml[8192];
        snprintf(chatml, sizeof(chatml), "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think></think>",
                 prompt ? prompt : "Hello!");
        n_prompt = q4_bpe_encode(&eng.bpe, chatml, toks, 4096);
    }

    if (verify_batch) {
        // Strict parity test: run B=1 step_one vs B=8 step_batch on the exact same prompt + 8 tokens!
        printf("=== VERIFY-BATCH PARITY TEST (prompt=%d tok) ===\n", n_prompt);
        engine_reset(&eng);
        for (int i = 0; i < n_prompt; ++i) engine_step(&eng, toks[i], (i == n_prompt - 1));
        int32_t ref_toks[16]; float ref_logits[16];
        ref_toks[0] = eng.io->argmax_token; ref_logits[0] = eng.io->argmax_logit;
        for (int s = 1; s < 12; ++s) {
            engine_step(&eng, ref_toks[s - 1], 1);
            ref_toks[s] = eng.io->argmax_token; ref_logits[s] = eng.io->argmax_logit;
        }
        printf("REF B=1: ");
        for (int s = 0; s < 12; ++s) printf("%d(%.2f) ", ref_toks[s], ref_logits[s]);
        printf("\n");

        // Now run batched prefill + speculative verify with partial rollback (commit 3, then commit 5)!
        engine_reset(&eng);
        int32_t bat_first = 0;
        engine_prefill(&eng, toks, n_prompt, &bat_first, 0.0f, 1.0f, 1);
        printf("BAT prefill first: %d (ref %d, logit %.2f vs %.2f)\n",
               bat_first, ref_toks[0], eng.io->batch_argmax_logit[(n_prompt - 1) % Q4_MAX_BATCH], ref_logits[0]);

        // Verify batch 1: feed [ref_toks[0..2], BOGUS, BOGUS, BOGUS, BOGUS, BOGUS], accept k=3!
        int32_t vb1[8] = { ref_toks[0], ref_toks[1], ref_toks[2], 999, 888, 777, 666, 555 };
        engine_step_batch(&eng, vb1, 8, 0, 1, 0xFFu);
        printf("BAT verify1 (accept k=3): got=[%d,%d,%d] ref=[%d,%d,%d] | time=%.2fms (HC=%.1f GDN=%.1f QSA=%.1f MoE=%.1f LM=%.1f uniq=%.1f/L)\n",
               eng.io->batch_argmax_token[0], eng.io->batch_argmax_token[1], eng.io->batch_argmax_token[2],
               ref_toks[1], ref_toks[2], ref_toks[3],
               eng.io->total_us / 1000.0, eng.io->us_hc / 1000.0, eng.io->us_gdn / 1000.0,
               eng.io->us_qsa / 1000.0, eng.io->us_moe / 1000.0, eng.io->us_lm_head / 1000.0,
               eng.io->moe_unique_sum / 40.0);
        eng.cur_pos += 3;
        eng.pending_commit_k = 2; // b=0 committed immediately during verify -> 2 remaining!

        // Verify batch 2 (tests lazy rollback/commit of k=3!): feed [ref_toks[3..7], 111, 222, 333]
        int32_t vb2[8] = { ref_toks[3], ref_toks[4], ref_toks[5], ref_toks[6], ref_toks[7], 111, 222, 333 };
        engine_step_batch(&eng, vb2, 8, 0, 1, 0xFFu);
        int mismatches = (bat_first != ref_toks[0]);
        for (int j = 0; j < 5; ++j) {
            if (eng.io->batch_argmax_token[j] != ref_toks[4 + j]) mismatches++;
        }
        printf("BAT verify2 (post-rollback): got=[%d,%d,%d,%d,%d] ref=[%d,%d,%d,%d,%d] | mismatches=%d\n",
               eng.io->batch_argmax_token[0], eng.io->batch_argmax_token[1], eng.io->batch_argmax_token[2],
               eng.io->batch_argmax_token[3], eng.io->batch_argmax_token[4],
               ref_toks[4], ref_toks[5], ref_toks[6], ref_toks[7], ref_toks[8], mismatches);
        engine_unload(&eng);
        return mismatches ? 1 : 0;
    }

    engine_reset(&eng);
    printf("Prompt (%d tokens): ", n_prompt);
    for (int i = 0; i < n_prompt && i < 16; ++i) printf("%d ", toks[i]);
    printf("\n");

    double tp0 = now_sec();
    int32_t cur = 0;
    if (eng.has_df2 || n_prompt > 1) {
        if (engine_prefill(&eng, toks, n_prompt, &cur, 0.0f, 1.0f, 1) != 0) return 2;
    } else {
        if (engine_step(&eng, toks[0], 1) != 0) return 2;
        cur = eng.io->argmax_token;
    }
    double tp_s = now_sec() - tp0;
    printf("Prefill: %d tok in %.1f ms (%.2f tok/s)\n", n_prompt, tp_s * 1000.0, (double)n_prompt / tp_s);

    printf("Output: ");
    double tg0 = now_sec();
    int gen_cnt = 0;
    int n_steps = 0, total_acc = 0;
    double sum_draft_ms = 0, sum_sel_ms = 0, sum_ver_ms = 0, sum_inj_ms = 0;
    uint64_t sum_hc = 0, sum_gdn = 0, sum_qsa = 0, sum_moe = 0, sum_lm = 0, sum_ple = 0, sum_uniq = 0;

    if (cur != (int32_t)eng.hdr.eos_token_id && cur != (int32_t)eng.hdr.pad_token_id) {
        char pc[256];
        q4_bpe_decode_tok(&eng.bpe, cur, pc, sizeof(pc));
        printf("%s", pc); fflush(stdout);
        gen_cnt++;
    }

    if (eng.has_df2 && eng.n_draft != 0) {
        int stopped = 0;
        int adaptive = (eng.n_draft < 0);
        int cur_nd = adaptive ? 4 : eng.n_draft;
        if (cur_nd > Q4DF2_BLOCK_SIZE - 1) cur_nd = Q4DF2_BLOCK_SIZE - 1;
        while (!stopped && gen_cnt < n_gen && eng.cur_pos + cur_nd + 2 < 4096) {
            int nd = cur_nd;
            int32_t draft[Q4_MAX_BATCH], ver_in[Q4_MAX_BATCH], emitted[Q4_MAX_BATCH];
            double sel_us = 0;
            if (engine_df2_draft(&eng, eng.cur_pos, cur, nd, 0.0f, draft, NULL, &sel_us) != nd) break;
            sum_draft_ms += eng.io->us_df2_draft / 1000.0;
            sum_sel_ms   += sel_us / 1000.0;

            ver_in[0] = cur;
            for (int j = 0; j < nd; ++j) ver_in[1 + j] = draft[j];
            uint32_t lmask = (1u << (nd + 1)) - 1u;
            int pos0 = eng.cur_pos;
            if (engine_step_batch(&eng, ver_in, nd + 1, 0, 1, lmask) != 0) break;
            sum_ver_ms += eng.io->total_us / 1000.0;
            sum_hc     += eng.io->us_hc;
            sum_gdn    += eng.io->us_gdn;
            sum_qsa    += eng.io->us_qsa;
            sum_moe    += eng.io->us_moe;
            sum_lm     += eng.io->us_lm_head;
            sum_ple    += eng.io->us_ple_wait;
            sum_uniq   += eng.io->moe_unique_sum;

            int k = verify_spec_batch(eng.io, draft, NULL, nd, 0.0f, 1.0f, 1, emitted);
            eng.cur_pos += k;
            eng.pending_commit_k = (uint32_t)(k - 1); // b=0 committed immediately during verify!
            engine_df2_inject(&eng, pos0, k);
            sum_inj_ms += eng.io->us_df2_inject / 1000.0;
            if (adaptive) cur_nd = adapt_ndraft(cur_nd, k - 1, Q4DF2_BLOCK_SIZE - 1);

            n_steps++;
            total_acc += k;
            for (int j = 0; j < k && gen_cnt < n_gen; ++j) {
                int32_t tk = emitted[j];
                if (tk == (int32_t)eng.hdr.eos_token_id || tk == (int32_t)eng.hdr.pad_token_id) { stopped = 1; break; }
                char pc[256];
                q4_bpe_decode_tok(&eng.bpe, tk, pc, sizeof(pc));
                printf("%s", pc); fflush(stdout);
                gen_cnt++;
                cur = tk;
            }
        }
    } else {
        while (gen_cnt < n_gen) {
            if (engine_step(&eng, cur, 1) != 0) break;
            sum_ver_ms += eng.io->total_us / 1000.0;
            sum_hc     += eng.io->us_hc;
            sum_gdn    += eng.io->us_gdn;
            sum_qsa    += eng.io->us_qsa;
            sum_moe    += eng.io->us_moe;
            sum_lm     += eng.io->us_lm_head;
            sum_ple    += eng.io->us_ple_wait;
            n_steps++;
            cur = eng.io->argmax_token;
            if (cur == (int32_t)eng.hdr.eos_token_id || cur == (int32_t)eng.hdr.pad_token_id) break;
            char pc[256];
            q4_bpe_decode_tok(&eng.bpe, cur, pc, sizeof(pc));
            printf("%s", pc); fflush(stdout);
            gen_cnt++;
        }
    }

    double tg_s = now_sec() - tg0;
    printf("\n\n=== M3 HEXAGON v81 TELEMETRY (DFlash-2=%s, ndraft=%d) ===\n",
           (eng.has_df2 && eng.n_draft != 0) ? "ON" : "OFF", eng.n_draft);
    printf("Decode: %d tokens in %.1f ms => %.2f tok/s (avg %.2f ms/tok)\n",
           gen_cnt, tg_s * 1000.0, (gen_cnt > 1 ? (double)(gen_cnt - 1) / tg_s : 0.0),
           (gen_cnt > 1 ? (tg_s * 1000.0) / (gen_cnt - 1) : 0.0));
    if (n_steps > 0) {
        if (eng.has_df2 && eng.n_draft != 0) {
            printf("DFlash-2: %d verify steps, avg_acc=%.2f tok/step | draft=%.2fms sel=%.2fms verify=%.2fms inject=%.2fms | uniq_exp=%.1f/L\n",
                   n_steps, (double)total_acc / n_steps,
                   sum_draft_ms / n_steps, sum_sel_ms / n_steps, sum_ver_ms / n_steps, sum_inj_ms / n_steps,
                   (double)sum_uniq / (n_steps * 40.0));
        }
        double d = (double)n_steps * 1000.0;
        printf("Verify DSP breakdown/step: HC=%.2fms | GDN=%.2fms | QSA=%.2fms | MoE=%.2fms | LM_Head=%.2fms | PLE_wait=%.3fms\n",
               sum_hc / d, sum_gdn / d, sum_qsa / d, sum_moe / d, sum_lm / d, sum_ple / d);
    }
    fflush(stdout);
    engine_unload(&eng);
    return 0;
}
#endif
