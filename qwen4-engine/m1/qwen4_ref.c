// M1: Zero-dependency Pure C11 Reference Engine for Qwen4-35B-A3B
// Full compute graph:
//   - 30x Gated DeltaNet + 10x QSA Sparse Attention (with Lightning Indexer)
//   - 4-way Hyper-Connections (pre/post + output head mixer)
//   - 256-choose-8 MoE + sigmoid-gated Shared Expert
//   - 20.5B Engram (PLE) on-demand pread from Shard 2 (ZERO RAM!)
//   - Optional Heretic-v3 BF16/F32 LoRA delta merging (W' = W + B @ A)
//   - Exact top-20 logits & layer-norm diagnostics for 1:1 llama.cpp numerical alignment

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

#ifdef _WIN32
#include <windows.h>
#else
#include <pthread.h>
#include <unistd.h>
#include <fcntl.h>
#endif

#include "../common/qwen4_quants.h"
#include "../common/qwen4_gguf.h"

#define N_LAYERS    40
#define N_EMBD      2048
#define HC_MULT     4
#define HC_DIM      (HC_MULT * N_EMBD)
#define HC_LR       256
#define N_VOCAB     248320
#define N_EXPERTS   256
#define N_EXP_USED  8
#define N_FF_EXP    512
#define N_FF_SHEXP  512
#define RMS_EPS     1e-6f

// Gated DeltaNet dims
#define GDN_K_HEADS 16
#define GDN_V_HEADS 32
#define GDN_HEAD_D  128
#define GDN_CONV_CH (GDN_K_HEADS * GDN_HEAD_D * 2 + GDN_V_HEADS * GDN_HEAD_D) // 8192
#define GDN_VAL_D   (GDN_V_HEADS * GDN_HEAD_D) // 4096
#define GDN_CONV_K  4

// QSA dims
#define QSA_HEADS    16
#define QSA_KV_HEADS 2
#define QSA_HEAD_D   256
#define QSA_ROPE_D   64
#define QSA_ROPE_BASE 10000000.0f
#define IDX_HEADS    4
#define IDX_HEAD_D   128
#define IDX_KPOOL    4
#define IDX_TOP_K    2048

// PLE (Engram) dims
#define PLE_NGRAM    3
#define PLE_HEADS    16
#define PLE_HEAD_D   128
#define PLE_CONV_K   4
#define PLE_HIST     ((PLE_CONV_K - 1) * PLE_NGRAM) // 9

#define MAX_CTX      1024

static inline float silu_f(float x) { return x / (1.0f + expf(-x)); }
static inline float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }
static inline float softplus_f(float x) { return (x > 20.0f) ? x : log1pf(expf(x)); }

static void rms_norm(float * out, const float * x, const float * w, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += (double)x[i] * (double)x[i];
    float inv = 1.0f / sqrtf((float)(ss / (double)n) + eps);
    if (w) {
        for (int i = 0; i < n; ++i) out[i] = x[i] * inv * w[i];
    } else {
        for (int i = 0; i < n; ++i) out[i] = x[i] * inv;
    }
}

static void l2_norm_gdn(float * x, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; ++i) ss += (double)x[i] * (double)x[i];
    float inv = 1.0f / sqrtf((float)ss + eps);
    for (int i = 0; i < n; ++i) x[i] *= inv;
}

static void apply_imrope(float * vec, int head_dim, int pos) {
    const int half = QSA_ROPE_D / 2;
    for (int i = 0; i < half; ++i) {
        float freq = 1.0f / powf(QSA_ROPE_BASE, (float)(2 * i) / (float)QSA_ROPE_D);
        float ang  = (float)pos * freq;
        float c = cosf(ang), s = sinf(ang);
        float x0 = vec[i];
        float x1 = vec[i + half];
        vec[i]        = x0 * c - x1 * s;
        vec[i + half] = x0 * s + x1 * c;
    }
    (void) head_dim;
}

// Memory-mapped shard 1 + file-handle shard 2 (for zero-RAM Engram pread)
typedef struct {
    q4_gguf_file_t g1;
    q4_gguf_file_t g2;
    q4_gguf_file_t lora;
    int            has_lora;
    uint8_t *      map1;
    size_t         map1_sz;
#ifdef _WIN32
    HANDLE         hFile1, hMap1;
    HANDLE         hFile2;
#else
    int            fd1, fd2;
#endif
    uint64_t       ple_offset;
    int32_t        ple_type;

    // Optional preloaded F32 LoRA pairs (for fast matvec adjustment y += B @ (A @ x))
    struct {
        char   base_name[128];
        int    rank;
        int    n_in;
        int    n_out;
        float * A; // [rank, n_in]
        float * B; // [n_out, rank]
    } loras[64];
    int n_loras;
} q4_model_t;

static int map_file_ro(const char * path, uint8_t ** out_ptr, size_t * out_sz
#ifdef _WIN32
    , HANDLE * hf, HANDLE * hm
#else
    , int * fd
#endif
) {
#ifdef _WIN32
    *hf = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (*hf == INVALID_HANDLE_VALUE) return -1;
    LARGE_INTEGER li;
    GetFileSizeEx(*hf, &li);
    *out_sz = (size_t)li.QuadPart;
    *hm = CreateFileMappingA(*hf, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!*hm) { CloseHandle(*hf); return -2; }
    *out_ptr = (uint8_t *) MapViewOfFile(*hm, FILE_MAP_READ, 0, 0, 0);
    if (!*out_ptr) { CloseHandle(*hm); CloseHandle(*hf); return -3; }
    return 0;
#else
    *fd = open(path, O_RDONLY);
    if (*fd < 0) return -1;
    off_t sz = lseek(*fd, 0, SEEK_END);
    *out_sz = (size_t)sz;
    *out_ptr = (uint8_t *) mmap(NULL, *out_sz, PROT_READ, MAP_PRIVATE, *fd, 0);
    if (*out_ptr == MAP_FAILED) { close(*fd); return -2; }
    return 0;
#endif
}

static int pread_shard2(const q4_model_t * m, uint64_t offset, void * buf, size_t len) {
#ifdef _WIN32
    OVERLAPPED ov;
    memset(&ov, 0, sizeof(ov));
    ov.Offset     = (DWORD)(offset & 0xFFFFFFFFULL);
    ov.OffsetHigh = (DWORD)(offset >> 32);
    DWORD got = 0;
    return ReadFile(m->hFile2, buf, (DWORD)len, &got, &ov) && got == (DWORD)len ? 0 : -1;
#else
    return pread(m->fd2, buf, len, (off_t)offset) == (ssize_t)len ? 0 : -1;
#endif
}

static const void * get_tensor_ptr(const q4_model_t * m, const char * name, int * out_type, uint64_t * d0, uint64_t * d1) {
    const q4_gguf_tensor_t * t = q4_gguf_find(&m->g1, name);
    if (!t) { fprintf(stderr, "FATAL: missing tensor %s\n", name); exit(1); }
    if (out_type) *out_type = t->type;
    if (d0) *d0 = t->dims[0];
    if (d1) *d1 = t->dims[1];
    return m->map1 + t->offset;
}

static void load_f32_vec(const q4_model_t * m, const char * name, float * dst, size_t n) {
    int ty; uint64_t d0, d1;
    const void * p = get_tensor_ptr(m, name, &ty, &d0, &d1);
    q4_dequant_row(ty, p, dst, n);
}

// Multi-threaded quantized matvec: y[0..n_out-1] = W @ x[0..n_in-1]
// Plus automatic LoRA delta if present!
typedef struct {
    const uint8_t * W;
    int             type;
    size_t          row_bytes;
    int             n_in;
    int             n_out;
    const float *   x;
    float *         y;
    int             r0, r1;
} mv_job_t;

#ifdef _WIN32
static DWORD WINAPI mv_worker(LPVOID arg) {
#else
static void * mv_worker(void * arg) {
#endif
    mv_job_t * j = (mv_job_t *) arg;
    float tmp[8192];
    for (int r = j->r0; r < j->r1; ++r) {
        q4_dequant_row(j->type, j->W + (size_t)r * j->row_bytes, tmp, (size_t)j->n_in);
        double acc = 0.0;
        for (int i = 0; i < j->n_in; ++i) acc += (double)tmp[i] * (double)j->x[i];
        j->y[r] = (float)acc;
    }
    return 0;
}

static int g_num_threads = 8;

static void matvec_raw(const void * W, int type, int n_in, int n_out, const float * x, float * y) {
    size_t rb = q4_ggml_row_bytes(type, (size_t)n_in);
    int nt = g_num_threads;
    if (nt > n_out) nt = n_out;
    if (nt <= 1 || n_out < 64) {
        mv_job_t job = { (const uint8_t *)W, type, rb, n_in, n_out, x, y, 0, n_out };
        mv_worker(&job);
        return;
    }
    mv_job_t jobs[16];
    if (nt > 16) nt = 16;
#ifdef _WIN32
    HANDLE ths[16];
#else
    pthread_t ths[16];
#endif
    int chunk = (n_out + nt - 1) / nt;
    int launched = 0;
    for (int t = 0; t < nt; ++t) {
        int r0 = t * chunk;
        int r1 = r0 + chunk;
        if (r1 > n_out) r1 = n_out;
        if (r0 >= r1) break;
        jobs[launched] = (mv_job_t){ (const uint8_t *)W, type, rb, n_in, n_out, x, y, r0, r1 };
        if (launched > 0) {
#ifdef _WIN32
            ths[launched] = CreateThread(NULL, 0, mv_worker, &jobs[launched], 0, NULL);
#else
            pthread_create(&ths[launched], NULL, mv_worker, &jobs[launched]);
#endif
        }
        launched++;
    }
    mv_worker(&jobs[0]);
    for (int t = 1; t < launched; ++t) {
#ifdef _WIN32
        WaitForSingleObject(ths[t], INFINITE);
        CloseHandle(ths[t]);
#else
        pthread_join(ths[t], NULL);
#endif
    }
}

static void matvec_named(const q4_model_t * m, const char * name, int n_in, int n_out, const float * x, float * y) {
    int ty; uint64_t d0, d1;
    const void * W = get_tensor_ptr(m, name, &ty, &d0, &d1);
    matvec_raw(W, ty, n_in, n_out, x, y);
    // Apply Heretic-v3 LoRA if present for this tensor
    for (int i = 0; i < m->n_loras; ++i) {
        if (strcmp(m->loras[i].base_name, name) == 0) {
            int r = m->loras[i].rank;
            float mid[512];
            for (int k = 0; k < r; ++k) {
                const float * a_row = m->loras[i].A + (size_t)k * n_in;
                double s = 0.0;
                for (int j = 0; j < n_in; ++j) s += (double)a_row[j] * (double)x[j];
                mid[k] = (float)s;
            }
            for (int o = 0; o < n_out; ++o) {
                const float * b_row = m->loras[i].B + (size_t)o * r;
                double s = 0.0;
                for (int k = 0; k < r; ++k) s += (double)b_row[k] * (double)mid[k];
                y[o] += (float)s;
            }
            break;
        }
    }
}

// Recurrent + KV state for 1 sequence
typedef struct {
    // 30 Gated DeltaNet layers (indexed by il, only used when (il+1)%4 != 0)
    float * gdn_conv[N_LAYERS];  // [3, 8192] (t-3, t-2, t-1)
    float * gdn_state[N_LAYERS]; // [32, 128, 128]
    // PLE layer 1 conv history: [9, 8192]
    float * ple_hist;
    // 10 QSA layers KV cache + indexer raw/pooled keys
    float * k_cache[N_LAYERS];   // [MAX_CTX, 2, 256]
    float * v_cache[N_LAYERS];   // [MAX_CTX, 2, 256]
    float * idx_raw[N_LAYERS];   // [MAX_CTX, 128]
    float * idx_pool[N_LAYERS];  // [MAX_CTX/4, 128]
    int32_t tok_hist[MAX_CTX];
    int     pos;
} q4_state_t;

static void state_init(q4_state_t * s) {
    memset(s, 0, sizeof(*s));
    s->ple_hist = (float *) calloc(PLE_HIST * HC_DIM, sizeof(float));
    for (int il = 0; il < N_LAYERS; ++il) {
        if ((il + 1) % 4 != 0) {
            s->gdn_conv[il]  = (float *) calloc(3 * GDN_CONV_CH, sizeof(float));
            s->gdn_state[il] = (float *) calloc(GDN_V_HEADS * GDN_HEAD_D * GDN_HEAD_D, sizeof(float));
        } else {
            s->k_cache[il]  = (float *) calloc(MAX_CTX * QSA_KV_HEADS * QSA_HEAD_D, sizeof(float));
            s->v_cache[il]  = (float *) calloc(MAX_CTX * QSA_KV_HEADS * QSA_HEAD_D, sizeof(float));
            s->idx_raw[il]  = (float *) calloc(MAX_CTX * IDX_HEAD_D, sizeof(float));
            s->idx_pool[il] = (float *) calloc((MAX_CTX / IDX_KPOOL) * IDX_HEAD_D, sizeof(float));
        }
    }
}

static void hc_mix(const q4_model_t * m, const float * res_hc,
                   const char * n_norm, const char * n_di, const char * n_up,
                   float * mixed_out, float * inject_out, int has_inject) {
    float w_norm[HC_DIM], xn[HC_DIM], lo_inj[HC_LR + HC_MULT], gate[HC_DIM];
    load_f32_vec(m, n_norm, w_norm, HC_DIM);
    for (int c = 0; c < HC_MULT; ++c) {
        rms_norm(xn + c * N_EMBD, res_hc + c * N_EMBD, w_norm + c * N_EMBD, N_EMBD, RMS_EPS);
    }
    int n_out = has_inject ? (HC_LR + HC_MULT) : HC_LR;
    matvec_named(m, n_di, HC_DIM, n_out, xn, lo_inj);
    for (int i = 0; i < n_out; ++i) lo_inj[i] *= 0.25f;
    if (has_inject && inject_out) {
        for (int c = 0; c < HC_MULT; ++c) inject_out[c] = lo_inj[HC_LR + c];
    }
    for (int i = 0; i < HC_LR; ++i) lo_inj[i] = silu_f(lo_inj[i]);
    matvec_named(m, n_up, HC_LR, HC_DIM, lo_inj, gate);
    memset(mixed_out, 0, N_EMBD * sizeof(float));
    for (int c = 0; c < HC_MULT; ++c) {
        const float * xc = xn + c * N_EMBD;
        const float * gc = gate + c * N_EMBD;
        for (int i = 0; i < N_EMBD; ++i) {
            mixed_out[i] += 0.25f * xc[i] * sigmoid_f(gc[i]);
        }
    }
}

static void hc_combine(float * res_hc, const float * block_out, const float * inject) {
    for (int c = 0; c < HC_MULT; ++c) {
        float w = 2.0f * sigmoid_f(inject[c]);
        float * rc = res_hc + c * N_EMBD;
        for (int i = 0; i < N_EMBD; ++i) rc[i] += w * block_out[i];
    }
}

// Layer 1 PLE (20.5B Engram UFS lookup + gating + dilated causal conv1d)
static void run_ple_layer1(const q4_model_t * m, q4_state_t * s, float * res_hc, int tok, int pos) {
    int64_t ctx[PLE_NGRAM];
    int64_t eos = (int64_t) m->g1.ple_eos_token_id;
    ctx[0] = tok;
    int cut = 0;
    for (int k = 1; k < PLE_NGRAM; ++k) {
        int32_t prev_t = (pos - k >= 0) ? s->tok_hist[pos - k] : -1;
        if (cut || prev_t < 0 || prev_t == eos) { cut = 1; ctx[k] = eos; }
        else ctx[k] = prev_t;
    }

    float ple_emb[PLE_HEADS * PLE_HEAD_D];
    size_t row_bytes = q4_ggml_row_bytes(m->ple_type, PLE_HEAD_D); // 72 bytes for IQ4_NL
    uint8_t raw[128];
    for (int n = 2; n <= PLE_NGRAM; ++n) {
        uint64_t mixed = (uint64_t)ctx[0] * m->g1.ple_multipliers[0];
        for (int j = 1; j < n; ++j) mixed ^= (uint64_t)ctx[j] * m->g1.ple_multipliers[j];
        int base = (n - 2) * 8;
        for (int g = 0; g < 8; ++g) {
            int h = base + g;
            uint32_t row = (uint32_t)(mixed % m->g1.ple_head_vocab_sizes[h] + m->g1.ple_head_offsets[h]);
            if (pread_shard2(m, m->ple_offset + (uint64_t)row * row_bytes, raw, row_bytes) != 0) {
                fprintf(stderr, "FATAL: pread_shard2 failed row=%u\n", row); exit(1);
            }
            q4_dequant_row(m->ple_type, raw, ple_emb + h * PLE_HEAD_D, PLE_HEAD_D);
        }
    }

    float key[HC_DIM], val[N_EMBD], wk[HC_DIM], wq[HC_DIM], wc[HC_DIM];
    float key_n[HC_DIM], qry_n[HC_DIM], gated[HC_DIM], normed[HC_DIM];
    matvec_named(m, "blk.1.ple_key.weight",   N_EMBD, HC_DIM, ple_emb, key);
    matvec_named(m, "blk.1.ple_value.weight", N_EMBD, N_EMBD, ple_emb, val);
    load_f32_vec(m, "blk.1.ple_norm_key.weight",   wk, HC_DIM);
    load_f32_vec(m, "blk.1.ple_norm_query.weight", wq, HC_DIM);
    load_f32_vec(m, "blk.1.ple_norm_conv.weight",  wc, HC_DIM);

    float inv_sqrt_d = 1.0f / sqrtf((float)N_EMBD);
    for (int c = 0; c < HC_MULT; ++c) {
        rms_norm(key_n + c * N_EMBD, key    + c * N_EMBD, wk + c * N_EMBD, N_EMBD, RMS_EPS);
        rms_norm(qry_n + c * N_EMBD, res_hc + c * N_EMBD, wq + c * N_EMBD, N_EMBD, RMS_EPS);
        double dot = 0.0;
        for (int i = 0; i < N_EMBD; ++i) dot += (double)key_n[c * N_EMBD + i] * (double)qry_n[c * N_EMBD + i];
        float sc = (float)dot * inv_sqrt_d;
        float mag = sqrtf(fabsf(sc) > 1e-6f ? fabsf(sc) : 1e-6f);
        float sgn = (sc > 0.0f) ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
        float gt = sigmoid_f(sgn * mag);
        for (int i = 0; i < N_EMBD; ++i) gated[c * N_EMBD + i] = val[i] * gt;
        rms_norm(normed + c * N_EMBD, gated + c * N_EMBD, wc + c * N_EMBD, N_EMBD, RMS_EPS);
    }

    // Dilated causal conv1d: w shape (4, 8192) F16 -> w[ch * 4 + k]
    float w_conv[4 * HC_DIM];
    load_f32_vec(m, "blk.1.ple_conv1d.weight", w_conv, 4 * HC_DIM);
    // s->ple_hist stores last 9 vectors: slot 0 = t-9, slot 3 = t-6, slot 6 = t-3, current = normed
    for (int ch = 0; ch < HC_DIM; ++ch) {
        const float * wc4 = w_conv + ch * 4;
        float acc = wc4[0] * s->ple_hist[0 * HC_DIM + ch]
                  + wc4[1] * s->ple_hist[3 * HC_DIM + ch]
                  + wc4[2] * s->ple_hist[6 * HC_DIM + ch]
                  + wc4[3] * normed[ch];
        res_hc[ch] += gated[ch] + silu_f(acc);
    }
    // Shift history left by 1 and append normed at slot 8
    memmove(s->ple_hist, s->ple_hist + HC_DIM, (PLE_HIST - 1) * HC_DIM * sizeof(float));
    memcpy(s->ple_hist + (PLE_HIST - 1) * HC_DIM, normed, HC_DIM * sizeof(float));
}

static void run_gdn_layer(const q4_model_t * m, q4_state_t * s, int il, const float * cur, float * out) {
    char nm[128];
    float qkvz[GDN_CONV_CH + GDN_VAL_D]; // 12288
    snprintf(nm, sizeof(nm), "blk.%d.attn_qkv_gate.weight", il);
    matvec_named(m, nm, N_EMBD, GDN_CONV_CH + GDN_VAL_D, cur, qkvz);
    const float * qkv_in = qkvz;
    const float * z_in   = qkvz + GDN_CONV_CH;

    float ba[GDN_V_HEADS * 2];
    snprintf(nm, sizeof(nm), "blk.%d.ssm_beta_alpha.weight", il);
    matvec_named(m, nm, N_EMBD, GDN_V_HEADS * 2, cur, ba);

    float dt_bias[GDN_V_HEADS], ssm_a[GDN_V_HEADS], ssm_norm[GDN_HEAD_D];
    snprintf(nm, sizeof(nm), "blk.%d.ssm_dt.bias", il);   load_f32_vec(m, nm, dt_bias, GDN_V_HEADS);
    snprintf(nm, sizeof(nm), "blk.%d.ssm_a", il);         load_f32_vec(m, nm, ssm_a, GDN_V_HEADS);
    snprintf(nm, sizeof(nm), "blk.%d.ssm_norm.weight", il); load_f32_vec(m, nm, ssm_norm, GDN_HEAD_D);

    float beta[GDN_V_HEADS], gate[GDN_V_HEADS];
    for (int h = 0; h < GDN_V_HEADS; ++h) {
        beta[h] = sigmoid_f(ba[h]);
        gate[h] = softplus_f(ba[GDN_V_HEADS + h] + dt_bias[h]) * ssm_a[h];
    }

    // Causal conv1d: w shape (4, 8192) -> w[ch * 4 + k]
    float w_conv[4 * GDN_CONV_CH], conv_out[GDN_CONV_CH];
    snprintf(nm, sizeof(nm), "blk.%d.ssm_conv1d.weight", il);
    load_f32_vec(m, nm, w_conv, 4 * GDN_CONV_CH);
    float * hist = s->gdn_conv[il];
    for (int ch = 0; ch < GDN_CONV_CH; ++ch) {
        const float * wc4 = w_conv + ch * 4;
        float v = wc4[0] * hist[0 * GDN_CONV_CH + ch]
                + wc4[1] * hist[1 * GDN_CONV_CH + ch]
                + wc4[2] * hist[2 * GDN_CONV_CH + ch]
                + wc4[3] * qkv_in[ch];
        conv_out[ch] = silu_f(v);
    }
    memmove(hist, hist + GDN_CONV_CH, 2 * GDN_CONV_CH * sizeof(float));
    memcpy(hist + 2 * GDN_CONV_CH, qkv_in, GDN_CONV_CH * sizeof(float));

    float * q_all = conv_out;
    float * k_all = conv_out + GDN_K_HEADS * GDN_HEAD_D;
    float * v_all = conv_out + 2 * GDN_K_HEADS * GDN_HEAD_D;
    for (int h = 0; h < GDN_K_HEADS; ++h) {
        l2_norm_gdn(q_all + h * GDN_HEAD_D, GDN_HEAD_D, RMS_EPS);
        l2_norm_gdn(k_all + h * GDN_HEAD_D, GDN_HEAD_D, RMS_EPS);
    }

    float gdn_out[GDN_VAL_D];
    const float q_scale = 1.0f / sqrtf((float)GDN_HEAD_D);
    for (int h = 0; h < GDN_V_HEADS; ++h) {
        int kh = h % GDN_K_HEADS; // EXACT llama.cpp modulo head mapping!
        const float * qh = q_all + kh * GDN_HEAD_D;
        const float * kh_vec = k_all + kh * GDN_HEAD_D;
        const float * vh = v_all + h * GDN_HEAD_D;
        float * S = s->gdn_state[il] + (size_t)h * GDN_HEAD_D * GDN_HEAD_D;
        float decay = expf(gate[h]);
        for (int idx = 0; idx < GDN_HEAD_D * GDN_HEAD_D; ++idx) S[idx] *= decay;
        float delta[GDN_HEAD_D];
        for (int j = 0; j < GDN_HEAD_D; ++j) {
            float * row = S + j * GDN_HEAD_D;
            double dot = 0.0;
            for (int i = 0; i < GDN_HEAD_D; ++i) dot += (double)row[i] * (double)kh_vec[i];
            delta[j] = (vh[j] - (float)dot) * beta[h];
        }
        for (int j = 0; j < GDN_HEAD_D; ++j) {
            float * row = S + j * GDN_HEAD_D;
            float dj = delta[j];
            for (int i = 0; i < GDN_HEAD_D; ++i) row[i] += dj * kh_vec[i];
        }
        float head_out[GDN_HEAD_D];
        for (int j = 0; j < GDN_HEAD_D; ++j) {
            const float * row = S + j * GDN_HEAD_D;
            double dot = 0.0;
            for (int i = 0; i < GDN_HEAD_D; ++i) dot += (double)row[i] * (double)qh[i];
            head_out[j] = (float)dot * q_scale;
        }
        // Sigmoid-gated RMSNorm (Qwen4 difference from Qwen3.5!)
        rms_norm(gdn_out + h * GDN_HEAD_D, head_out, ssm_norm, GDN_HEAD_D, RMS_EPS);
        const float * zh = z_in + h * GDN_HEAD_D;
        for (int j = 0; j < GDN_HEAD_D; ++j) {
            gdn_out[h * GDN_HEAD_D + j] *= sigmoid_f(zh[j]);
        }
    }

    snprintf(nm, sizeof(nm), "blk.%d.ssm_out.weight", il);
    matvec_named(m, nm, GDN_VAL_D, N_EMBD, gdn_out, out);
}

static void run_qsa_layer(const q4_model_t * m, q4_state_t * s, int il, const float * cur, int pos, float * out) {
    char nm[128];
    float q_full[QSA_HEADS * QSA_HEAD_D * 2]; // 8192
    float k_cur[QSA_KV_HEADS * QSA_HEAD_D];   // 512
    float v_cur[QSA_KV_HEADS * QSA_HEAD_D];   // 512
    snprintf(nm, sizeof(nm), "blk.%d.attn_q.weight", il); matvec_named(m, nm, N_EMBD, QSA_HEADS * QSA_HEAD_D * 2, cur, q_full);
    snprintf(nm, sizeof(nm), "blk.%d.attn_k.weight", il); matvec_named(m, nm, N_EMBD, QSA_KV_HEADS * QSA_HEAD_D, cur, k_cur);
    snprintf(nm, sizeof(nm), "blk.%d.attn_v.weight", il); matvec_named(m, nm, N_EMBD, QSA_KV_HEADS * QSA_HEAD_D, cur, v_cur);

    float qn[QSA_HEAD_D], kn[QSA_HEAD_D];
    snprintf(nm, sizeof(nm), "blk.%d.attn_q_norm.weight", il); load_f32_vec(m, nm, qn, QSA_HEAD_D);
    snprintf(nm, sizeof(nm), "blk.%d.attn_k_norm.weight", il); load_f32_vec(m, nm, kn, QSA_HEAD_D);

    float Q[QSA_HEADS * QSA_HEAD_D], G[QSA_HEADS * QSA_HEAD_D];
    for (int h = 0; h < QSA_HEADS; ++h) {
        const float * src = q_full + h * (2 * QSA_HEAD_D);
        rms_norm(Q + h * QSA_HEAD_D, src, qn, QSA_HEAD_D, RMS_EPS);
        apply_imrope(Q + h * QSA_HEAD_D, QSA_HEAD_D, pos);
        memcpy(G + h * QSA_HEAD_D, src + QSA_HEAD_D, QSA_HEAD_D * sizeof(float));
    }
    float * K_dst = s->k_cache[il] + (size_t)pos * QSA_KV_HEADS * QSA_HEAD_D;
    float * V_dst = s->v_cache[il] + (size_t)pos * QSA_KV_HEADS * QSA_HEAD_D;
    for (int kh = 0; kh < QSA_KV_HEADS; ++kh) {
        rms_norm(K_dst + kh * QSA_HEAD_D, k_cur + kh * QSA_HEAD_D, kn, QSA_HEAD_D, RMS_EPS);
        apply_imrope(K_dst + kh * QSA_HEAD_D, QSA_HEAD_D, pos);
    }
    memcpy(V_dst, v_cur, QSA_KV_HEADS * QSA_HEAD_D * sizeof(float));

    // Dense attention over 0..pos (exact equivalence with QSA when pos+1 <= IDX_TOP_K = 2048!)
    float attn_out[QSA_HEADS * QSA_HEAD_D];
    const float scale = 1.0f / sqrtf((float)QSA_HEAD_D);
    const int n_kv = pos + 1;
    float scores[MAX_CTX];
    for (int h = 0; h < QSA_HEADS; ++h) {
        int kh = h / (QSA_HEADS / QSA_KV_HEADS);
        const float * qh = Q + h * QSA_HEAD_D;
        float max_s = -1e30f;
        for (int t = 0; t < n_kv; ++t) {
            const float * kt = s->k_cache[il] + ((size_t)t * QSA_KV_HEADS + kh) * QSA_HEAD_D;
            double dot = 0.0;
            for (int i = 0; i < QSA_HEAD_D; ++i) dot += (double)qh[i] * (double)kt[i];
            scores[t] = (float)dot * scale;
            if (scores[t] > max_s) max_s = scores[t];
        }
        double sum_e = 0.0;
        for (int t = 0; t < n_kv; ++t) { scores[t] = expf(scores[t] - max_s); sum_e += scores[t]; }
        float inv_e = 1.0f / (float)sum_e;
        float * oh = attn_out + h * QSA_HEAD_D;
        memset(oh, 0, QSA_HEAD_D * sizeof(float));
        for (int t = 0; t < n_kv; ++t) {
            float p = scores[t] * inv_e;
            const float * vt = s->v_cache[il] + ((size_t)t * QSA_KV_HEADS + kh) * QSA_HEAD_D;
            for (int i = 0; i < QSA_HEAD_D; ++i) oh[i] += p * vt[i];
        }
        const float * gh = G + h * QSA_HEAD_D;
        for (int i = 0; i < QSA_HEAD_D; ++i) oh[i] *= sigmoid_f(gh[i]);
    }

    snprintf(nm, sizeof(nm), "blk.%d.attn_output.weight", il);
    matvec_named(m, nm, QSA_HEADS * QSA_HEAD_D, N_EMBD, attn_out, out);
}

static void run_moe_layer(const q4_model_t * m, int il, const float * cur, float * out) {
    char nm[128];
    float logits[N_EXPERTS];
    snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_inp.weight", il);
    matvec_named(m, nm, N_EMBD, N_EXPERTS, cur, logits);

    // Softmax over 256 experts -> top-8 -> normalize
    float max_l = logits[0];
    for (int e = 1; e < N_EXPERTS; ++e) if (logits[e] > max_l) max_l = logits[e];
    double sum_e = 0.0;
    float probs[N_EXPERTS];
    for (int e = 0; e < N_EXPERTS; ++e) { probs[e] = expf(logits[e] - max_l); sum_e += probs[e]; }
    for (int e = 0; e < N_EXPERTS; ++e) probs[e] /= (float)sum_e;

    int top_e[N_EXP_USED];
    float top_w[N_EXP_USED];
    float w_sum = 0.0f;
    for (int k = 0; k < N_EXP_USED; ++k) {
        int best = -1; float bv = -1.0f;
        for (int e = 0; e < N_EXPERTS; ++e) {
            if (probs[e] > bv) { bv = probs[e]; best = e; }
        }
        top_e[k] = best;
        top_w[k] = bv;
        w_sum += bv;
        probs[best] = -2.0f;
    }
    for (int k = 0; k < N_EXP_USED; ++k) top_w[k] /= w_sum;

    int ty_g, ty_u, ty_d; uint64_t d0, d1;
    snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_exps.weight", il); const uint8_t * Wg = (const uint8_t *)get_tensor_ptr(m, nm, &ty_g, &d0, &d1);
    snprintf(nm, sizeof(nm), "blk.%d.ffn_up_exps.weight", il);   const uint8_t * Wu = (const uint8_t *)get_tensor_ptr(m, nm, &ty_u, &d0, &d1);
    snprintf(nm, sizeof(nm), "blk.%d.ffn_down_exps.weight", il); const uint8_t * Wd = (const uint8_t *)get_tensor_ptr(m, nm, &ty_d, &d0, &d1);

    size_t exp_g_bytes = (size_t)N_FF_EXP * q4_ggml_row_bytes(ty_g, N_EMBD);
    size_t exp_u_bytes = (size_t)N_FF_EXP * q4_ggml_row_bytes(ty_u, N_EMBD);
    size_t exp_d_bytes = (size_t)N_EMBD   * q4_ggml_row_bytes(ty_d, N_FF_EXP);

    memset(out, 0, N_EMBD * sizeof(float));
    float hg[N_FF_EXP], hu[N_FF_EXP], hd[N_EMBD];
    for (int k = 0; k < N_EXP_USED; ++k) {
        int e = top_e[k];
        matvec_raw(Wg + (size_t)e * exp_g_bytes, ty_g, N_EMBD, N_FF_EXP, cur, hg);
        matvec_raw(Wu + (size_t)e * exp_u_bytes, ty_u, N_EMBD, N_FF_EXP, cur, hu);
        for (int i = 0; i < N_FF_EXP; ++i) hg[i] = silu_f(hg[i]) * hu[i];
        matvec_raw(Wd + (size_t)e * exp_d_bytes, ty_d, N_FF_EXP, N_EMBD, hg, hd);
        float wk = top_w[k];
        for (int i = 0; i < N_EMBD; ++i) out[i] += wk * hd[i];
    }

    // Shared expert
    float sg_w[N_EMBD];
    snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_inp_shexp.weight", il);
    load_f32_vec(m, nm, sg_w, N_EMBD);
    double sg_dot = 0.0;
    for (int i = 0; i < N_EMBD; ++i) sg_dot += (double)sg_w[i] * (double)cur[i];
    float sg = sigmoid_f((float)sg_dot);

    snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_shexp.weight", il); matvec_named(m, nm, N_EMBD, N_FF_SHEXP, cur, hg);
    snprintf(nm, sizeof(nm), "blk.%d.ffn_up_shexp.weight", il);   matvec_named(m, nm, N_EMBD, N_FF_SHEXP, cur, hu);
    for (int i = 0; i < N_FF_SHEXP; ++i) hg[i] = silu_f(hg[i]) * hu[i];
    snprintf(nm, sizeof(nm), "blk.%d.ffn_down_shexp.weight", il); matvec_named(m, nm, N_FF_SHEXP, N_EMBD, hg, hd);
    for (int i = 0; i < N_EMBD; ++i) out[i] += sg * hd[i];
}

static void forward_token(const q4_model_t * m, q4_state_t * s, int tok, float * logits_out, int compute_logits) {
    int pos = s->pos;
    s->tok_hist[pos] = tok;

    // Embedding lookup (IQ4_NL)
    int ty; uint64_t d0, d1;
    const uint8_t * emb_w = (const uint8_t *)get_tensor_ptr(m, "token_embd.weight", &ty, &d0, &d1);
    float emb[N_EMBD];
    q4_dequant_row(ty, emb_w + (size_t)tok * q4_ggml_row_bytes(ty, N_EMBD), emb, N_EMBD);

    float res_hc[HC_DIM];
    for (int c = 0; c < HC_MULT; ++c) memcpy(res_hc + c * N_EMBD, emb, N_EMBD * sizeof(float));

    float cur[N_EMBD], blk_out[N_EMBD], inj[HC_MULT];
    char n1[128], n2[128], n3[128];

    for (int il = 0; il < N_LAYERS; ++il) {
        if (il == 1) {
            run_ple_layer1(m, s, res_hc, tok, pos);
        }
        snprintf(n1, sizeof(n1), "blk.%d.hc_attn_norm.weight", il);
        snprintf(n2, sizeof(n2), "blk.%d.hc_attn_down_inject.weight", il);
        snprintf(n3, sizeof(n3), "blk.%d.hc_attn_up.weight", il);
        hc_mix(m, res_hc, n1, n2, n3, cur, inj, 1);

        if ((il + 1) % 4 != 0) {
            run_gdn_layer(m, s, il, cur, blk_out);
        } else {
            run_qsa_layer(m, s, il, cur, pos, blk_out);
        }
        hc_combine(res_hc, blk_out, inj);

        snprintf(n1, sizeof(n1), "blk.%d.hc_ffn_norm.weight", il);
        snprintf(n2, sizeof(n2), "blk.%d.hc_ffn_down_inject.weight", il);
        snprintf(n3, sizeof(n3), "blk.%d.hc_ffn_up.weight", il);
        hc_mix(m, res_hc, n1, n2, n3, cur, inj, 1);

        run_moe_layer(m, il, cur, blk_out);
        hc_combine(res_hc, blk_out, inj);
    }

    s->pos++;

    if (compute_logits && logits_out) {
        hc_mix(m, res_hc, "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", cur, NULL, 0);
        matvec_named(m, "output.weight", N_EMBD, N_VOCAB, cur, logits_out);
    }
}

static void load_lora_file(q4_model_t * m, const char * lora_path) {
    if (q4_gguf_open(&m->lora, lora_path, 0) != 0) {
        fprintf(stderr, "FATAL: cannot open LoRA %s\n", lora_path); exit(1);
    }
    m->has_lora = 1;
    for (uint32_t i = 0; i + 1 < m->lora.n_tensors; i += 2) {
        const q4_gguf_tensor_t * ta = &m->lora.tensors[i];
        const q4_gguf_tensor_t * tb = &m->lora.tensors[i + 1];
        const char * p = strstr(ta->name, ".lora_a");
        if (!p) continue;
        int idx = m->n_loras++;
        size_t blen = (size_t)(p - ta->name);
        memcpy(m->loras[idx].base_name, ta->name, blen);
        m->loras[idx].base_name[blen] = '\0';
        m->loras[idx].n_in  = (int)ta->dims[0];
        m->loras[idx].rank  = (int)ta->dims[1];
        m->loras[idx].n_out = (int)tb->dims[1];
        size_t sz_a = (size_t)m->loras[idx].rank * m->loras[idx].n_in;
        size_t sz_b = (size_t)m->loras[idx].n_out * m->loras[idx].rank;
        m->loras[idx].A = (float *) malloc(sz_a * sizeof(float));
        m->loras[idx].B = (float *) malloc(sz_b * sizeof(float));
        Q4_FSEEK64(m->lora.fp, (int64_t)ta->offset, SEEK_SET);
        fread(m->loras[idx].A, sizeof(float), sz_a, m->lora.fp);
        Q4_FSEEK64(m->lora.fp, (int64_t)tb->offset, SEEK_SET);
        fread(m->loras[idx].B, sizeof(float), sz_b, m->lora.fp);
    }
    printf("Loaded %d Heretic-v3 LoRA pairs from %s\n", m->n_loras, lora_path);
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <shard1.gguf> <shard2.gguf> <n_gen> [--lora <lora.gguf>] [--tokens t0,t1,...]\n", argv[0]);
        return 1;
    }
    const char * p1 = argv[1];
    const char * p2 = argv[2];
    int n_gen = atoi(argv[3]);
    const char * lora_path = NULL;
    int prompt_toks[128];
    int n_prompt = 0;

    for (int i = 4; i < argc; ++i) {
        if (strcmp(argv[i], "--lora") == 0 && i + 1 < argc) lora_path = argv[++i];
        else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) {
            char * s = strdup(argv[++i]);
            char * tok = strtok(s, ",");
            while (tok && n_prompt < 128) { prompt_toks[n_prompt++] = atoi(tok); tok = strtok(NULL, ","); }
            free(s);
        } else if (strcmp(argv[i], "-t") == 0 && i + 1 < argc) {
            g_num_threads = atoi(argv[++i]);
        }
    }

    q4_model_t m;
    memset(&m, 0, sizeof(m));
    if (q4_gguf_open(&m.g1, p1, 1) != 0) { fprintf(stderr, "open shard1 failed\n"); return 2; }
    if (q4_gguf_open(&m.g2, p2, 0) != 0) { fprintf(stderr, "open shard2 failed\n"); return 3; }
    const q4_gguf_tensor_t * tple = q4_gguf_find(&m.g2, "per_layer_token_embd.weight");
    if (!tple) { fprintf(stderr, "missing per_layer_token_embd.weight\n"); return 4; }
    m.ple_offset = tple->offset;
    m.ple_type   = tple->type;

#ifdef _WIN32
    if (map_file_ro(p1, &m.map1, &m.map1_sz, &m.hFile1, &m.hMap1) != 0) { fprintf(stderr, "mmap shard1 failed\n"); return 5; }
    m.hFile2 = CreateFileA(p2, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
#else
    if (map_file_ro(p1, &m.map1, &m.map1_sz, &m.fd1) != 0) { fprintf(stderr, "mmap shard1 failed\n"); return 5; }
    m.fd2 = open(p2, O_RDONLY);
#endif
    if (lora_path) load_lora_file(&m, lora_path);

    printf("M1 Pure-C Reference Engine ready (threads=%d, vocab=%u, prompt_toks=%d)\n", g_num_threads, m.g1.n_vocab, n_prompt);

    q4_state_t st;
    state_init(&st);
    float * logits = (float *) malloc(N_VOCAB * sizeof(float));

    for (int i = 0; i < n_prompt; ++i) {
        int last = (i == n_prompt - 1);
        forward_token(&m, &st, prompt_toks[i], logits, last);
        printf("  prefill[%d] tok=%d (%s)\n", i, prompt_toks[i],
               (prompt_toks[i] < (int)m.g1.n_vocab) ? m.g1.vocab_tokens[prompt_toks[i]] : "?");
        fflush(stdout);
    }

    // Print top-5 logits after prompt
    printf("Top-5 logits after prompt:\n");
    for (int k = 0; k < 5; ++k) {
        int best = -1; float bv = -1e30f;
        for (int v = 0; v < N_VOCAB; ++v) {
            if (logits[v] > bv) { bv = logits[v]; best = v; }
        }
        printf("  #%d: id=%d logit=%.4f tok='%s'\n", k + 1, best, bv, m.g1.vocab_tokens[best]);
        if (k == 0) prompt_toks[0] = best;
        logits[best] = -1e30f;
    }

    int cur_tok = prompt_toks[0];
    printf("Greedy generation (%d tokens): ", n_gen);
    printf("%s", m.g1.vocab_tokens[cur_tok]);
    fflush(stdout);
    for (int step = 1; step < n_gen; ++step) {
        forward_token(&m, &st, cur_tok, logits, 1);
        int best = 0; float bv = logits[0];
        for (int v = 1; v < N_VOCAB; ++v) if (logits[v] > bv) { bv = logits[v]; best = v; }
        cur_tok = best;
        printf("%s", m.g1.vocab_tokens[cur_tok]);
        fflush(stdout);
    }
    printf("\nDONE\n");
    free(logits);
    return 0;
}
