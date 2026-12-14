// M2 Packer: Converts Qwen4-35B-A3B-Full40-HMX-Compact-00001 + Heretic-v3 LoRA
// into custom Hexagon v81 .q4hex format:
//   - Bakes all 44 Heretic-v3 BF16/F32 abliteration LoRA deltas directly into weights (W' = W + B @ A)
//   - Packs all dense matrices + lm_head (split lo/hi) into HVX-planar Q4_64 (4.25 bpw, K multiple of 256)
//   - Keeps all 40 layers of MoE experts 100% LOSSLESS (Q1_128, IQ2_XXS, Q2_K)
//   - Packs every tensor cleanly inside 256 MiB 40-bit extended DMA64 slabs (never straddling slab boundary)
//   - Appends token_embd (IQ4_NL, CPU-pread only) + compact vocab/merges blob (zero DSP RAM!)

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <windows.h>

#include "qwen4_pack_quants.h"
#include "../common/qwen4_gguf.h"
#include "qwen4_format.h"

typedef struct {
    char   base_name[128];
    int    rank;
    int    n_in;
    int    n_out;
    float * A; // [rank, n_in]
    float * B; // [n_out, rank]
} lora_pair_t;

static lora_pair_t g_loras[64];
static int g_n_loras = 0;

static void load_loras(const char * path) {
    if (!path || strcmp(path, "none") == 0 || strcmp(path, "-") == 0) {
        printf("No LoRA specified -> packing pure base weights (abliterated_heretic_v3=0)\n");
        return;
    }
    q4_gguf_file_t lg;
    if (q4_gguf_open(&lg, path, 0) != 0) { fprintf(stderr, "FATAL: open lora %s\n", path); exit(1); }
    for (uint32_t i = 0; i + 1 < lg.n_tensors; i += 2) {
        const q4_gguf_tensor_t * ta = &lg.tensors[i];
        const q4_gguf_tensor_t * tb = &lg.tensors[i + 1];
        const char * p = strstr(ta->name, ".lora_a");
        if (!p) continue;
        int idx = g_n_loras++;
        size_t blen = (size_t)(p - ta->name);
        memcpy(g_loras[idx].base_name, ta->name, blen);
        g_loras[idx].base_name[blen] = '\0';
        g_loras[idx].n_in  = (int)ta->dims[0];
        g_loras[idx].rank  = (int)ta->dims[1];
        g_loras[idx].n_out = (int)tb->dims[1];
        size_t sz_a = (size_t)g_loras[idx].rank * g_loras[idx].n_in;
        size_t sz_b = (size_t)g_loras[idx].n_out * g_loras[idx].rank;
        g_loras[idx].A = (float *) malloc(sz_a * sizeof(float));
        g_loras[idx].B = (float *) malloc(sz_b * sizeof(float));
        Q4_FSEEK64(lg.fp, (int64_t)ta->offset, SEEK_SET);
        fread(g_loras[idx].A, sizeof(float), sz_a, lg.fp);
        Q4_FSEEK64(lg.fp, (int64_t)tb->offset, SEEK_SET);
        fread(g_loras[idx].B, sizeof(float), sz_b, lg.fp);
    }
    q4_gguf_close(&lg);
    printf("Loaded %d Heretic-v3 LoRA pairs for baking\n", g_n_loras);
}

static const lora_pair_t * find_lora(const char * name) {
    for (int i = 0; i < g_n_loras; ++i) {
        if (strcmp(g_loras[i].base_name, name) == 0) return &g_loras[i];
    }
    return NULL;
}

// Quantize one row of K floats (K % 256 == 0) into HVX-planar Q4_64:
//   For each 256-elem chunk c:
//     low nibble  of byte[c*128 + j] = q[c*256 + j] + 8       (j=0..127 -> blocks 4c+0, 4c+1)
//     high nibble of byte[c*128 + j] = q[c*256 + 128 + j] + 8 (j=0..127 -> blocks 4c+2, 4c+3)
//   Followed by K/64 fp16 scales at offset K/2.
static void quantize_row_q4_64(const float * src, uint8_t * dst, uint32_t K) {
    uint32_t rb = q4hex_q4_64_row_bytes(K);
    memset(dst, 0, rb);
    uint8_t  * qs = dst;
    uint16_t * sc = (uint16_t *)(dst + (K >> 1));
    uint32_t n_blk = K >> 6;
    uint8_t  qtmp[8192];

    for (uint32_t b = 0; b < n_blk; ++b) {
        const float * x = src + b * 64u;
        float amax = 0.0f;
        for (int i = 0; i < 64; ++i) {
            float a = fabsf(x[i]);
            if (a > amax) amax = a;
        }
        float d = amax / 7.5f;
        float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        sc[b] = q4_f32_to_fp16(d);
        float d_actual = q4_fp16_to_f32(sc[b]);
        id = (d_actual > 0.0f) ? (1.0f / d_actual) : 0.0f;
        for (int i = 0; i < 64; ++i) {
            int q = (int)lrintf(x[i] * id);
            if (q < -8) q = -8;
            if (q >  7) q =  7;
            qtmp[b * 64u + i] = (uint8_t)(q + 8);
        }
    }

    uint32_t n_chunks = K >> 8;
    for (uint32_t c = 0; c < n_chunks; ++c) {
        const uint8_t * lo = qtmp + c * 256u;
        const uint8_t * hi = lo + 128u;
        uint8_t * out = qs + c * 128u;
        for (uint32_t j = 0; j < 128u; ++j) {
            out[j] = (uint8_t)((lo[j] & 0x0Fu) | ((hi[j] & 0x0Fu) << 4));
        }
    }
}

// Slab allocator writing sequentially to output file (keeping each tensor inside one 256 MiB slab)
typedef struct {
    FILE *          fout;
    q4hex_header_t  hdr;
    uint32_t        cur_slab;
    uint64_t        cur_slab_used;
    uint8_t *       slab_buf;
} slab_writer_t;

static void sw_init(slab_writer_t * sw, FILE * fout) {
    memset(sw, 0, sizeof(*sw));
    sw->fout = fout;
    sw->hdr.magic   = Q4HEX_MAGIC;
    sw->hdr.version = Q4HEX_VERSION;
    sw->slab_buf = (uint8_t *) malloc(Q4HEX_SLAB_SIZE);
    if (!sw->slab_buf) { fprintf(stderr, "FATAL: malloc 256MB slab\n"); exit(1); }
    // Reserve header space at start of file (aligned to 4096)
    size_t hdr_pad = (sizeof(q4hex_header_t) + 4095u) & ~4095u;
    uint8_t * zeros = (uint8_t *) calloc(1, hdr_pad);
    fwrite(zeros, 1, hdr_pad, fout);
    free(zeros);
}

static void sw_flush_slab(slab_writer_t * sw) {
    if (sw->cur_slab_used == 0) return;
    uint32_t s = sw->cur_slab;
    if (s >= Q4HEX_MAX_SLABS) { fprintf(stderr, "FATAL: exceeded max slabs\n"); exit(1); }
    uint64_t foff = (uint64_t)Q4_FTELL64(sw->fout);
    // Pad slab size to 4096 bytes for clean DMA64/rpcmem
    uint64_t padded = (sw->cur_slab_used + 4095ULL) & ~4095ULL;
    if (padded > Q4HEX_SLAB_SIZE) padded = Q4HEX_SLAB_SIZE;
    if (padded > sw->cur_slab_used) memset(sw->slab_buf + sw->cur_slab_used, 0, (size_t)(padded - sw->cur_slab_used));
    sw->hdr.slab_file_offsets[s] = foff;
    sw->hdr.slab_sizes[s]        = padded;
    fwrite(sw->slab_buf, 1, (size_t)padded, sw->fout);
    printf("  Flushed slab[%02u]: %.2f MiB (file_off=%llu)\n", s, (double)padded / 1048576.0, (unsigned long long)foff);
    fflush(stdout);
    sw->cur_slab++;
    sw->cur_slab_used = 0;
    sw->hdr.n_slabs = sw->cur_slab;
}

static uint8_t * sw_alloc(slab_writer_t * sw, size_t bytes, q4hex_tref_t * tref,
                          uint32_t dtype, uint32_t n_in, uint32_t n_out, uint32_t row_bytes, uint32_t exp_bytes) {
    bytes = (bytes + 63u) & ~63u;
    if (bytes > Q4HEX_SLAB_SIZE) {
        fprintf(stderr, "FATAL: single tensor %zu bytes exceeds 256 MiB slab!\n", bytes);
        exit(1);
    }
    if (sw->cur_slab_used + bytes > Q4HEX_SLAB_SIZE) {
        sw_flush_slab(sw);
    }
    uint32_t off = (uint32_t)sw->cur_slab_used;
    tref->slab_idx    = sw->cur_slab;
    tref->slab_offset = off;
    tref->dtype       = dtype;
    tref->n_in        = n_in;
    tref->n_out       = n_out;
    tref->row_bytes   = row_bytes;
    tref->exp_bytes   = exp_bytes;
    tref->reserved    = 0;
    uint8_t * ptr = sw->slab_buf + off;
    sw->cur_slab_used += bytes;
    return ptr;
}

// Pack F32 vector/matrix directly (dequantizing F16/BF16/F32 -> F32)
static void pack_f32(slab_writer_t * sw, const q4_gguf_file_t * g, const uint8_t * map1,
                     const char * name, uint32_t n_in, uint32_t n_out, q4hex_tref_t * tref) {
    const q4_gguf_tensor_t * t = q4_gguf_find(g, name);
    if (!t) { fprintf(stderr, "FATAL: missing %s\n", name); exit(1); }
    size_t total_elems = (size_t)n_in * (size_t)n_out;
    uint8_t * dst = sw_alloc(sw, total_elems * 4u, tref, Q4HEX_F32, n_in, n_out, n_in * 4u, 0);
    pack_dequant_row(t->type, map1 + t->offset, (float *)dst, total_elems);
}

// Parallel row worker for dense Q4_64 packing (speeds up output_lo/hi & Q6_K dense projections ~10x!)
typedef struct {
    const uint8_t *    src_base;
    uint8_t *          dst;
    const lora_pair_t * lora;
    int                src_type;
    size_t             src_rb;
    uint32_t           n_in;
    uint32_t           row_start;
    uint32_t           row_count;
    uint32_t           dst_rb;
    volatile LONG      next_r;
} dense_pack_ctx_t;

static DWORD WINAPI dense_pack_worker(LPVOID arg) {
    dense_pack_ctx_t * c = (dense_pack_ctx_t *)arg;
    float row_f32[8192];
    for (;;) {
        LONG r0 = InterlockedExchangeAdd(&c->next_r, 16);
        if (r0 >= (LONG)c->row_count) break;
        LONG r1 = r0 + 16;
        if (r1 > (LONG)c->row_count) r1 = (LONG)c->row_count;
        for (LONG r = r0; r < r1; ++r) {
            uint32_t gr = c->row_start + (uint32_t)r;
            pack_dequant_row(c->src_type, c->src_base + (size_t)gr * c->src_rb, row_f32, c->n_in);
            if (c->lora) {
                int rank = c->lora->rank;
                const float * b_row = c->lora->B + (size_t)gr * rank;
                for (int k = 0; k < rank; ++k) {
                    float bk = b_row[k];
                    const float * a_row = c->lora->A + (size_t)k * c->n_in;
                    for (uint32_t j = 0; j < c->n_in; ++j) row_f32[j] += bk * a_row[j];
                }
            }
            quantize_row_q4_64(row_f32, c->dst + (size_t)r * c->dst_rb, c->n_in);
        }
    }
    return 0;
}

// Pack dense matrix [n_out, n_in] -> Q4HEX_Q4_64, baking LoRA if present!
// Supports optional row slicing [row_start .. row_start + row_count) for output_lo / output_hi!
static void pack_q4_64_slice(slab_writer_t * sw, const q4_gguf_file_t * g, const uint8_t * map1,
                             const char * name, uint32_t n_in, uint32_t row_start, uint32_t row_count, q4hex_tref_t * tref) {
    const q4_gguf_tensor_t * t = q4_gguf_find(g, name);
    if (!t) { fprintf(stderr, "FATAL: missing %s\n", name); exit(1); }
    const lora_pair_t * lora = find_lora(name);
    if (lora && row_start == 0) {
        printf("    [HERETIC-V3 BAKE] %s (rank=%d, %ux%u)\n", name, lora->rank, row_count, n_in);
    }
    uint32_t dst_rb = q4hex_q4_64_row_bytes(n_in);
    size_t src_rb = pack_ggml_row_bytes(t->type, n_in);
    if (src_rb == 0) { fprintf(stderr, "FATAL: unsupported dense type %d for %s\n", t->type, name); exit(1); }
    uint8_t * dst = sw_alloc(sw, (size_t)row_count * dst_rb, tref, Q4HEX_Q4_64, n_in, row_count, dst_rb, 0);

    dense_pack_ctx_t ctx = { map1 + t->offset, dst, lora, t->type, src_rb, n_in, row_start, row_count, dst_rb, 0 };
    if (row_count >= 512) {
        HANDLE th[12];
        for (int i = 0; i < 12; ++i) th[i] = CreateThread(NULL, 0, dense_pack_worker, &ctx, 0, NULL);
        WaitForMultipleObjects(12, th, TRUE, INFINITE);
        for (int i = 0; i < 12; ++i) CloseHandle(th[i]);
    } else {
        dense_pack_worker(&ctx);
    }
}

typedef struct {
    const uint8_t * src;
    uint8_t *       dst;
    int             src_type;
    uint32_t        dst_dtype;
    uint32_t        n_in;
    uint32_t        n_out;
    size_t          src_rb;
    size_t          src_exp_bytes;
    uint32_t        dst_rb;
    uint32_t        dst_exp_bytes;
    volatile LONG   next_e;
} moe_pack_ctx_t;

static DWORD WINAPI moe_pack_worker(LPVOID arg) {
    moe_pack_ctx_t * c = (moe_pack_ctx_t *)arg;
    float row_f32[8192];
    for (;;) {
        LONG e = InterlockedExchangeAdd(&c->next_e, 1);
        if (e >= Q4_N_EXPERTS) break;
        const uint8_t * se = c->src + (size_t)e * c->src_exp_bytes;
        uint8_t * de = c->dst + (size_t)e * c->dst_exp_bytes;
        for (uint32_t r = 0; r < c->n_out; ++r) {
            pack_dequant_row(c->src_type, se + (size_t)r * c->src_rb, row_f32, c->n_in);
            uint8_t * out_r = de + (size_t)r * c->dst_rb;
            if (c->dst_dtype == Q4HEX_Q1_128)      pack_quant_q1_0(row_f32, out_r, c->n_in);
            else if (c->dst_dtype == Q4HEX_Q2_K)   pack_quant_q2_k(row_f32, out_r, c->n_in);
            else if (c->dst_dtype == Q4HEX_IQ2_XXS) pack_quant_iq2_xxs(row_f32, out_r, c->n_in);
        }
    }
    return 0;
}

// Pack MoE expert tensor [256, n_out, n_in]:
//   - Official/Heretic-v3 (Compact GGUF): 100% lossless memcpy of Q1_0 / IQ2_XXS / Q2_K!
//   - Huihui mixed UD-IQ2_XXS GGUF: IQ3_XXS/IQ2_S -> Q2_K, down_exps & blk24..31 -> IQ2_XXS, blk4..23 gate/up -> Q1_0!
static void pack_moe_smart(slab_writer_t * sw, const q4_gguf_file_t * g, const uint8_t * map1,
                           const char * name, int il, int is_down, int mixed_mode,
                           uint32_t n_in, uint32_t n_out, q4hex_tref_t * tref) {
    const q4_gguf_tensor_t * t = q4_gguf_find(g, name);
    if (!t) { fprintf(stderr, "FATAL: missing %s\n", name); exit(1); }

    uint32_t dtype;
    if (!mixed_mode) {
        if (t->type == Q4_GGML_Q1_0)         dtype = Q4HEX_Q1_128;
        else if (t->type == Q4_GGML_IQ2_XXS) dtype = Q4HEX_IQ2_XXS;
        else if (t->type == Q4_GGML_Q2_K)    dtype = Q4HEX_Q2_K;
        else { fprintf(stderr, "FATAL: unexpected MoE type %d for %s\n", t->type, name); exit(1); }
    } else {
        if (t->type == Q4_GGML_Q2_K || t->type == Q4_GGML_IQ3_XXS || t->type == Q4_GGML_IQ2_S || t->type == Q4_GGML_Q4_K) {
            dtype = Q4HEX_Q2_K;
        } else if (t->type == Q4_GGML_IQ2_XXS) {
            dtype = (!is_down && il >= 4 && il <= 23) ? Q4HEX_Q1_128 : Q4HEX_IQ2_XXS;
        } else if (t->type == Q4_GGML_IQ2_XS) {
            dtype = Q4HEX_IQ2_XXS;
        } else if (t->type == Q4_GGML_Q1_0) {
            dtype = Q4HEX_Q1_128;
        } else {
            fprintf(stderr, "FATAL: unsupported MoE type %d for %s\n", t->type, name); exit(1);
        }
    }

    uint32_t rb = q4hex_row_bytes(dtype, n_in);
    uint32_t exp_bytes = n_out * rb;
    size_t total = (size_t)Q4_N_EXPERTS * exp_bytes;
    uint8_t * dst = sw_alloc(sw, total, tref, dtype, n_in, n_out, rb, exp_bytes);

    int exact_same =
        (t->type == Q4_GGML_Q1_0    && dtype == Q4HEX_Q1_128) ||
        (t->type == Q4_GGML_IQ2_XXS && dtype == Q4HEX_IQ2_XXS) ||
        (t->type == Q4_GGML_Q2_K    && dtype == Q4HEX_Q2_K);
    if (exact_same) {
        memcpy(dst, map1 + t->offset, total);
        return;
    }

    size_t src_rb = pack_ggml_row_bytes(t->type, n_in);
    moe_pack_ctx_t ctx = { map1 + t->offset, dst, t->type, dtype, n_in, n_out, src_rb, (size_t)n_out * src_rb, rb, exp_bytes, 0 };
    HANDLE th[16];
    for (int i = 0; i < 16; ++i) th[i] = CreateThread(NULL, 0, moe_pack_worker, &ctx, 0, NULL);
    WaitForMultipleObjects(16, th, TRUE, INFINITE);
    for (int i = 0; i < 16; ++i) CloseHandle(th[i]);
}

static int run_quant_selftest(void) {
    pack_iq2_init();
    float ref[2048], dq[2048];
    uint8_t qbuf[2048];
    uint32_t rng = 0x12345678u;
    for (int i = 0; i < 2048; ++i) {
        float s = 0.0f;
        for (int k = 0; k < 6; ++k) { rng = rng * 1664525u + 1013904223u; s += ((rng >> 8) & 0xFFFF) / 65535.0f - 0.5f; }
        ref[i] = s * 0.05f;
    }
    const char * names[3] = { "Q1_0", "IQ2_XXS", "Q2_K" };
    int dtypes[3] = { Q4_GGML_Q1_0, Q4_GGML_IQ2_XXS, Q4_GGML_Q2_K };
    for (int m = 0; m < 3; ++m) {
        if (m == 0) pack_quant_q1_0(ref, qbuf, 2048);
        else if (m == 1) pack_quant_iq2_xxs(ref, qbuf, 2048);
        else pack_quant_q2_k(ref, qbuf, 2048);
        q4_dequant_row(dtypes[m], qbuf, dq, 2048);
        double se = 0, ss = 0;
        for (int i = 0; i < 2048; ++i) { double d = ref[i] - dq[i]; se += d * d; ss += (double)ref[i] * ref[i]; }
        double sqnr = 10.0 * log10(ss / (se + 1e-18));
        printf("[SelfTest] %-7s round-trip SQNR = %.2f dB\n", names[m], sqnr);
        if (sqnr < (m == 0 ? 4.0 : 8.0)) return 1;
    }
    return 0;
}

int main(int argc, char ** argv) {
    if (argc >= 2 && strcmp(argv[1], "--self-test") == 0) return run_quant_selftest();
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <shard1.gguf> <heretic_lora.gguf|none> <output.q4hex> [--f16-sensitive]\n", argv[0]);
        return 1;
    }
    const char * p_gguf = argv[1];
    const char * p_lora = argv[2];
    const char * p_out  = argv[3];
    int f16_sensitive = 0;
    for (int ai = 4; ai < argc; ++ai) {
        if (strcmp(argv[ai], "--f16-sensitive") == 0) f16_sensitive = 1;
    }
    if (f16_sensitive) printf("Optional --f16-sensitive enabled: keeping ssm_beta_alpha & output_hc_down/up in F32 (for F16_T retiling)\n");

    pack_iq2_init();
    q4_gguf_file_t g1;
    if (q4_gguf_open(&g1, p_gguf, 1) != 0) { fprintf(stderr, "open shard1 failed\n"); return 2; }
    load_loras(p_lora);

    int mixed_mode = 0;
    for (uint32_t i = 0; i < g1.n_tensors; ++i) {
        if (strstr(g1.tensors[i].name, "_exps.") &&
            (g1.tensors[i].type == Q4_GGML_IQ2_XS || g1.tensors[i].type == Q4_GGML_IQ2_S || g1.tensors[i].type == Q4_GGML_IQ3_XXS)) {
            mixed_mode = 1;
            break;
        }
    }
    if (mixed_mode) printf("Detected mixed UD-IQ2_XXS MoE GGUF -> enabling layer-aware Q2_K/IQ2_XXS/Q1_0 packing!\n");

    HANDLE hf = CreateFileA(p_gguf, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    HANDLE hm = CreateFileMappingA(hf, NULL, PAGE_READONLY, 0, 0, NULL);
    const uint8_t * map1 = (const uint8_t *)MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
    if (!map1) { fprintf(stderr, "mmap shard1 failed\n"); return 3; }

    FILE * fout = fopen(p_out, "wb");
    if (!fout) { fprintf(stderr, "open output failed\n"); return 4; }

    slab_writer_t sw;
    sw_init(&sw, fout);
    sw.hdr.abliterated_heretic_v3 = (g_n_loras > 0) ? 1u : 0u;
    sw.hdr.eos_token_id     = g1.eos_token_id;
    sw.hdr.pad_token_id     = g1.pad_token_id;
    sw.hdr.ple_eos_token_id = g1.ple_eos_token_id;
    memcpy(sw.hdr.ple_multipliers,      g1.ple_multipliers,      sizeof(g1.ple_multipliers));
    memcpy(sw.hdr.ple_head_offsets,     g1.ple_head_offsets,     sizeof(g1.ple_head_offsets));
    memcpy(sw.hdr.ple_head_vocab_sizes, g1.ple_head_vocab_sizes, sizeof(g1.ple_head_vocab_sizes));

    printf("Packing 40 layers + output head into %s...\n", p_out);
    char nm[128];
    for (int il = 0; il < Q4_N_LAYERS; ++il) {
        q4hex_layer_t * L = &sw.hdr.layers[il];
        L->is_recr = ((il + 1) % 4 != 0) ? 1u : 0u;
        L->is_ple  = (il == 1) ? 1u : 0u;

        snprintf(nm, sizeof(nm), "blk.%d.hc_attn_norm.weight", il);        pack_f32(&sw, &g1, map1, nm, Q4_HC_DIM, 1, &L->hc_attn_norm);
        snprintf(nm, sizeof(nm), "blk.%d.hc_attn_down_inject.weight", il); pack_q4_64_slice(&sw, &g1, map1, nm, Q4_HC_DIM, 0, Q4_HC_LR + Q4_HC_MULT, &L->hc_attn_down_inject);
        snprintf(nm, sizeof(nm), "blk.%d.hc_attn_up.weight", il);          pack_q4_64_slice(&sw, &g1, map1, nm, Q4_HC_LR,  0, Q4_HC_DIM, &L->hc_attn_up);

        snprintf(nm, sizeof(nm), "blk.%d.hc_ffn_norm.weight", il);         pack_f32(&sw, &g1, map1, nm, Q4_HC_DIM, 1, &L->hc_ffn_norm);
        snprintf(nm, sizeof(nm), "blk.%d.hc_ffn_down_inject.weight", il);  pack_q4_64_slice(&sw, &g1, map1, nm, Q4_HC_DIM, 0, Q4_HC_LR + Q4_HC_MULT, &L->hc_ffn_down_inject);
        snprintf(nm, sizeof(nm), "blk.%d.hc_ffn_up.weight", il);           pack_q4_64_slice(&sw, &g1, map1, nm, Q4_HC_LR,  0, Q4_HC_DIM, &L->hc_ffn_up);

        if (L->is_ple) {
            pack_q4_64_slice(&sw, &g1, map1, "blk.1.ple_key.weight",   Q4_N_EMBD, 0, Q4_HC_DIM, &L->ple_key);
            pack_q4_64_slice(&sw, &g1, map1, "blk.1.ple_value.weight", Q4_N_EMBD, 0, Q4_N_EMBD, &L->ple_value);
            pack_f32(&sw, &g1, map1, "blk.1.ple_norm_key.weight",   Q4_HC_DIM, 1, &L->ple_norm_key);
            pack_f32(&sw, &g1, map1, "blk.1.ple_norm_query.weight", Q4_HC_DIM, 1, &L->ple_norm_query);
            pack_f32(&sw, &g1, map1, "blk.1.ple_norm_conv.weight",  Q4_HC_DIM, 1, &L->ple_norm_conv);
            pack_f32(&sw, &g1, map1, "blk.1.ple_conv1d.weight",     4, Q4_HC_DIM, &L->ple_conv1d);
        }

        if (L->is_recr) {
            snprintf(nm, sizeof(nm), "blk.%d.attn_qkv_gate.weight", il);  pack_q4_64_slice(&sw, &g1, map1, nm, Q4_N_EMBD, 0, Q4_GDN_CONV_CH + Q4_GDN_VAL_D, &L->attn_qkv_gate);
            snprintf(nm, sizeof(nm), "blk.%d.ssm_beta_alpha.weight", il);
            if (f16_sensitive) pack_f32(&sw, &g1, map1, nm, Q4_N_EMBD, Q4_GDN_V_HEADS * 2, &L->ssm_beta_alpha);
            else               pack_q4_64_slice(&sw, &g1, map1, nm, Q4_N_EMBD, 0, Q4_GDN_V_HEADS * 2, &L->ssm_beta_alpha);
            snprintf(nm, sizeof(nm), "blk.%d.ssm_conv1d.weight", il);     pack_f32(&sw, &g1, map1, nm, 4, Q4_GDN_CONV_CH, &L->ssm_conv1d);
            snprintf(nm, sizeof(nm), "blk.%d.ssm_dt.bias", il);           pack_f32(&sw, &g1, map1, nm, Q4_GDN_V_HEADS, 1, &L->ssm_dt_bias);
            snprintf(nm, sizeof(nm), "blk.%d.ssm_a", il);                 pack_f32(&sw, &g1, map1, nm, Q4_GDN_V_HEADS, 1, &L->ssm_a);
            snprintf(nm, sizeof(nm), "blk.%d.ssm_norm.weight", il);       pack_f32(&sw, &g1, map1, nm, Q4_GDN_HEAD_D, 1, &L->ssm_norm);
            snprintf(nm, sizeof(nm), "blk.%d.ssm_out.weight", il);        pack_q4_64_slice(&sw, &g1, map1, nm, Q4_GDN_VAL_D, 0, Q4_N_EMBD, &L->ssm_out);
        } else {
            snprintf(nm, sizeof(nm), "blk.%d.attn_q.weight", il);         pack_q4_64_slice(&sw, &g1, map1, nm, Q4_N_EMBD, 0, Q4_QSA_HEADS * Q4_QSA_HEAD_D * 2, &L->attn_q);
            snprintf(nm, sizeof(nm), "blk.%d.attn_k.weight", il);         pack_q4_64_slice(&sw, &g1, map1, nm, Q4_N_EMBD, 0, Q4_QSA_KV_HEADS * Q4_QSA_HEAD_D, &L->attn_k);
            snprintf(nm, sizeof(nm), "blk.%d.attn_v.weight", il);         pack_q4_64_slice(&sw, &g1, map1, nm, Q4_N_EMBD, 0, Q4_QSA_KV_HEADS * Q4_QSA_HEAD_D, &L->attn_v);
            snprintf(nm, sizeof(nm), "blk.%d.attn_q_norm.weight", il);    pack_f32(&sw, &g1, map1, nm, Q4_QSA_HEAD_D, 1, &L->attn_q_norm);
            snprintf(nm, sizeof(nm), "blk.%d.attn_k_norm.weight", il);    pack_f32(&sw, &g1, map1, nm, Q4_QSA_HEAD_D, 1, &L->attn_k_norm);
            snprintf(nm, sizeof(nm), "blk.%d.attn_output.weight", il);    pack_q4_64_slice(&sw, &g1, map1, nm, Q4_QSA_HEADS * Q4_QSA_HEAD_D, 0, Q4_N_EMBD, &L->attn_output);
            snprintf(nm, sizeof(nm), "blk.%d.indexer.q_proj.weight", il); pack_q4_64_slice(&sw, &g1, map1, nm, Q4_N_EMBD, 0, Q4_IDX_HEADS * Q4_IDX_HEAD_D, &L->idx_q_proj);
            snprintf(nm, sizeof(nm), "blk.%d.indexer.k_proj.weight", il); pack_q4_64_slice(&sw, &g1, map1, nm, Q4_N_EMBD, 0, Q4_IDX_HEAD_D, &L->idx_k_proj);
            snprintf(nm, sizeof(nm), "blk.%d.indexer.q_norm.weight", il); pack_f32(&sw, &g1, map1, nm, Q4_IDX_HEAD_D, 1, &L->idx_q_norm);
            snprintf(nm, sizeof(nm), "blk.%d.indexer.k_norm.weight", il); pack_f32(&sw, &g1, map1, nm, Q4_IDX_HEAD_D, 1, &L->idx_k_norm);
        }

        snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_inp.weight", il);       pack_f32(&sw, &g1, map1, nm, Q4_N_EMBD, Q4_N_EXPERTS, &L->ffn_gate_inp);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_exps.weight", il);      pack_moe_smart(&sw, &g1, map1, nm, il, 0, mixed_mode, Q4_N_EMBD, Q4_N_FF_EXP, &L->ffn_gate_exps);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_up_exps.weight", il);        pack_moe_smart(&sw, &g1, map1, nm, il, 0, mixed_mode, Q4_N_EMBD, Q4_N_FF_EXP, &L->ffn_up_exps);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_down_exps.weight", il);      pack_moe_smart(&sw, &g1, map1, nm, il, 1, mixed_mode, Q4_N_FF_EXP, Q4_N_EMBD, &L->ffn_down_exps);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_inp_shexp.weight", il); pack_f32(&sw, &g1, map1, nm, Q4_N_EMBD, 1, &L->ffn_gate_inp_shexp);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_gate_shexp.weight", il);     pack_q4_64_slice(&sw, &g1, map1, nm, Q4_N_EMBD, 0, Q4_N_FF_SHEXP, &L->ffn_gate_shexp);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_up_shexp.weight", il);       pack_q4_64_slice(&sw, &g1, map1, nm, Q4_N_EMBD, 0, Q4_N_FF_SHEXP, &L->ffn_up_shexp);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_down_shexp.weight", il);     pack_q4_64_slice(&sw, &g1, map1, nm, Q4_N_FF_SHEXP, 0, Q4_N_EMBD, &L->ffn_down_shexp);

        if ((il + 1) % 8 == 0) {
            printf("  Packed layer %02d/40 (cur_slab=%u, used=%.1f MiB)\n", il + 1, sw.cur_slab, (double)sw.cur_slab_used / 1048576.0);
            fflush(stdout);
        }
    }

    // Output head (split output.weight into lo/hi halves of 124160 rows each = 135 MiB each)
    pack_f32(&sw, &g1, map1, "output_hc_norm.weight", Q4_HC_DIM, 1, &sw.hdr.output_hc_norm);
    if (f16_sensitive) {
        pack_f32(&sw, &g1, map1, "output_hc_down.weight", Q4_HC_DIM, Q4_HC_LR, &sw.hdr.output_hc_down);
        pack_f32(&sw, &g1, map1, "output_hc_up.weight",   Q4_HC_LR,  Q4_HC_DIM, &sw.hdr.output_hc_up);
    } else {
        pack_q4_64_slice(&sw, &g1, map1, "output_hc_down.weight", Q4_HC_DIM, 0, Q4_HC_LR, &sw.hdr.output_hc_down);
        pack_q4_64_slice(&sw, &g1, map1, "output_hc_up.weight",   Q4_HC_LR,  0, Q4_HC_DIM, &sw.hdr.output_hc_up);
    }
    pack_q4_64_slice(&sw, &g1, map1, "output.weight", Q4_N_EMBD, 0, Q4_N_VOCAB_HALF, &sw.hdr.output_lo);
    pack_q4_64_slice(&sw, &g1, map1, "output.weight", Q4_N_EMBD, Q4_N_VOCAB_HALF, Q4_N_VOCAB - Q4_N_VOCAB_HALF, &sw.hdr.output_hi);

    sw_flush_slab(&sw);

    // Append CPU-side token_embd.weight (IQ4_NL, 286 MB, pread-only!)
    const q4_gguf_tensor_t * te = q4_gguf_find(&g1, "token_embd.weight");
    size_t te_bytes = (size_t)Q4_N_VOCAB * q4_ggml_row_bytes(te->type, Q4_N_EMBD);
    sw.hdr.tok_embd_file_offset = (uint64_t)Q4_FTELL64(fout);
    sw.hdr.tok_embd_bytes       = te_bytes;
    fwrite(map1 + te->offset, 1, te_bytes, fout);

    // Append compact vocab + merges blob: [u32 n_vocab][for each: u16 len, bytes][u32 n_merges][for each: u16 len, bytes]
    sw.hdr.vocab_file_offset = (uint64_t)Q4_FTELL64(fout);
    fwrite(&g1.n_vocab, 4, 1, fout);
    for (uint32_t i = 0; i < g1.n_vocab; ++i) {
        uint16_t ln = (uint16_t)strlen(g1.vocab_tokens[i]);
        fwrite(&ln, 2, 1, fout);
        if (ln) fwrite(g1.vocab_tokens[i], 1, ln, fout);
    }
    fwrite(&g1.n_merges, 4, 1, fout);
    for (uint32_t i = 0; i < g1.n_merges; ++i) {
        uint16_t ln = (uint16_t)strlen(g1.merges[i]);
        fwrite(&ln, 2, 1, fout);
        if (ln) fwrite(g1.merges[i], 1, ln, fout);
    }
    sw.hdr.vocab_bytes = (uint64_t)Q4_FTELL64(fout) - sw.hdr.vocab_file_offset;

    // Rewrite header at offset 0
    uint64_t total_file = (uint64_t)Q4_FTELL64(fout);
    Q4_FSEEK64(fout, 0, SEEK_SET);
    fwrite(&sw.hdr, sizeof(sw.hdr), 1, fout);
    fclose(fout);

    uint64_t dsp_bytes = 0;
    for (uint32_t s = 0; s < sw.hdr.n_slabs; ++s) dsp_bytes += sw.hdr.slab_sizes[s];
    printf("=== PACK COMPLETE ===\n");
    printf("Output: %s (%.2f GiB total)\n", p_out, (double)total_file / (1024.0*1024.0*1024.0));
    printf("DSP 40-bit slabs: %u slabs, total resident DSP RAM = %.2f GiB\n", sw.hdr.n_slabs, (double)dsp_bytes / (1024.0*1024.0*1024.0));
    printf("CPU-only sections: token_embd=%.1f MiB, vocab=%.1f MiB\n",
           (double)te_bytes / 1048576.0, (double)sw.hdr.vocab_bytes / 1048576.0);
    return 0;
}
