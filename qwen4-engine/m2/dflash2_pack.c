// M3 DFlash-2 Companion Packer: Converts dflash2-Qwen4-35B-A3B-Q8_0.gguf
// into Hexagon v81 .q4df2 format:
//   - Packs fc, selector_hidden, and all 5 layers into ONE 256 MiB Q4_64/F32 slab (~143 MiB)
//   - Appends raw Q8_0 selector_predecessor & selector_successor tables on disk (zero DSP RAM, CPU pread only!)

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <windows.h>

#include "../common/qwen4_quants.h"
#include "../common/qwen4_gguf.h"
#include "qwen4_format.h"

static void quantize_row_q4_64(const float * src, uint8_t * dst, uint32_t K) {
    uint32_t rb = q4hex_q4_64_row_bytes(K);
    memset(dst, 0, rb);
    uint8_t  * qs = dst;
    uint16_t * sc = (uint16_t *)(dst + (K >> 1));
    uint32_t n_blk = K >> 6;
    uint8_t  qtmp[16384];

    for (uint32_t b = 0; b < n_blk; ++b) {
        const float * x = src + b * 64u;
        float amax = 0.0f;
        for (int i = 0; i < 64; ++i) {
            float a = fabsf(x[i]);
            if (a > amax) amax = a;
        }
        float d = amax / 7.5f;
        sc[b] = q4_f32_to_fp16(d);
        float d_actual = q4_fp16_to_f32(sc[b]);
        float id = (d_actual > 0.0f) ? (1.0f / d_actual) : 0.0f;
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

typedef struct {
    uint8_t * buf;
    uint64_t  used;
    uint64_t  cap;
} df2_slab_t;

static uint8_t * df2_alloc(df2_slab_t * sl, size_t bytes, q4hex_tref_t * tref,
                           uint32_t dtype, uint32_t n_in, uint32_t n_out, uint32_t row_bytes) {
    bytes = (bytes + 63u) & ~63u;
    if (sl->used + bytes > sl->cap) {
        fprintf(stderr, "FATAL: DFlash-2 slab overflow (%llu + %zu > %llu)\n",
                (unsigned long long)sl->used, bytes, (unsigned long long)sl->cap);
        exit(1);
    }
    uint32_t off = (uint32_t)sl->used;
    tref->slab_idx    = 0; // remapped by host to hdr.n_slabs (35) at load time
    tref->slab_offset = off;
    tref->dtype       = dtype;
    tref->n_in        = n_in;
    tref->n_out       = n_out;
    tref->row_bytes   = row_bytes;
    tref->exp_bytes   = 0;
    tref->reserved    = 0;
    uint8_t * p = sl->buf + off;
    sl->used += bytes;
    return p;
}

static void pack_f32(df2_slab_t * sl, const q4_gguf_file_t * g, const uint8_t * map,
                     const char * name, uint32_t n_in, uint32_t n_out, q4hex_tref_t * tref) {
    const q4_gguf_tensor_t * t = q4_gguf_find(g, name);
    if (!t) { fprintf(stderr, "FATAL: missing tensor %s\n", name); exit(1); }
    size_t total = (size_t)n_in * (size_t)n_out;
    uint8_t * dst = df2_alloc(sl, total * 4u, tref, Q4HEX_F32, n_in, n_out, n_in * 4u);
    q4_dequant_row(t->type, map + t->offset, (float *)dst, total);
}

static void pack_q4_64(df2_slab_t * sl, const q4_gguf_file_t * g, const uint8_t * map,
                       const char * name, uint32_t n_in, uint32_t n_out, q4hex_tref_t * tref) {
    const q4_gguf_tensor_t * t = q4_gguf_find(g, name);
    if (!t) { fprintf(stderr, "FATAL: missing tensor %s\n", name); exit(1); }
    uint32_t dst_rb = q4hex_q4_64_row_bytes(n_in);
    size_t src_rb = q4_ggml_row_bytes(t->type, n_in);
    uint8_t * dst = df2_alloc(sl, (size_t)n_out * dst_rb, tref, Q4HEX_Q4_64, n_in, n_out, dst_rb);
    const uint8_t * src_base = map + t->offset;

    float row_f32[16384];
    for (uint32_t r = 0; r < n_out; ++r) {
        q4_dequant_row(t->type, src_base + (size_t)r * src_rb, row_f32, n_in);
        quantize_row_q4_64(row_f32, dst + (size_t)r * dst_rb, n_in);
    }
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <dflash2.gguf> <output.q4df2>\n", argv[0]);
        return 1;
    }
    const char * p_in  = argv[1];
    const char * p_out = argv[2];

    q4_gguf_file_t g;
    if (q4_gguf_open(&g, p_in, 0) != 0) {
        fprintf(stderr, "FATAL: open %s failed\n", p_in);
        return 2;
    }

    HANDLE hf = CreateFileA(p_in, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    HANDLE hm = CreateFileMappingA(hf, NULL, PAGE_READONLY, 0, 0, NULL);
    const uint8_t * map = (const uint8_t *) MapViewOfFile(hm, FILE_MAP_READ, 0, 0, 0);
    if (!map) { fprintf(stderr, "FATAL: mmap failed\n"); return 3; }

    df2_slab_t sl;
    sl.cap  = Q4HEX_SLAB_SIZE;
    sl.used = 0;
    sl.buf  = (uint8_t *) calloc(1, (size_t)sl.cap);
    if (!sl.buf) { fprintf(stderr, "FATAL: calloc 256MB\n"); return 4; }

    q4df2_header_t hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic         = Q4DF2_MAGIC;
    hdr.version       = Q4DF2_VERSION;
    hdr.block_size    = Q4DF2_BLOCK_SIZE;
    hdr.mask_token_id = Q4DF2_MASK_TOKEN;
    hdr.target_layers[0] = 20;
    hdr.target_layers[1] = 24;
    hdr.target_layers[2] = 28;
    hdr.target_layers[3] = 32;
    hdr.target_layers[4] = 36;
    hdr.sel_row_bytes = (uint32_t)q4_ggml_row_bytes(Q4_GGML_Q8_0, Q4DF2_SEL_RANK); // 272 bytes

    printf("Packing DFlash-2 global weights into Q4_64 slab...\n");
    pack_q4_64(&sl, &g, map, "fc.weight",               Q4DF2_N_ENC_IN, Q4DF2_N_EMBD,   &hdr.fc);
    pack_f32  (&sl, &g, map, "enc.output_norm.weight",  Q4DF2_N_EMBD,   1,              &hdr.enc_output_norm);
    pack_f32  (&sl, &g, map, "output_norm.weight",      Q4DF2_N_EMBD,   1,              &hdr.output_norm);
    pack_q4_64(&sl, &g, map, "selector_hidden.weight",  Q4DF2_N_EMBD,   Q4DF2_SEL_RANK, &hdr.selector_hidden);

    for (int il = 0; il < Q4DF2_N_LAYERS; ++il) {
        char nm[128];
        q4df2_layer_t * L = &hdr.layers[il];
        printf("  Packing DFlash-2 layer %d/%d...\n", il + 1, Q4DF2_N_LAYERS);
        snprintf(nm, sizeof(nm), "blk.%d.attn_norm.weight",       il); pack_f32  (&sl, &g, map, nm, Q4DF2_N_EMBD, 1,              &L->attn_norm);
        snprintf(nm, sizeof(nm), "blk.%d.attn_conv_base",         il); pack_f32  (&sl, &g, map, nm, Q4DF2_N_EMBD, 4,              &L->attn_conv_base);
        snprintf(nm, sizeof(nm), "blk.%d.attn_conv_proj.weight",  il); pack_q4_64(&sl, &g, map, nm, Q4DF2_N_EMBD, Q4DF2_CONV_PROJ,&L->attn_conv_proj);
        snprintf(nm, sizeof(nm), "blk.%d.attn_q.weight",          il); pack_q4_64(&sl, &g, map, nm, Q4DF2_N_EMBD, Q4DF2_N_EMBD,   &L->attn_q);
        snprintf(nm, sizeof(nm), "blk.%d.attn_k.weight",          il); pack_q4_64(&sl, &g, map, nm, Q4DF2_N_EMBD, 256,            &L->attn_k);
        snprintf(nm, sizeof(nm), "blk.%d.attn_v.weight",          il); pack_q4_64(&sl, &g, map, nm, Q4DF2_N_EMBD, 256,            &L->attn_v);
        snprintf(nm, sizeof(nm), "blk.%d.attn_q_norm.weight",     il); pack_f32  (&sl, &g, map, nm, Q4DF2_HEAD_D, 1,              &L->attn_q_norm);
        snprintf(nm, sizeof(nm), "blk.%d.attn_k_norm.weight",     il); pack_f32  (&sl, &g, map, nm, Q4DF2_HEAD_D, 1,              &L->attn_k_norm);
        snprintf(nm, sizeof(nm), "blk.%d.attn_output.weight",     il); pack_q4_64(&sl, &g, map, nm, Q4DF2_N_EMBD, Q4DF2_N_EMBD,   &L->attn_output);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_norm.weight",        il); pack_f32  (&sl, &g, map, nm, Q4DF2_N_EMBD, 1,              &L->ffn_norm);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_conv_base",          il); pack_f32  (&sl, &g, map, nm, Q4DF2_N_EMBD, 4,              &L->ffn_conv_base);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_conv_proj.weight",   il); pack_q4_64(&sl, &g, map, nm, Q4DF2_N_EMBD, Q4DF2_CONV_PROJ,&L->ffn_conv_proj);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_gate.weight",        il); pack_q4_64(&sl, &g, map, nm, Q4DF2_N_EMBD, Q4DF2_N_FF,     &L->ffn_gate);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_up.weight",          il); pack_q4_64(&sl, &g, map, nm, Q4DF2_N_EMBD, Q4DF2_N_FF,     &L->ffn_up);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_down.weight",        il); pack_q4_64(&sl, &g, map, nm, Q4DF2_N_FF,   Q4DF2_N_EMBD,   &L->ffn_down);
    }

    uint64_t slab_padded = (sl.used + 4095ULL) & ~4095ULL;
    size_t hdr_pad = (sizeof(q4df2_header_t) + 4095u) & ~4095u;

    const q4_gguf_tensor_t * t_prev = q4_gguf_find(&g, "selector_predecessor.weight");
    const q4_gguf_tensor_t * t_next = q4_gguf_find(&g, "selector_successor.weight");
    if (!t_prev || !t_next) { fprintf(stderr, "FATAL: missing selector tables\n"); return 5; }
    if (t_prev->type != Q4_GGML_Q8_0 || t_next->type != Q4_GGML_Q8_0) {
        fprintf(stderr, "FATAL: selector tables expected Q8_0 (got %d, %d)\n", t_prev->type, t_next->type);
        return 6;
    }
    uint64_t sel_bytes = (uint64_t)Q4_N_VOCAB * hdr.sel_row_bytes;

    hdr.slab_file_offset     = hdr_pad;
    hdr.slab_size            = slab_padded;
    hdr.sel_prev_file_offset = hdr.slab_file_offset + slab_padded;
    hdr.sel_next_file_offset = hdr.sel_prev_file_offset + ((sel_bytes + 4095ULL) & ~4095ULL);

    FILE * fout = fopen(p_out, "wb");
    if (!fout) { fprintf(stderr, "FATAL: create %s failed\n", p_out); return 7; }

    uint8_t * zhdr = (uint8_t *) calloc(1, hdr_pad);
    memcpy(zhdr, &hdr, sizeof(hdr));
    fwrite(zhdr, 1, hdr_pad, fout);
    free(zhdr);

    fwrite(sl.buf, 1, (size_t)slab_padded, fout);
    printf("Wrote DSP slab: %.2f MiB (used %.2f MiB)\n", (double)slab_padded / 1048576.0, (double)sl.used / 1048576.0);

    fwrite(map + t_prev->offset, 1, (size_t)sel_bytes, fout);
    uint64_t pad_prev = ((sel_bytes + 4095ULL) & ~4095ULL) - sel_bytes;
    if (pad_prev) { uint8_t z[4096] = {0}; fwrite(z, 1, (size_t)pad_prev, fout); }

    fwrite(map + t_next->offset, 1, (size_t)sel_bytes, fout);
    fclose(fout);

    printf("SUCCESS! Packed %s (DSP slab=%.2f MiB, on-disk selector=%.2f MiB, total=%.2f MiB)\n",
           p_out, (double)slab_padded / 1048576.0, (double)(2 * sel_bytes) / 1048576.0,
           (double)(hdr.sel_next_file_offset + sel_bytes) / 1048576.0);

    free(sl.buf);
    UnmapViewOfFile(map);
    CloseHandle(hm);
    CloseHandle(hf);
    q4_gguf_close(&g);
    return 0;
}
