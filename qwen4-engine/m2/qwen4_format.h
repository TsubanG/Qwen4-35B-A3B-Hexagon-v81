#ifndef QWEN4_FORMAT_H
#define QWEN4_FORMAT_H

#include <stdint.h>

#define Q4HEX_MAGIC        0x58454834u  // "4HEX"
#define Q4HEX_VERSION      1u
#define Q4HEX_SLAB_SIZE    (256ULL * 1024ULL * 1024ULL) // 256 MiB per 40-bit extended DMA slab
#define Q4HEX_MAX_SLABS    40u

// Model constants (Qwen4-35B-A3B)
#define Q4_N_LAYERS        40
#define Q4_N_EMBD          2048
#define Q4_HC_MULT         4
#define Q4_HC_DIM          8192
#define Q4_HC_LR           256
#define Q4_N_VOCAB         248320
#define Q4_N_VOCAB_HALF    124160
#define Q4_N_EXPERTS       256
#define Q4_N_EXP_USED      8
#define Q4_N_FF_EXP        512
#define Q4_N_FF_SHEXP      512
#define Q4_GDN_K_HEADS     16
#define Q4_GDN_V_HEADS     32
#define Q4_GDN_HEAD_D      128
#define Q4_GDN_CONV_CH     8192
#define Q4_GDN_VAL_D       4096
#define Q4_QSA_HEADS       16
#define Q4_QSA_KV_HEADS    2
#define Q4_QSA_HEAD_D      256
#define Q4_QSA_ROPE_D      64
#define Q4_IDX_HEADS       4
#define Q4_IDX_HEAD_D      128
#define Q4_IDX_KPOOL       4
#define Q4_IDX_TOP_K       2048
#define Q4_PLE_NGRAM       3
#define Q4_PLE_HEADS       16
#define Q4_PLE_HEAD_D      128
#define Q4_PLE_CONV_K      4
#define Q4_PLE_HIST        9

// Batched verify & DFlash-2 constants
#define Q4_MAX_BATCH       24
#define Q4_MAX_SPEC_BATCH  8
#define Q4_LM_TOP_K        256
#define Q4DF2_MAGIC        0x32464434u // "4DF2"
#define Q4DF2_VERSION      1u
#define Q4DF2_N_LAYERS     5
#define Q4DF2_N_TARGETS    5
#define Q4DF2_N_EMBD       2048
#define Q4DF2_N_ENC_IN     (Q4DF2_N_TARGETS * Q4DF2_N_EMBD) // 10240
#define Q4DF2_N_FF         6144
#define Q4DF2_HEADS        16
#define Q4DF2_KV_HEADS     2
#define Q4DF2_HEAD_D       128
#define Q4DF2_BLOCK_SIZE   8
#define Q4DF2_CONV_K       2
#define Q4DF2_CONV_G       16
#define Q4DF2_CONV_GROUPS  (Q4DF2_N_EMBD / Q4DF2_CONV_G)    // 128
#define Q4DF2_CONV_PROJ    (2 * Q4DF2_CONV_K * Q4DF2_CONV_GROUPS) // 512
#define Q4DF2_SEL_RANK     256
#define Q4DF2_SEL_TOPK     16
#define Q4DF2_MASK_TOKEN   248077
#define Q4DF2_SWA          2048

// DSP step_token() command codes
#define Q4_CMD_NOOP           0u
#define Q4_CMD_STEP_ONE       1u
#define Q4_CMD_STEP_BATCH     4u
#define Q4_CMD_COMMIT_ONLY    5u
#define Q4_CMD_DFLASH2_INIT   10u
#define Q4_CMD_DFLASH2_INJECT 11u
#define Q4_CMD_DFLASH2_DRAFT  12u

// Tensor encoding types inside .q4hex (v1 row-major & v2 HMX 32x32 tiled!)
enum q4hex_dtype {
    Q4HEX_F32       = 0,  // raw float32
    Q4HEX_Q4_64     = 1,  // v1 row-major Q4_64
    Q4HEX_Q1_128    = 2,  // v1 row-major Q1_0
    Q4HEX_IQ2_XXS   = 3,  // v1 row-major IQ2_XXS
    Q4HEX_Q2_K      = 4,  // v1 row-major Q2_K
    Q4HEX_Q4_64_T   = 11, // v2 HMX 32x32 tiled Q4_64:   [N/32][K/64]  x 1088B (64B fp16 sc + 1024B nibbles)
    Q4HEX_Q1_128_T  = 12, // v2 HMX 32x32 tiled Q1_128:  [N/32][K/128] x  576B (64B fp16 sc + 512B bits)
    Q4HEX_IQ2_XXS_T = 13, // v2 HMX 32x32 tiled IQ2_XXS: [N/32][K/256] x 2112B (64B fp16 d + 8x(128B grid + 128B ss))
    Q4HEX_Q2_K_T    = 14, // v2 HMX 32x32 tiled Q2_K:    [N/32][K/256] x 2688B (64B d + 64B dmin + 512B sc + 2048B qs)
    Q4HEX_F16_T     = 15, // v2 HMX 32x32 tiled FP16:    [N/32][K/32]  x 2048B (direct HMX FP16 tiles, ZERO dequant!)
};

// Bytes per 32-row column-tile for v2 HMX tiled dtypes
static inline uint32_t q4hex_tiled_ct_bytes(uint32_t dtype, uint32_t K) {
    switch (dtype) {
        case Q4HEX_Q4_64_T:   return (K >> 6) * 1088u;
        case Q4HEX_Q1_128_T:  return (K >> 7) * 576u;
        case Q4HEX_IQ2_XXS_T: return (K >> 8) * 2112u;
        case Q4HEX_Q2_K_T:    return (K >> 8) * 2688u;
        case Q4HEX_F16_T:     return (K >> 5) * 2048u;
        default: return 0;
    }
}

// Row byte stride helpers (must match packer & DSP kernels identically!)
static inline uint32_t q4hex_q4_64_row_bytes(uint32_t K) {
    uint32_t raw = (K >> 1) + (K >> 6) * 2u;
    return (raw + 63u) & ~63u;
}
static inline uint32_t q4hex_row_bytes(uint32_t dtype, uint32_t K) {
    switch (dtype) {
        case Q4HEX_F32:     return K * 4u;
        case Q4HEX_Q4_64:   return q4hex_q4_64_row_bytes(K);
        case Q4HEX_Q1_128:  return (K / 128u) * 18u;
        case Q4HEX_IQ2_XXS: return (K / 256u) * 66u;
        case Q4HEX_Q2_K:    return (K / 256u) * 84u;
        default: return 0;
    }
}

// Reference to a tensor located inside one of the 256 MiB 40-bit DSP slabs
typedef struct {
    uint32_t slab_idx;     // which 256 MiB slab [0..n_slabs-1]
    uint32_t slab_offset;  // byte offset inside that slab (64-byte aligned)
    uint32_t dtype;        // enum q4hex_dtype
    uint32_t n_in;         // inner dim K
    uint32_t n_out;        // outer dim N (or per-expert N for MoE)
    uint32_t row_bytes;    // bytes per row
    uint32_t exp_bytes;    // bytes per expert (0 for non-MoE, n_out * row_bytes for MoE)
    uint32_t reserved;
} q4hex_tref_t;

// All weight descriptors for one transformer layer
typedef struct {
    uint32_t is_recr; // 1 = Gated DeltaNet, 0 = QSA Sparse Attention
    uint32_t is_ple;  // 1 = Layer 1 Engram PLE
    uint32_t pad[2];

    // Hyper-connections
    q4hex_tref_t hc_attn_norm;        // F32 [8192]
    q4hex_tref_t hc_attn_down_inject; // Q4_64 [8192 -> 260]
    q4hex_tref_t hc_attn_up;          // Q4_64 [256 -> 8192]
    q4hex_tref_t hc_ffn_norm;         // F32 [8192]
    q4hex_tref_t hc_ffn_down_inject;  // Q4_64 [8192 -> 260]
    q4hex_tref_t hc_ffn_up;           // Q4_64 [256 -> 8192]

    // Token mixer (GDN if is_recr==1, else QSA)
    q4hex_tref_t attn_qkv_gate;       // GDN: Q4_64 [2048 -> 12288]
    q4hex_tref_t ssm_beta_alpha;      // GDN: Q4_64 [2048 -> 64]
    q4hex_tref_t ssm_conv1d;          // GDN: F32 [8192 * 4]
    q4hex_tref_t ssm_dt_bias;         // GDN: F32 [32]
    q4hex_tref_t ssm_a;               // GDN: F32 [32]
    q4hex_tref_t ssm_norm;            // GDN: F32 [128]
    q4hex_tref_t ssm_out;             // GDN: Q4_64 [4096 -> 2048] (Heretic-v3 baked!)

    q4hex_tref_t attn_q;              // QSA: Q4_64 [2048 -> 8192]
    q4hex_tref_t attn_k;              // QSA: Q4_64 [2048 -> 512]
    q4hex_tref_t attn_v;              // QSA: Q4_64 [2048 -> 512]
    q4hex_tref_t attn_q_norm;         // QSA: F32 [256]
    q4hex_tref_t attn_k_norm;         // QSA: F32 [256]
    q4hex_tref_t attn_output;         // QSA: Q4_64 [4096 -> 2048] (Heretic-v3 baked!)
    q4hex_tref_t idx_q_proj;          // QSA: Q4_64 [2048 -> 512]
    q4hex_tref_t idx_k_proj;          // QSA: Q4_64 [2048 -> 128]
    q4hex_tref_t idx_q_norm;          // QSA: F32 [128]
    q4hex_tref_t idx_k_norm;          // QSA: F32 [128]

    // Layer 1 PLE (only populated when is_ple==1)
    q4hex_tref_t ple_key;             // Q4_64 [2048 -> 8192]
    q4hex_tref_t ple_value;           // Q4_64 [2048 -> 2048]
    q4hex_tref_t ple_norm_key;        // F32 [8192]
    q4hex_tref_t ple_norm_query;      // F32 [8192]
    q4hex_tref_t ple_norm_conv;       // F32 [8192]
    q4hex_tref_t ple_conv1d;          // F32 [8192 * 4]

    // MoE + Shared Expert
    q4hex_tref_t ffn_gate_inp;        // F32 [2048 -> 256]
    q4hex_tref_t ffn_gate_exps;       // Q1_128 or IQ2_XXS [256 x 512 x 2048]
    q4hex_tref_t ffn_up_exps;         // Q1_128 or IQ2_XXS [256 x 512 x 2048]
    q4hex_tref_t ffn_down_exps;       // IQ2_XXS or Q2_K   [256 x 2048 x 512]
    q4hex_tref_t ffn_gate_inp_shexp;  // F32 [2048]
    q4hex_tref_t ffn_gate_shexp;      // Q4_64 [2048 -> 512]
    q4hex_tref_t ffn_up_shexp;        // Q4_64 [2048 -> 512]
    q4hex_tref_t ffn_down_shexp;      // Q4_64 [512 -> 2048] (Heretic-v3 baked!)
} q4hex_layer_t;

// Complete model descriptor passed ONCE to DSP at init (only ~45 KB!)
typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t n_slabs;
    uint32_t abliterated_heretic_v3; // 1 = Heretic-v3 baked in

    uint64_t slab_file_offsets[Q4HEX_MAX_SLABS]; // offset in .q4hex file
    uint64_t slab_sizes[Q4HEX_MAX_SLABS];        // actual used bytes in each slab (<= 256 MiB)
    uint64_t slab_dsp_vas[Q4HEX_MAX_SLABS];      // filled at runtime by DSP 40-bit extended mmap!

    // Non-DSP CPU-side file sections (ZERO DSP RAM!)
    uint64_t tok_embd_file_offset;  // IQ4_NL [248320 x 1152B]
    uint64_t tok_embd_bytes;
    uint64_t vocab_file_offset;     // packed vocab + merges blob
    uint64_t vocab_bytes;

    // PLE (Engram) metadata
    uint32_t eos_token_id;
    uint32_t pad_token_id;
    uint32_t ple_eos_token_id;
    uint32_t reserved0;
    uint64_t ple_multipliers[3];
    uint32_t ple_head_offsets[16];
    uint32_t ple_head_vocab_sizes[16];

    // Output head weights in DSP slabs
    q4hex_tref_t output_hc_norm;    // F32 [8192]
    q4hex_tref_t output_hc_down;    // Q4_64 [8192 -> 256]
    q4hex_tref_t output_hc_up;      // Q4_64 [256 -> 8192]
    q4hex_tref_t output_lo;         // Q4_64 [2048 -> 124160]
    q4hex_tref_t output_hi;         // Q4_64 [2048 -> 124160]

    q4hex_layer_t layers[Q4_N_LAYERS];
} q4hex_header_t;

// =========================================================================
// DFlash-2 Companion File Format (.q4df2) — 1 extra 256 MiB slab (#35)
// =========================================================================
typedef struct {
    q4hex_tref_t attn_norm;       // F32 [2048]
    q4hex_tref_t attn_conv_base;  // F32 [2048 * 2 * 2]
    q4hex_tref_t attn_conv_proj;  // Q4_64 [2048 -> 512]
    q4hex_tref_t attn_q;          // Q4_64 [2048 -> 2048]
    q4hex_tref_t attn_k;          // Q4_64 [2048 -> 256]
    q4hex_tref_t attn_v;          // Q4_64 [2048 -> 256]
    q4hex_tref_t attn_q_norm;     // F32 [128]
    q4hex_tref_t attn_k_norm;     // F32 [128]
    q4hex_tref_t attn_output;     // Q4_64 [2048 -> 2048]
    q4hex_tref_t ffn_norm;        // F32 [2048]
    q4hex_tref_t ffn_conv_base;   // F32 [2048 * 2 * 2]
    q4hex_tref_t ffn_conv_proj;   // Q4_64 [2048 -> 512]
    q4hex_tref_t ffn_gate;        // Q4_64 [2048 -> 6144]
    q4hex_tref_t ffn_up;          // Q4_64 [2048 -> 6144]
    q4hex_tref_t ffn_down;        // Q4_64 [6144 -> 2048]
} q4df2_layer_t;

typedef struct {
    uint32_t magic;
    uint32_t version;
    uint32_t slab_idx;        // filled at runtime by host (hdr.n_slabs = 35)
    uint32_t block_size;      // 8
    uint32_t mask_token_id;   // 248077
    uint32_t target_layers[Q4DF2_N_TARGETS]; // {20, 24, 28, 32, 36}
    uint32_t sel_row_bytes;   // 272 bytes (Q8_0 for rank=256)
    uint32_t reserved0;

    uint64_t slab_file_offset;
    uint64_t slab_size;
    uint64_t sel_prev_file_offset; // raw Q8_0 [248320 x 272B] on disk (CPU pread only!)
    uint64_t sel_next_file_offset; // raw Q8_0 [248320 x 272B] on disk (CPU pread only!)

    q4hex_tref_t fc;              // Q4_64 [10240 -> 2048]
    q4hex_tref_t enc_output_norm; // F32 [2048]
    q4hex_tref_t output_norm;     // F32 [2048]
    q4hex_tref_t selector_hidden; // Q4_64 [2048 -> 256]

    q4df2_layer_t layers[Q4DF2_N_LAYERS];
} q4df2_header_t;

// Fixed-size per-token / per-batch RPC control/activation packet shared between ARM64 Host & Hexagon v81 DSP
// (mapped in standard 32-bit RPCMEM so both CPU and DSP access it with zero-copy!)
typedef struct {
    // Inputs from Host -> DSP (single-token legacy fields kept at top)
    uint32_t cmd;          // Q4_CMD_*
    int32_t  pos;          // sequence position (start pos for batch / inject / draft)
    uint32_t compute_logits; // 1 = run output_hc + lm_head + argmax/top-k; 0 = prefill (skip lm_head!)
    uint32_t n_threads;    // HVX threads to use (default 8)
    float    tok_embd[Q4_N_EMBD]; // CPU pread'd embedding for current token (cmd=1)
    float    ple_embd[Q4_N_EMBD]; // CPU async pread'd 16x128 Engram embedding for current token (cmd=1)
    volatile uint32_t ple_ready;  // 1 when CPU finishes async UFS pread of ple_embd

    // Sampling / output from DSP -> Host (cmd=1)
    float    temperature;
    float    top_p;
    int32_t  top_k;
    int32_t  argmax_token;
    float    argmax_logit;
    int32_t  top_ids[Q4_LM_TOP_K];
    float    top_logits[Q4_LM_TOP_K];

    // PMU & timing telemetry from DSP (microseconds per component!)
    uint64_t total_us;
    uint64_t pcycles;
    uint64_t us_hc;
    uint64_t us_gdn;
    uint64_t us_qsa;
    uint64_t us_moe;
    uint64_t us_lm_head;
    uint64_t us_ple_wait;

    // ---- M3 Batched Target (B = 1..24 prefill, 1..8 verify) & DFlash-2 Fields ----
    uint32_t batch_n;              // number of tokens [1..24] for STEP_BATCH / DFLASH2_INJECT, [2..8] for DFLASH2_DRAFT
    uint32_t commit_now;           // 1 = commit GDN/conv directly (prefill); 0 = speculative verify (commits b=0 immediately!)
    uint32_t prev_commit_k;        // [0..7] additional accepted tokens from previous verify (b=1..k-1) to commit lazily
    uint32_t capture_target_feats; // 1 = capture target_feats[0..batch_n-1] at target_layers
    uint32_t logits_mask;          // bit b = 1 -> compute output_hc + lm_head for token b
    uint32_t moe_unique_sum;       // telemetry: total unique experts evaluated across 40 layers
    uint64_t us_df2_inject;
    uint64_t us_df2_draft;

    float    batch_tok_embd[Q4_MAX_BATCH][Q4_N_EMBD]; // [24][2048] embeddings for STEP_BATCH or DFLASH2_DRAFT
    float    batch_ple_embd[Q4_MAX_BATCH][Q4_N_EMBD]; // [24][2048] PLE embeddings for STEP_BATCH

    // Outputs for STEP_BATCH (per token b = 0..batch_n-1)
    int32_t  batch_argmax_token[Q4_MAX_BATCH];
    float    batch_argmax_logit[Q4_MAX_BATCH];
    int32_t  batch_top_ids[Q4_MAX_BATCH][Q4_LM_TOP_K];
    float    batch_top_logits[Q4_MAX_BATCH][Q4_LM_TOP_K];

    // Outputs for DFLASH2_DRAFT (for positions 1..7 -> indices 0..6)
    int32_t  df2_cand_ids[Q4DF2_BLOCK_SIZE - 1][Q4DF2_SEL_TOPK];
    float    df2_cand_unary[Q4DF2_BLOCK_SIZE - 1][Q4DF2_SEL_TOPK];
    float    df2_gate[Q4DF2_BLOCK_SIZE - 1][Q4DF2_SEL_RANK];

    // Used once on Q4_CMD_DFLASH2_INIT to transfer DFlash-2 metadata to DSP
    q4df2_header_t df2_hdr;
} q4hex_step_io_t;

#endif
