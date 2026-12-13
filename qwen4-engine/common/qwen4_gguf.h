#ifndef QWEN4_GGUF_H
#define QWEN4_GGUF_H

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

#ifdef _WIN32
#include <io.h>
#define Q4_FSEEK64 _fseeki64
#define Q4_FTELL64 _ftelli64
#else
#include <unistd.h>
#define Q4_FSEEK64 fseeko
#define Q4_FTELL64 ftello
#endif

typedef struct {
    char     name[128];
    uint32_t n_dims;
    uint64_t dims[4];
    int32_t  type;
    uint64_t offset;     // byte offset from start of file (already includes data_start)
} q4_gguf_tensor_t;

typedef struct {
    FILE *             fp;
    uint64_t           data_start;
    uint32_t           n_tensors;
    q4_gguf_tensor_t * tensors;

    // Qwen4 metadata
    uint32_t n_vocab;
    uint32_t eos_token_id;
    uint32_t pad_token_id;
    uint32_t ple_eos_token_id;
    uint64_t ple_multipliers[3];
    uint32_t ple_head_offsets[16];
    uint32_t ple_head_vocab_sizes[16];

    // Optional vocab (only loaded if load_vocab != 0)
    char **  vocab_tokens;
    uint32_t n_merges;
    char **  merges;
} q4_gguf_file_t;

static inline uint32_t gguf_ru32(FILE * f) { uint32_t v = 0; fread(&v, 4, 1, f); return v; }
static inline uint64_t gguf_ru64(FILE * f) { uint64_t v = 0; fread(&v, 8, 1, f); return v; }

static inline char * gguf_rstr_alloc(FILE * f) {
    uint64_t n = gguf_ru64(f);
    char * s = (char *) malloc((size_t)n + 1);
    if (n > 0) fread(s, 1, (size_t)n, f);
    s[n] = '\0';
    return s;
}

static inline void gguf_skip_val(FILE * f, uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: Q4_FSEEK64(f, 1, SEEK_CUR); break;
        case 2: case 3:         Q4_FSEEK64(f, 2, SEEK_CUR); break;
        case 4: case 5: case 6: Q4_FSEEK64(f, 4, SEEK_CUR); break;
        case 10: case 11: case 12: Q4_FSEEK64(f, 8, SEEK_CUR); break;
        case 8: { uint64_t n = gguf_ru64(f); Q4_FSEEK64(f, (int64_t)n, SEEK_CUR); break; }
        case 9: {
            uint32_t et = gguf_ru32(f);
            uint64_t ln = gguf_ru64(f);
            if (et == 0 || et == 1 || et == 7) { Q4_FSEEK64(f, (int64_t)ln, SEEK_CUR); }
            else if (et == 2 || et == 3)       { Q4_FSEEK64(f, (int64_t)(ln * 2), SEEK_CUR); }
            else if (et == 4 || et == 5 || et == 6) { Q4_FSEEK64(f, (int64_t)(ln * 4), SEEK_CUR); }
            else if (et == 10 || et == 11 || et == 12) { Q4_FSEEK64(f, (int64_t)(ln * 8), SEEK_CUR); }
            else { for (uint64_t i = 0; i < ln; ++i) gguf_skip_val(f, et); }
            break;
        }
        default: break;
    }
}

static inline int q4_gguf_open(q4_gguf_file_t * g, const char * path, int load_vocab) {
    memset(g, 0, sizeof(*g));
    g->fp = fopen(path, "rb");
    if (!g->fp) return -1;
    char magic[4];
    if (fread(magic, 1, 4, g->fp) != 4 || memcmp(magic, "GGUF", 4) != 0) {
        fclose(g->fp); g->fp = NULL; return -2;
    }
    uint32_t ver = gguf_ru32(g->fp);
    (void) ver;
    uint64_t nt  = gguf_ru64(g->fp);
    uint64_t nkv = gguf_ru64(g->fp);

    for (uint64_t i = 0; i < nkv; ++i) {
        char * key = gguf_rstr_alloc(g->fp);
        uint32_t t = gguf_ru32(g->fp);
        if (strcmp(key, "tokenizer.ggml.eos_token_id") == 0 && t == 4) {
            g->eos_token_id = gguf_ru32(g->fp);
        } else if (strcmp(key, "tokenizer.ggml.padding_token_id") == 0 && t == 4) {
            g->pad_token_id = gguf_ru32(g->fp);
        } else if (strcmp(key, "qwen4exp.ple.eos_token_id") == 0 && t == 4) {
            g->ple_eos_token_id = gguf_ru32(g->fp);
        } else if (strcmp(key, "qwen4exp.ple.layer_multipliers") == 0 && t == 9) {
            uint32_t et = gguf_ru32(g->fp);
            uint64_t ln = gguf_ru64(g->fp);
            for (uint64_t j = 0; j < ln; ++j) {
                uint64_t v = (et == 10 || et == 11) ? gguf_ru64(g->fp) : (uint64_t)gguf_ru32(g->fp);
                if (j < 3) g->ple_multipliers[j] = v;
            }
        } else if (strcmp(key, "qwen4exp.ple.head_offsets") == 0 && t == 9) {
            uint32_t et = gguf_ru32(g->fp);
            uint64_t ln = gguf_ru64(g->fp);
            for (uint64_t j = 0; j < ln; ++j) {
                uint64_t v = (et == 10 || et == 11) ? gguf_ru64(g->fp) : (uint64_t)gguf_ru32(g->fp);
                if (j < 16) g->ple_head_offsets[j] = (uint32_t)v;
            }
        } else if (strcmp(key, "qwen4exp.ple.head_vocab_sizes") == 0 && t == 9) {
            uint32_t et = gguf_ru32(g->fp);
            uint64_t ln = gguf_ru64(g->fp);
            for (uint64_t j = 0; j < ln; ++j) {
                uint64_t v = (et == 10 || et == 11) ? gguf_ru64(g->fp) : (uint64_t)gguf_ru32(g->fp);
                if (j < 16) g->ple_head_vocab_sizes[j] = (uint32_t)v;
            }
        } else if (load_vocab && strcmp(key, "tokenizer.ggml.tokens") == 0 && t == 9) {
            uint32_t et = gguf_ru32(g->fp); (void) et;
            uint64_t ln = gguf_ru64(g->fp);
            g->n_vocab = (uint32_t)ln;
            g->vocab_tokens = (char **) malloc((size_t)ln * sizeof(char *));
            for (uint64_t j = 0; j < ln; ++j) g->vocab_tokens[j] = gguf_rstr_alloc(g->fp);
        } else if (load_vocab && strcmp(key, "tokenizer.ggml.merges") == 0 && t == 9) {
            uint32_t et = gguf_ru32(g->fp); (void) et;
            uint64_t ln = gguf_ru64(g->fp);
            g->n_merges = (uint32_t)ln;
            g->merges = (char **) malloc((size_t)ln * sizeof(char *));
            for (uint64_t j = 0; j < ln; ++j) g->merges[j] = gguf_rstr_alloc(g->fp);
        } else {
            gguf_skip_val(g->fp, t);
        }
        free(key);
    }

    g->n_tensors = (uint32_t)nt;
    g->tensors = (q4_gguf_tensor_t *) calloc((size_t)nt, sizeof(q4_gguf_tensor_t));
    for (uint64_t i = 0; i < nt; ++i) {
        char * tn = gguf_rstr_alloc(g->fp);
        snprintf(g->tensors[i].name, sizeof(g->tensors[i].name), "%s", tn);
        free(tn);
        g->tensors[i].n_dims = gguf_ru32(g->fp);
        for (uint32_t d = 0; d < g->tensors[i].n_dims; ++d) {
            g->tensors[i].dims[d] = gguf_ru64(g->fp);
        }
        g->tensors[i].type   = (int32_t)gguf_ru32(g->fp);
        g->tensors[i].offset = gguf_ru64(g->fp);
    }
    int64_t cur = Q4_FTELL64(g->fp);
    g->data_start = (uint64_t)((cur + 31) & ~31LL);
    for (uint32_t i = 0; i < g->n_tensors; ++i) {
        g->tensors[i].offset += g->data_start;
    }
    return 0;
}

static inline const q4_gguf_tensor_t * q4_gguf_find(const q4_gguf_file_t * g, const char * name) {
    for (uint32_t i = 0; i < g->n_tensors; ++i) {
        if (strcmp(g->tensors[i].name, name) == 0) return &g->tensors[i];
    }
    return NULL;
}

static inline void q4_gguf_close(q4_gguf_file_t * g) {
    if (g->fp) fclose(g->fp);
    free(g->tensors);
    if (g->vocab_tokens) {
        for (uint32_t i = 0; i < g->n_vocab; ++i) free(g->vocab_tokens[i]);
        free(g->vocab_tokens);
    }
    if (g->merges) {
        for (uint32_t i = 0; i < g->n_merges; ++i) free(g->merges[i]);
        free(g->merges);
    }
    memset(g, 0, sizeof(*g));
}

#endif
