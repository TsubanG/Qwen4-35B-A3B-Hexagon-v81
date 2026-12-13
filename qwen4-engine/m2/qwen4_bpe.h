#ifndef QWEN4_BPE_H
#define QWEN4_BPE_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

// Zero-dependency Qwen4 GPT-2 byte-level BPE tokenizer + detokenizer
// Loaded directly from .q4hex vocab blob!

typedef struct {
    uint32_t n_vocab;
    char **  tokens;
    uint16_t * tok_lens;
    uint32_t n_merges;

    // Hash table: token string -> token id
    uint32_t tok_ht_mask;
    int32_t * tok_ht_ids;

    // Hash table: "a b" merge string -> merge rank (0 = highest priority)
    uint32_t mrg_ht_mask;
    int32_t * mrg_ht_rank;
    char **  mrg_keys;
    uint16_t * mrg_lens;

    // GPT-2 byte <-> unicode UTF-8 mapping
    char     byte_to_utf8[256][4];
    uint8_t  byte_to_utf8_len[256];
    int16_t  cp_to_byte[512]; // unicode codepoint [0..511] -> byte [0..255] or -1
} q4_bpe_t;

static inline uint32_t bpe_fnv1a(const char * s, size_t len) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint8_t) s[i];
        h *= 16777619u;
    }
    return h;
}

static inline void bpe_init_byte_tables(q4_bpe_t * b) {
    for (int i = 0; i < 512; ++i) b->cp_to_byte[i] = -1;
    int next_cp = 256;
    for (int c = 0; c < 256; ++c) {
        int cp;
        if ((c >= 33 && c <= 126) || (c >= 161 && c <= 172) || (c >= 174 && c <= 255)) {
            cp = c;
        } else {
            cp = next_cp++;
        }
        b->cp_to_byte[cp] = (int16_t) c;
        if (cp < 0x80) {
            b->byte_to_utf8[c][0] = (char) cp;
            b->byte_to_utf8[c][1] = '\0';
            b->byte_to_utf8_len[c] = 1;
        } else {
            b->byte_to_utf8[c][0] = (char)(0xC0 | (cp >> 6));
            b->byte_to_utf8[c][1] = (char)(0x80 | (cp & 0x3F));
            b->byte_to_utf8[c][2] = '\0';
            b->byte_to_utf8_len[c] = 2;
        }
    }
}

static inline int32_t bpe_find_tok(const q4_bpe_t * b, const char * s, size_t len) {
    uint32_t h = bpe_fnv1a(s, len) & b->tok_ht_mask;
    while (b->tok_ht_ids[h] >= 0) {
        int32_t id = b->tok_ht_ids[h];
        if (b->tok_lens[id] == len && memcmp(b->tokens[id], s, len) == 0) return id;
        h = (h + 1u) & b->tok_ht_mask;
    }
    return -1;
}

static inline int32_t bpe_find_merge(const q4_bpe_t * b, const char * a, size_t la, const char * c, size_t lc) {
    char buf[512];
    if (la + 1 + lc >= sizeof(buf)) return -1;
    memcpy(buf, a, la);
    buf[la] = ' ';
    memcpy(buf + la + 1, c, lc);
    size_t tot = la + 1 + lc;
    uint32_t h = bpe_fnv1a(buf, tot) & b->mrg_ht_mask;
    while (b->mrg_ht_rank[h] >= 0) {
        int32_t rk = b->mrg_ht_rank[h];
        if (b->mrg_lens[rk] == tot && memcmp(b->mrg_keys[rk], buf, tot) == 0) return rk;
        h = (h + 1u) & b->mrg_ht_mask;
    }
    return -1;
}

static inline int q4_bpe_load(q4_bpe_t * b, const uint8_t * blob, size_t blob_sz) {
    (void) blob_sz;
    memset(b, 0, sizeof(*b));
    bpe_init_byte_tables(b);
    const uint8_t * p = blob;

    memcpy(&b->n_vocab, p, 4); p += 4;
    b->tokens   = (char **) malloc(b->n_vocab * sizeof(char *));
    b->tok_lens = (uint16_t *) malloc(b->n_vocab * sizeof(uint16_t));

    uint32_t cap = 1;
    while (cap < b->n_vocab * 2u) cap <<= 1;
    b->tok_ht_mask = cap - 1u;
    b->tok_ht_ids  = (int32_t *) malloc(cap * sizeof(int32_t));
    for (uint32_t i = 0; i < cap; ++i) b->tok_ht_ids[i] = -1;

    for (uint32_t i = 0; i < b->n_vocab; ++i) {
        uint16_t ln; memcpy(&ln, p, 2); p += 2;
        b->tok_lens[i] = ln;
        b->tokens[i]   = (char *) malloc(ln + 1);
        if (ln) memcpy(b->tokens[i], p, ln);
        b->tokens[i][ln] = '\0';
        p += ln;
        uint32_t h = bpe_fnv1a(b->tokens[i], ln) & b->tok_ht_mask;
        while (b->tok_ht_ids[h] >= 0) h = (h + 1u) & b->tok_ht_mask;
        b->tok_ht_ids[h] = (int32_t) i;
    }

    memcpy(&b->n_merges, p, 4); p += 4;
    b->mrg_keys = (char **) malloc(b->n_merges * sizeof(char *));
    b->mrg_lens = (uint16_t *) malloc(b->n_merges * sizeof(uint16_t));
    uint32_t mcap = 1;
    while (mcap < b->n_merges * 2u) mcap <<= 1;
    b->mrg_ht_mask = mcap - 1u;
    b->mrg_ht_rank = (int32_t *) malloc(mcap * sizeof(int32_t));
    for (uint32_t i = 0; i < mcap; ++i) b->mrg_ht_rank[i] = -1;

    for (uint32_t i = 0; i < b->n_merges; ++i) {
        uint16_t ln; memcpy(&ln, p, 2); p += 2;
        b->mrg_lens[i] = ln;
        b->mrg_keys[i] = (char *) malloc(ln + 1);
        if (ln) memcpy(b->mrg_keys[i], p, ln);
        b->mrg_keys[i][ln] = '\0';
        p += ln;
        uint32_t h = bpe_fnv1a(b->mrg_keys[i], ln) & b->mrg_ht_mask;
        while (b->mrg_ht_rank[h] >= 0) h = (h + 1u) & b->mrg_ht_mask;
        b->mrg_ht_rank[h] = (int32_t) i;
    }
    return 0;
}

static inline void q4_bpe_free(q4_bpe_t * b) {
    if (!b) return;
    if (b->tokens) {
        for (uint32_t i = 0; i < b->n_vocab; ++i) free(b->tokens[i]);
        free(b->tokens);
    }
    free(b->tok_lens);
    free(b->tok_ht_ids);
    if (b->mrg_keys) {
        for (uint32_t i = 0; i < b->n_merges; ++i) free(b->mrg_keys[i]);
        free(b->mrg_keys);
    }
    free(b->mrg_lens);
    free(b->mrg_ht_rank);
    memset(b, 0, sizeof(*b));
}

// Decode a single token ID into raw UTF-8 bytes
static inline size_t q4_bpe_decode_tok(const q4_bpe_t * b, int32_t id, char * out, size_t out_cap) {
    if (id < 0 || (uint32_t)id >= b->n_vocab) return 0;
    const char * s = b->tokens[id];
    size_t slen = b->tok_lens[id];
    // Special tokens (<|...|>, <think>, </think>) return literal or empty
    if (slen >= 3 && s[0] == '<' && s[1] == '|') {
        return 0; // suppress control tokens in display stream
    }
    size_t n = 0;
    for (size_t i = 0; i < slen && n + 1 < out_cap; ) {
        uint8_t c0 = (uint8_t) s[i];
        int cp = 0;
        if (c0 < 0x80) { cp = c0; i += 1; }
        else if ((c0 & 0xE0) == 0xC0 && i + 1 < slen) {
            cp = ((c0 & 0x1F) << 6) | ((uint8_t)s[i + 1] & 0x3F);
            i += 2;
        } else {
            out[n++] = (char) c0;
            i += 1;
            continue;
        }
        if (cp >= 0 && cp < 512 && b->cp_to_byte[cp] >= 0) {
            out[n++] = (char) b->cp_to_byte[cp];
        } else {
            out[n++] = (char) c0;
        }
    }
    out[n] = '\0';
    return n;
}

// Encode plain UTF-8 chunk using greedy BPE merges
static inline int bpe_encode_chunk(const q4_bpe_t * b, const uint8_t * data, size_t len, int32_t * out, int max_out) {
    if (len == 0) return 0;
    typedef struct { char * s; uint16_t l; int prev, next; int alive; } sym_t;
    sym_t * syms = (sym_t *) malloc(len * sizeof(sym_t));
    for (size_t i = 0; i < len; ++i) {
        uint8_t c = data[i];
        uint8_t ul = b->byte_to_utf8_len[c];
        syms[i].s = (char *) malloc(ul + 1);
        memcpy(syms[i].s, b->byte_to_utf8[c], ul + 1);
        syms[i].l = ul;
        syms[i].prev = (int)i - 1;
        syms[i].next = (i + 1 < len) ? (int)i + 1 : -1;
        syms[i].alive = 1;
    }

    for (;;) {
        int best_i = -1;
        int32_t best_rank = 0x7FFFFFFF;
        for (int i = 0; i >= 0; i = syms[i].next) {
            int j = syms[i].next;
            if (j < 0) break;
            int32_t rk = bpe_find_merge(b, syms[i].s, syms[i].l, syms[j].s, syms[j].l);
            if (rk >= 0 && rk < best_rank) { best_rank = rk; best_i = i; }
        }
        if (best_i < 0) break;
        int j = syms[best_i].next;
        uint16_t nl = (uint16_t)(syms[best_i].l + syms[j].l);
        char * ns = (char *) malloc(nl + 1);
        memcpy(ns, syms[best_i].s, syms[best_i].l);
        memcpy(ns + syms[best_i].l, syms[j].s, syms[j].l);
        ns[nl] = '\0';
        free(syms[best_i].s);
        syms[best_i].s = ns;
        syms[best_i].l = nl;
        syms[best_i].next = syms[j].next;
        if (syms[j].next >= 0) syms[syms[j].next].prev = best_i;
        syms[j].alive = 0;
    }

    int count = 0;
    for (int i = 0; i >= 0; i = syms[i].next) {
        if (!syms[i].alive) continue;
        int32_t id = bpe_find_tok(b, syms[i].s, syms[i].l);
        if (id >= 0 && count < max_out) out[count++] = id;
    }
    for (size_t i = 0; i < len; ++i) free(syms[i].s);
    free(syms);
    return count;
}

// Encode string recognizing special tokens (<|im_start|>, <|im_end|>, <think>, </think>) + word/whitespace splitting
static inline int q4_bpe_encode(const q4_bpe_t * b, const char * text, int32_t * out, int max_out) {
    static const char * specials[] = {
        "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", NULL
    };
    int total = 0;
    size_t len = strlen(text);
    size_t pos = 0;

    while (pos < len && total < max_out) {
        // Check special token at pos
        int matched_sp = 0;
        for (int s = 0; specials[s]; ++s) {
            size_t sl = strlen(specials[s]);
            if (pos + sl <= len && memcmp(text + pos, specials[s], sl) == 0) {
                int32_t id = bpe_find_tok(b, specials[s], sl);
                if (id >= 0) {
                    out[total++] = id;
                    pos += sl;
                    matched_sp = 1;
                    break;
                }
            }
        }
        if (matched_sp) continue;

        // Split into GPT-2/Qwen4 pre-token chunks (up to next special token or word boundary)
        size_t start = pos;
        // Include optional leading space with the following word
        if (text[pos] == ' ' && pos + 1 < len && text[pos + 1] != ' ' && text[pos + 1] != '\n' && text[pos + 1] != '<') {
            pos++;
        }
        if (text[pos] == '\n') {
            pos++;
        } else if ((uint8_t)text[pos] >= 0x80) {
            // UTF-8 multibyte (CJK): take 1-2 characters per chunk so merges work naturally
            int nchars = 0;
            while (pos < len && (uint8_t)text[pos] >= 0x80 && nchars < 8) {
                uint8_t c = (uint8_t)text[pos];
                size_t clen = ((c & 0xE0) == 0xC0) ? 2 : ((c & 0xF0) == 0xE0) ? 3 : 4;
                if (pos + clen > len) break;
                pos += clen;
                nchars++;
            }
        } else if ((text[pos] >= 'a' && text[pos] <= 'z') || (text[pos] >= 'A' && text[pos] <= 'Z')) {
            while (pos < len && ((text[pos] >= 'a' && text[pos] <= 'z') || (text[pos] >= 'A' && text[pos] <= 'Z') || text[pos] == '\'')) {
                pos++;
            }
        } else if (text[pos] >= '0' && text[pos] <= '9') {
            // Qwen4 splits digits individually (1 digit per token!)
            pos++;
        } else {
            pos++;
        }
        total += bpe_encode_chunk(b, (const uint8_t *)(text + start), pos - start, out + total, max_out - total);
    }
    return total;
}

#endif
