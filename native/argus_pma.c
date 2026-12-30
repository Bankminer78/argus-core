// argus_pma.c -- Streaming C99 32-byte raw PMA packet aggregator for Hopper (sm_90) & Blackwell (sm_100/120).
// Streams arbitrarily large *_pma.bin files (e.g. 50M+ samples / 500+ MB) in 4 MB chunks with O(unique_rows)
// memory and <0.2s latency, producing bit-identical (group, unit, warp, smsp, pc, stall_key, not_issued, samples)
// aggregates to the full per-sample Python decoder without materializing raw per-sample arrays.
#define _FILE_OFFSET_BITS 64
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_UNITS 2048
#define CHUNK_PKTS 131072 /* 131072 * 32 B = 4 MiB */

typedef struct {
    uint64_t pc;
    uint64_t count;
    uint32_t meta; /* bit-packed: unit[10:0] | warp[16:11] | stall[22:17] | ni[23] | (smsp+1)[26:24] */
    int32_t  group;
    uint32_t used;
    uint32_t pad;
} agg_entry_t;

typedef struct {
    agg_entry_t* tab;
    size_t cap;  /* power of 2 */
    size_t len;
} agg_map_t;

static inline uint64_t hash_key(uint64_t pc, uint32_t meta, int32_t group) {
    uint64_t h = pc ^ (((uint64_t)meta | ((uint64_t)(uint32_t)group << 32)) * 0x9e3779b97f4a7c15ULL);
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    return h ^ (h >> 31);
}

static int map_init(agg_map_t* m, size_t init_cap) {
    m->tab = (agg_entry_t*)calloc(init_cap, sizeof(agg_entry_t));
    if (!m->tab) return -1;
    m->cap = init_cap;
    m->len = 0;
    return 0;
}

static int map_grow(agg_map_t* m) {
    size_t ncap = m->cap * 2;
    agg_entry_t* ntab = (agg_entry_t*)calloc(ncap, sizeof(agg_entry_t));
    if (!ntab) return -1;
    size_t mask = ncap - 1;
    for (size_t i = 0; i < m->cap; ++i) {
        if (!m->tab[i].used) continue;
        size_t pos = (size_t)hash_key(m->tab[i].pc, m->tab[i].meta, m->tab[i].group) & mask;
        while (ntab[pos].used) pos = (pos + 1) & mask;
        ntab[pos] = m->tab[i];
    }
    free(m->tab);
    m->tab = ntab;
    m->cap = ncap;
    return 0;
}

static inline int map_inc(agg_map_t* m, uint64_t pc, uint32_t meta, int32_t group) {
    if (m->len * 2 >= m->cap) {
        if (map_grow(m) != 0) return -1;
    }
    size_t mask = m->cap - 1;
    size_t pos = (size_t)hash_key(pc, meta, group) & mask;
    while (m->tab[pos].used) {
        if (m->tab[pos].pc == pc && m->tab[pos].meta == meta && m->tab[pos].group == group) {
            m->tab[pos].count++;
            return 0;
        }
        pos = (pos + 1) & mask;
    }
    m->tab[pos].pc = pc;
    m->tab[pos].meta = meta;
    m->tab[pos].group = group;
    m->tab[pos].count = 1;
    m->tab[pos].used = 1;
    m->len++;
    return 0;
}

static inline uint32_t pack_meta(uint16_t unit, uint8_t warp, uint8_t stall, uint8_t ni, int8_t smsp) {
    return ((uint32_t)(unit & 0x7FFu))
         | ((uint32_t)(warp & 0x3Fu) << 11)
         | ((uint32_t)(stall & 0x3Fu) << 17)
         | ((uint32_t)(ni & 1u) << 23)
         | ((uint32_t)((smsp + 1) & 0x7u) << 24);
}

static inline int emit_record(agg_map_t* m, uint16_t unit, const uint8_t rec[9], int is_sm120, int32_t group) {
    uint64_t lo;
    memcpy(&lo, rec, 8);
    uint8_t b8 = rec[8];
    uint64_t pc;
    uint8_t stall, warp, ni;
    int8_t smsp;
    if (is_sm120) {
        stall = (uint8_t)(lo & 0x3Fu);
        smsp = (int8_t)((lo >> 6) & 0x3u);
        pc = ((lo >> 8) & ((1ULL << 53) - 1ULL)) * 16ULL;
        ni = (uint8_t)((b8 >> 3) & 1u);
        warp = (uint8_t)((uint8_t)smsp * 12u + ((b8 >> 4) & 0xFu));
    } else {
        pc = (lo & ((1ULL << 53) - 1ULL)) * 16ULL;
        stall = (uint8_t)((lo >> 53) & 0x1Fu);
        warp = (uint8_t)((lo >> 58) & 0x3Fu);
        smsp = -1;
        ni = (uint8_t)((b8 >> 6) & 1u);
    }
    return map_inc(m, pc, pack_meta(unit, warp, stall, ni, smsp), group);
}

// Probe first chunk to auto-detect sm_120 vs sm_90/sm_100 identically to decode_pma().
static int detect_sm120(FILE* f, uint8_t* buf) {
    uint8_t carry[MAX_UNITS][9];
    uint8_t clen[MAX_UNITS];
    memset(clen, 0, sizeof clen);
    size_t nread = fread(buf, 1, 4096 * 32, f);
    size_t npkts = nread / 32;
    uint64_t total = 0, hits = 0;
    for (size_t i = 0; i < npkts; ++i) {
        const uint8_t* p = buf + i * 32;
        uint32_t hdr;
        memcpy(&hdr, p + 4, 4);
        uint32_t nb = hdr & 0x1Fu;
        if (nb == 0 || nb > 28) continue;
        uint16_t u = (uint16_t)(((hdr >> 8) & 0xFFu) | (((hdr >> 25) & 0x7u) << 8));
        uint8_t al = (uint8_t)((hdr >> 28) & 1u);
        if (al && clen[u] != 0) clen[u] = 0;
        uint8_t pay[28];
        memcpy(pay, p, 4);
        memcpy(pay + 4, p + 8, 24);
        uint32_t off = 0;
        if (clen[u] > 0) {
            uint32_t need = 9 - clen[u];
            if (nb < need) {
                memcpy(carry[u] + clen[u], pay, nb);
                clen[u] = (uint8_t)(clen[u] + nb);
                continue;
            }
            memcpy(carry[u] + clen[u], pay, need);
            clen[u] = 0;
            total++;
            if ((carry[u][8] & 0x3Fu) == 0x3Fu) hits++;
            off = need;
        }
        while (off + 9 <= nb) {
            total++;
            if ((pay[off + 8] & 0x3Fu) == 0x3Fu) hits++;
            off += 9;
        }
        if (off < nb) {
            uint32_t rem = nb - off;
            memcpy(carry[u], pay + off, rem);
            clen[u] = (uint8_t)rem;
        }
    }
    rewind(f);
    if (total == 0) return 0;
    return ((double)hits / (double)total) <= 0.8 ? 1 : 0;
}

static int stream_span(
    FILE* f,
    uint8_t* buf,
    agg_map_t* m,
    int is_sm120,
    int32_t group,
    uint64_t byte_len,
    int unlimited,
    uint64_t* total_samples
) {
    uint8_t carry[MAX_UNITS][9];
    uint8_t clen[MAX_UNITS];
    memset(clen, 0, sizeof clen);

    uint64_t rem_bytes = byte_len;
    while (unlimited || rem_bytes >= 32) {
        size_t want = CHUNK_PKTS * 32;
        if (!unlimited && rem_bytes < (uint64_t)want) {
            want = (size_t)((rem_bytes / 32) * 32);
        }
        if (want < 32) break;
        size_t nread = fread(buf, 1, want, f);
        if (nread < 32) break;
        if (!unlimited) rem_bytes -= (uint64_t)nread;

        size_t npkts = nread / 32;
        for (size_t i = 0; i < npkts; ++i) {
            const uint8_t* p = buf + i * 32;
            uint32_t hdr;
            memcpy(&hdr, p + 4, 4);
            uint32_t nb = hdr & 0x1Fu;
            if (nb == 0 || nb > 28) continue;
            uint16_t u = (uint16_t)(((hdr >> 8) & 0xFFu) | (((hdr >> 25) & 0x7u) << 8));
            uint8_t al = (uint8_t)((hdr >> 28) & 1u);
            if (al && clen[u] != 0) clen[u] = 0;

            uint8_t pay[28];
            memcpy(pay, p, 4);
            memcpy(pay + 4, p + 8, 24);

            uint32_t off = 0;
            if (clen[u] > 0) {
                uint32_t need = 9 - clen[u];
                if (nb < need) {
                    memcpy(carry[u] + clen[u], pay, nb);
                    clen[u] = (uint8_t)(clen[u] + nb);
                    continue;
                }
                memcpy(carry[u] + clen[u], pay, need);
                clen[u] = 0;
                if (emit_record(m, u, carry[u], is_sm120, group) != 0) return -2;
                (*total_samples)++;
                off = need;
            }
            while (off + 9 <= nb) {
                if (emit_record(m, u, pay + off, is_sm120, group) != 0) return -2;
                (*total_samples)++;
                off += 9;
            }
            if (off < nb) {
                uint32_t rem = nb - off;
                memcpy(carry[u], pay + off, rem);
                clen[u] = (uint8_t)rem;
            }
        }
    }
    return 0;
}

static int finalize_map(
    agg_map_t* m,
    uint64_t total_samples,
    uint64_t** out_pc,
    uint64_t** out_cnt,
    uint16_t** out_unit,
    uint8_t** out_warp,
    int8_t** out_smsp,
    uint8_t** out_stall,
    uint8_t** out_ni,
    int32_t** out_group,
    size_t* out_rows,
    uint64_t* out_total_samples
) {
    size_t n = m->len;
    *out_rows = n;
    *out_total_samples = total_samples;
    if (n == 0) { free(m->tab); return 0; }

    uint64_t* pcs    = (uint64_t*)malloc(n * sizeof(uint64_t));
    uint64_t* cnts   = (uint64_t*)malloc(n * sizeof(uint64_t));
    uint16_t* units  = (uint16_t*)malloc(n * sizeof(uint16_t));
    uint8_t*  warps  = (uint8_t*)malloc(n * sizeof(uint8_t));
    int8_t*   smsps  = (int8_t*)malloc(n * sizeof(int8_t));
    uint8_t*  stalls = (uint8_t*)malloc(n * sizeof(uint8_t));
    uint8_t*  nis    = (uint8_t*)malloc(n * sizeof(uint8_t));
    int32_t*  groups = out_group ? (int32_t*)malloc(n * sizeof(int32_t)) : NULL;
    if (!pcs || !cnts || !units || !warps || !smsps || !stalls || !nis || (out_group && !groups)) {
        free(pcs); free(cnts); free(units); free(warps); free(smsps); free(stalls); free(nis); free(groups);
        free(m->tab);
        return -2;
    }

    size_t k = 0;
    for (size_t i = 0; i < m->cap; ++i) {
        if (!m->tab[i].used) continue;
        uint32_t meta = m->tab[i].meta;
        pcs[k]    = m->tab[i].pc;
        cnts[k]   = m->tab[i].count;
        units[k]  = (uint16_t)(meta & 0x7FFu);
        warps[k]  = (uint8_t)((meta >> 11) & 0x3Fu);
        stalls[k] = (uint8_t)((meta >> 17) & 0x3Fu);
        nis[k]    = (uint8_t)((meta >> 23) & 1u);
        smsps[k]  = (int8_t)((int)((meta >> 24) & 0x7u) - 1);
        if (groups) groups[k] = m->tab[i].group;
        k++;
    }
    free(m->tab);

    *out_pc = pcs; *out_cnt = cnts; *out_unit = units;
    *out_warp = warps; *out_smsp = smsps; *out_stall = stalls; *out_ni = nis;
    if (out_group) *out_group = groups;
    return 0;
}

/* arch_mode: 0 = auto, 1 = sm_90/sm_100, 2 = sm_120 */
int argus_pma_aggregate(
    const char* path,
    int arch_mode,
    uint64_t** out_pc,
    uint64_t** out_cnt,
    uint16_t** out_unit,
    uint8_t** out_warp,
    int8_t** out_smsp,
    uint8_t** out_stall,
    uint8_t** out_ni,
    size_t* out_rows,
    uint64_t* out_total_samples,
    int* out_is_sm120
) {
    *out_pc = NULL; *out_cnt = NULL; *out_unit = NULL;
    *out_warp = NULL; *out_smsp = NULL; *out_stall = NULL; *out_ni = NULL;
    *out_rows = 0; *out_total_samples = 0; *out_is_sm120 = 0;

    FILE* f = fopen(path, "rb");
    if (!f) return -1;

    uint8_t* buf = (uint8_t*)malloc(CHUNK_PKTS * 32);
    if (!buf) { fclose(f); return -2; }

    int is_sm120 = (arch_mode == 2) ? 1 : ((arch_mode == 1) ? 0 : detect_sm120(f, buf));
    *out_is_sm120 = is_sm120;

    agg_map_t m;
    if (map_init(&m, 65536) != 0) { free(buf); fclose(f); return -2; }

    uint64_t total_samples = 0;
    int err = stream_span(f, buf, &m, is_sm120, -1, 0, 1, &total_samples);
    free(buf);
    fclose(f);
    if (err) { free(m.tab); return err; }

    return finalize_map(&m, total_samples, out_pc, out_cnt, out_unit, out_warp, out_smsp, out_stall, out_ni, NULL, out_rows, out_total_samples);
}

/* Stream per-range byte slices [slice_starts[s], slice_ends[s]) tagged with slice_groups[s] in one pass. */
int argus_pma_aggregate_slices(
    const char* path,
    int arch_mode,
    const uint64_t* slice_starts,
    const uint64_t* slice_ends,
    const int32_t* slice_groups,
    size_t num_slices,
    uint64_t** out_pc,
    uint64_t** out_cnt,
    uint16_t** out_unit,
    uint8_t** out_warp,
    int8_t** out_smsp,
    uint8_t** out_stall,
    uint8_t** out_ni,
    int32_t** out_group,
    size_t* out_rows,
    uint64_t* out_total_samples,
    int* out_is_sm120
) {
    *out_pc = NULL; *out_cnt = NULL; *out_unit = NULL;
    *out_warp = NULL; *out_smsp = NULL; *out_stall = NULL; *out_ni = NULL;
    if (out_group) *out_group = NULL;
    *out_rows = 0; *out_total_samples = 0; *out_is_sm120 = 0;

    FILE* f = fopen(path, "rb");
    if (!f) return -1;

    uint8_t* buf = (uint8_t*)malloc(CHUNK_PKTS * 32);
    if (!buf) { fclose(f); return -2; }

    int is_sm120 = (arch_mode == 2) ? 1 : ((arch_mode == 1) ? 0 : detect_sm120(f, buf));
    *out_is_sm120 = is_sm120;

    agg_map_t m;
    if (map_init(&m, 65536) != 0) { free(buf); fclose(f); return -2; }

    uint64_t total_samples = 0;
    int err = 0;
    for (size_t s = 0; s < num_slices; ++s) {
        uint64_t st = slice_starts[s];
        uint64_t en = slice_ends[s];
        if (en <= st) continue;
        if (fseeko(f, (off_t)st, SEEK_SET) != 0) { err = -1; break; }
        err = stream_span(f, buf, &m, is_sm120, slice_groups[s], en - st, 0, &total_samples);
        if (err) break;
    }

    free(buf);
    fclose(f);
    if (err) { free(m.tab); return err; }

    return finalize_map(&m, total_samples, out_pc, out_cnt, out_unit, out_warp, out_smsp, out_stall, out_ni, out_group, out_rows, out_total_samples);
}

void argus_pma_free(void* p) {
    free(p);
}
