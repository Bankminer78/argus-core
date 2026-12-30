// argus_pm.cpp -- Minimal unified CUPTI CounterData injector (PM Sampling + Range Profiler)
// with built-in UnitSight LOPDATA XOR per-unit recovery (every SM, SMSP, L1TEX, L2 slice, DRAM channel).
//
// Env:
//   ARGUS_OUT          output directory (default: /tmp/argus_out)
//   ARGUS_TAG          prefix (default: cap)
//   ARGUS_MODE         "pm" (timed waveforms, default) or "range" (per-launch counters)
//   ARGUS_METRICS      comma-separated CUPTI metric names (any of 3,886+ on B200!)
//   ARGUS_INTERVAL_NS  PM sampling period in ns (default: 100; 32 ns floor on B200)
//   ARGUS_ALLOW_REPLAY 0 = strict single-pass P=1 (default: 0); 1 = allow multi-pass in range mode
//   ARGUS_SAVE_CDI     1 = also dump raw cdi_init.bin + cdi_post.bin (default: 0)
//   ARGUS_KERNEL       optional kernel name substring filter
//   ARGUS_SKIP         launches to skip (default: 0)
//   ARGUS_MAX_RANGES   max launches to capture (default: 256; 0 = unlimited)
//   ARGUS_PROF_GATED   1 = only inside cudaProfilerStart/Stop (default: 0)
//   ARGUS_FLUSH_L2     1 = scrub L2 (>=2x L2, min 256 MiB) at capture window entry; "each" = before every captured launch; N>1 = N MiB (default: 0)
//   ARGUS_HWBUF_MB     PM hardware buffer MB (default: 256)
//   ARGUS_CHUNK        PM minimum CounterDataImage samples (default: 16384 * ceil(100/interval_ns); auto-scales with wall_us/interval_ns)
#include <cupti_target.h>
#include <cuda.h>
#include <cupti.h>
#include <cupti_profiler_target.h>
#include <cupti_profiler_host.h>
#include <cupti_pmsampling.h>
#include <cupti_range_profiler.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

static std::string env(const char* k, const char* d) { const char* v = getenv(k); return v ? v : d; }
static int alloc_global_range_idx(const std::string& dir, const std::string& tag, int fallback) {
    mkdir(dir.c_str(), 0755);
    char sp[512];
    snprintf(sp, sizeof sp, "%s/.%s_seq", dir.c_str(), tag.c_str());
    int fd = open(sp, O_CREAT | O_RDWR, 0666);
    if (fd < 0) return fallback;
    flock(fd, LOCK_EX);
    char buf[32] = {};
    ssize_t nr = pread(fd, buf, sizeof(buf) - 1, 0);
    int val = (nr > 0) ? atoi(buf) : 0;
    char out[32];
    int nw = snprintf(out, sizeof out, "%d\n", val + 1);
    if (ftruncate(fd, 0) == 0 && pwrite(fd, out, (size_t)nw, 0) < 0) {}
    flock(fd, LOCK_UN);
    close(fd);
    return val;
}
static std::vector<std::string> split_csv(const std::string& s) {
    std::vector<std::string> o; std::stringstream ss(s); std::string tok;
    while (std::getline(ss, tok, ',')) {
        size_t a = tok.find_first_not_of(" \t\r\n"), b = tok.find_last_not_of(" \t\r\n");
        if (a != std::string::npos) o.push_back(tok.substr(a, b - a + 1));
    }
    return o;
}

// LOPDATA header parser & compact per-unit binary writer (ARGUS_U1 format).
struct LopCounter {
    uint64_t hash;
    uint32_t rec_off;
    uint16_t max_recs;
    uint16_t num_units;
    std::string metric;
    double scale;
    std::vector<uint16_t> valid_slots; // exact physical unit slot indices (e.g. 148 of 160 SMs)
};

struct LopLayout {
    uint32_t n_counters = 0;
    uint64_t seg_base = 0, seg_stride = 0, num_segs = 0;
    uint32_t seg_hdr_sz = 0;
    std::vector<LopCounter> counters;
};

struct LopCachedCounter {
    std::string metric;
    double scale = 1.0;
    std::vector<uint16_t> valid_slots;
    bool has_real_slots = false;
};
static std::unordered_map<uint64_t, LopCachedCounter> g_lop_cache;

static bool parse_lop_layout(const std::vector<uint8_t>& post, LopLayout& L) {
    if (post.size() < 400 || memcmp(post.data(), "LOPDATA", 7) != 0) return false;
    auto u32 = [&](size_t o) { uint32_t v; memcpy(&v, post.data() + o, 4); return v; };
    auto u64 = [&](size_t o) { uint64_t v; memcpy(&v, post.data() + o, 8); return v; };
    uint32_t off_ct = u32(32); // header u32[8]
    uint32_t off_si = u32(56); // header u32[14]
    if (off_si + 48 > post.size()) return false;
    L.n_counters = u32(off_ct + 24);
    L.seg_base   = u64(off_si + 8);
    L.seg_stride = u64(off_si + 16);
    L.num_segs   = u64(off_si + 32);
    L.seg_hdr_sz = u32(off_si + 44);
    L.counters.clear();
    for (uint32_t i = 0; i < L.n_counters; ++i) {
        size_t o = off_ct + 40 + i * 24;
        if (o + 24 > post.size()) return false;
        LopCounter c{};
        c.hash = u64(o);
        c.rec_off = u32(o + 8);
        uint32_t cap = u32(o + 12);
        c.max_recs = (uint16_t)(cap & 0xffffu);
        c.num_units = (uint16_t)((cap >> 16) & 0xffffu);
        c.scale = 1.0;
        L.counters.push_back(c);
    }
    return true;
}

static uint64_t xor_u64(const uint8_t* a, const uint8_t* b, size_t off) {
    uint64_t va, vb; memcpy(&va, a + off, 8); memcpy(&vb, b + off, 8);
    return va ^ vb;
}

// Automatically identifies which CUPTI metric & scale factor corresponds to each raw LOPDATA counter
// by injecting a unit impulse into segment 0 of a temporary copy and asking CUPTI to evaluate it.
static void identify_counters(CUpti_Profiler_Host_Object* host,
                              std::vector<const char*>& mptrs,
                              const std::vector<uint8_t>& init,
                              std::vector<uint8_t>& post,
                              LopLayout& L) {
    if (L.num_segs == 0 || mptrs.empty()) return;
    size_t s0 = (size_t)L.seg_base;
    if (s0 + L.seg_stride > post.size()) return;
    std::vector<uint8_t> saved(post.begin() + s0, post.begin() + s0 + L.seg_stride);

    // First discover exact physical valid_slots for each counter from the real segment 0
    std::vector<bool> real_slots(L.counters.size(), false);
    for (size_t ci = 0; ci < L.counters.size(); ++ci) {
        auto& c = L.counters[ci];
        size_t b0 = s0 + L.seg_hdr_sz + (size_t)c.rec_off * 32;
        c.valid_slots.clear();
        for (uint16_t u = 0; u < c.max_recs; ++u) {
            if (xor_u64(init.data(), post.data(), b0 + 32 + (size_t)u * 32) != 0)
                c.valid_slots.push_back(u);
        }
        if (!c.valid_slots.empty()) {
            real_slots[ci] = true;
        } else {
            auto it = g_lop_cache.find(c.hash);
            if (it != g_lop_cache.end() && !it->second.valid_slots.empty()) {
                c.valid_slots = it->second.valid_slots;
                real_slots[ci] = it->second.has_real_slots;
            } else {
                for (uint16_t u = 0; u < c.num_units; ++u) c.valid_slots.push_back(u);
            }
        }
    }

    // Initialize every counter in segment 0 to (count=valid, sum=INIT_VAL) so BOTH linear metrics
    // and ratio metrics (num/den) evaluate to finite baselines (never NaN/Inf) and denominator
    // counters produce a negative Jacobian that resolves cleanly instead of staying hash_<hex>.
    const uint64_t INIT_VAL = 1000ull;
    auto xor_put = [&](size_t off, uint64_t val) {
        uint64_t iv; memcpy(&iv, init.data() + off, 8);
        uint64_t pv = iv ^ val;
        memcpy(post.data() + off, &pv, 8);
    };
    memcpy(post.data() + s0, init.data() + s0, L.seg_stride);
    memcpy(post.data() + s0, saved.data(), L.seg_hdr_sz);
    size_t trail_off = L.seg_hdr_sz + (L.counters.empty() ? 0 : (size_t)(L.counters.back().rec_off + L.counters.back().max_recs + 1) * 32);
    if (trail_off < L.seg_stride) memcpy(post.data() + s0 + trail_off, saved.data() + trail_off, L.seg_stride - trail_off);
    for (const auto& c : L.counters) {
        size_t b0 = s0 + L.seg_hdr_sz + (size_t)c.rec_off * 32;
        xor_put(b0, c.valid_slots.size());
        xor_put(b0 + 8, INIT_VAL);
        for (uint16_t sl : c.valid_slots) {
            size_t uo = b0 + 32 + (size_t)sl * 32;
            xor_put(uo, 1);
            xor_put(uo + 8, sl == c.valid_slots[0] ? INIT_VAL : 0ull);
        }
    }

    std::vector<double> base_vals(mptrs.size(), 0.0), vals(mptrs.size(), 0.0);
    CUpti_Profiler_Host_EvaluateToGpuValues_Params ev = {CUpti_Profiler_Host_EvaluateToGpuValues_Params_STRUCT_SIZE};
    ev.pHostObject = host; ev.pCounterDataImage = post.data(); ev.counterDataImageSize = post.size();
    ev.ppMetricNames = mptrs.data(); ev.numMetrics = mptrs.size(); ev.rangeIndex = 0;
    ev.pMetricValues = base_vals.data();
    cuptiProfilerHostEvaluateToGpuValues(&ev);

    const uint64_t IMP = 1000000ull;
    std::vector<std::vector<double>> jac(L.counters.size(), std::vector<double>(mptrs.size(), 0.0));
    std::vector<bool> is_ratio(mptrs.size(), false);
    for (size_t ci = 0; ci < L.counters.size(); ++ci) {
        auto& c = L.counters[ci];
        size_t b0 = s0 + L.seg_hdr_sz + (size_t)c.rec_off * 32;
        xor_put(b0 + 8, INIT_VAL + IMP);
        if (!c.valid_slots.empty()) xor_put(b0 + 32 + (size_t)c.valid_slots[0] * 32 + 8, INIT_VAL + IMP);
        ev.pMetricValues = vals.data();
        if (cuptiProfilerHostEvaluateToGpuValues(&ev) == CUPTI_SUCCESS) {
            for (size_t m = 0; m < mptrs.size(); ++m) {
                if (std::isfinite(base_vals[m]) && std::isfinite(vals[m])) {
                    double dv = vals[m] - base_vals[m];
                    jac[ci][m] = dv;
                    // Ratio denominators produce small negative perturbations (O(1) on INIT_VAL=1000),
                    // whereas linear differences (e.g. op_red = total - atom) produce large linear slopes (|dv| ~ IMP).
                    if (dv < -1e-9 && std::fabs(dv) < 1e-3 * (double)IMP) is_ratio[m] = true;
                }
            }
        }
        // Reset counter value back to INIT_VAL (keeping valid=1)
        xor_put(b0 + 8, INIT_VAL);
        if (!c.valid_slots.empty()) xor_put(b0 + 32 + (size_t)c.valid_slots[0] * 32 + 8, INIT_VAL);
    }
    for (size_t ci = 0; ci < L.counters.size(); ++ci) {
        auto& c = L.counters[ci];
        for (size_t m = 0; m < mptrs.size(); ++m) {
            double dv = jac[ci][m];
            if (dv > 1e-9) {
                if (!c.metric.empty()) c.metric += "|";
                c.metric += mptrs[m];
                if (!is_ratio[m] && c.scale == 1.0) c.scale = dv / (double)IMP;
            } else if (dv < -1e-9) {
                if (!c.metric.empty()) c.metric += "|";
                if (!is_ratio[m] && std::fabs(dv) >= 1e-3 * (double)IMP) {
                    c.metric += std::string(mptrs[m]) + "__sub";
                    if (c.scale == 1.0) c.scale = std::fabs(dv) / (double)IMP;
                } else {
                    c.metric += std::string(mptrs[m]) + "__denom";
                }
            }
        }
        if (!c.metric.empty()) {
            auto it = g_lop_cache.find(c.hash);
            if (it == g_lop_cache.end() || (!it->second.has_real_slots && real_slots[ci])) {
                g_lop_cache[c.hash] = LopCachedCounter{c.metric, c.scale, c.valid_slots, real_slots[ci]};
            }
        } else {
            auto it = g_lop_cache.find(c.hash);
            if (it != g_lop_cache.end() && !it->second.metric.empty()) {
                c.metric = it->second.metric;
                c.scale = it->second.scale;
                if (!it->second.valid_slots.empty()) c.valid_slots = it->second.valid_slots;
            }
        }
    }
    // Restore original segment 0
    memcpy(post.data() + s0, saved.data(), L.seg_stride);
}

static void write_units_header(FILE* f, const LopLayout& L,
                               const std::vector<uint64_t>& t_start,
                               const std::vector<uint64_t>& t_end) {
    const char magic[8] = {'A','R','G','U','S','U','1','\0'};
    uint32_t nseg = (uint32_t)t_start.size();
    uint32_t nc = (uint32_t)L.counters.size();
    fwrite(magic, 1, 8, f);
    fwrite(&nseg, 4, 1, f);
    fwrite(&nc, 4, 1, f);
    for (const auto& c : L.counters) {
        uint16_t mlen = (uint16_t)c.metric.size();
        uint16_t nvalid = (uint16_t)c.valid_slots.size();
        fwrite(&c.hash, 8, 1, f);
        fwrite(&c.num_units, 2, 1, f);
        fwrite(&c.max_recs, 2, 1, f);
        fwrite(&nvalid, 2, 1, f);
        fwrite(&mlen, 2, 1, f);
        fwrite(&c.scale, 8, 1, f);
        if (mlen) fwrite(c.metric.data(), 1, mlen, f);
        if (nvalid) fwrite(c.valid_slots.data(), 2, nvalid, f);
    }
    if (nseg) {
        fwrite(t_start.data(), 8, nseg, f);
        fwrite(t_end.data(), 8, nseg, f);
    }
}

static void write_units_seg(FILE* f, const LopLayout& L,
                            const std::vector<uint8_t>& init,
                            const std::vector<uint8_t>& post,
                            size_t si, std::vector<uint64_t>& row) {
    size_t pbase = (size_t)(L.seg_base + si * L.seg_stride + L.seg_hdr_sz);
    for (const auto& c : L.counters) {
        size_t b0 = pbase + (size_t)c.rec_off * 32;
        uint64_t bcnt = xor_u64(init.data(), post.data(), b0);
        uint64_t bsum = xor_u64(init.data(), post.data(), b0 + 8);
        fwrite(&bcnt, 8, 1, f);
        fwrite(&bsum, 8, 1, f);
        row.resize(c.valid_slots.size());
        for (size_t i = 0; i < c.valid_slots.size(); ++i)
            row[i] = xor_u64(init.data(), post.data(), b0 + 32 + (size_t)c.valid_slots[i] * 32 + 8);
        if (!row.empty()) fwrite(row.data(), 8, row.size(), f);
    }
}

// Compact binary file ARGUS_U1: stores exact per-unit uint64 values + physical slot masks + timestamps.
static void write_units_bin(const char* path,
                            const LopLayout& L,
                            const std::vector<uint8_t>& init,
                            const std::vector<uint8_t>& post,
                            const std::vector<uint64_t>& t_start,
                            const std::vector<uint64_t>& t_end,
                            const std::vector<size_t>& seg_indices) {
    FILE* f = fopen(path, "wb");
    if (!f) return;
    write_units_header(f, L, t_start, t_end);
    std::vector<uint64_t> row;
    for (size_t si : seg_indices) write_units_seg(f, L, init, post, si, row);
    fclose(f);
}

// ---- Injector state ----
static std::string g_dir, g_tag, g_mode, g_kernel, g_chip, g_cur_kname;
static int g_skip = 0, g_max = 256, g_seen = 0, g_cap = 0, g_cur_idx = -1, g_sm_present = 0;
static bool g_warned_max = false;
static bool g_gated = false, g_active = true, g_ready = false, g_tried = false, g_in_range = false;
static bool g_save_cdi = false, g_allow_replay = false, g_strict_metrics = false;
static bool g_flush_l2 = false, g_flush_each = false, g_need_flush = false, g_in_flush = false;
static size_t g_flush_l2_bytes = 0;
static uint64_t g_interval_ns = 100;
static size_t g_hwbuf = 256ull << 20, g_chunk = 16384, g_cdi_max_samples = 0;
static std::atomic<bool> g_cleaned{false};

static CUpti_Profiler_Host_Object* g_host = nullptr;
static CUpti_PmSampling_Object* g_pm = nullptr;
static CUpti_RangeProfiler_Object* g_rp = nullptr;
static std::vector<uint8_t> g_avail, g_cfg, g_cdi, g_cdi_init;
static std::vector<std::string> g_metrics, g_requested_metrics;
static std::vector<std::pair<std::string, std::string>> g_dropped_metrics;
static std::vector<const char*> g_mptrs;
static FILE* g_launchf = nullptr;
static std::chrono::steady_clock::time_point g_t0;

static void pm_cleanup() {
    if (g_cleaned.exchange(true)) return;
    if (g_pm) { CUpti_PmSampling_Disable_Params d = {CUpti_PmSampling_Disable_Params_STRUCT_SIZE}; d.pPmSamplingObject = g_pm; cuptiPmSamplingDisable(&d); g_pm = nullptr; }
    if (g_rp) { CUpti_RangeProfiler_Disable_Params d = {CUpti_RangeProfiler_Disable_Params_STRUCT_SIZE}; d.pRangeProfilerObject = g_rp; cuptiRangeProfilerDisable(&d); g_rp = nullptr; }
    if (g_host) { CUpti_Profiler_Host_Deinitialize_Params d = {CUpti_Profiler_Host_Deinitialize_Params_STRUCT_SIZE}; d.pHostObject = g_host; cuptiProfilerHostDeinitialize(&d); g_host = nullptr; }
    g_lop_cache.clear();
    if (g_launchf) { fclose(g_launchf); g_launchf = nullptr; }
}

static std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        if (c == '"' || c == '\\') { out.push_back('\\'); out.push_back(c); }
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else out.push_back(c);
    }
    return out;
}

static void write_metrics_status() {
    char mp[512];
    snprintf(mp, sizeof mp, "%s/%s_metrics.json", g_dir.c_str(), g_tag.c_str());
    FILE* f = fopen(mp, "w");
    if (!f) return;
    fprintf(f, "{\"requested_metrics\":[");
    for (size_t i = 0; i < g_requested_metrics.size(); ++i)
        fprintf(f, "%s\"%s\"", i ? "," : "", json_escape(g_requested_metrics[i]).c_str());
    fprintf(f, "],\"scheduled_metrics\":[");
    for (size_t i = 0; i < g_metrics.size(); ++i)
        fprintf(f, "%s\"%s\"", i ? "," : "", json_escape(g_metrics[i]).c_str());
    fprintf(f, "],\"dropped_metrics\":[");
    for (size_t i = 0; i < g_dropped_metrics.size(); ++i)
        fprintf(f, "%s{\"metric\":\"%s\",\"reason\":\"%s\"}", i ? "," : "",
                json_escape(g_dropped_metrics[i].first).c_str(),
                json_escape(g_dropped_metrics[i].second).c_str());
    fprintf(f, "]}\n");
    fclose(f);
}

static bool build_config(CUpti_ProfilerType ptype, const std::vector<std::string>& want) {
    g_requested_metrics = want;
    g_dropped_metrics.clear();
    std::vector<std::string> kept;
    for (const auto& m : want) {
        auto trial = kept; trial.push_back(m);
        std::vector<const char*> ptrs; for (auto& s : trial) ptrs.push_back(s.c_str());
        CUpti_Profiler_Host_Initialize_Params hi = {CUpti_Profiler_Host_Initialize_Params_STRUCT_SIZE};
        hi.profilerType = ptype; hi.pChipName = g_chip.c_str(); hi.pCounterAvailabilityImage = g_avail.data();
        if (cuptiProfilerHostInitialize(&hi) != CUPTI_SUCCESS) {
            g_dropped_metrics.push_back({m, "host_init_failed"});
            continue;
        }
        auto* h = hi.pHostObject;
        CUpti_Profiler_Host_ConfigAddMetrics_Params am = {CUpti_Profiler_Host_ConfigAddMetrics_Params_STRUCT_SIZE};
        am.pHostObject = h; am.ppMetricNames = ptrs.data(); am.numMetrics = ptrs.size();
        bool ok = false;
        std::string drop_reason;
        if (cuptiProfilerHostConfigAddMetrics(&am) == CUPTI_SUCCESS) {
            CUpti_Profiler_Host_GetConfigImageSize_Params gs = {CUpti_Profiler_Host_GetConfigImageSize_Params_STRUCT_SIZE};
            gs.pHostObject = h;
            if (cuptiProfilerHostGetConfigImageSize(&gs) == CUPTI_SUCCESS) {
                std::vector<uint8_t> cfg(gs.configImageSize);
                CUpti_Profiler_Host_GetConfigImage_Params gi = {CUpti_Profiler_Host_GetConfigImage_Params_STRUCT_SIZE};
                gi.pHostObject = h; gi.configImageSize = cfg.size(); gi.pConfigImage = cfg.data();
                if (cuptiProfilerHostGetConfigImage(&gi) == CUPTI_SUCCESS) {
                    CUpti_Profiler_Host_GetNumOfPasses_Params np = {CUpti_Profiler_Host_GetNumOfPasses_Params_STRUCT_SIZE};
                    np.pConfigImage = cfg.data(); np.configImageSize = cfg.size();
                    if (cuptiProfilerHostGetNumOfPasses(&np) == CUPTI_SUCCESS && (np.numOfPasses == 1 || g_allow_replay)) {
                        ok = true;
                        if (g_host) { CUpti_Profiler_Host_Deinitialize_Params d = {CUpti_Profiler_Host_Deinitialize_Params_STRUCT_SIZE}; d.pHostObject = g_host; cuptiProfilerHostDeinitialize(&d); }
                        g_host = h; g_cfg = std::move(cfg); kept = std::move(trial);
                    } else {
                        char rbuf[64];
                        snprintf(rbuf, sizeof rbuf, "passes=%zu>1", (size_t)np.numOfPasses);
                        drop_reason = rbuf;
                        fprintf(stderr, "[argus-pm] skip %s (passes=%zu > 1)\n", m.c_str(), (size_t)np.numOfPasses);
                    }
                } else {
                    drop_reason = "config_image_failed";
                }
            } else {
                drop_reason = "config_size_failed";
            }
        } else {
            drop_reason = "unsupported";
            fprintf(stderr, "[argus-pm] skip unsupported metric %s\n", m.c_str());
        }
        if (!ok) {
            g_dropped_metrics.push_back({m, drop_reason.empty() ? "unscheduled" : drop_reason});
            CUpti_Profiler_Host_Deinitialize_Params d = {CUpti_Profiler_Host_Deinitialize_Params_STRUCT_SIZE};
            d.pHostObject = h; cuptiProfilerHostDeinitialize(&d);
        }
    }
    g_metrics = kept;
    g_mptrs.clear(); for (auto& s : g_metrics) g_mptrs.push_back(s.c_str());
    write_metrics_status();
    if (!g_dropped_metrics.empty()) {
        std::string summary;
        for (size_t i = 0; i < g_dropped_metrics.size(); ++i) {
            if (i) summary += ", ";
            summary += g_dropped_metrics[i].first + " (" + g_dropped_metrics[i].second + ")";
        }
        if (g_strict_metrics) {
            fprintf(stderr, "[argus-pm] ERROR: strict metrics enabled (ARGUS_STRICT_METRICS=1); %zu requested metric(s) could not fit in P=1: %s\n",
                    g_dropped_metrics.size(), summary.c_str());
            fflush(stderr);
            pm_cleanup();
            _exit(121);
        }
        fprintf(stderr, "[argus-pm] WARNING: %zu requested metric(s) dropped in P=1: %s\n",
                g_dropped_metrics.size(), summary.c_str());
    }
    return !g_metrics.empty() && g_host != nullptr;
}

static bool setup_pm(CUcontext ctx) {
    if (g_tried) return g_ready;
    g_tried = true;
    mkdir(g_dir.c_str(), 0755);
    CUpti_Profiler_Initialize_Params pi = {CUpti_Profiler_Initialize_Params_STRUCT_SIZE};
    if (cuptiProfilerInitialize(&pi) != CUPTI_SUCCESS) return false;
    CUpti_Device_GetChipName_Params cn = {CUpti_Device_GetChipName_Params_STRUCT_SIZE}; cn.deviceIndex = 0;
    if (cuptiDeviceGetChipName(&cn) != CUPTI_SUCCESS) return false;
    g_chip = cn.pChipName;
    CUdevice cur_dev = 0;
    if (cuCtxGetDevice(&cur_dev) == CUDA_SUCCESS)
        cuDeviceGetAttribute(&g_sm_present, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, cur_dev);

    auto log_err = [](const char* what, CUptiResult r) {
        const char* s = "?"; cuptiGetResultString(r, &s);
        fprintf(stderr, "[argus-pm] %s failed: %s (%d)%s\n", what, s, (int)r,
                r == CUPTI_ERROR_INSUFFICIENT_PRIVILEGES ? " — run with sudo or set NVreg_RestrictProfilingToAdminUsers=0" : "");
        return false;
    };
    bool is_range = (g_mode == "range");
    if (is_range) {
        CUpti_Profiler_GetCounterAvailability_Params ca = {CUpti_Profiler_GetCounterAvailability_Params_STRUCT_SIZE};
        ca.ctx = ctx;
        CUptiResult r = cuptiProfilerGetCounterAvailability(&ca);
        if (r != CUPTI_SUCCESS) return log_err("cuptiProfilerGetCounterAvailability", r);
        g_avail.resize(ca.counterAvailabilityImageSize); ca.pCounterAvailabilityImage = g_avail.data();
        r = cuptiProfilerGetCounterAvailability(&ca);
        if (r != CUPTI_SUCCESS) return log_err("cuptiProfilerGetCounterAvailability", r);
    } else {
        CUpti_PmSampling_GetCounterAvailability_Params ca = {CUpti_PmSampling_GetCounterAvailability_Params_STRUCT_SIZE};
        ca.deviceIndex = 0;
        CUptiResult r = cuptiPmSamplingGetCounterAvailability(&ca);
        if (r != CUPTI_SUCCESS) return log_err("cuptiPmSamplingGetCounterAvailability", r);
        g_avail.resize(ca.counterAvailabilityImageSize); ca.pCounterAvailabilityImage = g_avail.data();
        r = cuptiPmSamplingGetCounterAvailability(&ca);
        if (r != CUPTI_SUCCESS) return log_err("cuptiPmSamplingGetCounterAvailability", r);
    }

    std::string def_m = is_range
        ? "sm__cycles_elapsed.sum,sm__cycles_active.sum,sm__pipe_tensor_cycles_active.sum,l1tex__m_xbar2l1tex_read_bytes.sum,lts__t_sectors_srcunit_tex_op_read.sum,lts__t_sectors_srcunit_tex_op_write.sum,lts__t_sectors_srcunit_tex_op_red.sum,lts__t_sectors.sum,dram__bytes_read.sum,dram__bytes_write.sum"
        : "sm__cycles_active.sum,sm__pipe_tensor_cycles_active_realtime.sum,lts__t_sectors_srcunit_tex.sum,lts__t_sectors.sum,dram__bytes_read.sum,dram__bytes_write.sum";
    if (!build_config(is_range ? CUPTI_PROFILER_TYPE_RANGE_PROFILER : CUPTI_PROFILER_TYPE_PM_SAMPLING,
                      split_csv(env("ARGUS_METRICS", def_m.c_str())))) return false;

    if (is_range) {
        CUpti_RangeProfiler_Enable_Params en = {CUpti_RangeProfiler_Enable_Params_STRUCT_SIZE}; en.ctx = ctx;
        if (cuptiRangeProfilerEnable(&en) != CUPTI_SUCCESS) return false;
        g_rp = en.pRangeProfilerObject;
        CUpti_RangeProfiler_GetCounterDataSize_Params ds = {CUpti_RangeProfiler_GetCounterDataSize_Params_STRUCT_SIZE};
        ds.pRangeProfilerObject = g_rp; ds.pMetricNames = g_mptrs.data(); ds.numMetrics = g_mptrs.size();
        ds.maxNumOfRanges = 1; ds.maxNumRangeTreeNodes = 4;
        if (cuptiRangeProfilerGetCounterDataSize(&ds) != CUPTI_SUCCESS) return false;
        g_cdi.resize(ds.counterDataSize);
    } else {
        CUpti_PmSampling_Enable_Params en = {CUpti_PmSampling_Enable_Params_STRUCT_SIZE}; en.deviceIndex = 0;
        if (cuptiPmSamplingEnable(&en) != CUPTI_SUCCESS) return false;
        g_pm = en.pPmSamplingObject;
        CUpti_PmSampling_SetConfig_Params sc = {CUpti_PmSampling_SetConfig_Params_STRUCT_SIZE};
        sc.pPmSamplingObject = g_pm; sc.configSize = g_cfg.size(); sc.pConfig = g_cfg.data();
        sc.hardwareBufferSize = g_hwbuf; sc.samplingInterval = g_interval_ns;
        sc.triggerMode = CUPTI_PM_SAMPLING_TRIGGER_MODE_GPU_TIME_INTERVAL;
        sc.hwBufferAppendMode = CUPTI_PM_SAMPLING_HARDWARE_BUFFER_APPEND_MODE_KEEP_LATEST;
        if (cuptiPmSamplingSetConfig(&sc) != CUPTI_SUCCESS) return false;
        CUpti_PmSampling_GetCounterDataSize_Params ds = {CUpti_PmSampling_GetCounterDataSize_Params_STRUCT_SIZE};
        ds.pPmSamplingObject = g_pm; ds.pMetricNames = g_mptrs.data(); ds.numMetrics = g_mptrs.size();
        ds.maxSamples = g_chunk;
        if (cuptiPmSamplingGetCounterDataSize(&ds) != CUPTI_SUCCESS) return false;
        g_cdi.resize(ds.counterDataSize);
        g_cdi_max_samples = g_chunk;
    }

    std::atexit(pm_cleanup);
    char lp[512]; snprintf(lp, sizeof lp, "%s/%s_launches.jsonl", g_dir.c_str(), g_tag.c_str());
    g_launchf = fopen(lp, "a");
    fprintf(stderr, "[argus-pm] ready chip=%s mode=%s metrics=%zu interval_ns=%llu\n",
            g_chip.c_str(), g_mode.c_str(), g_metrics.size(), (unsigned long long)g_interval_ns);
    g_ready = true;
    return true;
}

static void dump_range(int idx, const std::string& kn, double wall_us) {
    CUpti_RangeProfiler_PopRange_Params pop = {CUpti_RangeProfiler_PopRange_Params_STRUCT_SIZE}; pop.pRangeProfilerObject = g_rp;
    cuptiRangeProfilerPopRange(&pop);
    CUpti_RangeProfiler_Stop_Params sp = {CUpti_RangeProfiler_Stop_Params_STRUCT_SIZE}; sp.pRangeProfilerObject = g_rp;
    cuptiRangeProfilerStop(&sp);
    CUpti_RangeProfiler_DecodeData_Params dd = {CUpti_RangeProfiler_DecodeData_Params_STRUCT_SIZE}; dd.pRangeProfilerObject = g_rp;
    cuptiRangeProfilerDecodeData(&dd);

    char cpath[512], upath[512];
    snprintf(cpath, sizeof cpath, "%s/%s_range_r%d.csv", g_dir.c_str(), g_tag.c_str(), idx);
    snprintf(upath, sizeof upath, "%s/%s_units_r%d.bin", g_dir.c_str(), g_tag.c_str(), idx);
    if (g_save_cdi) {
        char p1[512], p2[512];
        snprintf(p1, sizeof p1, "%s/%s_cdi_init_r%d.bin", g_dir.c_str(), g_tag.c_str(), idx);
        snprintf(p2, sizeof p2, "%s/%s_cdi_post_r%d.bin", g_dir.c_str(), g_tag.c_str(), idx);
        FILE* f1 = fopen(p1, "wb"); if (f1) { fwrite(g_cdi_init.data(), 1, g_cdi_init.size(), f1); fclose(f1); }
        FILE* f2 = fopen(p2, "wb"); if (f2) { fwrite(g_cdi.data(), 1, g_cdi.size(), f2); fclose(f2); }
    }
    std::vector<double> vals(g_metrics.size(), 0.0);
    CUpti_Profiler_Host_EvaluateToGpuValues_Params ev = {CUpti_Profiler_Host_EvaluateToGpuValues_Params_STRUCT_SIZE};
    ev.pHostObject = g_host; ev.pCounterDataImage = g_cdi.data(); ev.counterDataImageSize = g_cdi.size();
    ev.ppMetricNames = g_mptrs.data(); ev.numMetrics = g_mptrs.size(); ev.rangeIndex = 0; ev.pMetricValues = vals.data();
    cuptiProfilerHostEvaluateToGpuValues(&ev);

    uint64_t t0_ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(g_t0.time_since_epoch()).count();
    uint64_t t1_ns = t0_ns + (uint64_t)(wall_us * 1000.0);

    FILE* f = fopen(cpath, "w");
    if (f) {
        fprintf(f, "idx,t_start_ns,t_end_ns");
        for (auto& m : g_metrics) fprintf(f, ",%s", m.c_str());
        fprintf(f, "\n0,%llu,%llu", (unsigned long long)t0_ns, (unsigned long long)t1_ns);
        for (double v : vals) fprintf(f, ",%.10g", v);
        fprintf(f, "\n");
        fclose(f);
    }
    LopLayout L;
    if (parse_lop_layout(g_cdi, L) && L.num_segs > 0) {
        identify_counters(g_host, g_mptrs, g_cdi_init, g_cdi, L);
        write_units_bin(upath, L, g_cdi_init, g_cdi, {t0_ns}, {t1_ns}, {0});
    }
    if (g_launchf) {
        fprintf(g_launchf, "{\"kind\":\"range\",\"range\":%d,\"kernel\":\"%s\",\"samples\":1,\"wall_us\":%.1f,\"num_sms_present\":%d,\"csv\":\"%s\",\"units\":\"%s\"}\n",
                idx, kn.c_str(), wall_us, g_sm_present, cpath, upath);
        fflush(g_launchf);
    }
    fprintf(stderr, "[argus-pm] range=%d kernel=%s mode=range wall_us=%.1f\n", idx, kn.c_str(), wall_us);
}

static void dump_pm(int idx, const std::string& kn, double wall_us) {
    CUpti_PmSampling_Stop_Params sp = {CUpti_PmSampling_Stop_Params_STRUCT_SIZE}; sp.pPmSamplingObject = g_pm;
    cuptiPmSamplingStop(&sp);
    double stop_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - g_t0).count();

    char cpath[512], upath[512], segpath[528];
    snprintf(cpath, sizeof cpath, "%s/%s_pm_r%d.csv", g_dir.c_str(), g_tag.c_str(), idx);
    snprintf(upath, sizeof upath, "%s/%s_units_r%d.bin", g_dir.c_str(), g_tag.c_str(), idx);
    snprintf(segpath, sizeof segpath, "%s.seg", upath);
    FILE* f = fopen(cpath, "w");
    if (!f) return;
    fprintf(f, "idx,t_start_ns,t_end_ns");
    for (auto& m : g_metrics) fprintf(f, ",%s", m.c_str());
    fprintf(f, "\n");

    // Auto-scale CounterDataImage capacity to cover the full Start..Stop sampling window
    // (CUPTI finalizes the post-Stop hardware buffer on the first DecodeData call, B200 32 ns
    // ticks faster than nominal (~24.5 ns), and CUPTI retains ~1k in-flight tail slots).
    double eff_us = std::max(wall_us, stop_us) + 500.0;
    size_t est_samples = (size_t)((eff_us * 1000.0) / (double)(g_interval_ns ? g_interval_ns : 1) * 2.5) + 8192;
    size_t need_samples = std::max(g_chunk, std::min(est_samples, (size_t)524288));
    if (need_samples > g_cdi_max_samples) {
        CUpti_PmSampling_GetCounterDataSize_Params ds = {CUpti_PmSampling_GetCounterDataSize_Params_STRUCT_SIZE};
        ds.pPmSamplingObject = g_pm; ds.pMetricNames = g_mptrs.data(); ds.numMetrics = g_mptrs.size();
        ds.maxSamples = need_samples;
        if (cuptiPmSamplingGetCounterDataSize(&ds) == CUPTI_SUCCESS && ds.counterDataSize > 0) {
            g_cdi.resize(ds.counterDataSize);
            g_cdi_max_samples = need_samples;
        }
    }

    FILE* sf = fopen(segpath, "wb");
    std::vector<double> vals(g_metrics.size(), 0.0);
    std::vector<uint64_t> all_ts, all_te, row;
    LopLayout L;
    bool layout_ok = false;
    int any_ovf = 0, truncated = 0;
    size_t chunks = 0;

    // Drain hardware-buffer records across chunks until END_OF_RECORDS or 0 completed samples.
    while (true) {
        memset(g_cdi.data(), 0, g_cdi.size());
        CUpti_PmSampling_CounterDataImage_Initialize_Params di = {CUpti_PmSampling_CounterDataImage_Initialize_Params_STRUCT_SIZE};
        di.pPmSamplingObject = g_pm; di.counterDataSize = g_cdi.size(); di.pCounterData = g_cdi.data();
        cuptiPmSamplingCounterDataImageInitialize(&di);
        g_cdi_init = g_cdi;

        CUpti_PmSampling_DecodeData_Params dd = {CUpti_PmSampling_DecodeData_Params_STRUCT_SIZE};
        dd.pPmSamplingObject = g_pm; dd.pCounterDataImage = g_cdi.data(); dd.counterDataImageSize = g_cdi.size();
        CUptiResult dr = cuptiPmSamplingDecodeData(&dd);
        if (dd.overflow) any_ovf = 1;

        if (g_save_cdi && chunks == 0) {
            char p1[512], p2[512];
            snprintf(p1, sizeof p1, "%s/%s_cdi_init_r%d.bin", g_dir.c_str(), g_tag.c_str(), idx);
            snprintf(p2, sizeof p2, "%s/%s_cdi_post_r%d.bin", g_dir.c_str(), g_tag.c_str(), idx);
            FILE* f1 = fopen(p1, "wb"); if (f1) { fwrite(g_cdi_init.data(), 1, g_cdi_init.size(), f1); fclose(f1); }
            FILE* f2 = fopen(p2, "wb"); if (f2) { fwrite(g_cdi.data(), 1, g_cdi.size(), f2); fclose(f2); }
        }

        CUpti_PmSampling_GetCounterDataInfo_Params inf = {CUpti_PmSampling_GetCounterDataInfo_Params_STRUCT_SIZE};
        inf.pCounterDataImage = g_cdi.data(); inf.counterDataImageSize = g_cdi.size();
        cuptiPmSamplingGetCounterDataInfo(&inf);
        if (inf.numCompletedSamples == 0) break;

        if (!layout_ok && parse_lop_layout(g_cdi, L)) {
            identify_counters(g_host, g_mptrs, g_cdi_init, g_cdi, L);
            layout_ok = true;
        }

        for (size_t i = 0; i < inf.numCompletedSamples; ++i) {
            CUpti_PmSampling_CounterData_GetSampleInfo_Params si = {CUpti_PmSampling_CounterData_GetSampleInfo_Params_STRUCT_SIZE};
            si.pPmSamplingObject = g_pm; si.pCounterDataImage = g_cdi.data(); si.counterDataImageSize = g_cdi.size(); si.sampleIndex = i;
            cuptiPmSamplingCounterDataGetSampleInfo(&si);
            if (all_ts.empty() && chunks == 0 && i == 0 &&
                (si.startTimestamp == 0 || (si.endTimestamp > si.startTimestamp && (si.endTimestamp - si.startTimestamp) > g_interval_ns * 20)))
                continue;
            CUpti_Profiler_Host_EvaluateToGpuValues_Params ev = {CUpti_Profiler_Host_EvaluateToGpuValues_Params_STRUCT_SIZE};
            ev.pHostObject = g_host; ev.pCounterDataImage = g_cdi.data(); ev.counterDataImageSize = g_cdi.size();
            ev.ppMetricNames = g_mptrs.data(); ev.numMetrics = g_mptrs.size(); ev.rangeIndex = i; ev.pMetricValues = vals.data();
            cuptiProfilerHostEvaluateToGpuValues(&ev);

            fprintf(f, "%zu,%llu,%llu", all_ts.size(), (unsigned long long)si.startTimestamp, (unsigned long long)si.endTimestamp);
            for (double v : vals) fprintf(f, ",%.10g", v);
            fprintf(f, "\n");
            all_ts.push_back(si.startTimestamp);
            all_te.push_back(si.endTimestamp);
            if (layout_ok && sf) write_units_seg(sf, L, g_cdi_init, g_cdi, i, row);
        }
        ++chunks;
        if (dd.decodeStopReason == CUPTI_PM_SAMPLING_DECODE_STOP_REASON_COUNTER_DATA_FULL) truncated = 1;
        else truncated = 0;
        if (dr != CUPTI_SUCCESS || chunks >= 1024) break;
        if (dd.decodeStopReason == CUPTI_PM_SAMPLING_DECODE_STOP_REASON_END_OF_RECORDS &&
            inf.numPopulatedSamples < inf.numTotalSamples)
            break;
    }
    fclose(f);
    if (sf) fclose(sf);
    if (truncated) {
        fprintf(stderr, "[argus-pm] WARNING: CounterDataImage full (%zu samples); set ARGUS_CHUNK larger to avoid truncation\n", all_ts.size());
    }

    if (layout_ok && !all_ts.empty()) {
        FILE* uf = fopen(upath, "wb");
        FILE* rf = fopen(segpath, "rb");
        if (uf) {
            write_units_header(uf, L, all_ts, all_te);
            if (rf) {
                std::vector<uint8_t> buf(1 << 20);
                size_t nr;
                while ((nr = fread(buf.data(), 1, buf.size(), rf)) > 0) fwrite(buf.data(), 1, nr, uf);
            }
            fclose(uf);
        }
        if (rf) fclose(rf);
    }
    unlink(segpath);

    if (g_launchf) {
        fprintf(g_launchf, "{\"kind\":\"pm\",\"range\":%d,\"kernel\":\"%s\",\"interval_ns\":%llu,\"samples\":%zu,\"chunks\":%zu,\"overflow\":%d,\"truncated\":%d,\"wall_us\":%.1f,\"num_sms_present\":%d,\"csv\":\"%s\",\"units\":\"%s\"}\n",
                idx, kn.c_str(), (unsigned long long)g_interval_ns, all_ts.size(), chunks, any_ovf, truncated, wall_us, g_sm_present, cpath, upath);
        fflush(g_launchf);
    }
    fprintf(stderr, "[argus-pm] range=%d kernel=%s samples=%zu chunks=%zu ovf=%d trunc=%d wall_us=%.1f\n",
            idx, kn.c_str(), all_ts.size(), chunks, any_ovf, truncated, wall_us);
}

static const char* kname(const CUpti_CallbackData* cb, CUfunction fn) {
    if (cb->symbolName && *cb->symbolName) return cb->symbolName;
    const char* n = nullptr;
    if (cuFuncGetName(&n, fn) != CUDA_SUCCESS || !n) cuKernelGetName(&n, (CUkernel)fn);
    return n ? n : "?";
}

static void flush_l2_ctx(CUcontext ctx) {
    if (!ctx) return;
    g_in_flush = true;
    size_t bytes = g_flush_l2_bytes;
    if (bytes == 0) {
        CUdevice dev = 0;
        int l2 = 0;
        if (cuCtxGetDevice(&dev) == CUDA_SUCCESS)
            cuDeviceGetAttribute(&l2, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, dev);
        bytes = std::max<size_t>(256ull << 20, l2 > 0 ? (size_t)l2 * 2ull : 0ull);
    }
    bytes &= ~3ull;
    cuCtxResetPersistingL2Cache();
    CUdeviceptr p = 0;
    if (bytes >= 4 && cuMemAlloc(&p, bytes) == CUDA_SUCCESS && p) {
        cuMemsetD32(p, 0x5A5A5A5Au, bytes / 4);
        cuCtxSynchronize();
        cuMemFree(p);
    }
    g_in_flush = false;
}

static void CUPTIAPI on_cb(void*, CUpti_CallbackDomain dom, CUpti_CallbackId id, const void* data) {
    if (g_cleaned.load() || g_in_flush) return;
    if (dom == CUPTI_CB_DOMAIN_RESOURCE) {
        if (id == CUPTI_CBID_RESOURCE_CONTEXT_DESTROY_STARTING) pm_cleanup();
        else if (id == CUPTI_CBID_RESOURCE_MODULE_LOADED && data) {
            auto* rd = (const CUpti_ResourceData*)data;
            auto* md = rd->resourceDescriptor ? (const CUpti_ModuleResourceData*)rd->resourceDescriptor : nullptr;
            if (md && md->pCubin && md->cubinSize > 0) {
                bool keep = true;
                if (!g_kernel.empty() && md->cubinSize >= 4 && memcmp(md->pCubin, "\x7f""ELF", 4) == 0) {
                    const char* cb = (const char*)md->pCubin;
                    keep = (std::search(cb, cb + md->cubinSize, g_kernel.begin(), g_kernel.end()) != cb + md->cubinSize);
                }
                if (keep) {
                    mkdir(g_dir.c_str(), 0755);
                    char cp[512];
                    snprintf(cp, sizeof cp, "%s/%s_mod%u.cubin", g_dir.c_str(), g_tag.c_str(), md->moduleId);
                    FILE* cf = fopen(cp, "wb");
                    if (cf) { fwrite(md->pCubin, 1, md->cubinSize, cf); fclose(cf); }
                }
            }
        }
        return;
    }
    if (dom == CUPTI_CB_DOMAIN_RUNTIME_API) {
        auto* cb = (const CUpti_CallbackData*)data;
        if (cb->callbackSite == CUPTI_API_ENTER) {
            if (id == CUPTI_RUNTIME_TRACE_CBID_cudaProfilerStart_v4000) { g_active = true; if (g_flush_l2) g_need_flush = true; }
            else if (id == CUPTI_RUNTIME_TRACE_CBID_cudaProfilerStop_v4000) g_active = false;
            else if (id == CUPTI_RUNTIME_TRACE_CBID_cudaDeviceReset_v3020) pm_cleanup();
        }
        return;
    }
    if (dom != CUPTI_CB_DOMAIN_DRIVER_API) return;
    auto* cb = (const CUpti_CallbackData*)data;
    if (id == CUPTI_DRIVER_TRACE_CBID_cuProfilerStart) { if (cb->callbackSite == CUPTI_API_ENTER) { g_active = true; if (g_flush_l2) g_need_flush = true; } return; }
    if (id == CUPTI_DRIVER_TRACE_CBID_cuProfilerStop)  { if (cb->callbackSite == CUPTI_API_ENTER) g_active = false; return; }
    if (id == CUPTI_DRIVER_TRACE_CBID_cuCtxDestroy || id == CUPTI_DRIVER_TRACE_CBID_cuCtxDestroy_v2) {
        if (cb->callbackSite == CUPTI_API_ENTER) pm_cleanup();
        return;
    }

    CUfunction fn = nullptr;
    if (id == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel || id == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz ||
        id == CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel || id == CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz)
        fn = *(CUfunction const*)cb->functionParams;
    else if (id == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx || id == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz)
        fn = ((const cuLaunchKernelEx_params*)cb->functionParams)->f;
    else return;

    const char* kn = kname(cb, fn);
    if (cb->callbackSite == CUPTI_API_ENTER) {
        if (g_gated && !g_active) return;
        if (!g_kernel.empty() && !strstr(kn, g_kernel.c_str())) return;
        int idx = g_seen++;
        g_in_range = false;
        if (idx < g_skip) return;
        if (g_max > 0 && g_cap >= g_max) {
            if (!g_warned_max) {
                g_warned_max = true;
                fprintf(stderr, "[argus-pm] WARNING: ARGUS_MAX_RANGES=%d reached; skipping remaining launches (pass --max-ranges 0 for unlimited)\n", g_max);
            }
            return;
        }
        CUcontext ctx = nullptr; cuCtxGetCurrent(&ctx);
        if (!setup_pm(ctx)) return;
        cuCtxSynchronize();
        if (g_flush_l2 && (g_need_flush || g_flush_each)) {
            g_need_flush = false;
            flush_l2_ctx(ctx);
        }
        if (g_mode == "range") {
            memset(g_cdi.data(), 0, g_cdi.size());
            CUpti_RangeProfiler_CounterDataImage_Initialize_Params di = {CUpti_RangeProfiler_CounterDataImage_Initialize_Params_STRUCT_SIZE};
            di.pRangeProfilerObject = g_rp; di.counterDataSize = g_cdi.size(); di.pCounterData = g_cdi.data();
            cuptiRangeProfilerCounterDataImageInitialize(&di);
            g_cdi_init = g_cdi;
            CUpti_RangeProfiler_SetConfig_Params sc = {CUpti_RangeProfiler_SetConfig_Params_STRUCT_SIZE};
            sc.pRangeProfilerObject = g_rp; sc.configSize = g_cfg.size(); sc.pConfig = g_cfg.data();
            sc.counterDataImageSize = g_cdi.size(); sc.pCounterDataImage = g_cdi.data();
            sc.range = CUPTI_UserRange; sc.replayMode = CUPTI_UserReplay;
            sc.maxRangesPerPass = 1; sc.numNestingLevels = 1; sc.minNestingLevel = 1; sc.targetNestingLevel = 1;
            if (cuptiRangeProfilerSetConfig(&sc) == CUPTI_SUCCESS) {
                // Use a short fixed CUPTI range name ("r0") instead of the full mangled symbol:
                // long PyTorch/C++ mangled names (300-500+ chars) overflow CUPTI's internal
                // CounterDataImage range-tree string buffer and cause DecodeData to zero/drop
                // the range (NaN CSV + unnamed hash_* counters). Full `kn` is recorded in launches.jsonl.
                CUpti_RangeProfiler_Start_Params st = {CUpti_RangeProfiler_Start_Params_STRUCT_SIZE}; st.pRangeProfilerObject = g_rp;
                CUpti_RangeProfiler_PushRange_Params pr = {CUpti_RangeProfiler_PushRange_Params_STRUCT_SIZE}; pr.pRangeProfilerObject = g_rp; pr.pRangeName = "r0";
                if (cuptiRangeProfilerStart(&st) == CUPTI_SUCCESS && cuptiRangeProfilerPushRange(&pr) == CUPTI_SUCCESS) {
                    g_in_range = true; g_cur_idx = alloc_global_range_idx(g_dir, g_tag, idx); g_cur_kname = kn; g_cap++;
                    g_t0 = std::chrono::steady_clock::now();
                }
            }
        } else {
            CUpti_PmSampling_Start_Params st = {CUpti_PmSampling_Start_Params_STRUCT_SIZE}; st.pPmSamplingObject = g_pm;
            if (cuptiPmSamplingStart(&st) == CUPTI_SUCCESS) {
                g_in_range = true; g_cur_idx = alloc_global_range_idx(g_dir, g_tag, idx); g_cur_kname = kn; g_cap++;
                g_t0 = std::chrono::steady_clock::now();
            }
        }
    } else if (g_in_range) {
        cuCtxSynchronize();
        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - g_t0).count();
        if (g_mode == "range") dump_range(g_cur_idx, g_cur_kname, us);
        else dump_pm(g_cur_idx, g_cur_kname, us);
        g_in_range = false;
    }
}

extern "C" int InitializeInjection(void) {
    g_dir = env("ARGUS_OUT", "/tmp/argus_out");
    g_tag = env("ARGUS_TAG", "cap");
    g_mode = env("ARGUS_MODE", "pm");
    g_kernel = env("ARGUS_KERNEL", "");
    g_skip = atoi(env("ARGUS_SKIP", "0").c_str());
    g_max = atoi(env("ARGUS_MAX_RANGES", "256").c_str());
    g_gated = atoi(env("ARGUS_PROF_GATED", "0").c_str()) != 0;
    g_active = !g_gated;
    g_save_cdi = atoi(env("ARGUS_SAVE_CDI", "0").c_str()) != 0;
    g_allow_replay = atoi(env("ARGUS_ALLOW_REPLAY", "0").c_str()) != 0;
    g_strict_metrics = atoi(env("ARGUS_STRICT_METRICS", "0").c_str()) != 0;
    {
        std::string fl = env("ARGUS_FLUSH_L2", "0");
        if (fl == "each" || fl == "all") {
            g_flush_l2 = true; g_flush_each = true; g_flush_l2_bytes = 0;
        } else if (fl == "1" || fl == "true" || fl == "yes") {
            g_flush_l2 = true; g_flush_each = false; g_flush_l2_bytes = 0;
        } else {
            long long mb = atoll(fl.c_str());
            if (mb > 1) { g_flush_l2 = true; g_flush_each = false; g_flush_l2_bytes = (size_t)mb << 20; }
        }
        g_need_flush = g_flush_l2 && !g_gated;
    }
    g_interval_ns = (uint64_t)atoll(env("ARGUS_INTERVAL_NS", "100").c_str());
    g_hwbuf = (size_t)atoll(env("ARGUS_HWBUF_MB", "256").c_str()) << 20;
    const char* chunk_env = getenv("ARGUS_CHUNK");
    if (chunk_env && *chunk_env) {
        g_chunk = (size_t)atoll(chunk_env);
    } else {
        uint64_t iv = g_interval_ns ? g_interval_ns : 1;
        size_t scale = (size_t)((100 + iv - 1) / iv); // ceil(100 / interval_ns)
        g_chunk = 16384ull * std::max<size_t>(1, scale);
    }

    CUpti_SubscriberHandle sub;
    if (cuptiSubscribe(&sub, (CUpti_CallbackFunc)on_cb, nullptr) != CUPTI_SUCCESS) return 0;
    cuptiEnableCallback(1, sub, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_CONTEXT_DESTROY_STARTING);
    cuptiEnableCallback(1, sub, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_MODULE_LOADED);
    for (CUpti_CallbackId c : {CUPTI_DRIVER_TRACE_CBID_cuProfilerStart, CUPTI_DRIVER_TRACE_CBID_cuProfilerStop,
                               CUPTI_DRIVER_TRACE_CBID_cuCtxDestroy, CUPTI_DRIVER_TRACE_CBID_cuCtxDestroy_v2,
                               CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz,
                               CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz,
                               CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel, CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz})
        cuptiEnableCallback(1, sub, CUPTI_CB_DOMAIN_DRIVER_API, c);
    cuptiEnableCallback(1, sub, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaProfilerStart_v4000);
    cuptiEnableCallback(1, sub, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaProfilerStop_v4000);
    cuptiEnableCallback(1, sub, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaDeviceReset_v3020);
    return 1;
}
