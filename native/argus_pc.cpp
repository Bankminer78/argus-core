// argus_pc.cpp -- Minimal CUPTI PC Sampling injector (Hopper sm_90 + Blackwell sm_100/sm_120).
// Works alone (ground-truth pc_r<N>.csv + launches.jsonl) or with LD_PRELOAD=libargus_tap.so
// (full raw 32-byte PMA stream preserving joint SM x warp_slot x PC x stall x local order).
//
// Env:
//   ARGUS_OUT         output directory (default: /tmp/argus_out)
//   ARGUS_TAG         prefix (default: cap)
//   ARGUS_PERIOD      log2(SM cycles), 5..31 (default: 8 => 256 cycles)
//   ARGUS_KERNEL      optional kernel name substring filter
//   ARGUS_SKIP        launches to skip (default: 0)
//   ARGUS_MAX_RANGES  max launches to sample (default: 256; 0 = unlimited)
//   ARGUS_PROF_GATED  1 = only inside cudaProfilerStart/Stop (default: 0)
//   ARGUS_HWBUF_MB    PMA hardware buffer MB (default: 512)
#include <cuda.h>
#include <cupti.h>
#include <cupti_pcsampling.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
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

static std::string g_dir, g_tag, g_kernel, g_cur_kname;
static int g_period = 8, g_skip = 0, g_max = 256, g_seen = 0, g_cap = 0, g_cur_idx = -1, g_sm_present = 0;
static bool g_ok = false, g_gated = false, g_active = true, g_in_range = false, g_warned_max = false;
static CUcontext g_ctx = nullptr;
static std::vector<std::string> g_reason;
static std::chrono::steady_clock::time_point g_t0;
static FILE* g_launchf = nullptr;

static void tap_mark(const char* fmt, int idx, int period, unsigned long long tot) {
    static void (*fn)(const char*) = (void (*)(const char*))dlsym(RTLD_DEFAULT, "argus_tap_mark");
    if (!fn) return;
    char buf[256];
    snprintf(buf, sizeof buf, fmt, idx, period, tot);
    fn(buf);
}

static bool pc_setup(CUcontext ctx) {
    g_ctx = ctx;
    mkdir(g_dir.c_str(), 0755);
    CUdevice cur_dev = 0;
    if (cuCtxGetDevice(&cur_dev) == CUDA_SUCCESS)
        cuDeviceGetAttribute(&g_sm_present, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, cur_dev);
    CUpti_PCSamplingEnableParams e = {CUpti_PCSamplingEnableParamsSize}; e.ctx = ctx;
    CUptiResult er = cuptiPCSamplingEnable(&e);
    if (er != CUPTI_SUCCESS) {
        const char* es = "?"; cuptiGetResultString(er, &es);
        fprintf(stderr, "[argus-pc] cuptiPCSamplingEnable failed: %s (%d)%s\n", es, (int)er,
                er == CUPTI_ERROR_INSUFFICIENT_PRIVILEGES ? " — run with sudo or set NVreg_RestrictProfilingToAdminUsers=0" : "");
        return false;
    }

    size_t n = 0;
    CUpti_PCSamplingGetNumStallReasonsParams nr = {CUpti_PCSamplingGetNumStallReasonsParamsSize};
    nr.ctx = ctx; nr.numStallReasons = &n;
    if (cuptiPCSamplingGetNumStallReasons(&nr) != CUPTI_SUCCESS) return false;

    std::vector<uint32_t> idx(n);
    std::vector<char*> nm(n);
    for (auto& p : nm) p = (char*)calloc(CUPTI_STALL_REASON_STRING_SIZE, 1);
    CUpti_PCSamplingGetStallReasonsParams gr = {CUpti_PCSamplingGetStallReasonsParamsSize};
    gr.ctx = ctx; gr.numStallReasons = n; gr.stallReasonIndex = idx.data(); gr.stallReasons = nm.data();
    if (cuptiPCSamplingGetStallReasons(&gr) != CUPTI_SUCCESS) return false;

    uint32_t mx = 0;
    for (auto i : idx) if (i > mx) mx = i;
    g_reason.assign(mx + 1, "");
    for (size_t i = 0; i < n; ++i) { g_reason[idx[i]] = nm[i]; free(nm[i]); }

    static std::vector<CUpti_PCSamplingPCData> bpcs(8192);
    static std::vector<CUpti_PCSamplingStallReason> brs;
    brs.assign(8192 * g_reason.size(), {});
    for (size_t i = 0; i < bpcs.size(); ++i) {
        bpcs[i].size = sizeof(CUpti_PCSamplingPCData);
        bpcs[i].stallReason = &brs[i * g_reason.size()];
        bpcs[i].stallReasonCount = g_reason.size();
    }
    static CUpti_PCSamplingData bdata = {};
    bdata.size = sizeof(bdata); bdata.collectNumPcs = bpcs.size(); bdata.pPcData = bpcs.data();

    CUpti_PCSamplingConfigurationInfo c[8] = {};
    c[0].attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_SAMPLING_PERIOD;
    c[0].attributeData.samplingPeriodData.samplingPeriod = g_period;
    c[1].attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_COLLECTION_MODE;
    c[1].attributeData.collectionModeData.collectionMode = CUPTI_PC_SAMPLING_COLLECTION_MODE_KERNEL_SERIALIZED;
    c[2].attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_ENABLE_START_STOP_CONTROL;
    c[2].attributeData.enableStartStopControlData.enableStartStopControl = 1;
    c[3].attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_HARDWARE_BUFFER_SIZE;
    c[3].attributeData.hardwareBufferSizeData.hardwareBufferSize = (size_t)atoll(env("ARGUS_HWBUF_MB", "512").c_str()) << 20;
    c[4].attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_SCRATCH_BUFFER_SIZE;
    c[4].attributeData.scratchBufferSizeData.scratchBufferSize = 16ull << 20;
    c[5].attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_WORKER_THREAD_PERIODIC_SLEEP_SPAN;
    c[5].attributeData.workerThreadPeriodicSleepSpanData.workerThreadPeriodicSleepSpan = 1;
    c[6].attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_OUTPUT_DATA_FORMAT;
    c[6].attributeData.outputDataFormatData.outputDataFormat = CUPTI_PC_SAMPLING_OUTPUT_DATA_FORMAT_PARSED;
    c[7].attributeType = CUPTI_PC_SAMPLING_CONFIGURATION_ATTR_TYPE_SAMPLING_DATA_BUFFER;
    c[7].attributeData.samplingDataBufferData.samplingDataBuffer = &bdata;

    CUpti_PCSamplingConfigurationInfoParams cp = {CUpti_PCSamplingConfigurationInfoParamsSize};
    cp.ctx = ctx; cp.numAttributes = 8; cp.pPCSamplingConfigurationInfo = c;
    if (cuptiPCSamplingSetConfigurationAttribute(&cp) != CUPTI_SUCCESS) return false;

    char lp[512];
    snprintf(lp, sizeof lp, "%s/%s_launches.jsonl", g_dir.c_str(), g_tag.c_str());
    g_launchf = fopen(lp, "a");
    tap_mark("gate=1 range=%d period=%d total=%llu", -1, g_period, 0);
    return true;
}

static void pc_stop_and_write(int idx, const std::string& kn, double wall_us) {
    CUpti_PCSamplingStopParams sp = {CUpti_PCSamplingStopParamsSize}; sp.ctx = g_ctx;
    cuptiPCSamplingStop(&sp);

    char path[512];
    snprintf(path, sizeof path, "%s/%s_pc_r%d.csv", g_dir.c_str(), g_tag.c_str(), idx);
    FILE* f = fopen(path, "w");
    if (!f) return;
    fprintf(f, "pc_offset,reason,samples,crc,func\n");

    const size_t NPC = 8192, NR = g_reason.size();
    std::vector<CUpti_PCSamplingPCData> pcs(NPC);
    std::vector<CUpti_PCSamplingStallReason> rs(NPC * NR);
    unsigned long long tot = 0, drop = 0; int full = 0;
    CUpti_PCSamplingData d = {}; d.size = sizeof(d); d.collectNumPcs = NPC; d.pPcData = pcs.data();
    do {
        for (size_t i = 0; i < NPC; ++i) {
            pcs[i].size = sizeof(CUpti_PCSamplingPCData);
            pcs[i].stallReason = &rs[i * NR];
            pcs[i].stallReasonCount = NR;
        }
        CUpti_PCSamplingGetDataParams gd = {CUpti_PCSamplingGetDataParamsSize};
        gd.ctx = g_ctx; gd.pcSamplingData = &d;
        if (cuptiPCSamplingGetData(&gd) != CUPTI_SUCCESS) break;
        tot += d.totalSamples; drop += d.droppedSamples; full |= d.hardwareBufferFull;
        for (size_t i = 0; i < d.totalNumPcs; ++i)
            for (size_t k = 0; k < pcs[i].stallReasonCount; ++k)
                if (pcs[i].stallReason[k].samples)
                    fprintf(f, "%llu,%s,%u,%llx,%s\n",
                            (unsigned long long)pcs[i].pcOffset,
                            g_reason[pcs[i].stallReason[k].pcSamplingStallReasonIndex].c_str(),
                            pcs[i].stallReason[k].samples,
                            (unsigned long long)pcs[i].cubinCrc,
                            pcs[i].functionName ? pcs[i].functionName : "?");
    } while (d.remainingNumPcs > 0);
    fclose(f);

    tap_mark("stop range=%d period=%d total=%llu", idx, g_period, tot);
    if (g_launchf) {
        fprintf(g_launchf, "{\"kind\":\"pc\",\"range\":%d,\"kernel\":\"%s\",\"period\":%d,\"cycles\":%llu,\"samples\":%llu,\"dropped\":%llu,\"hwfull\":%d,\"wall_us\":%.1f,\"num_sms_present\":%d,\"csv\":\"%s\"}\n",
                idx, kn.c_str(), g_period, 1ull << g_period, tot, drop, full, wall_us, g_sm_present, path);
        fflush(g_launchf);
    }
    fprintf(stderr, "[argus-pc] range=%d kernel=%s period=%d samples=%llu dropped=%llu wall_us=%.1f\n",
            idx, kn.c_str(), g_period, tot, drop, wall_us);
}

static const char* kname(const CUpti_CallbackData* cb, CUfunction fn) {
    if (cb->symbolName && *cb->symbolName) return cb->symbolName;
    const char* n = nullptr;
    if (cuFuncGetName(&n, fn) != CUDA_SUCCESS || !n) cuKernelGetName(&n, (CUkernel)fn);
    return n ? n : "?";
}

static void CUPTIAPI on_cb(void*, CUpti_CallbackDomain dom, CUpti_CallbackId id, const void* data) {
    if (dom == CUPTI_CB_DOMAIN_RESOURCE) {
        auto* rd = (const CUpti_ResourceData*)data;
        if (id == CUPTI_CBID_RESOURCE_CONTEXT_CREATED) {
            if (!g_ctx) g_ok = pc_setup(rd->context);
        } else if (id == CUPTI_CBID_RESOURCE_MODULE_LOADED && rd && rd->resourceDescriptor) {
            auto* md = (const CUpti_ModuleResourceData*)rd->resourceDescriptor;
            if (md->pCubin && md->cubinSize > 0) {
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
            if (id == CUPTI_RUNTIME_TRACE_CBID_cudaProfilerStart_v4000) g_active = true;
            else if (id == CUPTI_RUNTIME_TRACE_CBID_cudaProfilerStop_v4000) g_active = false;
        }
        return;
    }
    if (dom != CUPTI_CB_DOMAIN_DRIVER_API) return;
    auto* cb = (const CUpti_CallbackData*)data;
    if (id == CUPTI_DRIVER_TRACE_CBID_cuProfilerStart) { if (cb->callbackSite == CUPTI_API_ENTER) g_active = true; return; }
    if (id == CUPTI_DRIVER_TRACE_CBID_cuProfilerStop)  { if (cb->callbackSite == CUPTI_API_ENTER) g_active = false; return; }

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
        if (!g_ctx) { CUcontext cur = nullptr; cuCtxGetCurrent(&cur); if (cur) g_ok = pc_setup(cur); }
        int idx = g_seen++;
        g_in_range = false;
        if (!g_ok || idx < g_skip) return;
        if (g_max > 0 && g_cap >= g_max) {
            if (!g_warned_max) {
                g_warned_max = true;
                fprintf(stderr, "[argus-pc] WARNING: ARGUS_MAX_RANGES=%d reached; skipping remaining launches (pass --max-ranges 0 for unlimited)\n", g_max);
            }
            return;
        }
        cuCtxSynchronize();
        int fidx = alloc_global_range_idx(g_dir, g_tag, idx);
        tap_mark("start range=%d period=%d total=%llu", fidx, g_period, 0);
        CUpti_PCSamplingStartParams p = {CUpti_PCSamplingStartParamsSize}; p.ctx = g_ctx;
        if (cuptiPCSamplingStart(&p) == CUPTI_SUCCESS) {
            g_in_range = true; g_cur_idx = fidx; g_cur_kname = kn; g_cap++;
            g_t0 = std::chrono::steady_clock::now();
        } else {
            tap_mark("stop range=%d period=%d total=%llu", fidx, g_period, 0);
        }
    } else if (g_in_range) {
        cuCtxSynchronize();
        double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - g_t0).count();
        pc_stop_and_write(g_cur_idx, g_cur_kname, us);
        g_in_range = false;
    }
}

extern "C" int InitializeInjection(void) {
    g_dir = env("ARGUS_OUT", "/tmp/argus_out");
    g_tag = env("ARGUS_TAG", "cap");
    g_kernel = env("ARGUS_KERNEL", "");
    g_period = atoi(env("ARGUS_PERIOD", "8").c_str());
    g_skip = atoi(env("ARGUS_SKIP", "0").c_str());
    g_max = atoi(env("ARGUS_MAX_RANGES", "256").c_str());
    g_gated = atoi(env("ARGUS_PROF_GATED", "0").c_str()) != 0;
    g_active = !g_gated;

    CUpti_SubscriberHandle sub;
    if (cuptiSubscribe(&sub, (CUpti_CallbackFunc)on_cb, nullptr) != CUPTI_SUCCESS) return 0;
    cuptiEnableCallback(1, sub, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_CONTEXT_CREATED);
    cuptiEnableCallback(1, sub, CUPTI_CB_DOMAIN_RESOURCE, CUPTI_CBID_RESOURCE_MODULE_LOADED);
    for (CUpti_CallbackId c : {CUPTI_DRIVER_TRACE_CBID_cuProfilerStart, CUPTI_DRIVER_TRACE_CBID_cuProfilerStop,
                               CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz,
                               CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz,
                               CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel, CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz})
        cuptiEnableCallback(1, sub, CUPTI_CB_DOMAIN_DRIVER_API, c);
    cuptiEnableCallback(1, sub, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaProfilerStart_v4000);
    cuptiEnableCallback(1, sub, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaProfilerStop_v4000);
    return 1;
}
