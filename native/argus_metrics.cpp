// argus_metrics.cpp -- Lists all available CUPTI metrics on the live GPU (pm or range mode).
#include <cupti_target.h>
#include <cuda.h>
#include <cupti.h>
#include <cupti_profiler_target.h>
#include <cupti_profiler_host.h>
#include <cupti_pmsampling.h>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static int fail_cupti(const char* what, CUptiResult r) {
    const char* s = "?";
    cuptiGetResultString(r, &s);
    fprintf(stderr, "[argus-metrics] %s failed: %s (%d)\n", what, s, (int)r);
    return (r == CUPTI_ERROR_INSUFFICIENT_PRIVILEGES) ? 120 : 1;
}

int main(int argc, char** argv) {
    std::string mode = "range";
    std::string filt;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--pm")) mode = "pm";
        else if (!strcmp(argv[i], "--range")) mode = "range";
        else filt = argv[i];
    }
    if (cuInit(0) != CUDA_SUCCESS) { fprintf(stderr, "[argus-metrics] cuInit failed\n"); return 1; }
    CUdevice dev = 0;
    if (cuDeviceGet(&dev, 0) != CUDA_SUCCESS) { fprintf(stderr, "[argus-metrics] cuDeviceGet(0) failed\n"); return 1; }
    CUcontext ctx = nullptr;
    if (cuDevicePrimaryCtxRetain(&ctx, dev) != CUDA_SUCCESS || cuCtxSetCurrent(ctx) != CUDA_SUCCESS) {
        fprintf(stderr, "[argus-metrics] failed to create CUDA context\n");
        return 1;
    }

    CUpti_Profiler_Initialize_Params pi = {CUpti_Profiler_Initialize_Params_STRUCT_SIZE};
    CUptiResult r = cuptiProfilerInitialize(&pi);
    if (r != CUPTI_SUCCESS) return fail_cupti("cuptiProfilerInitialize", r);

    CUpti_Device_GetChipName_Params cn = {CUpti_Device_GetChipName_Params_STRUCT_SIZE};
    cn.deviceIndex = 0;
    r = cuptiDeviceGetChipName(&cn);
    if (r != CUPTI_SUCCESS) return fail_cupti("cuptiDeviceGetChipName", r);

    std::vector<uint8_t> avail;
    if (mode == "pm") {
        CUpti_PmSampling_GetCounterAvailability_Params ca = {CUpti_PmSampling_GetCounterAvailability_Params_STRUCT_SIZE};
        ca.deviceIndex = 0;
        r = cuptiPmSamplingGetCounterAvailability(&ca);
        if (r != CUPTI_SUCCESS) return fail_cupti("cuptiPmSamplingGetCounterAvailability", r);
        avail.resize(ca.counterAvailabilityImageSize);
        ca.pCounterAvailabilityImage = avail.data();
        r = cuptiPmSamplingGetCounterAvailability(&ca);
        if (r != CUPTI_SUCCESS) return fail_cupti("cuptiPmSamplingGetCounterAvailability", r);
    } else {
        CUpti_Profiler_GetCounterAvailability_Params ca = {CUpti_Profiler_GetCounterAvailability_Params_STRUCT_SIZE};
        ca.ctx = ctx;
        r = cuptiProfilerGetCounterAvailability(&ca);
        if (r != CUPTI_SUCCESS) return fail_cupti("cuptiProfilerGetCounterAvailability", r);
        avail.resize(ca.counterAvailabilityImageSize);
        ca.pCounterAvailabilityImage = avail.data();
        r = cuptiProfilerGetCounterAvailability(&ca);
        if (r != CUPTI_SUCCESS) return fail_cupti("cuptiProfilerGetCounterAvailability", r);
    }

    CUpti_Profiler_Host_Initialize_Params hi = {CUpti_Profiler_Host_Initialize_Params_STRUCT_SIZE};
    hi.profilerType = (mode == "pm") ? CUPTI_PROFILER_TYPE_PM_SAMPLING : CUPTI_PROFILER_TYPE_RANGE_PROFILER;
    hi.pChipName = cn.pChipName;
    hi.pCounterAvailabilityImage = avail.data();
    r = cuptiProfilerHostInitialize(&hi);
    if (r != CUPTI_SUCCESS) return fail_cupti("cuptiProfilerHostInitialize", r);

    for (CUpti_MetricType mt : {CUPTI_METRIC_TYPE_COUNTER, CUPTI_METRIC_TYPE_RATIO, CUPTI_METRIC_TYPE_THROUGHPUT}) {
        CUpti_Profiler_Host_GetBaseMetrics_Params bm = {CUpti_Profiler_Host_GetBaseMetrics_Params_STRUCT_SIZE};
        bm.pHostObject = hi.pHostObject;
        bm.metricType = mt;
        if (cuptiProfilerHostGetBaseMetrics(&bm) == CUPTI_SUCCESS) {
            for (size_t i = 0; i < bm.numMetrics; ++i) {
                const char* name = bm.ppMetricNames[i];
                if (filt.empty() || strstr(name, filt.c_str())) puts(name);
            }
        }
    }
    CUpti_Profiler_Host_Deinitialize_Params de = {CUpti_Profiler_Host_Deinitialize_Params_STRUCT_SIZE};
    de.pHostObject = hi.pHostObject;
    cuptiProfilerHostDeinitialize(&de);
    return 0;
}
