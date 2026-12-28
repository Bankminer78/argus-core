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

int main(int argc, char** argv) {
    std::string mode = "range";
    std::string filt;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--pm")) mode = "pm";
        else if (!strcmp(argv[i], "--range")) mode = "range";
        else filt = argv[i];
    }
    cuInit(0);
    CUdevice dev = 0; cuDeviceGet(&dev, 0);
    CUcontext ctx = nullptr; cuDevicePrimaryCtxRetain(&ctx, dev); cuCtxSetCurrent(ctx);

    CUpti_Profiler_Initialize_Params pi = {CUpti_Profiler_Initialize_Params_STRUCT_SIZE};
    if (cuptiProfilerInitialize(&pi) != CUPTI_SUCCESS) { fprintf(stderr, "cuptiProfilerInitialize failed\n"); return 1; }
    CUpti_Device_GetChipName_Params cn = {CUpti_Device_GetChipName_Params_STRUCT_SIZE}; cn.deviceIndex = 0;
    cuptiDeviceGetChipName(&cn);

    std::vector<uint8_t> avail;
    if (mode == "pm") {
        CUpti_PmSampling_GetCounterAvailability_Params ca = {CUpti_PmSampling_GetCounterAvailability_Params_STRUCT_SIZE};
        ca.deviceIndex = 0; cuptiPmSamplingGetCounterAvailability(&ca);
        avail.resize(ca.counterAvailabilityImageSize); ca.pCounterAvailabilityImage = avail.data();
        cuptiPmSamplingGetCounterAvailability(&ca);
    } else {
        CUpti_Profiler_GetCounterAvailability_Params ca = {CUpti_Profiler_GetCounterAvailability_Params_STRUCT_SIZE};
        ca.ctx = ctx; cuptiProfilerGetCounterAvailability(&ca);
        avail.resize(ca.counterAvailabilityImageSize); ca.pCounterAvailabilityImage = avail.data();
        cuptiProfilerGetCounterAvailability(&ca);
    }

    CUpti_Profiler_Host_Initialize_Params hi = {CUpti_Profiler_Host_Initialize_Params_STRUCT_SIZE};
    hi.profilerType = (mode == "pm") ? CUPTI_PROFILER_TYPE_PM_SAMPLING : CUPTI_PROFILER_TYPE_RANGE_PROFILER;
    hi.pChipName = cn.pChipName;
    hi.pCounterAvailabilityImage = avail.data();
    if (cuptiProfilerHostInitialize(&hi) != CUPTI_SUCCESS) { fprintf(stderr, "HostInitialize failed\n"); return 1; }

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
