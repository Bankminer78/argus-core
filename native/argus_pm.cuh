// argus_pm.cuh -- Zero-dependency device header for live in-kernel %pm0..%pm7 & hardware clock reads.
// Pair with LD_PRELOAD=libargus_rm.so (alone or simultaneously with CUPTI PC sampling!).
// PM0..PM3 read the local SMSP; PM4..PM7 read the SM (Bank B).
#pragma once
#include <stdint.h>

__device__ __forceinline__ uint32_t argus_smid()        { uint32_t r; asm volatile("mov.u32 %0, %%smid;"        : "=r"(r)); return r; }
__device__ __forceinline__ uint32_t argus_warpid()      { uint32_t r; asm volatile("mov.u32 %0, %%warpid;"      : "=r"(r)); return r; }
__device__ __forceinline__ uint32_t argus_clock32()     { uint32_t r; asm volatile("mov.u32 %0, %%clock;"       : "=r"(r)); return r; }
__device__ __forceinline__ uint64_t argus_clock64()     { uint64_t r; asm volatile("mov.u64 %0, %%clock64;"     : "=l"(r)); return r; }
__device__ __forceinline__ uint64_t argus_globaltimer() { uint64_t r; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(r)); return r; }

template <int K>
__device__ __forceinline__ uint32_t argus_pm() {
    uint32_t r = 0;
    if constexpr (K == 0) asm volatile("mov.u32 %0, %%pm0;" : "=r"(r));
    else if constexpr (K == 1) asm volatile("mov.u32 %0, %%pm1;" : "=r"(r));
    else if constexpr (K == 2) asm volatile("mov.u32 %0, %%pm2;" : "=r"(r));
    else if constexpr (K == 3) asm volatile("mov.u32 %0, %%pm3;" : "=r"(r));
    else if constexpr (K == 4) asm volatile("mov.u32 %0, %%pm4;" : "=r"(r));
    else if constexpr (K == 5) asm volatile("mov.u32 %0, %%pm5;" : "=r"(r));
    else if constexpr (K == 6) asm volatile("mov.u32 %0, %%pm6;" : "=r"(r));
    else if constexpr (K == 7) asm volatile("mov.u32 %0, %%pm7;" : "=r"(r));
    return r;
}

// 32-byte aligned device-side op-boundary marker record for slicing a single persistent
// launch into per-SM ops (joinable directly with 32 ns PM waveforms and PC samples via sm_id / t_ns).
struct alignas(16) ArgusOpMark {
    uint32_t sm_id;
    uint32_t op_id;
    uint64_t t_ns;
    uint32_t pm0;
    uint32_t pm1;
    uint32_t pm2;
    uint32_t pm3;
};

__device__ __forceinline__ void argus_mark_op(ArgusOpMark* ring, uint32_t idx, uint32_t op_id) {
    ring[idx] = {argus_smid(), op_id, argus_globaltimer(),
                 argus_pm<0>(), argus_pm<1>(), argus_pm<2>(), argus_pm<3>()};
}

// 2-instruction lightweight variant when %pm0..3 reads are not needed.
__device__ __forceinline__ void argus_mark_op_fast(ArgusOpMark* ring, uint32_t idx, uint32_t op_id) {
    ring[idx] = {argus_smid(), op_id, argus_globaltimer(), 0u, 0u, 0u, 0u};
}
