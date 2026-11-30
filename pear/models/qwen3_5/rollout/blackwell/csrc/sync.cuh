// The kernels' ordering with other grids: programmatic dependent launch on this GPU, and the system-scope release and
// acquire of the flags the two tensor-parallel GPUs exchange over NVLink.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>

namespace {

// Programmatic Dependent Launch (PDL) is disabled on B200 (sm_100):
// Under colocated GPU context-switching, allowing secondary kernels with programmaticStreamSerializationAllowed=1
// to tail-overlap draining primary kernels lets stream_gemm<kPartials, PAIR=true> execute tcgen05.alloc.cta_group::2
// (before pdl_wait) while sg_swiglu CTAs still hold TMEM prior to tc_dealloc, deadlocking the GPU pair in ar_norm.
__device__ __forceinline__ void pdl_wait() {}

__device__ __forceinline__ void pdl_launch_next() {}

__device__ __forceinline__ uint32_t ld_acquire_sys(const uint32_t* p) {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}

__device__ __forceinline__ void st_release_sys(uint32_t* p, uint32_t v) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}

}  // namespace
