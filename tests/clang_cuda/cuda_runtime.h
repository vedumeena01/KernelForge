// TEST ONLY. Just enough declarations for Clang's CUDA frontend to compile src/gpu.cu to
// PTX without the NVIDIA toolkit. It checks syntax, attributes and device code generation.
// It is not NVCC, links nothing and runs nothing.
#pragma once
#include <cstddef>
#include <cstdlib>
#define CUDART_VERSION 0
#define __CUDACC_VER_MAJOR__ 0
#define __CUDACC_VER_MINOR__ 0
#define __global__ __attribute__((global))
#define __device__ __attribute__((device))
#define __host__ __attribute__((host))
#define __shared__ __attribute__((shared))
struct dim3 { unsigned x,y,z; __host__ __device__ constexpr dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c) {} };
#define KF_SREG(kind,axis) __declspec(property(get=get_##axis)) unsigned axis; \
    __device__ static unsigned get_##axis() { return __nvvm_read_ptx_sreg_##kind##_##axis(); }
struct KfThread { KF_SREG(tid,x) KF_SREG(tid,y) };
struct KfBlock { KF_SREG(ctaid,x) KF_SREG(ctaid,y) };
extern const __device__ __attribute__((weak)) KfThread threadIdx;
extern const __device__ __attribute__((weak)) KfBlock blockIdx;
__device__ inline float __shfl_down_sync(unsigned mask,float v,int delta) { return __nvvm_shfl_sync_down_f32(mask,v,delta,31); }
enum cudaError_t { cudaSuccess=0,cudaErrorMemoryAllocation=2 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice=1,cudaMemcpyDeviceToHost=2 };
struct cudaDeviceProp { char name[256]; int major,minor; };
typedef struct CUevent_st* cudaEvent_t;
typedef struct CUstream_st* cudaStream_t;
extern "C" {
unsigned __cudaPushCallConfiguration(dim3,dim3,size_t=0,cudaStream_t=0);
unsigned cudaConfigureCall(dim3,dim3,size_t=0,cudaStream_t=0);
cudaError_t cudaLaunchKernel(const void*,dim3,dim3,void**,size_t,cudaStream_t);
const char* cudaGetErrorString(cudaError_t);
cudaError_t cudaGetLastError();
cudaError_t cudaSetDevice(int);
cudaError_t cudaDriverGetVersion(int*);
cudaError_t cudaMemGetInfo(size_t*,size_t*);
cudaError_t cudaFree(void*);
cudaError_t cudaMemset(void*,int,size_t);
cudaError_t cudaMemcpyAsync(void*,const void*,size_t,cudaMemcpyKind,cudaStream_t=0);
cudaError_t cudaStreamSynchronize(cudaStream_t);
cudaError_t cudaEventCreate(cudaEvent_t*);
cudaError_t cudaEventDestroy(cudaEvent_t);
cudaError_t cudaEventRecord(cudaEvent_t,cudaStream_t=0);
cudaError_t cudaEventSynchronize(cudaEvent_t);
cudaError_t cudaEventElapsedTime(float*,cudaEvent_t,cudaEvent_t);
}
cudaError_t cudaGetDeviceProperties(cudaDeviceProp*,int);
template<class T> cudaError_t cudaMalloc(T**,size_t);
