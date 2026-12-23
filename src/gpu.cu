#include <cuda_runtime.h>
#include "core.hpp"
#include <cstdio>

namespace kf {
namespace {
void check(cudaError_t err,const char* call) {
    if(err==cudaSuccess) return;
    string message=string(call)+" - "+cudaGetErrorString(err);
    if(err==cudaErrorMemoryAllocation) throw Skip(message);
    throw std::runtime_error(message);
}
#define CUDA(call) check((call),#call)
void cleanup(cudaError_t err) {
    if(err!=cudaSuccess) std::fprintf(stderr,"CUDA cleanup failed: %s\n",cudaGetErrorString(err));
}
struct Buffer {
    float* p=nullptr;
    explicit Buffer(size_t n) { if(n) CUDA(cudaMalloc(&p,n*sizeof(float))); }
    Buffer(const Buffer&)=delete;
    ~Buffer() { if(p) cleanup(cudaFree(p)); }
};
struct Event {
    cudaEvent_t e;
    Event() { CUDA(cudaEventCreate(&e)); }
    Event(const Event&)=delete;
    ~Event() { cleanup(cudaEventDestroy(e)); }
    void record() { CUDA(cudaEventRecord(e,0)); }
    double since(Event& start) {
        float ms=0;
        CUDA(cudaEventElapsedTime(&ms,start.e,e));
        return ms;
    }
};

// Flatten the tile grid so tall matrices are not limited by gridDim.y.
template<int T,bool shared>
__global__ void gemm(const float* a,const float* b,float* c,int m,int n,int k) {
    int x=threadIdx.x,y=threadIdx.y,cols=(n+T-1)/T;
    int i=(blockIdx.x/cols)*T+y,j=(blockIdx.x%cols)*T+x;
    float acc=0;
    if constexpr(shared) {
        __shared__ float left[T][T],right[T][T];
        for(int base=0;base<k;base+=T) {
            left[y][x]=(i<m && base+x<k)?a[i*k+base+x]:0;
            right[y][x]=(base+y<k && j<n)?b[(base+y)*n+j]:0;
            __syncthreads();
            for(int t=0;t<T;++t) acc+=left[y][t]*right[t][x];
            __syncthreads();
        }
    } else if(i<m && j<n) {
        for(int t=0;t<k;++t) acc+=a[i*k+t]*b[t*n+j];
    }
    if(i<m && j<n) c[i*n+j]=acc;
}

template<int T,int pad>
__global__ void transpose(const float* a,float* c,int m,int n) {
    int x=threadIdx.x,y=threadIdx.y,cols=(n+T-1)/T;
    int r=(blockIdx.x/cols)*T,s=(blockIdx.x%cols)*T;
    if constexpr(pad<0) {
        if(r+y<m && s+x<n) c[(s+x)*m+r+y]=a[(r+y)*n+s+x];
    } else {
        __shared__ float tile[T][T+pad];
        if(r+y<m && s+x<n) tile[y][x]=a[(r+y)*n+s+x];
        __syncthreads();
        if(s+y<n && r+x<m) c[(s+y)*m+r+x]=tile[x][y];
    }
}

__device__ float warpSum(float v) {
    for(int delta=16;delta;delta/=2)
        v+=__shfl_down_sync(0xffffffffu,v,delta);
    return v;
}
template<bool shuffle>
__global__ void partial(const float* a,float* c,int n) {
    __shared__ float sums[256];
    int t=threadIdx.x,i=blockIdx.x*256+t;
    float v=i<n?a[i]:0;
    if constexpr(shuffle) {
        v=warpSum(v);
        if(t%32==0) sums[t/32]=v;
        __syncthreads();
        if(t<32) {
            v=warpSum(t<8?sums[t]:0.f);
            if(t==0) c[blockIdx.x]=v;
        }
    } else {
        sums[t]=v;
        __syncthreads();
        for(int step=128;step;step/=2) {
            if(t<step) sums[t]+=sums[t+step];
            __syncthreads();
        }
        if(t==0) c[blockIdx.x]=sums[0];
    }
}
enum Action { scale,add,fused,copyData };
template<Action mode>
__global__ void element(const float* a,const float* b,float* c,int n) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i>=n) return;
    if constexpr(mode==scale) c[i]=2*a[i];
    if constexpr(mode==add) c[i]=a[i]+b[i];
    if constexpr(mode==fused) c[i]=2*a[i]+b[i];
    if constexpr(mode==copyData) c[i]=a[i];
}
void launch(const Case& q,float* a,float* b,float* c,float* tmp,float* alt) {
    int m=int(q.m),n=int(q.n),k=int(q.k);
    auto grid=[=](int t){return ((m+t-1)/t)*((n+t-1)/t);};
    int blocks=(n+255)/256;
    const auto& v=q.variant;
    if(q.op=="matmul") {
        if(v=="naive") gemm<16,false><<<grid(16),dim3(16,16)>>>(a,b,c,m,n,k);
        else if(v=="tiled") gemm<16,true><<<grid(16),dim3(16,16)>>>(a,b,c,m,n,k);
        else gemm<32,true><<<grid(32),dim3(32,32)>>>(a,b,c,m,n,k);
    } else if(q.op=="transpose") {
        if(v=="copy") element<copyData><<<(m*n+255)/256,256>>>(a,b,c,m*n);
        else if(v=="naive") transpose<16,-1><<<grid(16),dim3(16,16)>>>(a,c,m,n);
        else if(v=="tiled16") transpose<16,0><<<grid(16),dim3(16,16)>>>(a,c,m,n);
        else if(v=="padded16") transpose<16,1><<<grid(16),dim3(16,16)>>>(a,c,m,n);
        else if(v=="tiled") transpose<32,0><<<grid(32),dim3(32,32)>>>(a,c,m,n);
        else transpose<32,1><<<grid(32),dim3(32,32)>>>(a,c,m,n);
    } else if(q.op=="reduce") {
        do {
            blocks=(n+255)/256;
            float* dest=blocks==1?c:tmp;
            if(v=="warp") partial<true><<<blocks,256>>>(a,dest,n);
            else partial<false><<<blocks,256>>>(a,dest,n);
            CUDA(cudaGetLastError());
            a=dest;
            std::swap(tmp,alt);
            n=blocks;
        } while(n>1);
        return;
    } else if(v=="unfused") {
        element<scale><<<blocks,256>>>(a,b,tmp,n);
        CUDA(cudaGetLastError());
        element<add><<<blocks,256>>>(tmp,b,c,n);
    } else element<fused><<<blocks,256>>>(a,b,c,n);
    CUDA(cudaGetLastError());
}
}
Device device() {
    CUDA(cudaSetDevice(0));
    cudaDeviceProp p{};
    CUDA(cudaGetDeviceProperties(&p,0));
    int driver;
    CUDA(cudaDriverGetVersion(&driver));
    using std::to_string;
    return {p.name,to_string(driver),to_string(CUDART_VERSION),
        to_string(p.major)+"."+to_string(p.minor),
        " + NVCC "+to_string(__CUDACC_VER_MAJOR__)+"."+to_string(__CUDACC_VER_MINOR__)};
}
void gpu(const Case& q,const Data& a,const Data& b,Data& out,const Data& ref,
         int count,int warm,Samples& s) {
    // Allocate scratch only when a launch writes it: one block (n<=256) goes straight to the
    // output, and unused allocations would be reported by initcheck --track-unused-memory.
    auto partials=[](size_t n){return n>256?(n+255)/256:size_t(0);};
    size_t first=q.op=="reduce"?partials(q.n):q.variant=="unfused"?q.n:0;
    size_t second=q.op=="reduce"?partials(first):0;
    size_t available,total;
    CUDA(cudaMemGetInfo(&available,&total));
    if((q.a+q.b+q.c+first+second)*sizeof(float)>available)
        throw Skip("insufficient CUDA memory");
    Buffer x(q.a),y(q.b),z(q.c),tmp(first),alt(second);
    Event start,uploaded,computed,done;
    s.upload.reserve(count); s.download.reserve(count); s.total.reserve(count);
    for(int i=-warm;i<count;++i) {
        CUDA(cudaMemset(z.p,0xff,q.c*sizeof(float)));
        CUDA(cudaStreamSynchronize(0));
        auto begin=Clock::now();
        start.record();
        CUDA(cudaMemcpyAsync(x.p,a.data(),q.a*sizeof(float),cudaMemcpyHostToDevice,0));
        if(q.b) CUDA(cudaMemcpyAsync(y.p,b.data(),q.b*sizeof(float),cudaMemcpyHostToDevice,0));
        uploaded.record();
        launch(q,x.p,y.p,z.p,tmp.p,alt.p);
        computed.record();
        CUDA(cudaMemcpyAsync(out.data(),z.p,q.c*sizeof(float),cudaMemcpyDeviceToHost,0));
        done.record();
        CUDA(cudaEventSynchronize(done.e));
        auto end=Clock::now();
        verify(q,ref,out);
        if(i>=0) {
            s.total.push_back(std::chrono::duration<double,std::milli>(end-begin).count());
            s.upload.push_back(uploaded.since(start));
            s.compute.push_back(computed.since(uploaded));
            s.download.push_back(done.since(computed));
        }
    }
}
}
