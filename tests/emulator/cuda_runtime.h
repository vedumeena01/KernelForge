// TEST ONLY. A small CUDA execution model for running src/gpu.cu on a CPU.
//
// It executes the real kernel source (rewritten only by translate.py: launch syntax and
// pointer parameter types) with one fiber per CUDA thread. It enforces barrier and shuffle
// semantics and reports: shared-memory races inside a barrier interval, reads of unwritten
// shared or device memory, out-of-bounds accesses, two threads storing the same element,
// barrier divergence, full-mask shuffles with absent lanes, leaks and unused allocations.
//
// It also COUNTS modelled 32-byte sectors and 32-bank shared-memory conflicts per warp.
// Those numbers describe address patterns. They are not profiler data and say nothing
// about time. Event times here are host times of an emulator and mean nothing.
#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <ucontext.h>
#include <utility>
#include <vector>

#define CUDART_VERSION 0
#define __CUDACC_VER_MAJOR__ 0
#define __CUDACC_VER_MINOR__ 0
#define __global__
#define __device__
#define __host__
#define __shared__ static

namespace emu {
[[noreturn]] inline void fault(const std::string& what) {
    // A kernel defect is never recoverable, and must not look like an ordinary failed row.
    std::fflush(stdout);
    std::fprintf(stderr,"EMULATOR FAULT: %s\n",what.c_str());
    std::_Exit(86);
}
struct Uint3 { unsigned x=0,y=0,z=0; };
struct Dim3 {
    unsigned x,y,z;
    Dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c) {}
    size_t count() const { return size_t(x)*y*z; }
};
struct Stats {
    size_t launches=0,blocks=0,warpLoads=0,warpStores=0,loadSectors=0,storeSectors=0;
    size_t sharedOps=0,bankReplays=0,barriers=0;
};
struct Allocation { size_t n; std::vector<char> init; std::vector<int> writer; bool read=false,written=false; };
struct Shared;
enum class State { ready,sync,shuffle,done };
struct Fiber {
    ucontext_t ctx{};
    Uint3 tid;
    State state=State::ready;
    float send=0,receive=0;
    int delta=0;
    size_t shared=0,global=0;          // ordinal of the next access, to group a warp's lanes
};
struct Machine {
    std::map<float*,Allocation> heap;
    std::map<std::string,Stats> stats;
    std::vector<std::unique_ptr<char[]>> stacks;
    std::vector<Fiber> fibers;
    ucontext_t scheduler{};
    std::function<void()> body;
    int current=-1,epoch=0,launchId=0;
    long blockSerial=0;
    Stats* now=nullptr;
    // (warp, ordinal, is store) -> distinct addresses, one map per barrier interval
    std::map<std::pair<int,size_t>,std::set<uintptr_t>> sharedAccess;
    std::map<std::tuple<int,size_t,bool>,std::set<uintptr_t>> globalAccess;
    int allocations=0;
    size_t bytes=0;
    ~Machine() {
        if(!heap.empty()) { std::fprintf(stderr,"EMULATOR FAULT: %zu allocations leaked\n",heap.size()); std::fflush(stderr); std::_Exit(86); }
        if(const char* path=std::getenv("KF_EMU_STATS")) if(std::FILE* f=std::fopen(path,"a")) {
            for(auto& [name,s]:stats)
                std::fprintf(f,"{\"kernel\":\"%s\",\"launches\":%zu,\"blocks\":%zu,\"warp_loads\":%zu,\"warp_stores\":%zu,"
                    "\"load_sectors\":%zu,\"store_sectors\":%zu,\"shared_warp_ops\":%zu,\"bank_replays\":%zu,\"barriers\":%zu}\n",
                    name.c_str(),s.launches,s.blocks,s.warpLoads,s.warpStores,s.loadSectors,s.storeSectors,s.sharedOps,s.bankReplays,s.barriers);
            std::fclose(f);
        }
    }
};
inline Machine& machine() { static Machine m; return m; }
inline Uint3 threadIdx,blockIdx;
inline Dim3 gridDim,blockDim;
constexpr size_t STACK=32*1024;

inline void yield(State s) {
    auto& m=machine(); auto& f=m.fibers[m.current];
    f.state=s;
    swapcontext(&f.ctx,&m.scheduler);
}
inline void entry() {
    auto& m=machine();
    m.body();
    m.fibers[m.current].state=State::done;
    swapcontext(&m.fibers[m.current].ctx,&m.scheduler);
}
// Close a barrier interval: turn grouped addresses into model counts.
inline void settle() {
    auto& m=machine();
    for(auto& [key,addresses]:m.sharedAccess) {
        int bank[32]={},worst=0;
        for(auto a:addresses) worst=std::max(worst,++bank[a/4%32]);
        ++m.now->sharedOps; m.now->bankReplays+=size_t(worst-1);
    }
    for(auto& [key,addresses]:m.globalAccess) {
        std::set<uintptr_t> sectors;
        for(auto a:addresses) sectors.insert(a/32);
        bool store=std::get<2>(key);
        (store?m.now->warpStores:m.now->warpLoads)+=1;
        (store?m.now->storeSectors:m.now->loadSectors)+=sectors.size();
    }
    m.sharedAccess.clear(); m.globalAccess.clear();
    for(auto& f:m.fibers) f.shared=f.global=0;
    ++m.epoch;
}
// __shared__ storage is static: blocks run one at a time and every cell knows its owner block.
struct Shared {
    float v=0; long block=-1; int writeEpoch=-1,writer=-1,readEpoch=-1,reader=-1;
    void touch(bool store) {
        auto& m=machine(); int me=m.current;
        if(m.now==nullptr) fault("shared memory used outside a kernel");
        if(block!=m.blockSerial) {
            if(!store) fault("read of shared memory that this block never wrote");
            block=m.blockSerial; writeEpoch=readEpoch=-1;
        }
        if(writeEpoch==m.epoch && writer!=me) fault(store?"shared-memory write/write race":"shared-memory read/write race");
        if(store && readEpoch==m.epoch && reader!=me) fault("shared-memory read/write race");
        if(store) { writeEpoch=m.epoch; writer=me; }
        else { if(readEpoch!=m.epoch) reader=me; else if(reader!=me) reader=-2; readEpoch=m.epoch; }
        m.sharedAccess[{me/32,m.fibers[me].shared++}].insert(reinterpret_cast<uintptr_t>(this)/sizeof(Shared)*4);
    }
    template<class T,class=std::enable_if_t<std::is_same_v<T,float>>> operator T() const {
        const_cast<Shared*>(this)->touch(false); return v;
    }
    Shared& operator=(float x) { touch(true); v=x; return *this; }
    Shared& operator+=(float x) { float old=float(*this); return *this=old+x; }
    friend float operator*(const Shared& x,const Shared& y) { float l=float(x),r=float(y); return l*r; }
};
inline void global(float* p,long i,bool store) {
    auto& m=machine();
    if(!p) fault("null device pointer dereferenced");
    auto it=m.heap.find(p);
    if(it==m.heap.end()) fault("kernel used a pointer that is not a live device allocation");
    auto& a=it->second;
    if(i<0 || size_t(i)>=a.n) fault("device index "+std::to_string(i)+" outside [0,"+std::to_string(a.n)+")");
    if(store) {
        if(a.writer[i]==m.launchId) fault("element "+std::to_string(i)+" stored twice in one launch");
        a.writer[i]=m.launchId; a.init[i]=1; a.written=true;
    } else {
        if(!a.init[i]) fault("read of uninitialised device element "+std::to_string(i));
        if(a.writer[i]==m.launchId) fault("load of an element stored in the same launch");
        a.read=true;
    }
    // Align the model to the allocation, as cudaMalloc returns at least 256-byte alignment.
    m.globalAccess[{m.current/32,m.fibers[m.current].global++,store}].insert(uintptr_t(i)*4);
}
struct ConstPtr {
    const float* p;
    ConstPtr(const float* q):p(q) {}
    float operator[](long i) const { global(const_cast<float*>(p),i,false); return p[i]; }
};
struct Ptr {
    float* p;
    Ptr(float* q):p(q) {}
    struct Cell { float* p; long i; void operator=(float x) { global(p,i,true); p[i]=x; } };
    Cell operator[](long i) const { return {p,i}; }
};
inline void runBlock() {
    auto& m=machine();
    size_t n=blockDim.count();
    ++m.blockSerial; ++m.now->blocks;
    m.fibers.assign(n,Fiber{});
    while(m.stacks.size()<n) m.stacks.emplace_back(new char[STACK]);
    for(size_t i=0;i<n;++i) {
        auto& f=m.fibers[i];
        f.tid={unsigned(i%blockDim.x),unsigned(i/blockDim.x%blockDim.y),0};
        getcontext(&f.ctx);
        f.ctx.uc_stack.ss_sp=m.stacks[i].get(); f.ctx.uc_stack.ss_size=STACK; f.ctx.uc_link=nullptr;
        makecontext(&f.ctx,entry,0);
    }
    for(;;) {
        for(size_t i=0;i<n;++i) if(m.fibers[i].state==State::ready) {
            m.current=int(i); threadIdx=m.fibers[i].tid;
            swapcontext(&m.scheduler,&m.fibers[i].ctx);
        }
        m.current=-1;
        size_t done=0,sync=0,moved=0;
        for(auto& f:m.fibers) { done+=f.state==State::done; sync+=f.state==State::sync; }
        if(done==n) break;
        for(size_t w=0;w<n;w+=32) {
            size_t waiting=0,lanes=std::min<size_t>(32,n-w);
            for(size_t i=w;i<w+lanes;++i) waiting+=m.fibers[i].state==State::shuffle;
            if(!waiting) continue;
            if(waiting!=32) fault("full-mask shuffle with "+std::to_string(waiting)+" of 32 lanes present");
            for(size_t i=0;i<32;++i) {
                auto& f=m.fibers[w+i];
                if(f.delta!=m.fibers[w].delta) fault("lanes disagree on the shuffle distance");
                f.receive=i+f.delta<32?m.fibers[w+i+f.delta].send:f.send;
            }
            for(size_t i=0;i<32;++i) m.fibers[w+i].state=State::ready;
            ++moved;
        }
        if(moved) continue;
        if(sync!=n) fault("barrier divergence: "+std::to_string(sync)+" of "+std::to_string(n)+" threads arrived");
        ++m.now->barriers; settle();
        for(auto& f:m.fibers) f.state=State::ready;
    }
    settle();
}
template<class F> void launch(const char* name,Dim3 grid,Dim3 block,F body) {
    auto& m=machine();
    if(!grid.count() || !block.count()) fault("empty launch");
    if(block.count()>1024) fault("more than 1024 threads per block");
    gridDim=grid; blockDim=block; m.body=body; ++m.launchId;
    m.now=&m.stats[name]; ++m.now->launches;
    for(unsigned z=0;z<grid.z;++z) for(unsigned y=0;y<grid.y;++y) for(unsigned x=0;x<grid.x;++x) {
        blockIdx={x,y,z}; runBlock();
    }
    m.now=nullptr;
}
}
using emu::threadIdx; using emu::blockIdx; using emu::gridDim; using emu::blockDim;
using dim3=emu::Dim3;
inline void __syncthreads() { emu::yield(emu::State::sync); }
inline float __shfl_down_sync(unsigned mask,float v,int delta) {
    if(mask!=0xffffffffu) emu::fault("this model supports full masks only");
    auto& m=emu::machine(); int me=m.current;
    m.fibers[me].send=v; m.fibers[me].delta=delta;
    emu::yield(emu::State::shuffle);
    return m.fibers[me].receive;
}

// ---- runtime subset used by src/gpu.cu
enum cudaError_t { cudaSuccess=0,cudaErrorMemoryAllocation=2,cudaErrorInvalidValue=1 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice=1,cudaMemcpyDeviceToHost=2 };
struct cudaDeviceProp { char name[256]; int major,minor; };
struct EmuEvent { std::chrono::steady_clock::time_point t; bool recorded=false; };
using cudaEvent_t=EmuEvent*;
inline const char* cudaGetErrorString(cudaError_t e) { return e==cudaErrorMemoryAllocation?"out of memory":e?"invalid value":"no error"; }
inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaSetDevice(int) { return cudaSuccess; }
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p,int) {
    std::snprintf(p->name,sizeof p->name,"TEST ONLY EMULATOR"); p->major=p->minor=0; return cudaSuccess;
}
inline cudaError_t cudaDriverGetVersion(int* v) { *v=0; return cudaSuccess; }
inline cudaError_t cudaMemGetInfo(size_t* free,size_t* total) { *free=*total=size_t(1)<<33; return cudaSuccess; }
inline cudaError_t cudaMalloc(float** p,size_t bytes) {
    auto& m=emu::machine();
    static const char* failAt=std::getenv("KF_EMU_FAIL_ALLOC");
    if(failAt && ++m.allocations==std::atoi(failAt)) return cudaErrorMemoryAllocation;
    *p=static_cast<float*>(std::malloc(bytes));
    size_t n=bytes/4;
    for(size_t i=0;i<n;++i) (*p)[i]=NAN;
    m.heap[*p]={n,std::vector<char>(n),std::vector<int>(n,-1)};
    return cudaSuccess;
}
inline cudaError_t cudaFree(float* p) {
    auto& m=emu::machine(); auto it=m.heap.find(p);
    if(it==m.heap.end()) emu::fault("free of an unknown pointer");
    static const char* strict=std::getenv("KF_EMU_UNUSED");
    if(strict && *strict && !it->second.read && !it->second.written) emu::fault("allocation of "+std::to_string(it->second.n)+" floats was never used");
    m.heap.erase(it); std::free(p); return cudaSuccess;
}
inline emu::Allocation& emuBlock(const void* p,size_t bytes) {
    auto& m=emu::machine(); auto it=m.heap.find(static_cast<float*>(const_cast<void*>(p)));
    if(it==m.heap.end() || bytes>it->second.n*4) emu::fault("transfer outside a device allocation");
    return it->second;
}
inline cudaError_t cudaMemset(void* p,int v,size_t bytes) {
    auto& a=emuBlock(p,bytes); std::memset(p,v,bytes); std::fill_n(a.init.begin(),bytes/4,0); return cudaSuccess;
}
inline cudaError_t cudaMemcpyAsync(void* to,const void* from,size_t bytes,cudaMemcpyKind kind,int) {
    if(kind==cudaMemcpyHostToDevice) { auto& a=emuBlock(to,bytes); std::fill_n(a.init.begin(),bytes/4,1); a.written=true; }
    else { auto& a=emuBlock(from,bytes); a.read=true;
        for(size_t i=0;i<bytes/4;++i) if(!a.init[i]) emu::fault("downloaded element "+std::to_string(i)+" was never stored"); }
    std::memcpy(to,from,bytes); return cudaSuccess;
}
inline cudaError_t cudaStreamSynchronize(int) { return cudaSuccess; }
inline cudaError_t cudaEventCreate(cudaEvent_t* e) { *e=new EmuEvent; return cudaSuccess; }
inline cudaError_t cudaEventDestroy(cudaEvent_t e) { delete e; return cudaSuccess; }
inline cudaError_t cudaEventRecord(cudaEvent_t e,int) { e->t=std::chrono::steady_clock::now(); e->recorded=true; return cudaSuccess; }
inline cudaError_t cudaEventSynchronize(cudaEvent_t e) { return e->recorded?cudaSuccess:cudaErrorInvalidValue; }
inline cudaError_t cudaEventElapsedTime(float* ms,cudaEvent_t a,cudaEvent_t b) {
    if(!a->recorded || !b->recorded) return cudaErrorInvalidValue;
    double x=std::chrono::duration<double,std::milli>(b->t-a->t).count();
    // KF_EMU_TICK_MS models a coarse event clock, so short intervals can read as zero.
    static const char* tick=std::getenv("KF_EMU_TICK_MS");
    if(tick) x=std::floor(x/std::atof(tick))*std::atof(tick); else x=std::max(x,1e-6);
    *ms=float(x); return cudaSuccess;
}
