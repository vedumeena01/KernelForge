#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace kf {
using std::string;
using Data = std::vector<float>;
using Times = std::vector<double>;
using Clock = std::chrono::steady_clock;
struct Skip : std::runtime_error { using runtime_error::runtime_error; };
struct Device {
    string name, driver, toolkit, capability, compiler;
};
struct Case {
    string op, shape, variant;
    size_t m=1,n=1,k=1,a=0,b=0,c=0;
};
struct Samples {
    Times compute, upload, download, total;
};
#ifdef KF_GPU
Device device();
void gpu(const Case&, const Data&, const Data&, Data&, const Data&, int,int,Samples&);
#endif

inline void calculate(const Case& q,const Data& a,const Data& b,Data& out) {
    if(q.variant=="copy") std::copy(a.begin(),a.end(),out.begin());
    else if(q.op=="reduce") out[0]=float(std::accumulate(a.begin(),a.end(),0.0));
    else if(q.op=="vector")
        for(size_t i=0;i<q.n;++i) out[i]=2*a[i]+b[i];
    else if(q.op=="transpose") {
        for(size_t i=0;i<q.m;++i)
            for(size_t j=0;j<q.n;++j) out[j*q.m+i]=a[i*q.n+j];
    } else {
        for(size_t i=0;i<q.m;++i)
            for(size_t j=0;j<q.n;++j) {
                double sum=0;
                for(size_t t=0;t<q.k;++t) sum+=double(a[i*q.k+t])*b[t*q.n+j];
                out[i*q.n+j]=float(sum);
            }
    }
}
inline void verify(const Case& q,const Data& ref,const Data& out) {
    if(ref.size()!=out.size()) throw std::runtime_error("wrong output length");
    for(size_t i=0;i<out.size();++i) {
        double tolerance=0;
        if(q.op=="reduce" || q.op=="matmul")
            tolerance=2e-5+2e-5*std::abs(double(ref[i]));
        if(!std::isfinite(out[i]) || !std::isfinite(ref[i]) ||
            std::abs(double(out[i])-ref[i])>tolerance)
            throw std::runtime_error("incorrect or nonfinite element "+std::to_string(i));
    }
}
inline bool usable(const Times& t) {
    return !t.empty() && std::all_of(t.begin(),t.end(),[](double x){return x>0 && std::isfinite(x);});
}
inline Times summary(Times t) {
    if(!usable(t)) throw std::runtime_error("missing or invalid timer sample");
    std::sort(t.begin(),t.end());
    size_t n=t.size();
    double mean=std::accumulate(t.begin(),t.end(),0.)/double(n), variance=0;
    for(double x:t) variance+=(x-mean)*(x-mean);
    return {(t[(n-1)/2]+t[n/2])/2,t[n-1-n/20],t.front(),t.back(),mean,std::sqrt(variance/double(n))};
}
}
