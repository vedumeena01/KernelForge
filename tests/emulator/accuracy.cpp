// TEST ONLY. The benchmark inputs are multiples of 1/16, so its FP32 arithmetic is exact.
// Here the same kernels get full-mantissa inputs, and errors are held to the rigorous
// forward bound gamma(n)*sum|terms| with gamma(n)=n*u/(1-n*u).
#include "core.hpp"
#include <cstdio>
#include <random>
using namespace kf;
int main() {
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> draw(-1.f,1.f);
    int inexact=0; bool ok=true;
    auto run=[&](Case q,size_t roundings) {
        Data a(q.a),b(q.b),out(q.c),ref(q.c);
        for(auto& x:a) x=draw(rng);
        for(auto& x:b) x=draw(rng);
        calculate(q,a,b,ref);
        Samples s;
        gpu(q,a,b,out,ref,1,0,s);
        const double u=std::ldexp(1.,-24),g=double(roundings)*u/(1-double(roundings)*u);
        double worst=0;
        for(size_t i=0;i<q.c;++i) {
            double exact=0,size=0;
            size_t count=q.op=="matmul"?q.k:q.n;
            for(size_t t=0;t<count;++t) {
                double x=q.op=="matmul"?double(a[i/q.n*q.k+t])*b[t*q.n+i%q.n]:a[t];
                exact+=x; size+=std::abs(x);
            }
            double error=std::abs(out[i]-exact);
            inexact+=error>0;
            worst=std::max(worst,error/(g*size));
        }
        ok&=worst<=1;
        std::printf("%s %s %s: worst error / bound = %.3f\n",q.op.c_str(),q.variant.c_str(),q.shape.c_str(),worst);
    };
    for(string v:{"naive","tiled","tiled32"}) run({"matmul","33x17x257",v,33,17,257,33*257,257*17,33*17},257);
    // Three levels of 8 additions at most for n<=2^24.
    for(string v:{"basic","warp"}) run({"reduce","1003",v,1,1003,1,1003,0,1},24);
    std::printf("%d inexact results\n",inexact);
    return ok && inexact>100?0:1;
}
