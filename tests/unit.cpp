// TEST ONLY
#include "../src/core.hpp"
#include <iostream>
using namespace kf;
void check(bool ok) { if(!ok) throw std::runtime_error("unit check failed"); }
int main() {
    auto test=[](Case q,Data a,Data b,Data expected) {
        Data out(expected.size());
        calculate(q,a,b,out);
        check(out==expected);
    };
    test({"matmul","","",2,2,3},{1,2,3,-1,0,1},{1,0,2,-1,3,2},{14,4,2,2});
    test({"matmul","","",2,2,2},{1,0,0,1},{0,1,-2,3},{0,1,-2,3});
    test({"transpose","","",2,3},{1,2,3,4,5,6},{},{1,4,2,5,3,6});
    test({"vector","","",1,3},{1,-2,0},{-1,4,0},{1,0,0});
    test({"reduce","",""},{0,-2,3},{},{1});
    verify({"reduce","",""},{0},{1e-6f});
    for(float bad:{NAN,INFINITY,0.1f}) {
        try { verify({"matmul","",""},{0},{bad}); return 1; }
        catch(const std::runtime_error&) {}
    }
    check(summary({4,1,3,2})==Times({2.5,4,1,4,2.5,std::sqrt(1.25)}));
    for(const Times& bad:{Times{},Times{1,0},Times{1,-1},Times{NAN},Times{1,INFINITY}}) check(!usable(bad));
    check(usable({1e-9}));
    Times t(20,1); t.back()=2;
    check(summary(t)[1]==1);
    std::cout<<"unit passed\n";
}
