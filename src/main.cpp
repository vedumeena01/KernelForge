#include "core.hpp"
#include <atomic>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <map>
#include <random>
#include <sstream>
// CMake supplies these. A direct compiler call must not invent provenance.
#ifndef KF_OS
#define STR2(x) #x
#define STR(x) STR2(x)
#ifdef _WIN32
#define KF_OS "Windows"
#else
#define KF_OS "not recorded"
#endif
#define KF_CPU "(architecture not recorded)"
#ifdef _MSC_VER
#define KF_COMPILER "MSVC " STR(_MSC_FULL_VER)
#elif defined(__VERSION__)
#define KF_COMPILER __VERSION__
#else
#define KF_COMPILER "not recorded"
#endif
#define KF_FLAGS "not recorded (built without CMake)"
#endif
// TEST ONLY builds (tests/emulator) mark every document so no tool accepts it as measured.
#ifdef KF_TEST_ONLY
constexpr bool testOnly=true;
#else
constexpr bool testOnly=false;
#endif
namespace fs=std::filesystem;
using namespace kf;
using std::to_string;
using List=std::vector<string>;
const string help=R"(kf_bench --backend cpu|cuda --op all|matmul|transpose|reduce|vector
  --suite smoke|full --out DIR [--iterations 30] [--warmup 5] [--seed 1234]
  [--variant NAME] [--shape MxNxK|MxN|N] [--dump-output] [--reverse]
Use an empty or new directory. Shape and variant require a concrete op.
Dump requires both options and at most 65536 elements per array.
Reverse runs the same cases last to first. Compare both orders to expose clock or thermal drift.
CPU reference. CUDA matmul naive/tiled/tiled32, transpose naive/tiled/padded/tiled16/padded16/copy,
reduce basic/warp, vector unfused/fused. See README for limits.
)";
void require(bool ok,string message) {
    if(!ok) throw std::invalid_argument(message);
}
unsigned number(const string& s,unsigned limit,bool allowZero=false) {
    unsigned v=0;
    auto end=s.data()+s.size();
    auto r=std::from_chars(s.data(),end,v);
    require(r.ec==std::errc{} && r.ptr==end && (allowZero||v) && v<=limit,
            "expected decimal "+string(allowZero?"0":"1")+".."+to_string(limit)+", got "+s);
    return v;
}
size_t product(size_t a,size_t b) {
    require(a<=SIZE_MAX/sizeof(float)/b,"array byte size overflow");
    return a*b;
}
Case parseCase(string op,string shape,string variant,bool dump) {
    Case q{op,shape,variant};
    std::vector<size_t> d;
    size_t start=0;
    for(;;) {
        auto end=shape.find('x',start);
        d.push_back(number(shape.substr(start,end-start),INT32_MAX));
        if(end==string::npos) break;
        start=end+1;
    }
    require(shape[0]!='0' && shape.find("x0")==string::npos,"use canonical shape dimensions without leading zeros");
    require(d.size()==(op=="matmul"?3u:op=="transpose"?2u:1u),"wrong shape rank for "+op);
    q.n=d.back();
    if(d.size()>1) { q.m=d[0]; q.n=d[1]; }
    if(d.size()==3) q.k=d[2];
    q.c=op=="reduce"?1:product(q.m,q.n);
    q.a=op=="matmul"?product(q.m,q.k):product(q.m,q.n);
    q.b=op=="matmul"?product(q.k,q.n):op=="vector"?q.n:0;
    require(!dump || std::max({q.a,q.b,q.c})<=65536,"dump limit is 65536 elements per array");
    return q;
}
struct Options {
    string backend,dir;
    int iterations=30,warmup=5;
    unsigned seed=1234;
    bool dump=false,reverse=false;
    std::vector<Case> cases;
    Options(int argc,char** argv) {
        std::map<string,string> args;
        List names={"--backend","--op","--suite","--out","--variant","--shape","--iterations","--warmup","--seed"};
        for(int i=1;i<argc;++i) {
            string key=argv[i];
            if(key=="--dump-output") { require(!dump,"duplicate dump option"); dump=true; continue; }
            if(key=="--reverse") { require(!reverse,"duplicate reverse option"); reverse=true; continue; }
            require(std::find(names.begin(),names.end(),key)!=names.end(),"unknown option "+key);
            require(!args.count(key) && ++i<argc && *argv[i] && string(argv[i]).find("--")!=0,
                    "duplicate or missing value for "+key);
            args[key]=argv[i];
        }
        backend=args["--backend"]; dir=args["--out"];
        string op=args["--op"],suite=args["--suite"],variant=args["--variant"],shape=args["--shape"];
        require(backend=="cpu"||backend=="cuda","choose --backend cpu or cuda");
        require(!dir.empty(),"specify --out DIR");
        require(suite=="smoke"||suite=="full","choose --suite smoke or full");
        require(op!="all" || (!dump && variant.empty() && shape.empty()),"choose one op for overrides");
        require(!dump || (!variant.empty() && !shape.empty()),"dump requires --shape and --variant");
        if(args.count("--iterations")) iterations=int(number(args["--iterations"],100000));
        if(args.count("--warmup")) warmup=int(number(args["--warmup"],100000,true));
        if(args.count("--seed")) seed=number(args["--seed"],UINT32_MAX,true);
        auto add=[&](string name,List shapes,List variants) {
            if(op!="all" && op!=name) return;
            if(backend=="cpu") variants={"reference"};
            if(!variant.empty()) {
                require(std::find(variants.begin(),variants.end(),variant)!=variants.end(),"unsupported variant for "+name);
                variants={variant};
            }
            if(!shape.empty()) shapes={shape};
            else if(suite=="smoke") shapes.resize(1);
            for(auto& s:shapes) for(auto& v:variants) cases.push_back(parseCase(name,s,v,dump));
        };
        add("matmul",{"31x37x17","256x256x256","511x513x257"},{"naive","tiled","tiled32"});
        add("transpose",{"31x37","1024x1024","2049x2047"},{"naive","tiled","padded","tiled16","padded16","copy"});
        add("reduce",{"1003","65537","4194304"},{"basic","warp"});
        add("vector",{"1003","65537","4194304"},{"unfused","fused"});
        require(!cases.empty(),"choose a supported --op");
        if(reverse) std::reverse(cases.begin(),cases.end());
        require(!fs::exists(dir)||(fs::is_directory(dir)&&fs::is_empty(dir)),"use a new or empty --out directory");
    }
};
string quote(const string& s,bool csv=false) {
    string r="\"";
    for(unsigned char c:s) {
        if(c=='"') r+=csv?"\"\"":"\\\"";
        else if(!csv && c=='\\') r+="\\\\";
        else if(c<32 || c>126) r+='?';
        else r+=char(c);
    }
    return r+"\"";
}
template<class T> string decimal(T x) {
    std::ostringstream s; s<<std::setprecision(17)<<x; return s.str();
}
template<class T> void array(std::ostream& s,const T& values) {
    s<<'['<<std::setprecision(17);
    bool first=true;
    for(auto x:values) { if(!first) s<<','; first=false; s<<x; }
    s<<']';
}
std::ofstream file(const Options& o,string name) {
    std::ofstream f;
    f.exceptions(std::ios::badbit|std::ios::failbit);
    f.open(fs::path(o.dir)/name);
    return f;
}
const List columns={"run_id","backend","device","op","shape","variant","dtype","scope","status","correct",
    "iterations","warmup","median_ms","p95_ms","min_ms","max_ms","mean_ms","stddev_ms","gflops","gbps","reason"};
struct Writer {
    const Options& o;
    Device d;
    string id;
    std::ofstream json,csv,raw;
    int index=0,success=0;
    Writer(const Options& options,Device info):o(options),d(info),
        id((testOnly?"test-only-":"")+to_string(std::chrono::system_clock::now().time_since_epoch().count())+"-"+to_string(std::random_device{}())),
        json(file(o,"benchmarks.json")),csv(file(o,"benchmarks.csv")),raw(file(o,"samples.json")) {
        auto hw=file(o,"hardware.json");
        auto optional=[](string x){return x.empty()?string("null"):quote(x);};
        const char* mark=testOnly?"\"fixture\":true,":"";
        hw<<'{'<<mark<<"\"run_id\":"<<quote(id)<<",\"backend\":"<<quote(o.backend)<<",\"device\":"<<quote(d.name)
          <<",\"os\":"<<quote(KF_OS)<<",\"compiler\":"<<quote(KF_COMPILER+d.compiler)
          <<",\"flags\":"<<quote(KF_FLAGS)<<",\"driver\":"<<optional(d.driver)
          <<",\"toolkit\":"<<optional(d.toolkit)<<",\"compute_capability\":"<<optional(d.capability)
          <<",\"seed\":"<<o.seed<<",\"case_order\":"<<quote(o.reverse?"reverse":"forward")<<"}\n";
        hw.close();
        json<<'{'<<mark<<"\"schema_version\":1,\"run_id\":"<<quote(id)<<",\"rows\":[";
        raw<<'{';
        if(testOnly) raw<<"\"fixture\":true";
        for(size_t i=0;i<columns.size();++i) csv<<(i?",":"")<<columns[i];
        csv<<'\n';
    }
    void row(const Case& q,string scope,const Times& t,string status="ok",string reason="") {
        bool ok=status=="ok";
        List cells={id,o.backend,d.name,q.op,q.shape,q.variant,"fp32",scope,status,ok?"true":"false",
                    to_string(o.iterations),to_string(o.warmup)};
        cells.resize(columns.size());
        cells.back()=reason;
        if(ok) {
            auto stats=summary(t);
            for(size_t i=0;i<stats.size();++i) cells[12+i]=decimal(stats[i]);
            double scale=stats[0]*1e6;
            if(scope=="h2d") cells[19]=decimal(4.*double(q.a+q.b)/scale);
            else if(scope=="d2h") cells[19]=decimal(4.*double(q.c)/scale);
            else if(q.op=="matmul") cells[18]=decimal(2.*double(q.c)*double(q.k)/scale);
            else cells[19]=decimal(4.*double(q.a+q.b+q.c)/scale);
            if(success++ || testOnly) raw<<',';
            raw<<quote(to_string(index))<<':'; array(raw,t);
        }
        if(index++) json<<',';
        json<<"\n{";
        for(size_t i=0;i<cells.size();++i) {
            bool str=i<9||i==20;
            auto& x=cells[i];
            if(i) { csv<<','; json<<','; }
            csv<<(str?quote(x,true):x);
            json<<quote(columns[i])<<':'<<(str?quote(x):x.empty()?"null":x);
        }
        csv<<'\n'; json<<'}';
    }
    void close() {
        json<<"\n]}\n"; raw<<"}\n";
        json.close(); csv.close(); raw.close();
    }
};
void run(const Options& o,const Case& q,Writer& writer) {
    constexpr size_t budget=128*1024*1024;
    if(std::max({q.a,q.b,q.c})>budget || q.a+q.b+2*q.c>budget)
        throw Skip("host array budget exceeds 512 MiB");
    if(q.op=="matmul" && q.c>1000000000/q.k) throw Skip("over one billion reference products");
    Data a(q.a),b(q.b),out(q.c,NAN),ref(q.c);
    std::mt19937 rng(o.seed);
    auto generate=[&](){return float(int(rng()%33)-16)/16;};
    std::generate(a.begin(),a.end(),generate);
    std::generate(b.begin(),b.end(),generate);
    calculate(q,a,b,ref);
    Samples s;
    s.compute.reserve(o.iterations);
    if(o.backend=="cpu") {
        auto batch=[&](int calls) {
            auto start=Clock::now();
            for(int j=0;j<calls;++j) {
                calculate(q,a,b,out);
                std::atomic_signal_fence(std::memory_order_seq_cst);
            }
            auto stop=Clock::now();
            verify(q,ref,out);
            return std::chrono::duration<double,std::milli>(stop-start).count();
        };
        // Some clocks tick every 100 ns. A batch of at least 0.05 ms keeps that below 0.2 %.
        int repeat=1;
        while(repeat<(1<<20) && batch(repeat)<0.05) repeat*=2;
        for(int i=-o.warmup;i<o.iterations;++i) {
            double ms=batch(repeat);
            if(i>=0) s.compute.push_back(ms/repeat);
        }
    }
#ifdef KF_GPU
    else gpu(q,a,b,out,ref,o.iterations,o.warmup,s);
#endif
    if(o.dump) {
        auto f=file(o,"case.json");
        f<<(testOnly?"{\"fixture\":true,":"{")<<"\"op\":"<<quote(q.op)<<",\"shape\":"<<quote(q.shape)<<",\"variant\":"<<quote(q.variant)
         <<",\"backend\":"<<quote(o.backend)<<",\"seed\":"<<o.seed<<",\"inputs\":[";
        array(f,a); if(q.b) { f<<','; array(f,b); }
        f<<"],\"output\":"; array(f,out); f<<"}\n"; f.close();
    }
    // Results were verified above. A scope whose timer did not advance has no measurement,
    // but that must not discard the other scopes of the same case.
    auto emit=[&](string scope,const Times& t) {
        if(usable(t)) writer.row(q,scope,t);
        else writer.row(q,scope,{},"skipped","timer sample was zero or nonfinite; use a larger shape");
    };
    emit(o.backend=="cpu"?"compute":"kernel",s.compute);
    if(o.backend=="cuda") {
        emit("h2d",s.upload);
        emit("d2h",s.download);
        emit("end_to_end",s.total);
    }
}
int main(int argc,char** argv) try {
    if(argc==2 && string(argv[1])=="--help") { std::cout<<help; return 0; }
    Options o(argc,argv);
    Device d{};
    d.name="Host CPU " KF_CPU;
    if(o.backend=="cuda") {
#ifdef KF_GPU
        try { d=device(); }
        catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 3; }
#else
        std::cerr<<"Rebuild with KF_ENABLE_CUDA=ON for CUDA\n"; return 3;
#endif
    }
    fs::create_directories(o.dir);
    Writer writer(o,d);
    bool failed=false;
    for(auto& q:o.cases) {
        try { run(o,q,writer); }
        catch(const std::ios_base::failure&) { throw; }
        catch(const std::exception& e) {
            bool skip=dynamic_cast<const Skip*>(&e)||dynamic_cast<const std::bad_alloc*>(&e);
            failed|=!skip;
            std::cerr<<q.op<<" "<<q.variant<<" "<<q.shape<<" "<<e.what()<<'\n';
            writer.row(q,o.backend=="cpu"?"compute":"kernel",{},skip?"skipped":"failed",e.what());
        }
    }
    writer.close();
    std::cout<<writer.id<<" "<<writer.success<<" successful rows\n";
    return failed?1:writer.success?0:3;
} catch(const std::invalid_argument& e) {
    std::cerr<<e.what()<<"\n"<<help; return 2;
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n'; return 1;
}


