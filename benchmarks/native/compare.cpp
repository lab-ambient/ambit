// Same-library ORT controls: compute-only lower bound and minimal JSON adapter.
#include "ambit/runtime.hpp"
#include <onnxruntime_cxx_api.h>
#include <json.hpp>
#include <openssl/evp.h>
#include <sys/resource.h>
#ifdef __APPLE__
#include <mach/mach.h>
#else
#include <unistd.h>
#endif
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <vector>
using json = nlohmann::json;
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;
std::string read(const fs::path& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + p.string());
    return std::string(std::istreambuf_iterator<char>(f), {});
}
std::string hash(const std::string& s) {
    unsigned char bytes[EVP_MAX_MD_SIZE]; unsigned int n = 0;
    if (!EVP_Digest(s.data(), s.size(), bytes, &n, EVP_sha256(), nullptr)) throw std::runtime_error("digest failed");
    std::ostringstream out; out << std::hex << std::setfill('0');
    for (unsigned int i = 0; i < n; ++i) out << std::setw(2) << unsigned(bytes[i]);
    return out.str();
}
uint64_t rss() {
#ifdef __APPLE__
    mach_task_basic_info_data_t info{}; mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &count) != KERN_SUCCESS) throw std::runtime_error("RSS unavailable");
    return info.resident_size;
#else
    uint64_t total, resident; std::ifstream stream("/proc/self/statm");
    if (!(stream >> total >> resident)) throw std::runtime_error("RSS unavailable");
    return resident * static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
#endif
}
uint64_t peak() {
    rusage usage{}; if (getrusage(RUSAGE_SELF, &usage)) throw std::runtime_error("getrusage failed");
#ifdef __APPLE__
    return usage.ru_maxrss;
#else
    return static_cast<uint64_t>(usage.ru_maxrss) * 1024;
#endif
}
double milliseconds(Clock::time_point start) { return std::chrono::duration<double, std::milli>(Clock::now()-start).count(); }
struct Buffer { std::vector<float> floats; std::vector<int64_t> integers; std::unique_ptr<bool[]> booleans; };
struct Feed { std::vector<Buffer> buffers; std::vector<Ort::Value> tensors; };
struct Direct {
    Ort::Env env{ORT_LOGGING_LEVEL_ERROR, "direct-ort"};
    Ort::SessionOptions options;
    std::unique_ptr<Ort::Session> session;
    std::vector<std::string> names, outputs;
    std::vector<const char*> input_ptrs, output_ptrs;
    std::string manifest_hash;
    Direct(const std::string& graph, const std::string& identity) : manifest_hash(identity) {
        options.SetIntraOpNumThreads(1); options.SetInterOpNumThreads(1);
        options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
        session = std::make_unique<Ort::Session>(env, graph.data(), graph.size(), options);
        Ort::AllocatorWithDefaultOptions allocator;
        for (size_t i=0;i<session->GetInputCount();++i) names.emplace_back(session->GetInputNameAllocated(i,allocator).get());
        for (size_t i=0;i<session->GetOutputCount();++i) outputs.emplace_back(session->GetOutputNameAllocated(i,allocator).get());
        for (const auto& n:names) input_ptrs.push_back(n.c_str());
        for (const auto& n:outputs) output_ptrs.push_back(n.c_str());
    }
    Feed feed(const json& request) {
        Feed f; f.buffers.resize(names.size());
        auto memory=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
        for (size_t i=0;i<names.size();++i) {
            const auto& v=request.at("inputs").at(names[i]); auto shape=v.at("shape").get<std::vector<int64_t>>();
            auto& b=f.buffers[i]; const auto& data=v.at("data"); const size_t n=data.size();
            if (v.at("dtype")=="float32") {
                b.floats=data.get<std::vector<float>>();
                f.tensors.push_back(Ort::Value::CreateTensor<float>(memory,b.floats.data(),n,shape.data(),shape.size()));
            } else if (v.at("dtype")=="bool") {
                b.booleans=std::make_unique<bool[]>(n); for(size_t j=0;j<n;++j)b.booleans[j]=data[j].get<bool>();
                f.tensors.push_back(Ort::Value::CreateTensor<bool>(memory,b.booleans.get(),n,shape.data(),shape.size()));
            } else {
                b.integers=data.get<std::vector<int64_t>>();
                f.tensors.push_back(Ort::Value::CreateTensor<int64_t>(memory,b.integers.data(),n,shape.data(),shape.size()));
            }
        }
        return f;
    }
    std::vector<Ort::Value> run(Feed& f) {
        return session->Run(Ort::RunOptions{nullptr},input_ptrs.data(),f.tensors.data(),f.tensors.size(),output_ptrs.data(),output_ptrs.size());
    }
    std::string run_json(const std::string& request) {
        auto f=feed(json::parse(request)); auto result=run(f); json tensors=json::object(), statuses=json::array();
        for (size_t i=0;i<result.size();++i) {
            auto info=result[i].GetTensorTypeAndShapeInfo(); json data=json::array(); bool boolean=info.GetElementType()==ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL;
            for (size_t j=0;j<info.GetElementCount();++j) {
                if(boolean)data.push_back(result[i].GetTensorData<bool>()[j]);
                else data.push_back(result[i].GetTensorData<float>()[j]);
            }
            tensors[outputs[i]]={{"dtype",boolean?"bool":"float32"},{"shape",info.GetShape()},{"data",data}};
        }
        for(const auto& v:tensors.at("valid").at("data"))statuses.push_back(v.get<bool>()?"valid":"unavailable");
        return json({{"outputs",tensors},{"status",statuses},{"backend","onnxruntime-cpu"},{"manifest_sha256",manifest_hash}}).dump();
    }
};
void check(const std::string& a,const std::string& b) {
    auto x=json::parse(a),y=json::parse(b);
    if(x.at("status")!=y.at("status"))throw std::runtime_error("status mismatch");
    for(auto it=x.at("outputs").begin();it!=x.at("outputs").end();++it) {
        const auto& left=it.value(); const auto& right=y.at("outputs").at(it.key());
        if(left.at("dtype")!=right.at("dtype")||left.at("shape")!=right.at("shape"))throw std::runtime_error("binding mismatch");
        for(size_t j=0;j<left.at("data").size();++j) {
            if(left.at("dtype")=="bool") { if(left.at("data")[j]!=right.at("data")[j])throw std::runtime_error("validity mismatch"); }
            else {double u=left.at("data")[j].get<double>(),v=right.at("data")[j].get<double>(); if(!std::isfinite(v)||std::abs(u-v)>1e-5+1e-4*std::abs(u))throw std::runtime_error("numeric mismatch");}
        }
    }
}
int main(int argc,char** argv) try {
    if(argc!=3)throw std::runtime_error("usage: ambit_native_benchmark PACKAGE OUTPUT_JSON");
    const fs::path root=argv[1], destination=argv[2];
    if(fs::exists(destination))throw std::runtime_error("refusing to replace result");
    auto manifest_text=read(root/"manifest.json"); auto manifest=json::parse(manifest_text);
    auto graph=read(root/manifest.at("graph").get<std::string>());
    auto request=read(root/"normal.request.json");
    auto start=Clock::now(); Direct direct(graph,hash(manifest_text)); double direct_load=milliseconds(start);
    start=Clock::now(); ambit::Runtime runtime(root.string()); double ambit_load=milliseconds(start);
    // All golden inputs, including missing and empty, must agree before timing.
    std::vector<std::string> cases,expected;
    for(const auto& c:manifest.at("validation").at("cases")) {
        cases.push_back(read(root/(c.get<std::string>()+".request.json")));
        expected.push_back(direct.run_json(cases.back())); check(expected.back(),runtime.infer(cases.back()));
    }
    auto f=direct.feed(json::parse(request));
    volatile size_t consumed=0;
    std::array<std::string,3> names={"direct_ort_tensors","direct_ort_json","ambit_json"};
    std::array<std::function<void()>,3> calls={
        [&](){auto value=direct.run(f); consumed=value.size();},
        [&](){consumed=direct.run_json(request).size();},
        [&](){consumed=runtime.infer(request).size();}
    };
    json arms=json::object(); for(const auto& name:names)arms[name]={{"rounds",json::array()}};
    std::mt19937 random(20261203); std::array<size_t,3> order={0,1,2};
    for(int round=0;round<7;++round) {
        std::shuffle(order.begin(),order.end(),random);
        for(size_t index:order) {
            for(int i=0;i<100;++i)calls[index]();
            std::vector<double> samples; samples.reserve(1000);
            for(int i=0;i<1000;++i){start=Clock::now();calls[index]();samples.push_back(milliseconds(start));}
            auto sorted=samples; std::sort(sorted.begin(),sorted.end());
            arms[names[index]]["rounds"].push_back({{"p50_ms",sorted[500]},{"p95_ms",sorted[950]},{"samples_ms",samples}});
        }
    }
    for(const auto& name:names) {
        std::vector<double> medians, tails;
        for(const auto& r:arms[name]["rounds"]){medians.push_back(r.at("p50_ms"));tails.push_back(r.at("p95_ms"));}
        std::sort(medians.begin(),medians.end());std::sort(tails.begin(),tails.end());
        arms[name]["p50_ms"]=medians[3];arms[name]["p95_ms"]=tails[3];
    }
    auto malformed=json::parse(request);malformed["inputs"].begin().value()["shape"]=json::array({999});
    const auto bad=malformed.dump();size_t rejected=0;uint64_t before=rss();start=Clock::now();
    json snapshots=json::array({{{"completed",0},{"rss_bytes",before}}});
    for(size_t i=0;i<10000;++i) {
        if(i%100==0){try{runtime.infer(bad);}catch(const std::exception& e){if(std::string(e.what()).find("E_SHAPE")!=std::string::npos)++rejected;else throw;}}
        auto result=runtime.infer(cases[i%cases.size()]);check(expected[i%cases.size()],result);
        if((i+1)%1000==0)snapshots.push_back({{"completed",i+1},{"rss_bytes",rss()}});
    }
    if(rejected!=100)throw std::runtime_error("invalid request accepted");
    json result={{"schema_version",1},{"package",manifest.at("name")},{"graph_sha256",hash(graph)},
        {"manifest_sha256",hash(manifest_text)},{"graph_bytes",graph.size()},{"request_bytes",request.size()},
        {"onnxruntime",Ort::GetVersionString()},{"threads",1},{"constructor_ms",{{"direct_ort",direct_load},{"ambit",ambit_load}}},
        {"arms",arms},{"conformance_cases",cases.size()},
        {"soak",{{"successful_requests",10000},{"invalid_requests_rejected",rejected},{"seconds",milliseconds(start)/1000},
                 {"rss_before_bytes",before},{"rss_after_bytes",rss()},{"process_peak_rss_bytes",peak()},{"rss_snapshots",snapshots}}},
        {"limits","Compute-only ORT excludes JSON/checks. All sessions coexist; process RSS is not an isolated per-framework comparison. Startup is descriptive single observation. No hard deadlines or scalability claim."}};
    (void)consumed;std::ofstream file(destination);file<<result.dump(2)<<'\n';if(!file)throw std::runtime_error("result write failed");
    std::cout<<json({{"package",result["package"]},{"conformance_cases",cases.size()},{"ambit_p50_ms",arms["ambit_json"]["p50_ms"]},{"direct_ort_p50_ms",arms["direct_ort_tensors"]["p50_ms"]}}).dump()<<'\n';
    return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
