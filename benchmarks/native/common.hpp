#pragma once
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
