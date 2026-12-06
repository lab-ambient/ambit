#pragma once
#include "ort_adapter.hpp"
#include <set>
// Independent narrow control for the study's fixed-shape, self-contained packages.
// This is not a replacement for all Ambit loader hardening or a universal ONNX loader.
struct CheckedPackage {
    json manifest;
    std::unique_ptr<Direct> backend;
    fs::path root;
    fs::path file(const std::string& name) {
        fs::path rel(name);
        if(rel.empty()||rel.is_absolute())throw std::runtime_error("path");
        fs::path cursor=root;
        for(const auto& part:rel) {
            if(part==".."||part==".")throw std::runtime_error("path");
            cursor/=part;if(fs::is_symlink(cursor))throw std::runtime_error("symlink");
        }
        if(!fs::is_regular_file(cursor)||fs::file_size(cursor)>512*1024*1024)throw std::runtime_error("artifact limit");
        return cursor;
    }
    explicit CheckedPackage(const std::string& path):root(path) {
        auto text=read(file("manifest.json"));manifest=json::parse(text);
        auto version=manifest.at("package_format_version");
        if(version!="0.2"&&version!="0.3")throw std::runtime_error("version");
        if(version=="0.2"&&manifest.contains("input_semantics"))throw std::runtime_error("downgrade");
        std::set<std::string> declared;
        for(const auto& item:manifest.at("artifacts")) {
            const auto name=item.at("path").get<std::string>();
            if(!declared.insert(name).second)throw std::runtime_error("duplicate artifact");
            auto raw=read(file(name));
            if(raw.size()!=item.at("size_bytes")||hash(raw)!=item.at("sha256"))throw std::runtime_error("integrity");
        }
        auto graph=manifest.at("graph").get<std::string>();if(!declared.count(graph))throw std::runtime_error("undeclared graph");
        backend=std::make_unique<Direct>(read(file(graph)),hash(text));
        for(const auto& item:manifest.at("validation").at("cases")) {
            const auto name=item.get<std::string>();
            if(!declared.count(name+".request.json")||!declared.count(name+".expected.json"))throw std::runtime_error("undeclared golden");
            auto expected=json::parse(read(file(name+".expected.json")));
            json statuses=json::array();for(auto v:expected.at("valid").at("data"))statuses.push_back(v.get<bool>()?"valid":"unavailable");
            check(run(read(file(name+".request.json"))),json({{"outputs",expected},{"status",statuses}}).dump());
        }
    }
    std::string run(const std::string& text) {
        auto request=json::parse(text);const bool semantic=manifest.at("package_format_version")=="0.3";
        if(!request.is_object()||request.size()!=(semantic?2u:1u))throw std::runtime_error("fields");
        if(semantic&&request.at("semantics")!=manifest.at("input_semantics"))throw std::runtime_error("semantics");
        auto input=request.at("inputs");
        if(!input.is_object()||input.size()!=manifest.at("inputs").size())throw std::runtime_error("inputs");
        for(auto it=manifest.at("inputs").begin();it!=manifest.at("inputs").end();++it) {
            const auto& v=input.at(it.key());const auto& spec=it.value();
            if(v.at("dtype")!=spec.at("dtype")||v.at("shape")!=spec.at("shape"))throw std::runtime_error("tensor contract");
            size_t count=1;for(auto n:spec.at("shape")){const auto x=n.get<int64_t>();if(x<1||x>1048576||count>1048576/size_t(x))throw std::runtime_error("size");count*=size_t(x);}
            if(v.at("data").size()!=count)throw std::runtime_error("data size");
            for(auto x:v.at("data")) {
                if(spec.at("dtype")=="bool"){if(!x.is_boolean())throw std::runtime_error("boolean");}
                else if(!x.is_number()||!std::isfinite(x.get<double>()))throw std::runtime_error("finite numeric");
            }
        }
        auto result=backend->run_json(text);auto out=json::parse(result).at("outputs");
        if(out.size()!=manifest.at("outputs").size())throw std::runtime_error("outputs");
        for(auto it=manifest.at("outputs").begin();it!=manifest.at("outputs").end();++it) {
            const auto& v=out.at(it.key());if(v.at("shape")!=it.value().at("shape")||v.at("dtype")!=it.value().at("dtype"))throw std::runtime_error("output contract");
            if(v.at("dtype")=="float32")for(auto x:v.at("data"))if(!std::isfinite(x.get<double>()))throw std::runtime_error("output finite");
        }
        return result;
    }
};
