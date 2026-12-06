#include "common.hpp"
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
