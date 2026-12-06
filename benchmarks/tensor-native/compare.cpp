#include "../native/common.hpp"
#include <map>
#include <mutex>
struct NativeFeed {
    Feed feed;
    std::vector<ambit::TensorView> views;
};
NativeFeed native_feed(Direct& direct, const json& request) {
    NativeFeed value; value.feed=direct.feed(request);
    for(size_t i=0;i<direct.names.size();++i) {
        const auto& name=direct.names[i]; const auto& input=request.at("inputs").at(name);
        auto& buffer=value.feed.buffers[i]; const bool boolean=input.at("dtype")=="bool";
        if(!boolean && input.at("dtype")!="float32") throw std::runtime_error("study expects float/bool");
        value.views.push_back({name,input.at("dtype"),input.at("shape").get<std::vector<int64_t>>(),
            boolean?static_cast<const void*>(buffer.booleans.get()):static_cast<const void*>(buffer.floats.data()),
            input.at("data").size()*(boolean?sizeof(bool):sizeof(float))});
    }
    return value;
}
json as_json(const ambit::TensorResult& result) {
    json out=json::object();
    for(const auto& t:result.outputs) {
        json values=json::array();
        if(t.dtype=="bool") for(auto v:t.booleans)values.push_back(v!=0);
        else for(auto v:t.floats)values.push_back(v);
        out[t.name]={{"shape",t.shape},{"dtype",t.dtype},{"data",values}};
    }
    return {{"outputs",out},{"status",result.status}};
}
// Independent minimal checked adapter: same per-call tensor checks and owned
// output copies; no package format implementation. Package verification is
// performed by the Ambit constructor before any timed call in every arm.
struct Checked {
    Direct& direct; const json& manifest; std::mutex mutex;
    ambit::TensorResult run(const std::vector<ambit::TensorView>& views) {
        std::lock_guard<std::mutex> guard(mutex);
        if(views.size()!=direct.names.size())throw std::runtime_error("input count");
        std::map<std::string,const ambit::TensorView*> indexed;
        for(const auto& view:views)if(!indexed.emplace(view.name,&view).second)throw std::runtime_error("duplicate");
        auto memory=Ort::MemoryInfo::CreateCpu(OrtArenaAllocator,OrtMemTypeDefault);
        std::vector<Ort::Value> tensors;
        for(const auto& name:direct.names) {
            auto& v=*indexed.at(name);auto& spec=manifest.at("inputs").at(name);
            auto shape=spec.at("shape").get<std::vector<int64_t>>();
            bool boolean=v.dtype=="bool";size_t n=1;for(auto d:shape)n*=static_cast<size_t>(d);
            size_t width=boolean?sizeof(uint8_t):sizeof(float);
            if(v.shape!=shape||v.dtype!=spec.at("dtype")||!v.data||v.byte_size!=n*width||reinterpret_cast<uintptr_t>(v.data)%width)
                throw std::runtime_error("binding");
            for(size_t j=0;j<n;++j) {
                if(boolean) {if(static_cast<const uint8_t*>(v.data)[j]>1)throw std::runtime_error("bool");}
                else if(!std::isfinite(static_cast<const float*>(v.data)[j]))throw std::runtime_error("finite");
            }
            tensors.push_back(Ort::Value::CreateTensor(memory,const_cast<void*>(v.data),v.byte_size,v.shape.data(),v.shape.size(),
                boolean?ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT));
        }
        auto values=direct.session->Run(Ort::RunOptions{nullptr},direct.input_ptrs.data(),tensors.data(),tensors.size(),
                                       direct.output_ptrs.data(),direct.output_ptrs.size());
        ambit::TensorResult result;result.manifest_sha256=direct.manifest_hash;result.backend="onnxruntime-cpu";
        for(size_t i=0;i<values.size();++i) {
            auto info=values[i].GetTensorTypeAndShapeInfo();auto& spec=manifest.at("outputs").at(direct.outputs[i]);
            bool boolean=spec.at("dtype")=="bool";
            if(info.GetShape()!=spec.at("shape").get<std::vector<int64_t>>() || info.GetElementType()!=
               (boolean?ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT))throw std::runtime_error("output contract");
            ambit::TensorOutput output;output.name=direct.outputs[i];output.dtype=spec.at("dtype");output.shape=info.GetShape();
            for(size_t j=0;j<info.GetElementCount();++j) {
                if(boolean) {
                    bool v=values[i].GetTensorData<bool>()[j];output.booleans.push_back(v?1:0);
                    if(output.name=="valid")result.status.push_back(v?"valid":"unavailable");
                } else {
                    float v=values[i].GetTensorData<float>()[j];if(!std::isfinite(v))throw std::runtime_error("finite output");
                    output.floats.push_back(v);
                }
            }
            result.outputs.push_back(std::move(output));
        }
        return result;
    }
};
int main(int argc,char** argv) try {
    if(argc!=4)throw std::runtime_error("usage: ambit_tensor_benchmark PACKAGE REQUESTS_JSONL RESULT");
    fs::path root=argv[1], requests=argv[2], destination=argv[3];
    if(fs::exists(destination))throw std::runtime_error("result exists");
    auto manifest_text=read(root/"manifest.json");auto manifest=json::parse(manifest_text);
    auto graph=read(root/manifest.at("graph").get<std::string>());
    ambit::Runtime runtime(root.string());Direct direct(graph,hash(manifest_text));Checked checked{direct,manifest,{}};
    std::vector<NativeFeed> feeds;std::vector<std::string> texts;
    std::ifstream stream(requests);std::string line;size_t verified=0, correct=0;
    double max_error=0;
    while(std::getline(stream,line)) {
        auto entry=json::parse(line);auto text=entry.at("request").dump();auto feed=native_feed(direct,entry.at("request"));
        auto reference=direct.run_json(text);auto typed=runtime.infer_tensors(feed.views);
        check(reference,runtime.infer(text));check(reference,as_json(typed).dump());check(reference,as_json(checked.run(feed.views)).dump());
        auto ref=json::parse(reference).at("outputs").at("values").at("data").get<std::vector<float>>();
        auto actual=as_json(typed).at("outputs").at("values").at("data").get<std::vector<float>>();
        for(size_t i=0;i<ref.size();++i)max_error=std::max(max_error,static_cast<double>(std::abs(ref[i]-actual[i])));
        if(std::distance(actual.begin(),std::max_element(actual.begin(),actual.end()))==entry.at("label").get<int>())++correct;
        if(entry.at("timing").get<bool>()){feeds.push_back(std::move(feed));texts.push_back(std::move(text));}
        ++verified;
    }
    if(verified!=2280||feeds.size()!=128)throw std::runtime_error("unexpected study count");
    size_t golden=0;
    for(const auto& name:manifest.at("validation").at("cases")) {
        auto text=read(root/(name.get<std::string>()+".request.json"));auto feed=native_feed(direct,json::parse(text));
        check(runtime.infer(text),as_json(runtime.infer_tensors(feed.views)).dump());++golden;
    }
    std::array<std::string,4> names={"direct_ort_unchecked","direct_ort_checked","ambit_tensors","ambit_json"};
    volatile size_t consumed=0;size_t index=0;
    std::array<std::function<void()>,4> calls={
        [&](){consumed=direct.run(feeds[index].feed).size();},
        [&](){consumed=checked.run(feeds[index].views).outputs.size();},
        [&](){consumed=runtime.infer_tensors(feeds[index].views).outputs.size();},
        [&](){consumed=runtime.infer(texts[index]).size();}
    };
    std::mt19937 random(20261206);std::array<size_t,4> order={0,1,2,3};json arms=json::object();
    for(auto name:names)arms[name]={{"rounds",json::array()}};
    for(size_t round=0;round<7;++round) {
        std::shuffle(order.begin(),order.end(),random);
        for(size_t arm:order) {
            for(index=0;index<32;++index)calls[arm]();
            std::vector<double> samples;
            for(index=0;index<feeds.size();++index){auto start=Clock::now();calls[arm]();samples.push_back(milliseconds(start));}
            auto sorted=samples;std::sort(sorted.begin(),sorted.end());
            arms[names[arm]]["rounds"].push_back({{"samples_ms",samples},{"p50_ms",sorted[64]},{"p95_ms",sorted[121]}});
        }
    }
    for(auto name:names) {
        std::vector<double> medians,tails;
        for(const auto& r:arms[name]["rounds"]){medians.push_back(r.at("p50_ms"));tails.push_back(r.at("p95_ms"));}
        std::sort(medians.begin(),medians.end());std::sort(tails.begin(),tails.end());
        arms[name]["p50_ms"]=medians[3];arms[name]["p95_ms"]=tails[3];
    }
    json result={{"graph_sha256",hash(graph)},{"manifest_sha256",hash(manifest_text)},{"onnxruntime",Ort::GetVersionString()},
                 {"heldout_windows",verified},{"correct",correct},{"accuracy",double(correct)/verified},
                 {"max_absolute_output_difference",max_error},{"golden_cases",golden},{"arms",arms}};
    std::ofstream out(destination);out<<result.dump(2)<<'\n';if(!out)throw std::runtime_error("write");
    (void)consumed;std::cout<<result.at("accuracy")<<'\n';return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
