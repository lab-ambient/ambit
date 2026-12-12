#include "ambit/runtime.hpp"
#include <json.hpp>
#include <fstream>
#include <iostream>
#include <limits>
#include <cmath>
#include <functional>
using json=nlohmann::json;
struct Owned {std::vector<float> f; std::vector<uint8_t> b; std::vector<int64_t> i;};
int main(int argc,char** argv) try {
    if(argc!=2)throw std::runtime_error("package required");
    ambit::Runtime runtime(argv[1]);
    auto manifest=json::parse(runtime.metadata());
    auto fails=[&](const std::vector<ambit::TensorView>& v){try{runtime.infer_tensors(v);}catch(const std::exception&){return;}throw std::runtime_error("malformed view accepted");};
    for(const auto& c:manifest["validation"]["cases"]){
        std::ifstream stream(std::string(argv[1])+"/"+c.get<std::string>()+".request.json");json request;stream>>request;
        std::vector<Owned> owned(request["inputs"].size());std::vector<ambit::TensorView> views;size_t k=0;
        for(auto it=request["inputs"].begin();it!=request["inputs"].end();++it,++k){
            auto& v=it.value();auto& o=owned[k];
            auto shape = v["shape"].get<std::vector<int64_t>>();
            if (v["dtype"] == "float32") {
                o.f = v["data"].get<std::vector<float>>();
                views.push_back(ambit::tensor_view(it.key(), shape, o.f));
            } else if (v["dtype"] == "bool") {
                for (const auto& x : v["data"]) o.b.push_back(x.get<bool>());
                views.push_back(ambit::tensor_view(it.key(), shape, o.b));
            } else if (v["dtype"] == "int64") {
                o.i = v["data"].get<std::vector<int64_t>>();
                views.push_back(ambit::tensor_view(it.key(), shape, o.i));
            } else throw std::runtime_error("unexpected test dtype");
        }
        if(manifest["package_format_version"]=="0.3") {
            for(auto& view:views){const auto& sem=request["semantics"][view.name];view.semantics={sem["unit"],sem["preprocessing_id"],sem["feature_schema_id"]};}
            for(int field=0;field<3;++field){auto bad=views;if(field==0)bad[0].semantics.unit="wrong";if(field==1)bad[0].semantics.preprocessing_id="wrong";if(field==2)bad[0].semantics.feature_schema_id="wrong";fails(bad);}
        }
        auto actual=runtime.infer_tensors(views);auto expected=json::parse(runtime.infer(request.dump()));
        if(actual.status!=expected["status"].get<std::vector<std::string>>())throw std::runtime_error("status differs");
        for(const auto& output:actual.outputs){const auto& e=expected["outputs"][output.name];
            if(output.dtype=="float32"){for(size_t j=0;j<output.floats.size();++j)if(std::abs(output.floats[j]-e["data"][j].get<float>())>1e-5)throw std::runtime_error("float differs");}
            else for(size_t j=0;j<output.booleans.size();++j)if(bool(output.booleans[j])!=e["data"][j].get<bool>())throw std::runtime_error("mask differs");
        }
        auto bad=views;bad[0].byte_size=0;fails(bad);
        bad=views;bad[0].shape={-1};fails(bad);
        bad=views;bad[0].data=nullptr;fails(bad);
        bad=views;bad.push_back(views[0]);fails(bad);
        for(size_t j=0;j<views.size();++j){
            if(!owned[j].f.empty()){auto old=owned[j].f[0];owned[j].f[0]=std::numeric_limits<float>::quiet_NaN();fails(views);owned[j].f[0]=old;}
            if(!owned[j].b.empty()){auto old=owned[j].b[0];owned[j].b[0]=2;fails(views);owned[j].b[0]=old;}
        }
        runtime.infer_tensors(views); // Recovery after rejected buffers.
    }
    std::cout<<"Tensor API conformance passed\n";return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
