#include "ambit/runtime.hpp"
#include <map>
#include <onnxruntime_cxx_api.h>
#include <openssl/evp.h>
#include <json.hpp>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <mutex>
#include <set>
#include <regex>
#include <array>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace ambit {
namespace {
using json = nlohmann::json;
namespace fs = std::filesystem;
constexpr size_t max_json = 16 * 1024 * 1024;
constexpr size_t max_elements = 1024 * 1024;
[[noreturn]] void fail(const std::string& code, const std::string& message) {
    throw std::runtime_error(code + ": " + message);
}
json parse(const std::string& text) {
    if (text.size() > max_json) fail("E_LIMIT", "JSON exceeds 16 MiB");
    std::vector<std::set<std::string>> keys;
    auto callback = [&keys](int depth, json::parse_event_t event, json& value) {
        if (depth > 32) fail("E_LIMIT", "JSON nesting exceeds 32");
        if (event == json::parse_event_t::object_start) keys.emplace_back();
        if (event == json::parse_event_t::key && !keys.back().insert(value.get<std::string>()).second)
            fail("E_JSON", "duplicate object key");
        if (event == json::parse_event_t::object_end) keys.pop_back();
        return true;
    };
    try { return json::parse(text, callback); }
    catch (const json::exception&) { fail("E_JSON", "invalid JSON"); }
}
std::string read(const fs::path& path, size_t limit) {
    if (!fs::is_regular_file(path) || fs::file_size(path) > limit) fail("E_LIMIT", "file missing or exceeds size limit");
    std::ifstream stream(path, std::ios::binary);
    if (!stream) fail("E_IO", "cannot open file");
    std::string data(static_cast<size_t>(fs::file_size(path)), '\0');
    stream.read(data.data(), static_cast<std::streamsize>(data.size()));
    if (!stream && !data.empty()) fail("E_IO", "short read");
    return data;
}
std::string sha256(const std::string& bytes) {
    unsigned char digest[EVP_MAX_MD_SIZE]; unsigned int length = 0;
    if (!EVP_Digest(bytes.data(), bytes.size(), digest, &length, EVP_sha256(), nullptr)) fail("E_HASH", "SHA-256 failed");
    std::ostringstream out;
    for (unsigned int i = 0; i < length; ++i) out << std::hex << std::setw(2) << std::setfill('0') << static_cast<int>(digest[i]);
    return out.str();
}
fs::path safe_path(const fs::path& root, const std::string& value) {
    if (value.empty() || value.find('\\') != std::string::npos || value.find('\0') != std::string::npos || value.back() == '/' || value.find("//") != std::string::npos)
        fail("E_PATH", "invalid package path");
    fs::path relative(value), target(root);
    if (relative.is_absolute()) fail("E_PATH", "absolute package path");
    for (const auto& part : relative) {
        if (part == ".." || part == ".") fail("E_PATH", "non-normalized package path");
        target /= part;
        if (fs::is_symlink(target)) fail("E_PATH", "symlink in package");
    }
    if (!fs::is_regular_file(target)) fail("E_PATH", "package file missing");
    return target;
}
size_t count(const json& shape) {
    if (!shape.is_array() || shape.empty() || shape.size() > 6) fail("E_SHAPE", "rank must be 1..6");
    size_t n = 1;
    for (const auto& d : shape) {
        if (!d.is_number_integer() || d.get<int64_t>() <= 0 || d.get<int64_t>() > static_cast<int64_t>(max_elements)) fail("E_SHAPE", "invalid dimension");
        auto dim = d.get<size_t>();
        if (n > max_elements / dim) fail("E_LIMIT", "tensor exceeds element limit");
        n *= dim;
    }
    return n;
}
ONNXTensorElementDataType dtype(const std::string& value) {
    if (value == "float32") return ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
    if (value == "bool") return ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL;
    if (value == "int64") return ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64;
    fail("E_DTYPE", "only float32, bool and int64 are supported");
}
// Keep backend diagnostics off the machine-readable CLI error channel.
// Failed ONNX operations still raise Ort::Exception with their status message.
void ORT_API_CALL quiet_backend_log(void*, OrtLoggingLevel, const char*, const char*, const char*, const char*) {}
std::array<unsigned long, 3> version(const std::string& value) {
    if (!std::regex_match(value, std::regex("[0-9]{1,8}\\.[0-9]{1,8}\\.[0-9]{1,8}"))) fail("E_VERSION", "invalid backend version");
    std::istringstream stream(value);
    std::array<unsigned long, 3> result{};
    std::string part;
    for (auto& item : result) { std::getline(stream, part, '.'); item = std::stoul(part); }
    return result;
}
struct Buffer {
    std::vector<float> floats;
    std::vector<int64_t> integers;
    std::unique_ptr<bool[]> booleans;
};
}
struct Runtime::Impl {
    fs::path root;
    json manifest;
    std::string digest;
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "ambit", quiet_backend_log, nullptr};
    Ort::SessionOptions options;
    std::unique_ptr<Ort::Session> session;
    std::mutex mutex;
    std::vector<std::string> names, output_names;

    explicit Impl(const std::string& directory) : root(directory) {
        if (fs::is_symlink(root) || !fs::is_directory(root)) fail("E_PATH", "expected package directory");
        auto raw = read(safe_path(root, "manifest.json"), 1024 * 1024);
        digest = sha256(raw);
        manifest = parse(raw);
        if (manifest.at("package_format_version") != "0.2" && manifest.at("package_format_version") != "0.3") fail("E_VERSION", "runtime requires package format 0.2 or 0.3");
        if (manifest.at("runtime_compatibility").at("api") != "0.2" || manifest.at("runtime_compatibility").at("backend") != "onnxruntime") fail("E_VERSION", "incompatible runtime");
        if (manifest.at("opset") != 18 || manifest.at("preprocessing").at("mode") != "in_graph" || manifest.at("temporal_policy").at("mode") != "prealigned_window") fail("E_UNSUPPORTED", "only opset 18, in-graph preprocessing and prealigned windows are supported");
        if (manifest.at("profile") != "end_to_end" && manifest.at("profile") != "feature_only") fail("E_MANIFEST", "invalid profile");
        if (manifest.at("resources").at("max_tensor_elements") != max_elements || manifest.at("resources").at("max_request_bytes") != max_json) fail("E_LIMIT", "unsupported resource profile");
        if (version(manifest.at("runtime_compatibility").at("minimum_version")) > version(Ort::GetVersionString())) fail("E_VERSION", "backend is older than package minimum");
        for (const auto& side : {"inputs", "outputs"}) {
            const auto& specs = manifest.at(side);
            if (!specs.is_object() || specs.empty()) fail("E_MANIFEST", "nonempty tensor maps required");
            for (auto it = specs.begin(); it != specs.end(); ++it) {
                const auto& spec = it.value();
                if (it.key().empty() || it.key().find('\0') != std::string::npos || !spec.is_object() || spec.size() != 2) fail("E_MANIFEST", "invalid tensor specification");
                count(spec.at("shape"));
                auto kind = dtype(spec.at("dtype"));
                if (std::string(side) == "outputs" && kind == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64) fail("E_DTYPE", "outputs support float32 or bool");
            }
        }
        if (manifest.contains("input_semantics") && manifest.at("package_format_version") != "0.3") fail("E_VERSION", "input semantics require format 0.3");
        if (manifest.at("package_format_version") == "0.3") {
            if (!manifest.contains("input_semantics")) fail("E_SEMANTICS", "missing input semantics");
            const auto& semantic = manifest.at("input_semantics");
            if (!semantic.is_object() || semantic.size() != manifest.at("inputs").size()) fail("E_SEMANTICS", "exact input semantics required");
            for (auto it = manifest.at("inputs").begin(); it != manifest.at("inputs").end(); ++it) {
                if (!semantic.contains(it.key())) fail("E_SEMANTICS", "missing input semantics");
                const auto& value = semantic.at(it.key());
                if (!value.is_object() || value.size() != 3) fail("E_SEMANTICS", "invalid semantic fields");
                for (const auto& key : {"unit", "preprocessing_id", "feature_schema_id"}) {
                    if (!value.contains(key) || !value.at(key).is_string()) fail("E_SEMANTICS", "semantic text required");
                    const auto text = value.at(key).get<std::string>();
                    if (text.empty() || text.size() > 200 || std::any_of(text.begin(), text.end(), [](unsigned char c){ return c < 32; })) fail("E_SEMANTICS", "invalid semantic text");
                }
            }
        }
        const auto& outputs = manifest.at("outputs");
        if (!outputs.contains("valid") || outputs.at("valid").at("dtype") != "bool" || outputs.at("valid").at("shape").size() != 1) fail("E_GRAPH", "valid output must be bool[B]");
        for (const auto& spec : outputs) {
            if (spec.at("shape")[0] != outputs.at("valid").at("shape")[0]) fail("E_GRAPH", "output batch dimensions must agree");
        }
        const auto& validation = manifest.at("validation");
        for (const auto& field : {"atol", "rtol"}) {
            if (!validation.at(field).is_number()) fail("E_VALIDATION", "numeric tolerance required");
            double value = validation.at(field).get<double>();
            if (!std::isfinite(value) || value < 0 || value > 1e-3) fail("E_VALIDATION", "invalid tolerance");
        }
        if (!validation.at("cases").is_array() || validation.at("cases").empty()) fail("E_VALIDATION", "golden cases required");
        std::set<std::string> cases;
        for (const auto& item : validation.at("cases")) {
            auto name = item.get<std::string>();
            if (!std::regex_match(name, std::regex("[A-Za-z0-9_-]+")) || !cases.insert(name).second) fail("E_VALIDATION", "invalid or duplicate case name");
        }
        std::set<std::string> declared;
        size_t total = 0;
        std::string graph_bytes;
        for (const auto& a : manifest.at("artifacts")) {
            std::string name = a.at("path").get<std::string>();
            if (name == "manifest.json" || !declared.insert(name).second) fail("E_MANIFEST", "duplicate or self-referencing artifact");
            auto bytes = read(safe_path(root, name), 128 * 1024 * 1024);
            total += bytes.size();
            if (total > 512 * 1024 * 1024) fail("E_LIMIT", "package exceeds 512 MiB");
            if (!a.at("size_bytes").is_number_integer() || a.at("size_bytes").get<int64_t>() < 0 || a.at("size_bytes").get<size_t>() != bytes.size() || a.at("sha256") != sha256(bytes)) fail("E_INTEGRITY", "artifact size or hash mismatch");
            if (name == manifest.at("graph")) graph_bytes = std::move(bytes);
        }
        for (const auto& name : cases) {
            if (!declared.count(name + ".request.json") || !declared.count(name + ".expected.json")) fail("E_VALIDATION", "golden files must be declared");
        }
        for (const auto& entry : fs::recursive_directory_iterator(root)) {
            if (entry.is_symlink()) fail("E_PATH", "symlink in package");
            if (entry.is_regular_file() && fs::relative(entry.path(), root).generic_string() != "manifest.json" && !declared.count(fs::relative(entry.path(), root).generic_string())) fail("E_INTEGRITY", "undeclared file");
        }
        if (graph_bytes.empty()) fail("E_MANIFEST", "missing graph artifact");
        options.SetIntraOpNumThreads(1);
        options.SetInterOpNumThreads(1);
        options.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
        // Memory-loaded graph deliberately has no package path for external data.
        session = std::make_unique<Ort::Session>(env, graph_bytes.data(), graph_bytes.size(), options);
        Ort::AllocatorWithDefaultOptions allocator;
        if (!manifest.at("inputs").is_object() || !manifest.at("outputs").is_object()) fail("E_MANIFEST", "tensor maps required");
        if (session->GetInputCount() != manifest.at("inputs").size() || session->GetOutputCount() != manifest.at("outputs").size()) fail("E_GRAPH", "graph bindings differ from manifest");
        for (size_t i=0; i<session->GetInputCount(); ++i) {
            names.emplace_back(session->GetInputNameAllocated(i, allocator).get());
            auto type_info = session->GetInputTypeInfo(i);
            auto info = type_info.GetTensorTypeAndShapeInfo();
            const auto& spec = manifest.at("inputs").at(names.back());
            count(spec.at("shape"));
            if (info.GetShape() != spec.at("shape").get<std::vector<int64_t>>() || info.GetElementType() != dtype(spec.at("dtype"))) fail("E_GRAPH", "input type or static shape mismatch");
        }
        for (size_t i=0; i<session->GetOutputCount(); ++i) {
            output_names.emplace_back(session->GetOutputNameAllocated(i, allocator).get());
            auto type_info = session->GetOutputTypeInfo(i);
            auto info = type_info.GetTensorTypeAndShapeInfo();
            const auto& spec = manifest.at("outputs").at(output_names.back());
            count(spec.at("shape"));
            if (info.GetShape() != spec.at("shape").get<std::vector<int64_t>>() || info.GetElementType() != dtype(spec.at("dtype"))) fail("E_GRAPH", "output type or static shape mismatch");
        }
        if (!manifest.at("outputs").contains("valid") || manifest.at("outputs").at("valid").at("dtype") != "bool") fail("E_GRAPH", "bool valid output required");
    }

    TensorResult run_tensors(const std::vector<TensorView>& inputs) {
        std::lock_guard<std::mutex> guard(mutex);
        if (inputs.size() != names.size()) fail("E_INPUT", "exact graph inputs required");
        std::map<std::string, const TensorView*> bound;
        for (const auto& input : inputs)
            if (!bound.emplace(input.name, &input).second) fail("E_INPUT", "duplicate input name");
        auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        std::vector<Ort::Value> tensors;
        std::vector<const char*> input_ptrs, output_ptrs;
        for (const auto& name : names) {
            if (!bound.count(name)) fail("E_INPUT", "missing graph input");
            const auto& input = *bound.at(name);
            if (manifest.at("package_format_version") == "0.3") {
                const auto& expected = manifest.at("input_semantics").at(name);
                if (input.semantics.unit != expected.at("unit") || input.semantics.preprocessing_id != expected.at("preprocessing_id") || input.semantics.feature_schema_id != expected.at("feature_schema_id")) fail("E_SEMANTICS", "input semantic contract mismatch");
            }
            const auto& spec = manifest.at("inputs").at(name);
            if (input.shape != spec.at("shape").get<std::vector<int64_t>>() || input.dtype != spec.at("dtype"))
                fail("E_SHAPE", "input shape or dtype mismatch");
            size_t n = count(spec.at("shape"));
            auto kind = dtype(input.dtype);
            size_t width = kind == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT ? sizeof(float) :
                           kind == ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 ? sizeof(int64_t) : sizeof(uint8_t);
            if (!input.data || input.byte_size != n * width || reinterpret_cast<uintptr_t>(input.data) % width)
                fail("E_SHAPE", "invalid buffer length or alignment");
            if (kind == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
                const auto* data = static_cast<const float*>(input.data);
                for (size_t j=0; j<n; ++j) if (!std::isfinite(data[j])) fail("E_NUMERIC", "non-finite float input");
            } else if (kind == ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL) {
                const auto* data = static_cast<const uint8_t*>(input.data);
                for (size_t j=0; j<n; ++j) if (data[j] > 1) fail("E_DTYPE", "boolean bytes must be 0 or 1");
            }
            tensors.push_back(Ort::Value::CreateTensor(memory, const_cast<void*>(input.data), input.byte_size,
                                                     input.shape.data(), input.shape.size(), kind));
            input_ptrs.push_back(name.c_str());
        }
        for (const auto& name : output_names) output_ptrs.push_back(name.c_str());
        auto values = session->Run(Ort::RunOptions{nullptr}, input_ptrs.data(), tensors.data(), tensors.size(), output_ptrs.data(), output_ptrs.size());
        TensorResult result;
        result.manifest_sha256 = digest;
        result.backend = "onnxruntime-cpu";
        for (size_t i=0; i<values.size(); ++i) {
            auto info = values[i].GetTensorTypeAndShapeInfo();
            const auto& spec = manifest.at("outputs").at(output_names[i]);
            if (info.GetShape() != spec.at("shape").get<std::vector<int64_t>>() || info.GetElementType() != dtype(spec.at("dtype")))
                fail("E_GRAPH", "actual output contract mismatch");
            TensorOutput output;
            output.name = output_names[i]; output.dtype = spec.at("dtype"); output.shape = info.GetShape();
            size_t n = count(spec.at("shape"));
            if (info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
                const auto* data = values[i].GetTensorData<float>();
                for (size_t j=0; j<n; ++j) if (!std::isfinite(data[j])) fail("E_NUMERIC", "non-finite model output");
                output.floats.assign(data, data+n);
            } else if (info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL) {
                const auto* data = values[i].GetTensorData<bool>();
                for (size_t j=0; j<n; ++j) output.booleans.push_back(data[j] ? 1 : 0);
                if (output.name == "valid") for (size_t j=0; j<n; ++j) result.status.push_back(data[j] ? "valid" : "unavailable");
            } else fail("E_DTYPE", "unsupported output dtype");
            result.outputs.push_back(std::move(output));
        }
        return result;
    }

    json run(const json& request) {
        std::lock_guard<std::mutex> guard(mutex);
        const bool semantic = manifest.at("package_format_version") == "0.3";
        if (semantic && (!request.is_object() || !request.contains("semantics") || request.at("semantics") != manifest.at("input_semantics"))) fail("E_SEMANTICS", "input semantic contract mismatch");
        if (!request.is_object() || request.size() != (semantic ? 2u : 1u) || !request.contains("inputs")) fail("E_INPUT", "request fields do not match package profile");
        const auto& inputs = request.at("inputs");
        if (!inputs.is_object() || inputs.size() != names.size()) fail("E_INPUT", "exact graph inputs required");
        std::vector<Buffer> buffers(names.size());
        std::vector<Ort::Value> tensors;
        std::vector<const char*> input_ptrs, output_ptrs;
        auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        for (size_t i=0; i<names.size(); ++i) {
            if (!inputs.contains(names[i])) fail("E_INPUT", "missing graph input");
            const auto& input = inputs.at(names[i]);
            if (!input.is_object() || input.size() != 3 || !input.contains("shape") || !input.contains("dtype") || !input.contains("data")) fail("E_INPUT", "tensor requires shape, dtype and data");
            count(input.at("shape"));
            const auto& spec = manifest.at("inputs").at(names[i]);
            if (input.at("shape") != spec.at("shape") || input.at("dtype") != spec.at("dtype")) fail("E_SHAPE", "input shape or dtype mismatch");
            auto shape = spec.at("shape").get<std::vector<int64_t>>();
            size_t n = count(spec.at("shape"));
            const auto& data = input.at("data");
            if (!data.is_array() || data.size() != n) fail("E_SHAPE", "flat data length mismatch");
            auto kind = dtype(spec.at("dtype"));
            auto& buffer = buffers[i];
            if (kind == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
                for (const auto& x : data) {
                    if (!x.is_number()) fail("E_DTYPE", "float data must be numeric");
                    float value = x.get<float>();
                    if (!std::isfinite(value)) fail("E_NUMERIC", "non-finite float input");
                    buffer.floats.push_back(value);
                }
                tensors.push_back(Ort::Value::CreateTensor<float>(memory, buffer.floats.data(), n, shape.data(), shape.size()));
            } else if (kind == ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL) {
                buffer.booleans = std::make_unique<bool[]>(n);
                for (size_t j=0; j<n; ++j) {
                    if (!data[j].is_boolean()) fail("E_DTYPE", "mask data must be boolean");
                    buffer.booleans[j] = data[j].get<bool>();
                }
                tensors.push_back(Ort::Value::CreateTensor<bool>(memory, buffer.booleans.get(), n, shape.data(), shape.size()));
            } else {
                for (const auto& x : data) {
                    if (!x.is_number_integer() || (x.is_number_unsigned() && x.get<uint64_t>() > static_cast<uint64_t>(INT64_MAX))) fail("E_DTYPE", "int64 data required");
                    buffer.integers.push_back(x.get<int64_t>());
                }
                tensors.push_back(Ort::Value::CreateTensor<int64_t>(memory, buffer.integers.data(), n, shape.data(), shape.size()));
            }
            input_ptrs.push_back(names[i].c_str());
        }
        for (const auto& name : output_names) output_ptrs.push_back(name.c_str());
        auto values = session->Run(Ort::RunOptions{nullptr}, input_ptrs.data(), tensors.data(), tensors.size(), output_ptrs.data(), output_ptrs.size());
        json outputs = json::object();
        for (size_t i=0; i<values.size(); ++i) {
            auto info = values[i].GetTensorTypeAndShapeInfo();
            const auto& spec = manifest.at("outputs").at(output_names[i]);
            if (info.GetShape() != spec.at("shape").get<std::vector<int64_t>>()) fail("E_GRAPH", "actual output shape mismatch");
            size_t n = count(spec.at("shape"));
            json data = json::array();
            if (info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL) {
                auto ptr = values[i].GetTensorData<bool>();
                for (size_t j=0; j<n; ++j) data.push_back(ptr[j]);
            } else if (info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
                auto ptr = values[i].GetTensorData<float>();
                for (size_t j=0; j<n; ++j) {
                    if (!std::isfinite(ptr[j])) fail("E_NUMERIC", "non-finite model output");
                    data.push_back(ptr[j]);
                }
            } else fail("E_DTYPE", "output supports float32 or bool only");
            outputs[output_names[i]] = {{"shape", spec.at("shape")}, {"dtype", spec.at("dtype")}, {"data", data}};
        }
        json statuses = json::array();
        for (const auto& valid : outputs.at("valid").at("data")) statuses.push_back(valid.get<bool>() ? "valid" : "unavailable");
        return {{"outputs", outputs}, {"status", statuses}, {"manifest_sha256", digest}, {"backend", "onnxruntime-cpu"}};
    }
};

Runtime::Runtime(const std::string& directory) try : impl_(std::make_unique<Impl>(directory)) {}
catch (const json::exception&) { fail("E_MANIFEST", "missing or malformed manifest field"); }
catch (const Ort::Exception& e) { fail("E_GRAPH", e.what()); }
Runtime::~Runtime() = default;
TensorResult Runtime::infer_tensors(const std::vector<TensorView>& inputs) { return impl_->run_tensors(inputs); }
std::string Runtime::metadata() const { return impl_->manifest.dump(2); }
std::string Runtime::infer(const std::string& request) { return impl_->run(parse(request)).dump(); }
std::string Runtime::validate_vectors() {
    size_t passed = 0;
    const auto& validation = impl_->manifest.at("validation");
    const double atol = validation.at("atol"), rtol = validation.at("rtol");
    if (!std::isfinite(atol) || !std::isfinite(rtol) || atol < 0 || rtol < 0 || atol > 1e-3 || rtol > 1e-3) fail("E_VALIDATION", "invalid tolerance");
    if (!validation.at("cases").is_array() || validation.at("cases").empty()) fail("E_VALIDATION", "no golden vectors");
    for (const auto& item : validation.at("cases")) {
        const auto name = item.get<std::string>();
        auto request = parse(read(safe_path(impl_->root, name + ".request.json"), max_json));
        auto expected = parse(read(safe_path(impl_->root, name + ".expected.json"), max_json));
        auto actual = impl_->run(request).at("outputs");
        if (expected.size() != actual.size()) fail("E_VALIDATION", "output count mismatch");
        for (auto it = expected.begin(); it != expected.end(); ++it) {
            const auto& e = it.value(); const auto& a = actual.at(it.key());
            if (e.at("shape") != a.at("shape") || e.at("dtype") != a.at("dtype") || e.at("data").size() != a.at("data").size()) fail("E_VALIDATION", "tensor metadata mismatch");
            for (size_t i=0; i<e.at("data").size(); ++i) {
                if (e.at("dtype") == "bool") {
                    if (e.at("data")[i] != a.at("data")[i]) fail("E_VALIDATION", "mask mismatch");
                } else {
                    double x = e.at("data")[i].get<double>(), y = a.at("data")[i].get<double>();
                    if (!std::isfinite(x) || std::abs(x-y) > atol + rtol * std::abs(x)) fail("E_VALIDATION", "numerical mismatch");
                }
            }
        }
        ++passed;
    }
    return json({{"passed", passed}, {"backend", "onnxruntime-cpu"}, {"manifest_sha256", impl_->digest}}).dump();
}
}
