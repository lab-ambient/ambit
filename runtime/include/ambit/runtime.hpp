#pragma once
#include <memory>
#include <string>
#include <vector>
#include <cstdint>
#include <cstddef>

namespace ambit {
// Non-owning input view. Buffers must be contiguous, aligned, and remain alive
// and unchanged until infer_tensors returns. Bool buffers use bytes 0 or 1.
struct InputSemantics {
    std::string unit;
    std::string preprocessing_id;
    std::string feature_schema_id;
};
struct TensorView {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    const void* data = nullptr;
    size_t byte_size = 0;
    InputSemantics semantics = {};
};
struct TensorOutput {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    std::vector<float> floats;
    std::vector<uint8_t> booleans;
};
struct TensorResult {
    std::vector<TensorOutput> outputs;
    std::vector<std::string> status;
    std::string manifest_sha256;
    std::string backend;
};
// Experimental C++ API: JSON or typed tensors. Tensor inputs are borrowed;
// outputs are owned. The instance is thread-safe through serialized runs.
class Runtime {
public:
    explicit Runtime(const std::string& package_directory);
    ~Runtime();
    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;
    std::string metadata() const;
    std::string infer(const std::string& request);
    TensorResult infer_tensors(const std::vector<TensorView>& inputs);
    std::string validate_vectors();
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
