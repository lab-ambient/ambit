#pragma once
#include <memory>
#include <type_traits>
#include <utility>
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
// Borrow a named vector. Byte vectors represent boolean masks, checked at inference.
// Keep the vector alive and do not resize it while the view is in use.
template<class T>
TensorView tensor_view(std::string name, std::vector<int64_t> shape,
                       const std::vector<T>& values, InputSemantics semantics = {}) {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, uint8_t> ||
                  std::is_same_v<T, int64_t>, "Expected float, uint8_t mask or int64_t");
    const char* dtype = std::is_same_v<T, float> ? "float32" :
                        std::is_same_v<T, uint8_t> ? "bool" : "int64";
    return {std::move(name), dtype, std::move(shape), values.data(),
            values.size() * sizeof(T), std::move(semantics)};
}
template<class T>
TensorView tensor_view(std::string, std::vector<int64_t>,
                       const std::vector<T>&&, InputSemantics = {}) = delete;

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
