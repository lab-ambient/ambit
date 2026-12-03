#pragma once
#include <memory>
#include <string>

namespace ambit {
// Experimental C++ API. Requests/results use the documented JSON tensor format.
// Each call owns its buffers. The instance is thread-safe through serialized runs.
class Runtime {
public:
    explicit Runtime(const std::string& package_directory);
    ~Runtime();
    Runtime(const Runtime&) = delete;
    Runtime& operator=(const Runtime&) = delete;
    std::string metadata() const;
    std::string infer(const std::string& request);
    std::string validate_vectors();
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
