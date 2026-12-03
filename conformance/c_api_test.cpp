#include "ambit/ambit.h"
#include <cassert>
#include <fstream>
#include <string>
int main(int argc, char** argv) {
    assert(ambit_abi_version() == 1);
    char* error = nullptr;
    ambit_handle* handle = nullptr;
    if (ambit_open(nullptr, &handle, &error) != 1 || handle != nullptr || error == nullptr) return 1;
    ambit_string_free(error);
    if (argc != 3) return 2;
    if (ambit_open(argv[1], &handle, &error)) { ambit_string_free(error); return 3; }
    std::ifstream in(argv[2]);
    std::string request((std::istreambuf_iterator<char>(in)), {});
    char* output = nullptr;
    int status = ambit_infer(handle, request.data(), request.size(), &output, &error);
    bool success = status == 0 && output && std::string(output).find("onnxruntime-cpu") != std::string::npos;
    ambit_string_free(output); ambit_string_free(error); ambit_close(handle);
    return success ? 0 : 4;
}
