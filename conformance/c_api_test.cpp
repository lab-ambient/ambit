#include "ambit/ambit.h"
#include <fstream>
#include <string>

int main(int argc, char** argv) {
    // Explicit checks remain enabled in Release builds (unlike assert).
    if (ambit_abi_version() != 1) return 1;
    char* error = nullptr;
    ambit_handle* handle = nullptr;
    if (ambit_open(nullptr, &handle, &error) != 1 || handle != nullptr || error == nullptr) return 2;
    ambit_string_free(error);
    if (argc != 3) return 3;
    if (ambit_open(argv[1], &handle, &error)) { ambit_string_free(error); return 4; }
    std::ifstream in(argv[2]);
    if (!in) { ambit_close(handle); return 5; }
    std::string request((std::istreambuf_iterator<char>(in)), {});
    bool success = true;
    for (int iteration = 0; iteration < 20; ++iteration) {
        char* output = nullptr;
        int status = ambit_infer(handle, "{}", 2, &output, &error);
        success = success && status == 1 && output == nullptr && error != nullptr;
        ambit_string_free(output); ambit_string_free(error);
        status = ambit_infer(handle, request.data(), request.size(), &output, &error);
        success = success && status == 0 && error == nullptr && output && std::string(output).find("onnxruntime-cpu") != std::string::npos;
        ambit_string_free(output); ambit_string_free(error);
    }
    ambit_close(handle);
    ambit_close(nullptr);
    ambit_string_free(nullptr);
    return success ? 0 : 6;
}
