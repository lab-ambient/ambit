#include "ambit/ambit.h"
#include "ambit/runtime.hpp"
#include <cstdlib>
#include <cstring>
#include <exception>
#include <memory>
#include <new>
#include <stdexcept>
struct ambit_handle { ambit::Runtime runtime; explicit ambit_handle(const char* path) : runtime(path) {} };
namespace {
char* copy(const char* text, size_t size) {
    char* result = static_cast<char*>(std::malloc(size + 1));
    if (!result) throw std::bad_alloc();
    std::memcpy(result, text, size); result[size] = 0; return result;
}
void set_error(char** error, const char* message) noexcept {
    if (!error) return;
    try { *error = copy(message, std::strlen(message)); } catch (...) { *error = nullptr; }
}
}
extern "C" {
unsigned int ambit_abi_version(void) { return 1; }
int ambit_open(const char* path, ambit_handle** output, char** error) {
    if (error) *error = nullptr;
    if (output) *output = nullptr;
    try {
        if (!path || !output) throw std::invalid_argument("E_ARGUMENT: null open argument");
        *output = new ambit_handle(path); return 0;
    } catch (const std::exception& e) { set_error(error, e.what()); } catch (...) { set_error(error, "E_INTERNAL"); }
    return 1;
}
int ambit_infer(ambit_handle* handle, const char* request, size_t length, char** output, char** error) {
    if (error) *error = nullptr;
    if (output) *output = nullptr;
    try {
        if (!handle || !request || !output) throw std::invalid_argument("E_ARGUMENT: null infer argument");
        if (length > 16 * 1024 * 1024) throw std::invalid_argument("E_LIMIT: request too large");
        auto result = handle->runtime.infer(std::string(request, length));
        *output = copy(result.data(), result.size()); return 0;
    } catch (const std::exception& e) { set_error(error, e.what()); } catch (...) { set_error(error, "E_INTERNAL"); }
    return 1;
}
void ambit_close(ambit_handle* handle) { delete handle; }
void ambit_string_free(char* value) { std::free(value); }
}
