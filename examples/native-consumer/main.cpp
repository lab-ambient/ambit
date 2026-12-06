#include <ambit/runtime.hpp>
#include <iostream>
#include <exception>
int main(int argc, char** argv) {
    if (argc != 2) { std::cerr << "usage: consumer PACKAGE\n"; return 2; }
    try {
        ambit::Runtime runtime(argv[1]);
        std::cout << runtime.validate_vectors() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n'; return 1;
    }
}
