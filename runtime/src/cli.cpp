#include <iostream>
#include <string_view>
#include "ambit/version.hpp"

int main(int argc, char** argv) {
    const std::string_view command = argc > 1 ? argv[1] : "--help";
    if (command == "--version" && argc == 2) {
        std::cout << "Ambit " << ambit::version << " (development scaffold)\n";
        return 0;
    }
    if (command == "--help" || command == "help") {
        std::cout << "Ambit — by Lab Ambient\n"
                     "Usage: ambit --version | --help\n"
                     "Planned: inspect, validate, run, serve\n"
                     "No inference backend is included in this scaffold.\n";
        return 0;
    }
    std::cerr << "E_NOT_IMPLEMENTED: command '" << command
              << "' is not available; no model was executed.\n";
    return 2;
}
