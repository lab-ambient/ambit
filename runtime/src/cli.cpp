#include "ambit/runtime.hpp"
#include "ambit/version.hpp"
#include <httplib.h>
#include <json.hpp>
#include <fstream>
#include <filesystem>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    try {
        const std::string command = argc > 1 ? argv[1] : "--help";
        if (command == "--version" && argc == 2) { std::cout << "Ambit " << ambit::version << "\n"; return 0; }
        if (command == "--help" || command == "help") {
            std::cout << "Ambit — by Lab Ambient\n"
                         "  ambit inspect PACKAGE\n  ambit validate PACKAGE\n"
                         "  ambit run PACKAGE --input REQUEST.json\n"
                         "  ambit stream PACKAGE < requests.jsonl\n"
                         "  ambit serve PACKAGE [--port PORT]\n"
                         "Experimental CPU inference; fixed-shape package formats 0.2 and 0.3.\n";
            return 0;
        }
        if (command != "inspect" && command != "validate" && command != "run" && command != "stream" && command != "serve") throw std::runtime_error("E_ARGUMENT: unknown command");
        if (argc < 3) throw std::runtime_error("E_ARGUMENT: package path required");
        if ((command == "inspect" || command == "validate" || command == "stream") && argc != 3) throw std::runtime_error("E_ARGUMENT: unexpected arguments");
        if (command == "run" && (argc != 5 || std::string(argv[3]) != "--input")) throw std::runtime_error("E_ARGUMENT: expected --input REQUEST.json");
        if (command == "serve" && !(argc == 3 || (argc == 5 && std::string(argv[3]) == "--port"))) throw std::runtime_error("E_ARGUMENT: expected optional --port PORT");
        ambit::Runtime runtime(argv[2]);
        if (command == "inspect") std::cout << runtime.metadata() << '\n';
        else if (command == "validate") std::cout << runtime.validate_vectors() << '\n';
        else if (command == "stream") {
            std::cin.tie(nullptr);
            std::vector<char> buffer(16 * 1024 * 1024 + 2);
            for (size_t line = 1;; ++line) {
                std::cin.getline(buffer.data(), buffer.size());
                if (std::cin.bad()) throw std::runtime_error("E_IO: cannot read stream");
                if (std::cin.eof() && !std::cin.gcount()) break;
                try {
                    if (std::cin.fail()) throw std::runtime_error("E_LIMIT: request exceeds 16 MiB");
                    const auto size = std::cin.gcount() - (std::cin.eof() ? 0 : 1);
                    if (size > 16 * 1024 * 1024) throw std::runtime_error("E_LIMIT: request exceeds 16 MiB");
                    std::string request(buffer.data(), size);
                    if (request.find('\0') != std::string::npos) throw std::runtime_error("E_JSON: embedded NUL");
                    std::cout << runtime.infer(request) << '\n' << std::flush;
                    if (!std::cout) throw std::runtime_error("E_IO: cannot write result");
                } catch (const std::exception& e) {
                    throw std::runtime_error("line " + std::to_string(line) + ": " + e.what());
                }
                if (std::cin.eof()) break;
            }
        } else if (command == "run") {
            if (!std::filesystem::is_regular_file(argv[4]) || std::filesystem::file_size(argv[4]) > 16 * 1024 * 1024) throw std::runtime_error("E_LIMIT: request file missing or too large");
            std::ifstream in(argv[4], std::ios::binary);
            if (!in) throw std::runtime_error("E_IO: cannot open request");
            std::string request((std::istreambuf_iterator<char>(in)), {});
            std::cout << runtime.infer(request) << '\n';
        } else {
            int port = 8080;
            if (argc == 5) {
                size_t consumed = 0; port = std::stoi(argv[4], &consumed);
                if (consumed != std::string(argv[4]).size()) throw std::runtime_error("E_ARGUMENT: invalid port");
            }
            if (port < 1024 || port > 65535) throw std::runtime_error("E_ARGUMENT: port must be 1024..65535");
            httplib::Server server;
            server.new_task_queue = [] { return new httplib::ThreadPool(2, 8); };
            server.set_payload_max_length(16 * 1024 * 1024);
            server.set_read_timeout(5, 0); server.set_write_timeout(5, 0);
            server.Get("/v1/health", [](const auto&, auto& res) { res.set_content("{\"status\":\"ok\"}", "application/json"); });
            server.Get("/v1/model", [&](const auto&, auto& res) { res.set_content(runtime.metadata(), "application/json"); });
            server.Post("/v1/infer", [&](const auto& req, auto& res) {
                try {
                    if (req.has_header("Origin")) { res.status = 403; res.set_content("{\"error\":\"browser origins disabled\"}", "application/json"); return; }
                    res.set_content(runtime.infer(req.body), "application/json");
                } catch (const std::exception& e) {
                    res.status = 400;
                    res.set_content(nlohmann::json({{"error", e.what()}}).dump(), "application/json");
                }
            });
            std::cerr << "Ambit listening on http://127.0.0.1:" << port << " (local development only)\n";
            if (!server.listen("127.0.0.1", port)) throw std::runtime_error("E_SERVER: cannot listen");
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << nlohmann::json({{"error", error.what()}}).dump() << '\n';
        return 2;
    }
}
