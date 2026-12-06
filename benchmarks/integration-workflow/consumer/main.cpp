#include <fstream>
#include <iostream>
#include <stdexcept>
#ifdef USE_AMBIT
#include <ambit/runtime.hpp>
#else
#include "checked_package.hpp"
#endif
int main(int argc,char** argv) try {
    if(argc!=3)throw std::runtime_error("usage: consumer PACKAGE REQUEST_JSON");
    std::ifstream input(argv[2]);if(!input)throw std::runtime_error("request unavailable");
    std::string request(std::istreambuf_iterator<char>(input),{});
#ifdef USE_AMBIT
    ambit::Runtime runtime(argv[1]);runtime.validate_vectors();std::cout<<runtime.infer(request)<<'\n';
#else
    CheckedPackage runtime(argv[1]);std::cout<<runtime.run(request)<<'\n';
#endif
    return 0;
} catch(const std::exception& e) { std::cerr<<e.what()<<'\n';return 2; }
