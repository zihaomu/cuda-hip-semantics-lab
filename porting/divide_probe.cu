// CUDA runs its native intrinsic. HIP runs the migration helper on identical inputs.
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include "divide.hpp"
#else
#include <cuda_runtime.h>
#endif
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <strings.h>
#include <fstream>
#include <set>
#include <string>

#define TRY(call) do { auto rc = (call); if (int(rc) != 0) { \
    std::fprintf(stderr, "%s returned %d\n", #call, int(rc)); std::exit(2); } } while (0)

struct Row { unsigned x, y, result; };
__global__ void evaluate(Row* rows, unsigned n) {
    unsigned i = threadIdx.x;
    if (i >= n) return;
    float x = __uint_as_float(rows[i].x), y = __uint_as_float(rows[i].y);
#if defined(__HIPCC__)
    rows[i].result = __float_as_uint(fast_divide_large_y(x, y));
#else
    rows[i].result = __float_as_uint(__fdividef(x, y));
#endif
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    int devices = 0, version = 0, driver = 0;
    char pci[32]{};
    // Include the exact lower boundary, the next binary32 value, both signs,
    // a small denominator and infinity. Preserve signs of zero in the output.
    unsigned xs[] = {0u, 0x80000000u, 0x3f800000u, 0xbf800000u, 0x7f000000u,
                     0x7f800000u, 0xff800000u, 0x7fc00001u};
    unsigned ys[] = {0x40400000u, 0x7e800000u, 0x7e800001u, 0x7f000000u,
                     0xff000000u, 0x7f7fffffu, 0x7f800000u};
    Row rows[sizeof(xs)/4 * (sizeof(ys)/4)];
    unsigned n = 0;
    for (auto x : xs) for (auto y : ys) rows[n++] = {x, y, 0};
    Row* device = nullptr;
#if defined(__HIPCC__)
    TRY(hipGetDeviceCount(&devices)); TRY(hipDeviceGetPCIBusId(pci, sizeof(pci), 0));
    TRY(hipRuntimeGetVersion(&version)); TRY(hipDriverGetVersion(&driver));
#else
    TRY(cudaGetDeviceCount(&devices)); TRY(cudaDeviceGetPCIBusId(pci, sizeof(pci), 0));
    TRY(cudaRuntimeGetVersion(&version)); TRY(cudaDriverGetVersion(&driver));
#endif
    if (devices != 1 || strcasecmp(argv[1], pci)) return 3;
    std::printf("pci=%s runtime=%d driver=%d\n", pci, version, driver);
#if defined(__HIPCC__)
    TRY(hipMalloc(&device, sizeof(rows)));
    TRY(hipMemcpy(device, rows, sizeof(rows), hipMemcpyHostToDevice));
    evaluate<<<1, 64>>>(device,n); TRY(hipGetLastError());
    TRY(hipMemcpy(rows, device, sizeof(rows), hipMemcpyDeviceToHost)); TRY(hipFree(device));
#else
    TRY(cudaMalloc(&device, sizeof(rows)));
    TRY(cudaMemcpy(device, rows, sizeof(rows), cudaMemcpyHostToDevice));
    evaluate<<<1, 64>>>(device,n); TRY(cudaGetLastError());
    TRY(cudaMemcpy(rows, device, sizeof(rows), cudaMemcpyDeviceToHost)); TRY(cudaFree(device));
#endif
    for (auto row : rows) std::printf("%08x %08x %08x\n", row.x, row.y, row.result);
    std::ifstream maps("/proc/self/maps");
    std::set<std::string> libs;
    for (std::string line; std::getline(maps, line);) {
        auto pos = line.find('/');
        if (pos != std::string::npos && (line.find("libamdhip64") != line.npos ||
            line.find("libhsa-runtime64") != line.npos || line.find("libcuda") != line.npos))
            libs.insert(line.substr(pos));
    }
    for (const auto& lib : libs) std::printf("DSO %s\n", lib.c_str());
}
