// Standalone HIP port of the behaviors discussed in the article. Linux, C++17.
#include "recipes.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <string>
#include <strings.h>
#include <thread>
#include <vector>
using namespace std::chrono_literals;

static void check(hipError_t rc, const char* expr) {
    if (rc == hipSuccess) return;
    std::fprintf(stderr, "%s: %s\n", expr, hipGetErrorString(rc));
    std::exit(2);
}
#define HIP(call) check((call), #call)
static void require(bool ok, const char* item) {
    if (!ok) { std::fprintf(stderr, "failed: %s\n", item); std::exit(1); }
}
__global__ void write_epoch(unsigned* out, unsigned epoch) {
    unsigned i = blockDim.x * blockIdx.x + threadIdx.x;
    out[i] = 107u * epoch + 13007u * i;
}
static void publication_and_wait(hipStream_t s) {
    constexpr unsigned count = 256 * 1024;
    unsigned *host, *alias;
    HIP(hipHostMalloc(&host, count * sizeof(*host), hipHostMallocMapped | hipHostMallocCoherent));
    HIP(hipHostGetDevicePointer(reinterpret_cast<void**>(&alias), host, 0));
    void* slot;
    HIP(hipExtMallocWithFlags(&slot, sizeof(uint64_t), hipMallocSignalMemory));
    auto* ready = static_cast<uint64_t*>(slot);
    __atomic_store_n(ready, uint64_t{0}, __ATOMIC_RELEASE);
    hipEvent_t release;
    HIP(hipEventCreateWithFlags(&release, hipEventDisableTiming | hipEventReleaseToSystem));
    for (unsigned epoch = 1; epoch <= 32; ++epoch) {
        write_epoch<<<count / 256, 256, 0, s>>>(alias, epoch);
        HIP(hipGetLastError());
        HIP(publish64(s, release, ready, epoch, false));
        auto deadline = std::chrono::steady_clock::now() + 3s;
        while (__atomic_load_n(ready, __ATOMIC_ACQUIRE) != epoch)
            require(std::chrono::steady_clock::now() < deadline, "publication deadline");
        // Check every word before synchronize. This CPU also owns slot reuse.
        for (unsigned i = 0; i < count; ++i)
            require(host[i] == 107u * epoch + 13007u * i, "snapshot at ready");
        HIP(hipStreamSynchronize(s));
    }
    std::puts("D01/D04 eager WRITE64: 32 x 1 MiB at ready OK");
    int can_wait;
    HIP(hipDeviceGetAttribute(&can_wait, hipDeviceAttributeCanUseStreamWaitValue, 0));
    if (!can_wait) {
        std::puts("D02/D03 skipped: device does not advertise stream WAIT");
    } else {
        require(reached_cyclic(uint32_t{0}, UINT32_MAX) && reached_cyclic(uint64_t{0}, UINT64_MAX)
             && !reached_cyclic(UINT32_MAX, uint32_t{0}) && !reached_cyclic(UINT64_MAX, uint64_t{0})
             && !reached_cyclic(uint64_t{1} << 63, uint64_t{0}), "cyclic compare");
        __atomic_store_n(ready, uint64_t{0}, __ATOMIC_RELEASE); // previous slot drained
        notify_if_reached(UINT64_MAX, uint64_t{0}, ready);
        require(__atomic_load_n(ready, __ATOMIC_ACQUIRE) == 0, "too early");
        // Independent CPU producer is armed before submitting the WAIT. Its
        // real sequence advances across zero to 1, skipping the target 0.
        std::thread producer([&] {
            std::this_thread::sleep_for(20ms);
            notify_if_reached(uint64_t{1}, uint64_t{0}, ready);
        });
        HIP(hipStreamWaitValue64(s, ready, 1, hipStreamWaitValueEq, UINT64_MAX));
        write_epoch<<<count / 256, 256, 0, s>>>(alias, 99);
        HIP(hipGetLastError());
        producer.join();
        HIP(hipStreamSynchronize(s));
        require(host[count - 1] == 107u * 99 + 13007u * (count - 1), "post-WAIT work");
        std::puts("D02/D03 full-word EQ and CPU cyclic threshold OK");
    }
    HIP(hipEventDestroy(release)); HIP(hipFree(ready)); HIP(hipHostFree(host));
}

static void buffer_lifetimes(hipStream_t s) {
    constexpr size_t bytes = 4096 + 32;
    unsigned char *stage, *device;
    HIP(hipHostMalloc(&stage, bytes, hipHostMallocDefault));
    int pools;
    HIP(hipDeviceGetAttribute(&pools, hipDeviceAttributeMemoryPoolsSupported, 0));
    if (pools) { HIP(hipMallocAsync(&device, bytes, s)); }
    else { HIP(hipMalloc(&device, bytes)); }
    std::fill_n(stage, bytes, 0x37);
    HIP(hipMemcpyAsync(device, stage, bytes, hipMemcpyHostToDevice, s));
    HIP(hipMemsetAsync(device + 16, 0xab, 4096, s));
    HIP(hipMemcpyAsync(stage, device, bytes, hipMemcpyDeviceToHost, s));
    if (pools) HIP(hipFreeAsync(device, s)); // last use is ordered before free
    HIP(hipStreamSynchronize(s));           // CPU may now read/reuse stage
    for (size_t i = 0; i < bytes; ++i)
        require(stage[i] == ((i >= 16 && i < 4112) ? 0xab : 0x37), "fill / guard bytes");
    if (!pools) HIP(hipFree(device));
    HIP(hipHostFree(stage));
    std::printf("D05/D09/D11 pinned staging, offset fill with guards, pools=%d OK\n", pools);
}

__global__ __launch_bounds__(256) void group_example(Votes32* votes, unsigned* records,
                                                      unsigned record_capacity) {
    __shared__ int tile[64]; // one block of 64 threads in this example
    const unsigned i = threadIdx.x;
    tile[i] = int(i);
    __syncthreads();
    votes[i] = vote32(i % 2 == i / 32, tile[(i + 1) % 64]);
    if (i < record_capacity) records[i] = unsigned(tile[i]) * 3;
}
static void group_and_limits(hipStream_t s) {
    // CUDA's cache-preference call is optional for this algorithm. Shared
    // storage (LDS) and the barrier above express the reuse it actually needs.
    constexpr unsigned capacity = 7;
    Votes32* votes;
    unsigned* records;
    HIP(hipMalloc(&votes, 64 * sizeof(Votes32)));
    HIP(hipMalloc(&records, (capacity + 1) * sizeof(unsigned)));
    HIP(hipMemsetAsync(records, 0xff, (capacity + 1) * sizeof(unsigned), s));
    size_t fifo;
    auto rc = hipDeviceGetLimit(&fifo, hipLimitPrintfFifoSize);
    if (rc != hipSuccess && rc != hipErrorUnsupportedLimit) HIP(rc);
    if (rc == hipErrorUnsupportedLimit) (void)hipGetLastError(); // consumed, expected
    int active_blocks;
    HIP(hipOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks, group_example, 64, 0));
    group_example<<<1, 64, 0, s>>>(votes, records, capacity);
    HIP(hipGetLastError());
    HIP(hipStreamSynchronize(s));
    Votes32 cpu[64]; unsigned log[capacity + 1];
    HIP(hipMemcpy(cpu, votes, sizeof(cpu), hipMemcpyDeviceToHost));
    HIP(hipMemcpy(log, records, sizeof(log), hipMemcpyDeviceToHost));
    for (unsigned i = 0; i < 64; ++i) {
        const bool lower = i < 32;
        require(cpu[i].ballot == (lower ? 0x55555555u : 0xaaaaaaaau) &&
                cpu[i].active == UINT32_MAX && cpu[i].count == 16 &&
                cpu[i].first == (lower ? 1 : 33), "vote/active/count/shuffle");
    }
    for (unsigned i = 0; i < capacity; ++i) require(log[i] == i * 3, "log record");
    require(log[capacity] == UINT32_MAX && active_blocks > 0, "capacity/occupancy");
    std::printf("D06/D07/D08/D12: 64 lanes, bounded log %u/64, FIFO rc=%d, active blocks=%d OK\n",
                capacity, int(rc), active_blocks);
    HIP(hipFree(records)); HIP(hipFree(votes));
}

__global__ void finite_work(unsigned* dest, unsigned long long cycles) {
    auto start = clock64();
    while (clock64() - start < cycles) {}
    *dest = 71;
}
static void retire_and_read() {
    unsigned *host, *alias;
    HIP(hipHostMalloc(&host, sizeof(unsigned), hipHostMallocMapped | hipHostMallocCoherent));
    HIP(hipHostGetDevicePointer(reinterpret_cast<void**>(&alias), host, 0));
    hipStream_t s;
    HIP(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    finite_work<<<1,1,0,s>>>(alias, 1); HIP(hipGetLastError()); HIP(hipStreamSynchronize(s));
    *host = 0;
    finite_work<<<1,1,0,s>>>(alias, 55000000); HIP(hipGetLastError());
    RetiredStream ticket;
    HIP(retire(s, ticket)); require(s == nullptr, "stream ownership transferred");
    auto rc = collect(ticket);
    const bool pending = rc == hipErrorNotReady;
    if (pending) HIP(collect(ticket, true)); else HIP(rc);
    require(*host == 71 && !ticket.stream && !ticket.done, "retirement / mapped alias");
    std::printf("D10/D13 retired pending=%d, mapped output=71 OK\n", int(pending));
    HIP(hipHostFree(host));
}
static void launch_policy(hipStream_t s) {
    unsigned *device, host = 0;
    HIP(hipMalloc(&device, sizeof(unsigned)));
    HIP(hipFuncSetAttribute(reinterpret_cast<const void*>(sample_shared),
                            hipFuncAttributeMaxDynamicSharedMemorySize, shared_cap));
    HIP(launch_shared(s, device, 512));
    HIP(hipStreamSynchronize(s)); HIP(hipMemcpy(&host, device, sizeof(host), hipMemcpyDeviceToHost));
    require(host == 46, "legal shared size");
    HIP(hipMemsetAsync(device, 0, sizeof(*device), s));
    require(launch_shared(s, device, 2048) == hipErrorInvalidValue, "cap");
    HIP(hipStreamSynchronize(s)); HIP(hipMemcpy(&host, device, sizeof(host), hipMemcpyDeviceToHost));
    require(host == 0, "rejected launch must leave output alone");
    HIP(hipFree(device));
    int lowest, highest;
    HIP(hipDeviceGetStreamPriorityRange(&lowest, &highest));
    for (int requested : {highest, 0, lowest}) {
        hipStream_t priority_stream; int actual;
        HIP(hipStreamCreateWithPriority(&priority_stream, hipStreamNonBlocking, requested));
        HIP(hipStreamGetPriority(priority_stream, &actual));
        require(actual == std::clamp(requested, highest, lowest), "priority class");
        HIP(hipStreamDestroy(priority_stream));
    }
    std::printf("D14/D15 accepted 512, rejected 2048 before dispatch; priority [%d,%d] OK\n",
                highest, lowest);
}
int main(int argc, char** argv) {
    if (argc != 2) return 2;
    int n; char pci[32]{};
    HIP(hipGetDeviceCount(&n)); HIP(hipDeviceGetPCIBusId(pci, sizeof(pci), 0));
    require(n == 1 && !strcasecmp(argv[1], pci), "expected single PCI device");
    hipDeviceProp_t p; HIP(hipGetDeviceProperties(&p, 0));
    std::printf("pci=%s gpu=%s arch=%s warp=%d\n", pci, p.name, p.gcnArchName, p.warpSize);
    hipStream_t s; HIP(hipStreamCreateWithFlags(&s, hipStreamNonBlocking));
    publication_and_wait(s); buffer_lifetimes(s); group_and_limits(s);
    retire_and_read(); launch_policy(s); HIP(hipStreamDestroy(s));
    std::ifstream maps("/proc/self/maps"); std::set<std::string> dsos;
    for (std::string line; std::getline(maps, line);) {
        auto pos = line.find('/');
        if (pos != line.npos && (line.find("libamdhip64") != line.npos ||
            line.find("libhsa-runtime64") != line.npos)) dsos.insert(line.substr(pos));
    }
    for (const auto& path : dsos) std::printf("DSO %s\n", path.c_str());
}
