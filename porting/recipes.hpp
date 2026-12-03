// HIP C++17. The caller checks returned HIP status and owns all handles.
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>
#include <limits>
#include <type_traits>

// D01/D04. One event per in-flight slot, recorded after its producers in s.
inline hipError_t publish64(hipStream_t s, hipEvent_t system_release,
                            void* signal, uint64_t epoch, bool capturing) {
    auto rc = capturing
        ? hipEventRecordWithFlags(system_release, s, hipEventRecordExternal)
        : hipEventRecord(system_release, s);
    if (rc != hipSuccess) return rc;
    return hipStreamWriteValue64(s, signal, epoch, hipStreamWriteValueDefault);
}

// D03. Single CPU publisher, one outstanding threshold, one latched signal.
// Call when arming (with the current sequence) and on every sequence update.
template<class U>
inline bool reached_cyclic(U current, U target) {
    static_assert(std::is_unsigned_v<U> && (sizeof(U) == 4 || sizeof(U) == 8));
    constexpr U sign = U{1} << (std::numeric_limits<U>::digits - 1);
    return ((current - target) & sign) == 0;
}
template<class U>
inline void notify_if_reached(U current, U target, uint64_t* signal) {
    if (reached_cyclic(current, target))
        __atomic_store_n(signal, uint64_t{1}, __ATOMIC_RELEASE);
}

// D06. Full, converged groups of 32. The caller uses a 1-D block with size
// a multiple of 32. Vote over the active wave and then select the logical tile.
struct Votes32 { unsigned ballot, active, count; int first; };
__device__ inline Votes32 vote32(bool predicate, int value) {
    const unsigned long long participants = __activemask();
    const unsigned base = (threadIdx.x % warpSize) & ~31u;
    const auto bits = __ballot_sync(participants, predicate);
    const auto tile = static_cast<unsigned>(bits >> base);
    return {tile, static_cast<unsigned>(participants >> base),
            static_cast<unsigned>(__popc(tile)), __shfl_sync(participants, value, 0, 32)};
}

// D10. Call from one owning host thread/device. On success, ownership moves
// from s to ticket. Retain all buffer owners until collection succeeds.
struct RetiredStream {
    hipStream_t stream = nullptr;
    hipEvent_t done = nullptr;
    RetiredStream() = default;
    RetiredStream(const RetiredStream&) = delete;
    RetiredStream& operator=(const RetiredStream&) = delete;
};
inline hipError_t retire(hipStream_t& s, RetiredStream& ticket) {
    if (!s || ticket.stream || ticket.done) return hipErrorInvalidValue;
    hipEvent_t done;
    auto rc = hipEventCreateWithFlags(&done, hipEventDisableTiming);
    if (rc != hipSuccess) return rc;
    rc = hipEventRecord(done, s);
    if (rc != hipSuccess) {
        (void)hipEventDestroy(done);
        return rc;
    }
    ticket.stream = s;
    ticket.done = done;
    s = nullptr;
    return hipSuccess;
}
inline hipError_t collect(RetiredStream& ticket, bool drain = false) {
    if (!ticket.done) return hipErrorInvalidValue;
    if (ticket.stream) {
        auto rc = drain ? hipEventSynchronize(ticket.done) : hipEventQuery(ticket.done);
        if (rc != hipSuccess) return rc;  // NotReady: retry later, keeping ownership
        rc = hipStreamDestroy(ticket.stream);
        if (rc != hipSuccess) return rc;
        ticket.stream = nullptr;
    }
    auto rc = hipEventDestroy(ticket.done);
    if (rc == hipSuccess) ticket.done = nullptr;
    return rc;
}

// D14. Call the same wrapper from all launch sites for this kernel.
// The example touches the first and last byte, so it needs at least 2 bytes.
constexpr unsigned shared_cap = 1024;
static __global__ void sample_shared(unsigned* output, unsigned bytes) {
    extern __shared__ unsigned char tile[];
    tile[0] = 17;
    tile[bytes - 1] = 29;
    *output = unsigned(tile[0]) + tile[bytes - 1];
}
inline hipError_t launch_shared(hipStream_t s, unsigned* output, size_t bytes) {
    if (bytes < 2 || bytes > shared_cap) return hipErrorInvalidValue;
    sample_shared<<<1, 1, bytes, s>>>(output, static_cast<unsigned>(bytes));
    return hipGetLastError();
}
