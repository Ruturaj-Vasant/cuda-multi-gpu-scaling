// linktest.cu: measures the links a multi-GPU program depends on.
//   1. Can GPU0 and GPU1 access each other directly (P2P)?
//   2. Host->GPU and GPU->host bandwidth (pinned memory), per GPU.
//   3. GPU0->GPU1 copy: (a) direct peer copy (if P2P), (b) staged through pinned host memory.
//   4. Latency (time for a tiny 8-byte message) for each path.
// Build: nvcc -O3 -o linktest linktest.cu      Run: ./linktest
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <chrono>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t ck_e = (x); if (ck_e != cudaSuccess) { \
    printf("CUDA error %s at %s:%d\n", cudaGetErrorString(ck_e), __FILE__, __LINE__); exit(1);} } while (0)

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Median wall time of `reps` calls of fn(), after 2 warm-up calls (every fn() here ends synchronized).
template <class F> static double timeit(F fn, int reps = 10) {
    std::vector<double> times;
    fn(); fn();
    for (int i = 0; i < reps; i++) {
        double start = now();
        fn();
        times.push_back(now() - start);
    }
    std::sort(times.begin(), times.end());
    return times[reps / 2];
}

int main() {
    int ngpu = 0; CK(cudaGetDeviceCount(&ngpu));
    printf("GPUs: %d\n", ngpu);
    for (int d = 0; d < ngpu; d++) {
        cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, d));
        printf("  GPU%d: %s, sm_%d%d, %d SMs, %.1f GB, bus %d-bit\n", d, prop.name, prop.major, prop.minor,
               prop.multiProcessorCount, prop.totalGlobalMem / 1e9, prop.memoryBusWidth);
    }
    const size_t big = 256ull << 20, tiny = 8;   // 256 MB and 8 bytes
    char *h; CK(cudaMallocHost(&h, big));
    char *dbuf[2] = {nullptr, nullptr};          // only GPU0 and GPU1 are tested
    for (int d = 0; d < ngpu && d < 2; d++) { CK(cudaSetDevice(d)); CK(cudaMalloc(&dbuf[d], big)); }

    printf("\nHost <-> GPU (pinned, 256 MB; latency = 8 B copy)\n");
    for (int d = 0; d < ngpu && d < 2; d++) {
        CK(cudaSetDevice(d));
        double h2d = timeit([&] { CK(cudaMemcpy(dbuf[d], h, big, cudaMemcpyHostToDevice)); });
        double d2h = timeit([&] { CK(cudaMemcpy(h, dbuf[d], big, cudaMemcpyDeviceToHost)); });
        double lat = timeit([&] { CK(cudaMemcpy(dbuf[d], h, tiny, cudaMemcpyHostToDevice)); }, 50);
        printf("  GPU%d: H2D %.2f GB/s, D2H %.2f GB/s, H2D latency %.1f us\n", d, big / h2d / 1e9, big / d2h / 1e9, lat * 1e6);
    }
    if (ngpu < 2) { printf("\nOnly one GPU: no GPU-to-GPU tests.\n"); return 0; }

    int a01 = 0, a10 = 0;
    CK(cudaDeviceCanAccessPeer(&a01, 0, 1)); CK(cudaDeviceCanAccessPeer(&a10, 1, 0));
    printf("\nP2P supported: GPU0->GPU1 %s, GPU1->GPU0 %s\n", a01 ? "YES" : "no", a10 ? "YES" : "no");

    // (a) cudaMemcpyPeer: uses direct P2P if enabled, otherwise the driver stages it.
    auto peer = [&](size_t bytes) {
        CK(cudaMemcpyPeer(dbuf[1], 1, dbuf[0], 0, bytes));
        CK(cudaSetDevice(1)); CK(cudaDeviceSynchronize());
        CK(cudaSetDevice(0));
    };
    CK(cudaSetDevice(0));
    double t_drv = timeit([&] { peer(big); }), l_drv = timeit([&] { peer(tiny); }, 50);
    printf("\nGPU0 -> GPU1, 256 MB\n");
    printf("  cudaMemcpyPeer, P2P NOT enabled (driver path): %.2f GB/s, latency %.1f us\n", big / t_drv / 1e9, l_drv * 1e6);
    if (a01 && a10) {
        CK(cudaSetDevice(0)); CK(cudaDeviceEnablePeerAccess(1, 0));
        CK(cudaSetDevice(1)); CK(cudaDeviceEnablePeerAccess(0, 0));
        CK(cudaSetDevice(0));
        double t_p2p = timeit([&] { peer(big); }), l_p2p = timeit([&] { peer(tiny); }, 50);
        printf("  cudaMemcpyPeer, P2P enabled (direct):          %.2f GB/s, latency %.1f us\n", big / t_p2p / 1e9, l_p2p * 1e6);
    }
    // (b) Explicitly staged through pinned host memory (what our programs do without P2P).
    auto staged = [&](size_t bytes) {
        CK(cudaSetDevice(0)); CK(cudaMemcpy(h, dbuf[0], bytes, cudaMemcpyDeviceToHost));
        CK(cudaSetDevice(1)); CK(cudaMemcpy(dbuf[1], h, bytes, cudaMemcpyHostToDevice));
    };
    double t_st = timeit([&] { staged(big); }), l_st = timeit([&] { staged(tiny); }, 50);
    printf("  staged via pinned host (D2H then H2D):        %.2f GB/s, latency %.1f us\n", big / t_st / 1e9, l_st * 1e6);
    return 0;
}
