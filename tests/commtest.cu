// commtest.cu: four quick measurements for the multi-GPU project.
//
//   ./commtest setup                 1) cost of bringing up GPU0 and then GPU1 (fresh process)
//   ./commtest pipe                  2) GPU0->GPU1 through host memory: plain vs. chunked pipeline
//                                    3) both directions at the same time (like a halo swap)
//   ./commtest triad <gpu> <reps>    4a) memory-bound kernel speed on one GPU (straggler victim)
//   ./commtest busy <gpu> <sec> <compute|memory>   4b) noise job that keeps a GPU busy
//
// Build: nvcc -O3 -std=c++17 -arch=native -o commtest commtest.cu
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include <chrono>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t ck_e = (x); if (ck_e != cudaSuccess) { \
    printf("CUDA error %s at %s:%d\n", cudaGetErrorString(ck_e), __FILE__, __LINE__); exit(1);} } while (0)

static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
// Median wall time of `reps` calls of fn(), after 2 warm-up calls.
template <class F> static double median_time(F fn, int reps = 10) {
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

// ---------------------------------------------------------------- 1) setup cost
static void setup_test() {
    double t0 = now();
    CK(cudaSetDevice(0)); CK(cudaFree(0));         // creates the context on GPU0
    double t1 = now();
    CK(cudaSetDevice(1)); CK(cudaFree(0));         // creates the context on GPU1
    double t2 = now();
    void *dbuf; CK(cudaMalloc(&dbuf, 1ull << 30));       // 1 GB on GPU1
    double t3 = now();
    void *hbuf; CK(cudaMallocHost(&hbuf, 1ull << 30));   // 1 GB pinned host memory
    double t4 = now();
    int p2p = 0; CK(cudaDeviceCanAccessPeer(&p2p, 1, 0));
    double t5 = now(), t6 = t5;                      // stays 0 ms when P2P is not supported
    if (p2p) { CK(cudaDeviceEnablePeerAccess(0, 0)); t6 = now(); }
    printf("setup: first GPU (driver + context) %.1f ms | second GPU context %.1f ms | "
           "cudaMalloc 1 GB %.2f ms | cudaMallocHost 1 GB %.1f ms | enable P2P %s %.2f ms\n",
           (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3, (t4 - t3) * 1e3,
           p2p ? "yes" : "n/a", (t6 - t5) * 1e3);
}

// ---------------------------------------------------------------- 2) + 3) host-staged copies
struct Dir {                      // one direction: src GPU -> pinned host buffer -> dst GPU
    int src, dst;
    char *dsrc, *ddst, *h;           // buffer on the src GPU, on the dst GPU, pinned host staging buffer
    cudaStream_t s_out, s_in;        // s_out on src GPU (D2H), s_in on dst GPU (H2D)
    std::vector<cudaEvent_t> ev;     // recorded on src GPU after each chunk's D2H
};
static Dir make_dir(int src, int dst, size_t bytes, int max_chunks) {
    Dir d; d.src = src; d.dst = dst;
    CK(cudaSetDevice(src)); CK(cudaMalloc(&d.dsrc, bytes)); CK(cudaMemset(d.dsrc, 1, bytes));
    CK(cudaStreamCreateWithFlags(&d.s_out, cudaStreamNonBlocking));
    d.ev.resize(max_chunks);
    for (auto &ev : d.ev) CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
    CK(cudaSetDevice(dst)); CK(cudaMalloc(&d.ddst, bytes));
    CK(cudaStreamCreateWithFlags(&d.s_in, cudaStreamNonBlocking));
    CK(cudaMallocHost(&d.h, bytes));
    return d;
}
// Issue a chunked, pipelined copy: chunk i's H2D overlaps chunk i+1's D2H.
// chunk == bytes gives the plain "D2H then H2D" copy.
static void issue(Dir &d, size_t bytes, size_t chunk) {
    int i = 0;
    for (size_t off = 0; off < bytes; off += chunk, i++) {
        size_t len = std::min(chunk, bytes - off);
        CK(cudaSetDevice(d.src));
        CK(cudaMemcpyAsync(d.h + off, d.dsrc + off, len, cudaMemcpyDeviceToHost, d.s_out));
        CK(cudaEventRecord(d.ev[i], d.s_out));
        CK(cudaSetDevice(d.dst));
        CK(cudaStreamWaitEvent(d.s_in, d.ev[i], 0));
        CK(cudaMemcpyAsync(d.ddst + off, d.h + off, len, cudaMemcpyHostToDevice, d.s_in));
    }
}
static void finish(Dir &d) { CK(cudaStreamSynchronize(d.s_in)); CK(cudaStreamSynchronize(d.s_out)); }

// The source was filled with 1s: the last MB at the destination must be all 1s too.
static bool check(Dir &d, size_t bytes) {
    std::vector<char> tail(1 << 20);
    CK(cudaSetDevice(d.dst));
    CK(cudaMemcpy(tail.data(), d.ddst + bytes - tail.size(), tail.size(), cudaMemcpyDeviceToHost));
    for (char c : tail) if (c != 1) return false;
    return true;
}

// "4 MB" or "256 KB"
static std::string chunk_label(size_t c) {
    return c >= (1 << 20) ? std::to_string(c >> 20) + " MB" : std::to_string(c >> 10) + " KB";
}

static void pipe_test() {
    const size_t bytes = 256ull << 20;
    const size_t chunks[] = {256ull << 20, 64ull << 20, 16ull << 20, 4ull << 20, 1ull << 20, 256ull << 10, 64ull << 10};
    const int max_chunks = bytes / (64 << 10) + 1;
    Dir a = make_dir(0, 1, bytes, max_chunks);   // GPU0 -> GPU1
    Dir b = make_dir(1, 0, bytes, max_chunks);   // GPU1 -> GPU0

    printf("\n2) One direction, GPU0 -> GPU1, 256 MB through pinned host memory\n");
    printf("   %-10s %10s\n", "chunk", "GB/s");
    for (size_t c : chunks) {
        double t = median_time([&] { issue(a, bytes, c); finish(a); });
        printf("   %-10s %10.2f%s\n", chunk_label(c).c_str(), bytes / t / 1e9,
               c == bytes ? "   (plain: D2H then H2D)" : "");
    }
    printf("   result correct: %s\n", check(a, bytes) ? "yes" : "NO");

    printf("\n3) Both directions at once (GPU0->GPU1 and GPU1->GPU0, 256 MB each)\n");
    printf("   %-10s %18s %18s\n", "chunk", "per direction GB/s", "total GB/s");
    for (size_t c : chunks) {
        double t = median_time([&] { issue(a, bytes, c); issue(b, bytes, c); finish(a); finish(b); });
        printf("   %-10s %18.2f %18.2f\n", chunk_label(c).c_str(), bytes / t / 1e9, 2 * bytes / t / 1e9);
    }
    printf("   result correct: %s / %s\n", check(a, bytes) ? "yes" : "NO", check(b, bytes) ? "yes" : "NO");

    // Driver path for comparison: cudaMemcpyPeerAsync both directions on separate streams.
    int p2p = 0; CK(cudaDeviceCanAccessPeer(&p2p, 0, 1));
    auto both_peer = [&] {
        CK(cudaSetDevice(0)); CK(cudaMemcpyPeerAsync(a.ddst, 1, a.dsrc, 0, bytes, a.s_out));
        CK(cudaSetDevice(1)); CK(cudaMemcpyPeerAsync(b.ddst, 0, b.dsrc, 1, bytes, b.s_out));
        finish(a); finish(b);
    };
    double t_off = median_time(both_peer);
    printf("   cudaMemcpyPeerAsync both ways, P2P off: %.2f GB/s per direction\n", bytes / t_off / 1e9);
    if (p2p) {
        CK(cudaSetDevice(0)); CK(cudaDeviceEnablePeerAccess(1, 0));
        CK(cudaSetDevice(1)); CK(cudaDeviceEnablePeerAccess(0, 0));
        double t_on = median_time(both_peer);
        printf("   cudaMemcpyPeerAsync both ways, P2P on:  %.2f GB/s per direction\n", bytes / t_on / 1e9);
    }
}

// ---------------------------------------------------------------- 4) straggler
// triad is the memory-bound victim; spin is the compute-bound noise job.
__global__ void triad(float *a, const float *b, const float *c, float s, size_t n) {
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        a[i] = b[i] + s * c[i];
}
__global__ void spin(float *out, int iters) {
    float x = threadIdx.x * 1e-3f, y = 1.0001f;
    for (int i = 0; i < iters; i++) { x = x * y + 1e-7f; y = y * 0.99999f + 1e-6f; }
    if (x == 12345.f) out[0] = x;                // never true; the possible store stops the compiler removing the loop
}

static void triad_test(int gpu, int reps) {
    const size_t n = 128ull << 20;               // 3 arrays x 512 MB
    CK(cudaSetDevice(gpu));
    float *a, *b, *c;
    CK(cudaMalloc(&a, n * 4)); CK(cudaMalloc(&b, n * 4)); CK(cudaMalloc(&c, n * 4));
    CK(cudaMemset(b, 0, n * 4)); CK(cudaMemset(c, 0, n * 4));
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, gpu));
    int blocks = prop.multiProcessorCount * 8;
    cudaEvent_t start, stop; CK(cudaEventCreate(&start)); CK(cudaEventCreate(&stop));
    std::vector<float> times_ms;
    for (int r = 0; r < reps + 2; r++) {              // the first 2 runs are warm-up
        CK(cudaEventRecord(start));
        triad<<<blocks, 256>>>(a, b, c, 2.f, n);
        CK(cudaGetLastError());
        CK(cudaEventRecord(stop));
        CK(cudaEventSynchronize(stop));
        float ms; CK(cudaEventElapsedTime(&ms, start, stop));
        if (r >= 2) times_ms.push_back(ms);
    }
    std::sort(times_ms.begin(), times_ms.end());
    float median = times_ms[reps / 2];
    printf("   triad on GPU%d: median %.2f ms (%.0f GB/s), min %.2f, max %.2f ms\n",
           gpu, median, 3.0 * n * 4 / (median * 1e-3) / 1e9, times_ms.front(), times_ms.back());
}
// Keep `gpu` busy for `sec` seconds with memory-bound (triad) or compute-bound (spin) kernels.
static void busy(int gpu, double sec, bool memory) {
    CK(cudaSetDevice(gpu));
    const size_t n = 64ull << 20;
    float *a, *b, *c; CK(cudaMalloc(&a, n * 4)); CK(cudaMalloc(&b, n * 4)); CK(cudaMalloc(&c, n * 4));
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, gpu));
    int blocks = prop.multiProcessorCount * 8;
    double end = now() + sec;
    while (now() < end) {
        for (int k = 0; k < 10; k++) {
            if (memory) triad<<<blocks, 256>>>(a, b, c, 1.f, n);
            else        spin<<<blocks, 256>>>(a, 20000);
        }
        CK(cudaDeviceSynchronize());
    }
}

int main(int argc, char **argv) {
    if (argc < 2) { printf("usage: see top of file\n"); return 1; }
    if (!strcmp(argv[1], "setup")) setup_test();
    else if (!strcmp(argv[1], "pipe")) pipe_test();
    else if (!strcmp(argv[1], "triad")) triad_test(atoi(argv[2]), atoi(argv[3]));
    else if (!strcmp(argv[1], "busy")) busy(atoi(argv[2]), atof(argv[3]), !strcmp(argv[4], "memory"));
    return 0;
}
