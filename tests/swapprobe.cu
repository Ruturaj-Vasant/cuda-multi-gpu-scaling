// swapprobe.cu: two-way GPU0 <-> GPU1 swap time vs. message size, for each copy method.
// This is the "link" input of the model (latency alpha and bandwidth beta per method), measured
// once per machine, independently of any application.
//   plain : D2H of the whole message, then H2D (through pinned host memory)
//   chunk : same, split in 4 MB pieces so the D2H of piece i+1 overlaps the H2D of piece i
//   peer  : cudaMemcpyPeerAsync with peer access NOT enabled (driver chooses the path)
//   p2p   : cudaMemcpyPeerAsync with peer access enabled (direct PCIe peer copy), if supported
// Output: SWAP,method,bytes_per_direction,median_us
// Build: nvcc -O3 -std=c++17 -arch=native -o swapprobe swapprobe.cu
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
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main() {
    const size_t max_bytes = 256ull << 20, CHUNK = 4 << 20;
    // per GPU: a device buffer (send half, then receive half), a pinned host staging buffer, a stream,
    // and one event per chunk so the receiving GPU's H2D waits only for that chunk's D2H
    char *dbuf[2], *hbuf[2]; cudaStream_t stream[2]; std::vector<cudaEvent_t> ev[2];
    for (int k = 0; k < 2; k++) {
        CK(cudaSetDevice(k)); CK(cudaMalloc(&dbuf[k], 2 * max_bytes)); CK(cudaMallocHost(&hbuf[k], max_bytes));
        CK(cudaStreamCreateWithFlags(&stream[k], cudaStreamNonBlocking));
        ev[k].resize(max_bytes / CHUNK + 2);
        for (auto &e : ev[k]) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    }
    int p2p = 0; CK(cudaDeviceCanAccessPeer(&p2p, 0, 1));
    auto sync = [&] { for (int k = 0; k < 2; k++) { CK(cudaSetDevice(k)); CK(cudaStreamSynchronize(stream[k])); } };
    // GPU k sends dbuf[k][0..bytes) to dbuf[1-k][max_bytes..max_bytes+bytes), in pieces of `step` bytes
    auto staged = [&](size_t bytes, size_t step) {
        for (int k = 0; k < 2; k++) {
            int j = 1 - k, c = 0;
            for (size_t off = 0; off < bytes; off += step, c++) {
                size_t len = std::min(step, bytes - off);
                CK(cudaSetDevice(k));
                CK(cudaMemcpyAsync(hbuf[k] + off, dbuf[k] + off, len, cudaMemcpyDeviceToHost, stream[k]));
                CK(cudaEventRecord(ev[k][c], stream[k]));
                CK(cudaSetDevice(j));
                CK(cudaStreamWaitEvent(stream[j], ev[k][c], 0));
                CK(cudaMemcpyAsync(dbuf[j] + max_bytes + off, hbuf[k] + off, len, cudaMemcpyHostToDevice, stream[j]));
            }
        }
        sync();
    };
    auto peer = [&](size_t bytes) {
        for (int k = 0; k < 2; k++) {
            CK(cudaSetDevice(k));
            CK(cudaMemcpyPeerAsync(dbuf[1 - k] + max_bytes, 1 - k, dbuf[k], k, bytes, stream[k]));
        }
        sync();
    };
    std::vector<std::string> methods = {"plain", "chunk", "peer"};
    if (p2p) methods.push_back("p2p");
    for (auto &m : methods) {
        if (m == "p2p") {      // enabled only now, so that "peer" above measured the path without peer access
            CK(cudaSetDevice(0)); CK(cudaDeviceEnablePeerAccess(1, 0));
            CK(cudaSetDevice(1)); CK(cudaDeviceEnablePeerAccess(0, 0));
        }
        for (size_t bytes = 4096; bytes <= max_bytes; bytes *= 4) {
            auto swap_once = [&] {
                if (m == "plain") staged(bytes, bytes);
                else if (m == "chunk") staged(bytes, CHUNK);
                else peer(bytes);
            };
            std::vector<double> times;
            swap_once(); swap_once();                         // warm-up
            int reps = bytes < (16 << 20) ? 25 : 9;           // small swaps are noisier: more repeats
            for (int r = 0; r < reps; r++) {
                double start = now();
                swap_once();
                times.push_back(now() - start);
            }
            std::sort(times.begin(), times.end());
            printf("SWAP,%s,%zu,%.2f\n", m.c_str(), bytes, times[reps / 2] * 1e6);
        }
    }
    return 0;
}
