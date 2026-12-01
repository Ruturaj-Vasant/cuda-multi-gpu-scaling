// devprobe.cu: measures the hardware numbers the model needs, once per GPU (not per program).
//   1. Peak specs from the driver: SMs, clock, memory bus width, memory clock, L2 size.
//   2. Streaming (coalesced) bandwidth: triad a = b + s*c.
//   3. Random-gather bandwidth vs. table size: out[i] = table[idx[i]] (idx random), for
//      tables from 256 KB to 1 GB. Small tables fit in L2 and are fast; big ones go to DRAM.
//   4. Empty-kernel launch + sync overhead.
// Build: nvcc -O3 -std=c++17 -arch=native -o devprobe devprobe.cu    Run: ./devprobe [gpu]
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <chrono>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t ck_e = (x); if (ck_e != cudaSuccess) { \
    printf("CUDA error %s at %s:%d\n", cudaGetErrorString(ck_e), __FILE__, __LINE__); exit(1);} } while (0)
typedef long long i64;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

__global__ void triad(float *a, const float *b, const float *c, i64 n) {
    for (i64 i = blockIdx.x * (i64)blockDim.x + threadIdx.x; i < n; i += (i64)gridDim.x * blockDim.x) a[i] = b[i] + 2.f * c[i];
}
__global__ void gather(float *out, const float *tab, const unsigned *idx, i64 n) {
    for (i64 i = blockIdx.x * (i64)blockDim.x + threadIdx.x; i < n; i += (i64)gridDim.x * blockDim.x) out[i] = __ldg(&tab[idx[i]]);
}
__global__ void empty() {}
// CSR-style gather with one warp per row (the PageRank access pattern): row r has `deg` entries.
__global__ void warp_rows(float *out, const float *tab, const unsigned *idx, int nrows, int deg) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    int nwarps = (gridDim.x * blockDim.x) >> 5;
    for (int r = warp; r < nrows; r += nwarps) {
        float s = 0.f;
        for (i64 k = (i64)r * deg + lane; k < (i64)(r + 1) * deg; k += 32) s += __ldg(&tab[idx[k]]);
        for (int offset = 16; offset; offset >>= 1) s += __shfl_down_sync(0xffffffff, s, offset);
        if (lane == 0) out[r] = s;
    }
}

// one hub row of H entries (row 0) among R ordinary rows of L entries, grid-stride warp per row
__global__ void hub_rows(float *out, const float *tab, const unsigned *idx, int R, int H, int L) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    int nwarps = (gridDim.x * blockDim.x) >> 5;
    for (int r = warp; r <= R; r += nwarps) {
        i64 row_begin = r == 0 ? 0 : H + (i64)(r - 1) * L, row_end = r == 0 ? H : row_begin + L;
        float s = 0.f;
        for (i64 k = row_begin + lane; k < row_end; k += 32) s += __ldg(&tab[idx[k]]);
        for (int offset = 16; offset; offset >>= 1) s += __shfl_down_sync(0xffffffff, s, offset);
        if (lane == 0) out[r] = s;
    }
}

// Median CUDA-event time in ms of `reps` calls of launch(), after one warm-up call.
template <class F> static float med_ms(F launch, int reps = 9) {
    cudaEvent_t start, stop; CK(cudaEventCreate(&start)); CK(cudaEventCreate(&stop));
    std::vector<float> times_ms;
    launch(); CK(cudaDeviceSynchronize());
    for (int r = 0; r < reps; r++) {
        CK(cudaEventRecord(start));
        launch();
        CK(cudaEventRecord(stop));
        CK(cudaEventSynchronize(stop));
        float ms; CK(cudaEventElapsedTime(&ms, start, stop));
        times_ms.push_back(ms);
    }
    std::sort(times_ms.begin(), times_ms.end());
    return times_ms[reps / 2];
}

// idx[0..count) = xorshift64 sequence from `seed`, reduced modulo `range` (fixed seeds: repeatable probes)
static void fill_random(std::vector<unsigned> &idx, i64 count, unsigned long long seed, unsigned long long range) {
    unsigned long long s = seed;
    for (i64 i = 0; i < count; i++) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; idx[i] = (unsigned)(s % range); }
}

int main(int argc, char **argv) {
    int gpu = argc > 1 ? atoi(argv[1]) : 0;
    CK(cudaSetDevice(gpu));
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, gpu));
    int clock_khz = 0, mem_clock_khz = 0;
    CK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, gpu));
    CK(cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, gpu));
    double peak_bw = 2.0 * mem_clock_khz * 1e3 * (prop.memoryBusWidth / 8) / 1e9;     // GB/s (DDR: 2 transfers per clock)
    printf("PROBE,spec,%s,sm_%d%d,SMs=%d,clock_MHz=%d,mem_clock_MHz=%d,bus_bits=%d,L2_MB=%.2f,peak_bw_GBs=%.1f,mem_GB=%.2f\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount, clock_khz / 1000, mem_clock_khz / 1000,
           prop.memoryBusWidth, prop.l2CacheSize / 1048576.0, peak_bw, prop.totalGlobalMem / 1e9);
    int blocks = prop.multiProcessorCount * 8;
    const i64 n = 64ll << 20;                                           // 64 M elements
    float *a, *b, *c; unsigned *idx;
    CK(cudaMalloc(&a, n * 4)); CK(cudaMalloc(&b, n * 4)); CK(cudaMalloc(&c, n * 4)); CK(cudaMalloc(&idx, n * 4));
    CK(cudaMemset(b, 0, n * 4)); CK(cudaMemset(c, 0, n * 4));
    float ms = med_ms([&] { triad<<<blocks, 256>>>(a, b, c, n); });
    // triad moves 12 bytes per element: read b and c, write a
    printf("PROBE,stream_bw_GBs,%.1f,eff=%.2f\n", 12.0 * n / (ms * 1e-3) / 1e9, 12.0 * n / (ms * 1e-3) / 1e9 / peak_bw);
    float *tab; i64 max_table = 256ll << 20; CK(cudaMalloc(&tab, max_table * 4)); CK(cudaMemset(tab, 0, max_table * 4));
    std::vector<unsigned> h_idx(n);
    for (i64 table = 64 << 10; table <= max_table; table *= 4) {        // table size in elements (256 KB .. 1 GB)
        fill_random(h_idx, n, 1234567 + table, table);
        CK(cudaMemcpy(idx, h_idx.data(), n * 4, cudaMemcpyHostToDevice));
        ms = med_ms([&] { gather<<<blocks, 256>>>(a, tab, idx, n); });
        // useful bytes: 4 (idx) + 4 (gathered value) + 4 (write) per element
        printf("PROBE,gather,table_MB=%.2f,useful_GBs=%.1f,ns_per_elem=%.4f\n", table * 4 / 1048576.0,
               12.0 * n / (ms * 1e-3) / 1e9, ms * 1e6 / n);
    }
    // warp-per-row cost: 64 M entries spread over rows of 1..256 entries, tables of 1 MB (L2) and 16 MB (DRAM)
    for (i64 table : {256ll << 10, 4ll << 20}) {
        fill_random(h_idx, n, 99 + table, table);
        CK(cudaMemcpy(idx, h_idx.data(), n * 4, cudaMemcpyHostToDevice));
        for (int deg : {1, 2, 4, 8, 16, 32, 64, 256}) {
            int nrows = (int)(n / deg);
            ms = med_ms([&] { warp_rows<<<blocks, 256>>>(a, tab, idx, nrows, deg); });
            printf("PROBE,warprows,table_MB=%.2f,deg=%d,rows=%d,ns_per_row=%.4f,ns_per_entry=%.4f\n",
                   table * 4 / 1048576.0, deg, nrows, ms * 1e6 / nrows, ms * 1e6 / n);
        }
    }
    // tail: ONE warp walks one long row alone (what happens to a hub vertex): ns per 32-entry step
    for (i64 table : {256ll << 10, 4ll << 20}) {
        fill_random(h_idx, 32768, 7 + table, table);
        CK(cudaMemcpy(idx, h_idx.data(), 32768 * 4, cudaMemcpyHostToDevice));
        for (int deg : {4096, 32768}) {
            ms = med_ms([&] { warp_rows<<<1, 32>>>(a, tab, idx, 1, deg); });
            printf("PROBE,tail,table_MB=%.2f,deg=%d,ns_per_step=%.2f\n", table * 4 / 1048576.0, deg, ms * 1e6 / (deg / 32));
        }
    }
    // hub on a busy GPU: the kernel ends when the hub's warp ends, so time / (H/32) = cost of one warp step
    // while the other warps keep the memory system busy (the small-graph regime of PageRank)
    {
        fill_random(h_idx, 8 << 20, 4242, 256 << 10);
        CK(cudaMemcpy(idx, h_idx.data(), (8ll << 20) * 4, cudaMemcpyHostToDevice));
        for (int R : {16384, 65536, 262144}) {
            int H = 16384, L = 16;
            float with_hub = med_ms([&] { hub_rows<<<blocks, 256>>>(a, tab, idx, R, H, L); });
            float without_hub = med_ms([&] { hub_rows<<<blocks, 256>>>(a, tab, idx, R, 32, L); });   // hub cut to 32 entries
            printf("PROBE,hubload,rows=%d,ns_per_step=%.2f,base_us=%.2f\n", R, with_hub * 1e6 / (H / 32), without_hub * 1e3);
        }
    }
    double t0 = now();
    for (int i = 0; i < 1000; i++) { empty<<<1, 32>>>(); CK(cudaDeviceSynchronize()); }
    printf("PROBE,launch_sync_us,%.2f\n", (now() - t0) * 1e3);          // ms for 1000 = us per launch
    return 0;
}
