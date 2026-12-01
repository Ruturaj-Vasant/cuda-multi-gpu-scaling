// suite.cu: the benchmark suite for the single- vs multi-GPU model (slide 23).
// Every program runs the SAME kernels on 1 or 2 GPUs (the work is split by rows/ranges), is
// timed the same way, checks its answer, and prints its "task traits" for the model.
//
//   ./suite mc     <paths_per_step_M> [opts]   Monte Carlo option pricing  (embarrassingly parallel)
//   ./suite sieve  <limit_G>          [opts]   segmented prime sieve       (heavy shared memory per block)
//   ./suite heat   <N>                [opts]   2D heat stencil N x N       (global memory + halo swap every step)
//   ./suite stream <MB_per_step>      [opts]   host -> GPU -> host stream  (heavy host<->device traffic)
// opts: --gpus 1|2  --iters K  --method plain|chunk|peer|p2p (heat/stream)  --chunk BYTES
// heat also runs a small elementwise check against the CPU after the timed run (see heat_check).
// Exit status: 0 = ok, 4 = a check failed (its field starts with BAD), other nonzero = error.
//
// Output line:
// SUITE,prog,size,ngpu,method,setup_s,iters,per_iter_ms,comp_ms,comm_ms,
//       mem_bytes_per_step,flops_per_step,gpu_xchg_bytes_per_step,host_bytes_per_step,check
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <chrono>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t ck_e = (x); if (ck_e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(ck_e), __FILE__, __LINE__); exit(1);} } while (0)
typedef long long i64;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// command-line options, and one stream per GPU
static int G = 1, ITERS = 10; static std::string METHOD = "plain"; static size_t CHUNK = 4 << 20;
static std::vector<cudaStream_t> S;
static void sync_all() { for (int k = 0; k < G; k++) { CK(cudaSetDevice(k)); CK(cudaStreamSynchronize(S[k])); } }
// End of setup: wait for all work on every GPU. A cudaMemcpy from pageable memory (or a device-to-device cudaMemcpy)
// can return before its copy has landed, and the default stream it uses is not ordered with the streams S[k] (D-024).
static void sync_devices() { for (int k = 0; k < G; k++) { CK(cudaSetDevice(k)); CK(cudaDeviceSynchronize()); } }
static int sms(int k) {          // cached: cudaGetDeviceProperties is slow
    static int count[8] = {0};
    if (!count[k]) CK(cudaDeviceGetAttribute(&count[k], cudaDevAttrMultiProcessorCount, k));
    return count[k];
}

// Prints the SUITE line. tot, comp and comm are totals over all iterations (printed per iteration, in ms);
// mem, flops, xb (GPU-to-GPU bytes) and hb (host bytes) are per step.
// A check field that starts with "BAD" makes the program exit with status 4 (after printing its line).
static bool CHECK_FAILED = false;
static void report(const char *prog, double size, double setup, double tot, double comp, double comm,
                   double mem, double flops, double xb, double hb, const std::string &check) {
    if (check.compare(0, 3, "BAD") == 0) CHECK_FAILED = true;
    printf("SUITE,%s,%g,%d,%s,%.4f,%d,%.4f,%.4f,%.4f,%.6g,%.6g,%.6g,%.6g,%s\n", prog, size, G,
           G > 1 || !strcmp(prog, "stream") ? METHOD.c_str() : "-", setup, ITERS, tot / ITERS * 1e3,
           comp / ITERS * 1e3, comm / ITERS * 1e3, mem, flops, xb, hb, check.c_str());
}

// =========================================================== 1) Monte Carlo (European call option)
// splitmix64 finalizer: a counter-based random generator, so path p gets the same numbers on any GPU
__device__ __forceinline__ unsigned long long mix(unsigned long long z) {
    z += 0x9E3779B97F4A7C15ull; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31);
}
// Each thread simulates `per` paths with 64 time steps each; block partial sums of the payoff.
__global__ void mc_kernel(i64 first_path, i64 npaths, int per, double *part) {
    __shared__ double sh[256];
    const float S0 = 100, K = 105, r = 0.05f, sig = 0.2f, T = 1.0f; const int steps = 64;
    const float dt = T / steps, drift = (r - 0.5f * sig * sig) * dt, vol = sig * sqrtf(dt);
    double acc = 0;
    i64 tid = blockIdx.x * (i64)blockDim.x + threadIdx.x;
    for (int j = 0; j < per; j++) {
        i64 p = tid * per + j; if (p >= npaths) break;
        unsigned long long st = mix(first_path + p);
        float lnS = logf(S0);
        for (int s = 0; s < steps; s += 2) {                 // Box-Muller: 2 normals per 2 uniforms
            st = mix(st);
            float u1 = ((st >> 40) + 1) * (1.0f / 16777217.0f), u2 = ((st & 0xFFFFFF) + 0.5f) * (1.0f / 16777216.0f);
            float rad = sqrtf(-2.f * logf(u1)), a = 6.2831853f * u2;
            lnS += drift + vol * rad * cosf(a); lnS += drift + vol * rad * sinf(a);
        }
        acc += fmaxf(expf(lnS) - K, 0.f);
    }
    sh[threadIdx.x] = acc; __syncthreads();
    for (int s = 128; s; s >>= 1) { if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s]; __syncthreads(); }
    if (threadIdx.x == 0) part[blockIdx.x] = sh[0];
}
static void run_mc(double millions) {
    i64 N = (i64)(millions * 1e6); const int per = 16, TPB = 256;   // N paths per step
    double t_setup_start = now();
    std::vector<double *> part(G), hpart(G); std::vector<int> nblocks(G); std::vector<i64> first(G + 1);
    for (int k = 0; k <= G; k++) first[k] = N * k / G;
    for (int k = 0; k < G; k++) {
        CK(cudaSetDevice(k));
        i64 n = first[k + 1] - first[k];
        nblocks[k] = (int)((n + (i64)per * TPB - 1) / ((i64)per * TPB));
        CK(cudaMalloc(&part[k], nblocks[k] * 8)); CK(cudaMallocHost(&hpart[k], nblocks[k] * 8));
    }
    double setup = now() - t_setup_start, comp = 0, comm = 0, price = 0;
    double t0 = now();
    for (int it = 0; it < ITERS; it++) {
        double t_a = now();
        for (int k = 0; k < G; k++) {
            CK(cudaSetDevice(k));
            // every step prices fresh paths: path ids continue from the previous step
            mc_kernel<<<nblocks[k], TPB, 0, S[k]>>>((i64)it * N + first[k], first[k + 1] - first[k], per, part[k]);
            CK(cudaGetLastError());
        }
        sync_all();
        double t_b = now(); comp += t_b - t_a;
        double sum = 0;
        for (int k = 0; k < G; k++) {
            CK(cudaSetDevice(k)); CK(cudaMemcpyAsync(hpart[k], part[k], nblocks[k] * 8, cudaMemcpyDeviceToHost, S[k]));
        }
        sync_all();
        for (int k = 0; k < G; k++) for (int i = 0; i < nblocks[k]; i++) sum += hpart[k][i];
        price = expf(-0.05f) * sum / N;                     // discount the mean payoff by e^(-rT)
        comm += now() - t_b;
    }
    double tot = now() - t0;
    // Black-Scholes closed form for S0=100, K=105, r=5%, sigma=20%, T=1: 8.0214
    std::string chk = fabs(price - 8.0214) < 0.05 ? "OK(price=" + std::to_string(price) + ")" : "BAD(price=" + std::to_string(price) + ")";
    double flops = N * 64.0 * 12;                           // ~12 flops per time step (incl. transcendentals)
    report("mc", millions, setup, tot, comp, comm, 0, flops, 0, (double)G * 1024 * 8, chk);
}

// =========================================================== 2) Segmented sieve (shared memory)
// Each block owns a segment of SEG odd numbers held as a bit-field in shared memory, crosses out
// the multiples of every base prime there, and counts the primes left.
const int SEG = 32768 * 8;                                 // odd numbers per segment (32 KB of bits)
__global__ void sieve_kernel(i64 lo, i64 hi, const int *bp, int nbp, unsigned long long *count) {
    __shared__ unsigned bits[SEG / 32];
    for (i64 seg = blockIdx.x; ; seg += gridDim.x) {
        i64 start = lo + seg * (i64)SEG * 2;               // first odd number of this segment
        if (start >= hi) break;
        for (int i = threadIdx.x; i < SEG / 32; i += blockDim.x) bits[i] = 0;
        __syncthreads();
        for (int j = threadIdx.x; j < nbp; j += blockDim.x) {
            // first multiple of p in the segment, at least p*p (smaller ones have a smaller factor)
            i64 p = bp[j], m = ((start + p - 1) / p) * p; if (m < p * p) m = p * p;
            if ((m & 1) == 0) m += p;                       // odd multiples only
            for (; m < start + (i64)SEG * 2; m += 2 * p) {
                int idx = (int)((m - start) >> 1);
                atomicOr(&bits[idx >> 5], 1u << (idx & 31));
            }
        }
        __syncthreads();
        unsigned c = 0;
        for (int i = threadIdx.x; i < SEG / 32; i += blockDim.x) {
            unsigned w = ~bits[i];
            for (int b = 0; b < 32; b++) {                  // drop numbers past hi and the number 1
                i64 v = start + 2 * (i64)(i * 32 + b);
                if ((w >> b & 1) && (v >= hi || v < 3)) w &= ~(1u << b);
            }
            c += __popc(w);
        }
        atomicAdd(count, (unsigned long long)c);
        __syncthreads();
    }
}
static void run_sieve(double giga) {
    i64 N = (i64)(giga * 1e9);                             // count primes below N
    // odd base primes up to sqrt(N), by a plain sieve on the host
    int root = (int)sqrt((double)N) + 1;
    std::vector<char> composite(root + 1, 0); std::vector<int> bp;
    for (int i = 3; i <= root; i += 2)
        if (!composite[i]) { bp.push_back(i); for (i64 j = (i64)i * i; j <= root; j += 2 * i) composite[j] = 1; }
    double t_setup_start = now();
    std::vector<int *> dbp(G); std::vector<unsigned long long *> dcount(G); std::vector<i64> cut(G + 1);
    i64 nseg = (N / 2 + SEG - 1) / SEG;
    for (int k = 0; k <= G; k++) cut[k] = 1 + (nseg * k / G) * (i64)SEG * 2;   // split by segments
    cut[G] = std::max(cut[G], (i64)N);
    for (int k = 0; k < G; k++) {
        CK(cudaSetDevice(k)); CK(cudaMalloc(&dbp[k], bp.size() * 4)); CK(cudaMalloc(&dcount[k], 8));
        CK(cudaMemcpy(dbp[k], bp.data(), bp.size() * 4, cudaMemcpyHostToDevice));
    }
    sync_devices();
    double setup = now() - t_setup_start, comp = 0, comm = 0; unsigned long long total = 0;
    double t0 = now();
    for (int it = 0; it < ITERS; it++) {
        double t_a = now();
        for (int k = 0; k < G; k++) {
            CK(cudaSetDevice(k)); CK(cudaMemsetAsync(dcount[k], 0, 8, S[k]));
            sieve_kernel<<<sms(k) * 4, 512, 0, S[k]>>>(cut[k], std::min(cut[k + 1], N), dbp[k], (int)bp.size(), dcount[k]);
            CK(cudaGetLastError());
        }
        sync_all();
        double t_b = now(); comp += t_b - t_a;
        total = 1;                                          // the prime 2
        for (int k = 0; k < G; k++) {
            unsigned long long c;
            CK(cudaSetDevice(k)); CK(cudaMemcpy(&c, dcount[k], 8, cudaMemcpyDeviceToHost));
            total += c;
        }
        comm += now() - t_b;
    }
    double tot = now() - t0;
    // known prime counts pi(N); other limits print the count without a verdict
    struct { i64 n; i64 pi; } known[] = {{(i64)1e8, 5761455}, {(i64)1e9, 50847534}, {(i64)2e9, 98222287},
                                         {(i64)4e9, 189961812}, {(i64)1e10, 455052511}};
    std::string chk = "count=" + std::to_string(total);
    for (auto &kv : known) if (kv.n == N) chk = (total == (unsigned long long)kv.pi ? "OK(" : "BAD(") + chk + ")";
    double ops = 0;
    for (int p : bp) ops += (double)N / (2.0 * p);         // crossings-off
    report("sieve", giga, setup, tot, comp, comm, 0, ops, 0, (double)G * 8, chk);
}

// =========================================================== 3) 2D heat stencil with halo swap
__global__ void heat_kernel(const float *in, float *out, int rows, int N) {
    // rows = my interior rows; in/out have one halo row above and below (rows+2 rows total)
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (x >= N || y > rows) return;
    i64 i = (i64)y * N + x;
    float c = in[i], l = x > 0 ? in[i - 1] : c, rr = x < N - 1 ? in[i + 1] : c;
    out[i] = c + 0.2f * (in[i - N] + in[i + N] + l + rr - 4 * c);
}
// Runs `iters` steps of an N x N grid split by rows over the G GPUs and returns the sum of the final grid; with
// grid != nullptr it also returns the whole final grid (row-major). The rows above row 0 and below row N-1 are fixed
// copies of the initial rows 0 and N-1. Times (s) go to setup, comp, comm and tot.
static bool PEER_ENABLED = false;          // peer access may be enabled once per process (the check run comes second)
static double heat_sim(int N, int iters, double &setup, double &comp, double &comm, double &tot, std::vector<float> *grid) {
    std::vector<int> first_row(G + 1);
    for (int k = 0; k <= G; k++) first_row[k] = (int)((i64)N * k / G);
    double t_setup_start = now();
    std::vector<float *> a(G), b(G); std::vector<std::vector<cudaEvent_t>> ev(G);
    std::vector<float> init((size_t)N * N);
    for (i64 i = 0; i < (i64)N * N; i++) init[i] = (float)((i * 2654435761u) % 1000) * 1e-3f;   // deterministic
    float *hstage; CK(cudaMallocHost(&hstage, (size_t)N * 4 * 4));                       // 4 staging rows
    for (int k = 0; k < G; k++) {
        int rows = first_row[k + 1] - first_row[k]; size_t bytes = (size_t)(rows + 2) * N * 4;
        CK(cudaSetDevice(k)); CK(cudaMalloc(&a[k], bytes)); CK(cudaMalloc(&b[k], bytes));
        // copy my rows plus neighbours' boundary rows (or my own edge row at the outer boundary)
        int top = first_row[k] > 0 ? first_row[k] - 1 : 0, bot = first_row[k + 1] < N ? first_row[k + 1] : N - 1;
        CK(cudaMemcpy(a[k], init.data() + (size_t)top * N, (size_t)N * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(a[k] + N, init.data() + (size_t)first_row[k] * N, (size_t)rows * N * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(a[k] + (size_t)(rows + 1) * N, init.data() + (size_t)bot * N, (size_t)N * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(b[k], a[k], bytes, cudaMemcpyDeviceToDevice));
        ev[k].resize(64);
        for (auto &e : ev[k]) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    }
    if (G == 2 && METHOD == "p2p" && !PEER_ENABLED) {
        CK(cudaSetDevice(0)); CK(cudaDeviceEnablePeerAccess(1, 0));
        CK(cudaSetDevice(1)); CK(cudaDeviceEnablePeerAccess(0, 0));
        PEER_ENABLED = true;
    }
    sync_devices();
    setup = now() - t_setup_start; comp = 0; comm = 0;
    size_t row_bytes = (size_t)N * 4;
    // copy one row from GPU s to GPU d (both rows are device pointers); slot picks the staging row
    // and the events, so the two directions of a halo swap do not share them
    auto copy_row = [&](int s, const float *src, int d, float *dst, int slot) {
        if (METHOD == "peer" || METHOD == "p2p") { CK(cudaSetDevice(s)); CK(cudaMemcpyPeerAsync(dst, d, src, s, row_bytes, S[s])); return; }
        size_t step = METHOD == "chunk" ? std::min(CHUNK, row_bytes) : row_bytes;
        int c = 0;
        for (size_t off = 0; off < row_bytes; off += step, c++) {
            size_t len = std::min(step, row_bytes - off); int e = slot * 16 + c;
            CK(cudaSetDevice(s));
            CK(cudaMemcpyAsync((char *)(hstage + slot * N) + off, (const char *)src + off, len, cudaMemcpyDeviceToHost, S[s]));
            CK(cudaEventRecord(ev[s][e], S[s]));
            CK(cudaSetDevice(d)); CK(cudaStreamWaitEvent(S[d], ev[s][e], 0));
            CK(cudaMemcpyAsync((char *)dst + off, (char *)(hstage + slot * N) + off, len, cudaMemcpyHostToDevice, S[d]));
        }
    };
    double t0 = now();
    for (int it = 0; it < iters; it++) {
        double t_a = now();
        for (int k = 0; k < G; k++) {
            int rows = first_row[k + 1] - first_row[k];
            CK(cudaSetDevice(k));
            dim3 blk(32, 8), grd((N + 31) / 32, (rows + 7) / 8);
            heat_kernel<<<grd, blk, 0, S[k]>>>(a[k], b[k], rows, N); CK(cudaGetLastError());
        }
        sync_all();
        double t_b = now(); comp += t_b - t_a;
        if (G == 2) {
            int rows0 = first_row[1];
            copy_row(0, b[0] + (size_t)rows0 * N, 1, b[1], 0);                 // GPU0 last row -> GPU1 top halo
            copy_row(1, b[1] + N, 0, b[0] + (size_t)(rows0 + 1) * N, 1);       // GPU1 first row -> GPU0 bottom halo
        }
        sync_all(); comm += now() - t_b;
        for (int k = 0; k < G; k++) std::swap(a[k], b[k]);
    }
    tot = now() - t0;
    // checksum of the interior (compare 1 vs 2 GPUs: must match)
    double sum = 0;
    if (grid) grid->resize((size_t)N * N);
    for (int k = 0; k < G; k++) {
        int rows = first_row[k + 1] - first_row[k]; std::vector<float> h((size_t)rows * N);
        CK(cudaSetDevice(k)); CK(cudaMemcpy(h.data(), a[k] + N, h.size() * 4, cudaMemcpyDeviceToHost));
        for (float v : h) sum += v;
        if (grid) std::copy(h.begin(), h.end(), grid->begin() + (size_t)first_row[k] * N);
    }
    return sum;
}
// Elementwise check of the same GPU code path (same GPU count and copy method) against a CPU run, on a fixed
// small grid after the timed run: HEAT_CHECK_N^2 cells, HEAT_CHECK_STEPS steps, max |GPU - CPU| <= HEAT_CHECK_TOL.
// The tolerance covers float rounding (the GPU may fuse multiply-adds); a wrong or missing halo row moves cells by ~1e-2.
const int HEAT_CHECK_N = 256, HEAT_CHECK_STEPS = 20; const double HEAT_CHECK_TOL = 1e-5;
static double heat_check() {
    const int N = HEAT_CHECK_N;
    double setup, comp, comm, tot; std::vector<float> gpu;
    heat_sim(N, HEAT_CHECK_STEPS, setup, comp, comm, tot, &gpu);
    std::vector<float> cur((size_t)N * N), next((size_t)N * N);
    for (i64 i = 0; i < (i64)N * N; i++) cur[i] = (float)((i * 2654435761u) % 1000) * 1e-3f;   // same start as heat_sim
    std::vector<float> top(cur.begin(), cur.begin() + N), bottom(cur.end() - N, cur.end());  // fixed outer rows
    for (int it = 0; it < HEAT_CHECK_STEPS; it++) {
        for (int y = 0; y < N; y++)
            for (int x = 0; x < N; x++) {
                size_t i = (size_t)y * N + x;
                float c = cur[i], l = x > 0 ? cur[i - 1] : c, r = x < N - 1 ? cur[i + 1] : c;
                float up = y > 0 ? cur[i - N] : top[x], down = y < N - 1 ? cur[i + N] : bottom[x];
                next[i] = c + 0.2f * (up + down + l + r - 4 * c);
            }
        cur.swap(next);
    }
    double max_err = 0;
    for (size_t i = 0; i < cur.size(); i++) max_err = std::max(max_err, (double)fabsf(gpu[i] - cur[i]));
    printf("heat check vs CPU: %dx%d grid, %d steps, %d GPU(s): max error %.2e (tolerance %.0e) -> %s\n", N, N,
           HEAT_CHECK_STEPS, G, max_err, HEAT_CHECK_TOL, max_err <= HEAT_CHECK_TOL ? "OK" : "BAD");
    return max_err;
}
static void run_heat(double Nd) {
    int N = (int)Nd;
    double setup, comp, comm, tot;
    double sum = heat_sim(N, ITERS, setup, comp, comm, tot, nullptr);   // the timed run
    double max_err = heat_check();
    // the field stays "checksum=<sum>" when the CPU check passes (the analysis compares sums across GPU counts)
    char chk[96];
    if (max_err <= HEAT_CHECK_TOL) snprintf(chk, sizeof chk, "checksum=%.6e", sum);
    else snprintf(chk, sizeof chk, "BAD(checksum=%.6e;cpu_maxerr=%.2e)", sum, max_err);
    double cells = (double)N * N; size_t row_bytes = (size_t)N * 4;
    report("heat", N, setup, tot, comp, comm, cells * 8, cells * 7, G == 2 ? 2.0 * row_bytes : 0, 0, chk);
}

// =========================================================== 4) Streaming (host -> GPU -> host)
__global__ void stream_kernel(const float *in, float *out, i64 n) {
    for (i64 i = blockIdx.x * (i64)blockDim.x + threadIdx.x; i < n; i += (i64)gridDim.x * blockDim.x) {
        float v = in[i];
        out[i] = sqrtf(v * v + 1.f) * 0.5f + v;             // light work per element
    }
}
static void run_stream(double MB) {
    i64 n = (i64)(MB * (1 << 20) / 4);                     // floats per step (whole batch)
    double t_setup_start = now();
    float *hin, *hout; CK(cudaMallocHost(&hin, n * 4)); CK(cudaMallocHost(&hout, n * 4));
    for (i64 i = 0; i < n; i++) hin[i] = (float)(i % 1000) * 0.01f;
    std::vector<float *> din(G), dout(G); std::vector<i64> first(G + 1);
    for (int k = 0; k <= G; k++) first[k] = n * k / G;
    for (int k = 0; k < G; k++) {
        CK(cudaSetDevice(k));
        i64 m = first[k + 1] - first[k];
        CK(cudaMalloc(&din[k], m * 4)); CK(cudaMalloc(&dout[k], m * 4));
    }
    // 3 streams per GPU: in "chunk" mode consecutive chunks go to different streams, so the copy in
    // of one chunk, the kernel of another and the copy out of a third run at the same time.
    std::vector<std::vector<cudaStream_t>> streams(G, std::vector<cudaStream_t>(3));
    for (int k = 0; k < G; k++) {
        CK(cudaSetDevice(k));
        for (auto &st : streams[k]) CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    }
    double setup = now() - t_setup_start, comp = 0, comm = 0;
    double t0 = now();
    for (int it = 0; it < ITERS; it++) {
        for (int k = 0; k < G; k++) {
            CK(cudaSetDevice(k));
            i64 m = first[k + 1] - first[k];
            i64 step = METHOD == "chunk" ? (i64)(CHUNK / 4) : m;
            int q = 0;
            for (i64 off = 0; off < m; off += step, q = (q + 1) % 3) {
                i64 len = std::min(step, m - off);
                CK(cudaMemcpyAsync(din[k] + off, hin + first[k] + off, len * 4, cudaMemcpyHostToDevice, streams[k][q]));
                stream_kernel<<<sms(k) * 8, 256, 0, streams[k][q]>>>(din[k] + off, dout[k] + off, len);
                CK(cudaMemcpyAsync(hout + first[k] + off, dout[k] + off, len * 4, cudaMemcpyDeviceToHost, streams[k][q]));
            }
        }
        for (int k = 0; k < G; k++) { CK(cudaSetDevice(k)); CK(cudaDeviceSynchronize()); }
    }
    double tot = now() - t0; comm = tot;                    // transfer-dominated; not separable when overlapped
    // spot-check every 9973rd element against the same formula on the host
    double err = 0;
    for (i64 i = 0; i < n; i += 9973) { float v = hin[i]; err = std::max(err, (double)fabsf(hout[i] - (sqrtf(v * v + 1.f) * 0.5f + v))); }
    report("stream", MB, setup, tot, comp, comm, n * 8.0, n * 5.0, 0, n * 8.0, err < 1e-4 ? "OK" : "BAD");
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: see top of suite.cu\n"); return 1; }
    std::string prog = argv[1]; double size = atof(argv[2]);
    for (int i = 3; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--gpus") G = atoi(argv[++i]);
        else if (a == "--iters") ITERS = atoi(argv[++i]);
        else if (a == "--method") METHOD = argv[++i];
        else if (a == "--chunk") CHUNK = atoll(argv[++i]);
    }
    double t_ctx_start = now();
    S.resize(G);
    for (int k = 0; k < G; k++) {
        CK(cudaSetDevice(k)); CK(cudaFree(0));
        CK(cudaStreamCreateWithFlags(&S[k], cudaStreamNonBlocking));
    }
    fprintf(stderr, "contexts for %d GPU(s): %.3f s\n", G, now() - t_ctx_start);
    if (prog == "mc") run_mc(size);
    else if (prog == "sieve") run_sieve(size);
    else if (prog == "heat") run_heat(size);
    else if (prog == "stream") run_stream(size);
    else { fprintf(stderr, "unknown program\n"); return 1; }
    return CHECK_FAILED ? 4 : 0;
}
