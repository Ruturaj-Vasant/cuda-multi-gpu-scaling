// pagerank.cu: PageRank on the CPU, 1 GPU or 2 GPUs (one machine), with selectable
// GPU-to-GPU exchange methods. Same kernel and same math for 1 and 2 GPUs.
//
// Generate a synthetic R-MAT graph:
//   ./pagerank gen <scale> <edge_factor> <graph.bin>
// Convert a SNAP edge list (text or .gz) to a binary pull-CSR graph:
//   ./pagerank convert <edges.txt[.gz]> <graph.bin> [undirected]
// Run:
//   ./pagerank run <graph.bin> [--gpus 1|2] [--iters 50] [--method plain|chunk|peer|p2p]
//                  [--chunk 4194304] [--split 0.5] [--cpu] [--cpu-only] [--threads T]
// Exit status: 0 = ok, 4 = --cpu check failed (MISMATCH), other nonzero = error.
//
// PageRank (pull form, damping d = 0.85, dangling mass spread evenly):
//   r_new[v] = (1-d)/n + d * ( sum_{u->v} r[u]/outdeg[u]  +  D/n ),  D = sum of r over dangling u
// Each GPU owns a contiguous range of vertices (split so the in-edges are balanced, or by --split).
// Every iteration each GPU needs the full vector x[u] = r[u]/outdeg[u], so the two GPUs swap their
// halves of x: this swap is the communication we study.
//
// Graph file (little endian): n (i64), m (i64), row pointers rp[n+1] (i64), in-neighbours col[m] (u32),
// out-degrees od[n] (u32). The in-edges of vertex v are col[rp[v] .. rp[v+1]).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <algorithm>
#include <chrono>
#include <omp.h>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t ck_e = (x); if (ck_e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(ck_e), __FILE__, __LINE__); exit(1);} } while (0)

typedef long long i64;
static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// ------------------------------------------------------------------ graph file
struct Graph { i64 n = 0, m = 0; std::vector<i64> rp; std::vector<unsigned> col, od; };
static void build_and_write(std::vector<unsigned> &src, std::vector<unsigned> &dst, i64 n, const char *out, double t0);

static void convert(const char *in, const char *out, bool undirected) {
    std::string cmd = std::string(strstr(in, ".gz") ? "gzip -dc " : "cat ") + "'" + in + "'";
    FILE *f = popen(cmd.c_str(), "r");
    if (!f) { perror("popen"); exit(1); }
    std::vector<unsigned> src, dst;
    src.reserve(1 << 26); dst.reserve(1 << 26);
    static char line[1 << 20];
    unsigned max_id = 0;
    double t0 = now();
    while (fgets(line, sizeof line, f)) {
        if (line[0] == '#' || line[0] == '%' || line[0] == '\n') continue;   // SNAP comments, blank lines
        char *p = line, *end;
        unsigned long a = strtoul(p, &end, 10); if (end == p) continue;
        p = end;
        unsigned long b = strtoul(p, &end, 10); if (end == p) continue;
        if (a == b) continue;                                               // drop self loops
        src.push_back(a); dst.push_back(b);
        max_id = std::max(max_id, (unsigned)std::max(a, b));
        if (undirected) { src.push_back(b); dst.push_back(a); }
    }
    pclose(f);
    printf("read %zu edges, %u vertices in %.1f s\n", src.size(), max_id + 1, now() - t0);
    build_and_write(src, dst, (i64)max_id + 1, out, t0);
}

// R-MAT synthetic graph (Graph500 parameters a=.57 b=.19 c=.19), 2^scale vertices, ef*2^scale edges.
// Vertex ids are scrambled with a fixed permutation so that high-degree vertices are spread out.
// The edges depend on the OpenMP thread count (one random stream per thread), so the experiment
// scripts fix OMP_NUM_THREADS to get identical graphs on every machine.
static void generate(int scale, int ef, const char *out) {
    i64 n = 1ll << scale, m = (i64)ef * n;
    std::vector<unsigned> src(m), dst(m), perm(n);
    double t0 = now();
    // Fisher-Yates shuffle with a fixed LCG seed
    for (i64 i = 0; i < n; i++) perm[i] = i;
    unsigned long long lcg = 12345;
    for (i64 i = n - 1; i > 0; i--) {
        lcg = lcg * 6364136223846793005ull + 1442695040888963407ull;
        std::swap(perm[i], perm[(lcg >> 17) % (i + 1)]);
    }
#pragma omp parallel
    {
        // xorshift64 per thread, uniform double in [0, 1)
        unsigned long long r = 88172645463325252ull ^ (0x9E3779B97F4A7C15ull * (omp_get_thread_num() + 1));
        auto rnd = [&] { r ^= r << 13; r ^= r >> 7; r ^= r << 17; return (r >> 11) * (1.0 / 9007199254740992.0); };
#pragma omp for schedule(static)
        for (i64 e = 0; e < m; e++) {
            unsigned u = 0, v = 0;
            // each bit picks a quadrant: [0,a) -> (0,0), [a,a+b) -> (0,1), [a+b,a+b+c) -> (1,0), rest -> (1,1)
            for (int b = 0; b < scale; b++) {
                double p = rnd();
                int bit_u = p >= 0.57 + 0.19, bit_v = (p >= 0.57 && p < 0.76) || p >= 0.95;
                u |= bit_u << b; v |= bit_v << b;
            }
            src[e] = perm[u]; dst[e] = perm[v];
        }
    }
    // drop self loops
    i64 kept = 0;
    for (i64 e = 0; e < m; e++)
        if (src[e] != dst[e]) { src[kept] = src[e]; dst[kept] = dst[e]; kept++; }
    src.resize(kept); dst.resize(kept);
    printf("generated R-MAT scale %d ef %d: %lld edges in %.1f s\n", scale, ef, kept, now() - t0);
    build_and_write(src, dst, n, out, t0);
}

// Edge list -> pull CSR (edges grouped by destination), then write the graph file.
static void build_and_write(std::vector<unsigned> &src, std::vector<unsigned> &dst, i64 n, const char *out, double t0) {
    Graph g; g.n = n; g.m = src.size();
    g.rp.assign(g.n + 1, 0); g.od.assign(g.n, 0);
    for (i64 i = 0; i < g.m; i++) { g.rp[dst[i] + 1]++; g.od[src[i]]++; }
    for (i64 v = 0; v < g.n; v++) g.rp[v + 1] += g.rp[v];
    g.col.resize(g.m);
    std::vector<i64> next_slot(g.rp.begin(), g.rp.end() - 1);
    for (i64 i = 0; i < g.m; i++) g.col[next_slot[dst[i]]++] = src[i];
    FILE *f = fopen(out, "wb");
    fwrite(&g.n, 8, 1, f); fwrite(&g.m, 8, 1, f);
    fwrite(g.rp.data(), 8, g.n + 1, f); fwrite(g.col.data(), 4, g.m, f); fwrite(g.od.data(), 4, g.n, f);
    fclose(f);
    i64 dangling = 0;
    for (i64 v = 0; v < g.n; v++) dangling += g.od[v] == 0;
    printf("wrote %s: n=%lld m=%lld dangling=%lld (%.1f s total)\n", out, g.n, g.m, dangling, now() - t0);
}

static Graph load(const char *path) {
    Graph g;
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    if (fread(&g.n, 8, 1, f) != 1 || fread(&g.m, 8, 1, f) != 1) exit(1);
    g.rp.resize(g.n + 1); g.col.resize(g.m); g.od.resize(g.n);
    if (fread(g.rp.data(), 8, g.n + 1, f) != (size_t)g.n + 1 || fread(g.col.data(), 4, g.m, f) != (size_t)g.m ||
        fread(g.od.data(), 4, g.n, f) != (size_t)g.n) { fprintf(stderr, "short read\n"); exit(1); }
    fclose(f);
    return g;
}

// ------------------------------------------------------------------ CPU reference (OpenMP, double)
static std::vector<double> cpu_pagerank(const Graph &g, int iters, double &secs) {
    const double d = 0.85; i64 n = g.n;
    std::vector<double> r(n, 1.0 / n), x(n), r_next(n);
    double t0 = now();
    for (int it = 0; it < iters; it++) {
        double D = 0;   // dangling mass
#pragma omp parallel for reduction(+ : D)
        for (i64 v = 0; v < n; v++) { x[v] = g.od[v] ? r[v] / g.od[v] : 0.0; if (!g.od[v]) D += r[v]; }
        double base = (1 - d) / n + d * D / n;
#pragma omp parallel for schedule(dynamic, 4096)
        for (i64 v = 0; v < n; v++) {
            double s = 0;
            for (i64 k = g.rp[v]; k < g.rp[v + 1]; k++) s += x[g.col[k]];
            r_next[v] = base + d * s;
        }
        r.swap(r_next);
    }
    secs = now() - t0;
    return r;
}

// ------------------------------------------------------------------ GPU kernels
// One warp per vertex: lanes stride over the in-edges, then a warp reduction.
// rp is local to this GPU's vertex range; col holds global vertex ids, so x is the full vector.
__global__ void pull_kernel(const i64 *rp, const unsigned *col, const float *x, float *rnew,
                            int nloc, float base, float d) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    int nwarps = (gridDim.x * blockDim.x) >> 5;
    for (int v = warp; v < nloc; v += nwarps) {
        float s = 0.f;
        for (i64 k = rp[v] + lane; k < rp[v + 1]; k += 32) s += __ldg(&x[col[k]]);
        for (int o = 16; o; o >>= 1) s += __shfl_down_sync(0xffffffff, s, o);
        if (lane == 0) rnew[v] = base + d * s;
    }
}
// x_out = r_new/outdeg for my vertices; per-block partial sums of dangling mass and |r_new - r_old|.
// The host adds the partials in a fixed order, so the result does not depend on block scheduling.
__global__ void post_kernel(const float *rnew, const float *rold, const unsigned *od, float *xout,
                            int nloc, double *partials) {
    __shared__ double s_dang[256], s_diff[256];
    double dang = 0, diff = 0;
    for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < nloc; v += gridDim.x * blockDim.x) {
        float r = rnew[v]; unsigned o = od[v];
        xout[v] = o ? r / o : 0.f;
        if (!o) dang += r;
        diff += fabs((double)r - (double)rold[v]);
    }
    s_dang[threadIdx.x] = dang; s_diff[threadIdx.x] = diff;
    __syncthreads();
    for (int s = blockDim.x / 2; s; s >>= 1) {
        if (threadIdx.x < s) { s_dang[threadIdx.x] += s_dang[threadIdx.x + s]; s_diff[threadIdx.x] += s_diff[threadIdx.x + s]; }
        __syncthreads();
    }
    if (threadIdx.x == 0) { partials[2 * blockIdx.x] = s_dang[0]; partials[2 * blockIdx.x + 1] = s_diff[0]; }
}

// ------------------------------------------------------------------ multi-GPU driver
const int PB = 1024;                    // blocks of post_kernel (number of partial sums)
struct Dev {
    int id; i64 v0, v1, e0, e1;         // my vertex range [v0,v1) and edge range [e0,e1)
    i64 *rp; unsigned *col, *od;        // my part of the graph (rp rebased to start at 0)
    float *x;                           // full x vector (my slice is x[v0..v1), the rest arrives by exchange)
    float *ra, *rb;                     // rank of my vertices: current and next, swapped every iteration
    double *part;                       // post_kernel partial sums (2 per block)
    cudaStream_t s; std::vector<cudaEvent_t> ev;    // one event per chunk of the host-staged exchange
    double *hpart;                      // pinned host copy of the partials
};

int main(int argc, char **argv) {
    if (argc >= 4 && !strcmp(argv[1], "convert")) { convert(argv[2], argv[3], argc > 4 && !strcmp(argv[4], "undirected")); return 0; }
    if (argc >= 5 && !strcmp(argv[1], "gen")) { generate(atoi(argv[2]), atoi(argv[3]), argv[4]); return 0; }
    if (argc < 3 || strcmp(argv[1], "run")) { fprintf(stderr, "usage: see top of pagerank.cu\n"); return 1; }
    const char *path = argv[2];
    int ngpu = 1, iters = 50; std::string method = "plain"; size_t chunk = 4 << 20; double split = -1;
    bool cpu = false, cpu_only = false; int threads = 0;
    for (int i = 3; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--gpus") ngpu = atoi(argv[++i]);
        else if (a == "--iters") iters = atoi(argv[++i]);
        else if (a == "--method") method = argv[++i];
        else if (a == "--chunk") chunk = atoll(argv[++i]);
        else if (a == "--split") split = atof(argv[++i]);
        else if (a == "--cpu") cpu = true;
        else if (a == "--cpu-only") cpu = cpu_only = true;
        else if (a == "--threads") threads = atoi(argv[++i]);
    }
    if (threads) omp_set_num_threads(threads);
    double t_load_start = now();
    Graph g = load(path);
    double t_load = now() - t_load_start;
    const i64 n = g.n; const float d = 0.85f;
    printf("graph %s: n=%lld m=%lld (%.2f GB edges), load %.1f s\n", path, n, g.m, g.m * 4 / 1e9, t_load);

    std::vector<double> ref; double t_cpu = 0;
    if (cpu) {
        ref = cpu_pagerank(g, iters, t_cpu);
        printf("CPU (%d threads): %d iters in %.3f s (%.2f ms/iter)\n", omp_get_max_threads(), iters, t_cpu, t_cpu / iters * 1e3);
        if (cpu_only) return 0;
    }

    // ---- setup: contexts, split, copies (timed separately from the iterations)
    double t_setup_start = now();
    std::vector<Dev> dv(ngpu);
    for (int k = 0; k < ngpu; k++) { CK(cudaSetDevice(k)); CK(cudaFree(0)); }   // create the contexts
    double t_ctx = now() - t_setup_start;
    // vertex split: balance in-edges (default) or give GPU0 a fraction `split` of the edges
    std::vector<i64> cut(ngpu + 1, 0); cut[ngpu] = n;
    for (int k = 1; k < ngpu; k++) {
        double frac = (split > 0 && ngpu == 2) ? split : (double)k / ngpu;
        i64 target = (i64)(frac * g.m);
        cut[k] = std::lower_bound(g.rp.begin(), g.rp.end(), target) - g.rp.begin();
    }
    float *hx; CK(cudaMallocHost(&hx, n * sizeof(float)));       // pinned staging buffer for x
    for (i64 v = 0; v < n; v++) hx[v] = g.od[v] ? (1.0f / n) / g.od[v] : 0.f;
    double D0 = 0;
    for (i64 v = 0; v < n; v++) if (!g.od[v]) D0 += 1.0 / n;
    double t_copy_start = now();
    for (int k = 0; k < ngpu; k++) {
        Dev &q = dv[k];
        q.id = k; q.v0 = cut[k]; q.v1 = cut[k + 1]; q.e0 = g.rp[q.v0]; q.e1 = g.rp[q.v1];
        i64 nloc = q.v1 - q.v0, mloc = q.e1 - q.e0;
        CK(cudaSetDevice(k));
        CK(cudaStreamCreateWithFlags(&q.s, cudaStreamNonBlocking));
        CK(cudaMalloc(&q.rp, (nloc + 1) * 8)); CK(cudaMalloc(&q.col, std::max<i64>(mloc, 1) * 4));
        CK(cudaMalloc(&q.od, nloc * 4)); CK(cudaMalloc(&q.x, n * 4));
        CK(cudaMalloc(&q.ra, nloc * 4)); CK(cudaMalloc(&q.rb, nloc * 4)); CK(cudaMalloc(&q.part, PB * 16));
        CK(cudaMallocHost(&q.hpart, PB * 16));
        std::vector<i64> rp_local(nloc + 1);
        for (i64 v = 0; v <= nloc; v++) rp_local[v] = g.rp[q.v0 + v] - q.e0;
        CK(cudaMemcpy(q.rp, rp_local.data(), (nloc + 1) * 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(q.col, g.col.data() + q.e0, mloc * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(q.od, g.od.data() + q.v0, nloc * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(q.x, hx, n * 4, cudaMemcpyHostToDevice));
        std::vector<float> r0(nloc, 1.0f / n);
        CK(cudaMemcpy(q.ra, r0.data(), nloc * 4, cudaMemcpyHostToDevice));
        size_t nchunks = (nloc * 4 + chunk - 1) / chunk + 1;
        q.ev.resize(nchunks);
        for (auto &e : q.ev) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
    }
    bool p2p_ok = false;
    if (ngpu == 2) {
        int a = 0, b = 0;
        CK(cudaDeviceCanAccessPeer(&a, 0, 1)); CK(cudaDeviceCanAccessPeer(&b, 1, 0));
        p2p_ok = a && b;
    }
    if (method == "p2p") {
        if (!p2p_ok) { fprintf(stderr, "P2P not supported on this machine\n"); return 2; }
        CK(cudaSetDevice(0)); CK(cudaDeviceEnablePeerAccess(1, 0));
        CK(cudaSetDevice(1)); CK(cudaDeviceEnablePeerAccess(0, 0));
    }
    for (int k = 0; k < ngpu; k++) { CK(cudaSetDevice(k)); CK(cudaDeviceSynchronize()); }
    double t_copy = now() - t_copy_start, t_setup = now() - t_setup_start;

    // ---- exchange: every GPU sends its slice of x to every other GPU
    // peer/p2p: one cudaMemcpyPeerAsync per destination (peer access decides the path).
    // plain/chunk: GPU -> pinned hx -> other GPUs; with chunk, the host-to-GPU copy of piece c
    // waits only for the GPU-to-host copy of piece c (event), so the two directions overlap.
    auto exchange = [&]() {
        if (ngpu == 1) return;
        for (int k = 0; k < ngpu; k++) {
            Dev &q = dv[k];
            size_t bytes = (q.v1 - q.v0) * 4; float *src = q.x + q.v0;
            if (method == "peer" || method == "p2p") {
                for (int j = 0; j < ngpu; j++) if (j != k) {
                    CK(cudaSetDevice(k)); CK(cudaMemcpyPeerAsync(dv[j].x + q.v0, j, src, k, bytes, q.s));
                }
                continue;
            }
            size_t step = method == "chunk" ? chunk : bytes;
            int c = 0;
            for (size_t off = 0; off < bytes; off += step, c++) {
                size_t len = std::min(step, bytes - off);
                CK(cudaSetDevice(k));
                CK(cudaMemcpyAsync((char *)(hx + q.v0) + off, (char *)src + off, len, cudaMemcpyDeviceToHost, q.s));
                CK(cudaEventRecord(q.ev[c], q.s));
                for (int j = 0; j < ngpu; j++) if (j != k) {
                    CK(cudaSetDevice(j)); CK(cudaStreamWaitEvent(dv[j].s, q.ev[c], 0));
                    CK(cudaMemcpyAsync((char *)(dv[j].x + q.v0) + off, (char *)(hx + q.v0) + off, len, cudaMemcpyHostToDevice, dv[j].s));
                }
            }
        }
    };
    auto sync_all = [&]() { for (int k = 0; k < ngpu; k++) { CK(cudaSetDevice(k)); CK(cudaStreamSynchronize(dv[k].s)); } };

    // ---- iterations: compute, exchange and the host reduction are timed separately with the
    // host clock after syncing every GPU (CUDA events cannot time across two GPUs)
    double D = D0, diff = 0, t_comp = 0, t_exch = 0, t_red = 0;
    std::vector<int> grid(ngpu);
    for (int k = 0; k < ngpu; k++) { cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, k)); grid[k] = p.multiProcessorCount * 8; }
    double t0 = now();
    for (int it = 0; it < iters; it++) {
        float base = (float)((1 - d) / n + d * D / n);
        double t_a = now();
        for (int k = 0; k < ngpu; k++) {
            Dev &q = dv[k]; int nloc = q.v1 - q.v0;
            CK(cudaSetDevice(k));
            pull_kernel<<<grid[k], 256, 0, q.s>>>(q.rp, q.col, q.x, q.rb, nloc, base, d);
            post_kernel<<<PB, 256, 0, q.s>>>(q.rb, q.ra, q.od, q.x + q.v0, nloc, q.part);
            CK(cudaGetLastError());
            CK(cudaMemcpyAsync(q.hpart, q.part, PB * 16, cudaMemcpyDeviceToHost, q.s));
        }
        sync_all();
        double t_b = now(); t_comp += t_b - t_a;
        exchange(); sync_all();
        double t_c = now(); t_exch += t_c - t_b;
        D = 0; diff = 0;
        for (int k = 0; k < ngpu; k++)
            for (int i = 0; i < PB; i++) { D += dv[k].hpart[2 * i]; diff += dv[k].hpart[2 * i + 1]; }
        for (int k = 0; k < ngpu; k++) std::swap(dv[k].ra, dv[k].rb);
        t_red += now() - t_c;
    }
    double t_iter = now() - t0;

    // ---- report, and check against the CPU
    std::vector<float> r(n);
    for (int k = 0; k < ngpu; k++) {
        CK(cudaSetDevice(k));
        CK(cudaMemcpy(r.data() + dv[k].v0, dv[k].ra, (dv[k].v1 - dv[k].v0) * 4, cudaMemcpyDeviceToHost));
    }
    double sum = 0;
    for (float v : r) sum += v;
    printf("GPUs=%d method=%s chunk=%zu split=%s p2p_supported=%d\n", ngpu, ngpu > 1 ? method.c_str() : "-", chunk,
           split > 0 ? std::to_string(split).c_str() : "edges-balanced", p2p_ok);
    for (int k = 0; k < ngpu; k++)
        printf("  GPU%d: vertices %lld, edges %lld (%.1f%%)\n", k, dv[k].v1 - dv[k].v0, dv[k].e1 - dv[k].e0, 100.0 * (dv[k].e1 - dv[k].e0) / g.m);
    printf("setup %.3f s (contexts %.3f, graph copy %.3f) | %d iters %.3f s = %.3f ms/iter "
           "[compute %.3f, exchange %.3f, reduce %.3f ms/iter] | last L1 change %.2e | sum %.6f\n",
           t_setup, t_ctx, t_copy, iters, t_iter, t_iter / iters * 1e3, t_comp / iters * 1e3, t_exch / iters * 1e3,
           t_red / iters * 1e3, diff, sum);
    bool check_failed = false;
    if (cpu) {
        double l1 = 0, max_err = 0;
        for (i64 v = 0; v < n; v++) { double e = fabs(r[v] - ref[v]); l1 += e; max_err = std::max(max_err, e); }
        check_failed = !(l1 < 1e-3);
        printf("check vs CPU: L1 error %.3e, max error %.3e -> %s\n", l1, max_err, check_failed ? "MISMATCH" : "OK");
    }
    printf("CSV,%s,%lld,%lld,%d,%s,%zu,%.3f,%.4f,%.4f,%.6f,%.6f,%.6f,%.6f,%.4f\n", path, n, g.m, ngpu,
           ngpu > 1 ? method.c_str() : "-", chunk, split, t_setup, t_iter, t_iter / iters, t_comp / iters,
           t_exch / iters, t_red / iters, t_cpu);
    return check_failed ? 4 : 0;                // 4 = the answer failed its check (the CSV line is still printed)
}
