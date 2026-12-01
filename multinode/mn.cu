// mn.cu: PageRank, 2D heat stencil, Monte Carlo, data-parallel MLP training and n-body on 1..7 GPUs spread over several machines.
//
// One process per machine drives that machine's GPUs (pick them with CUDA_VISIBLE_DEVICES).
// The machines form a ring of TCP connections: each process listens on 127.0.0.1:<listen> and
// connects to 127.0.0.1:<next>. On CIMS only SSH is open between machines, so <next> is the local end
// of an SSH tunnel to the next machine (see mnrun.sh). Data goes machine to machine directly.
//
//   ./mn pr   <graph.bin> [opts]     PageRank (same kernels as pagerank.cu); exchange = ring all-gather of x
//   ./mn heat <N>         [opts]     N x N heat stencil (same kernel as suite.cu); exchange = halo rows
//   ./mn mc   <Mpaths>    [opts]     Monte Carlo option pricing (same kernel as suite.cu); exchange = 1 number
//   ./mn train <H>        [opts]     MLP 1024-H-16, synchronous data-parallel SGD (cuBLAS); exchange = ring all-reduce
//                                    of the gradient; --batch B (global batch, default 8192) --chunk C (rows per pass)
//   ./mn nbody <bodies>   [opts]     all-pairs gravity (D-021: blind test of the model); exchange = ring all-gather of the positions
//   ./mn net  <bytes>     [opts]     network probe: ring all-gather of <bytes> per machine, no GPU work
// opts: --rank r --nodes N --listen P --next Q --layout 2,2,1 (GPUs per machine, ring order)
//       --w 1,1,1,1,1 (relative share of the work of every GPU, global order) --iters K --check
//       --bw <Mbit/s> (pace every send to emulate a slower link)
// --check: pr, mc, nbody and train compare with a CPU or 1-GPU reference; heat adds a small elementwise CPU check.
// Exit status: 0 = ok, 4 = a check failed (BAD or replicas=DIFFER in the MN line), other nonzero = error.
//
// Work is split over all GPUs in global order (machine 0's GPUs, then machine 1's, ...) in proportion
// to --w. Output (rank 0):
// MN,prog,size,nodes,layout,w,ngpu,iters,per_step_ms,comp_ms(max machine),net_ms,local_ms,setup_s,check,comp_per_machine
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <thread>
#include <algorithm>
#include <chrono>
#include <unistd.h>
#include <csignal>
#include <sys/time.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <omp.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#define CK(x) do { cudaError_t ck_e = (x); if (ck_e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(ck_e), __FILE__, __LINE__); exit(1);} } while (0)
typedef long long i64;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static int Rank = 0, N = 1, ITERS = 10; static bool CHECK = false;   // my machine, machines in the ring
static std::vector<int> LAYOUT{1}; static std::vector<double> W;   // GPUs per machine; work share per GPU
static int G = 1, GLO = 0, GL = 1;          // total GPUs, my first global GPU, my GPU count
static std::vector<cudaStream_t> S;         // one stream per local GPU

// ============================================================ network (ring of TCP connections)
static int sock_prev = -1, sock_next = -1;
static double BW_LIMIT = 0;                 // --bw <Mbit/s>: emulate a slower link (bytes/s); 0 = full speed
static void sendall(int s, const void *p, size_t n) {
    const char *c = (const char *)p;
    if (BW_LIMIT <= 0) {
        while (n) {
            ssize_t k = send(s, c, std::min(n, (size_t)1 << 22), 0);
            if (k <= 0) { perror("send"); exit(3); }
            c += k; n -= k;
        }
        return;
    }
    // paced: 64 KB pieces, never ahead of start + sent / BW_LIMIT, so each link carries at most BW_LIMIT
    double t0 = now(); size_t sent = 0;
    while (n) {
        ssize_t k = send(s, c, std::min(n, (size_t)65536), 0);
        if (k <= 0) { perror("send"); exit(3); }
        c += k; n -= k; sent += k;
        double wait = t0 + sent / BW_LIMIT - now();
        if (wait > 0) usleep((useconds_t)(wait * 1e6));
    }
}
static void recvall(int s, void *p, size_t n) {
    char *c = (char *)p;
    while (n) {
        ssize_t k = recv(s, c, n, 0);
        if (k <= 0) { fprintf(stderr, "rank %d: recv failed\n", Rank); exit(3); }
        c += k; n -= k;
    }
}
// no Nagle delay for the small messages (sums, halo rows); 8 MB buffers keep a fast link busy
static void tune(int s) {
    int one = 1, bufsize = 8 << 20;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    setsockopt(s, SOL_SOCKET, SO_SNDBUF, &bufsize, sizeof bufsize); setsockopt(s, SOL_SOCKET, SO_RCVBUF, &bufsize, sizeof bufsize);
}
// Handshake: both sides send MAGIC and wait at most 5 s for it. If the "next" port belongs to some other program
// (random ports can collide on a shared machine), the reply is missing or wrong and we retry, instead of
// blocking forever (this happened once on cuda2).
static const int MAGIC = 0x4D4E5247;
static bool hello(int s) {
    timeval tv{5, 0}; setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    int mine = MAGIC, theirs = 0;
    if (send(s, &mine, 4, MSG_NOSIGNAL) != 4) return false;
    bool ok = recv(s, &theirs, 4, MSG_WAITALL) == 4 && theirs == MAGIC;
    timeval no_timeout{0, 0}; setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &no_timeout, sizeof no_timeout);
    return ok;
}
static void net_init(int listen_port, int next_port) {
    if (N == 1) return;
    signal(SIGPIPE, SIG_IGN);           // a dead peer shows up as a send error, not a silent exit
    int listen_sock = socket(AF_INET, SOCK_STREAM, 0), one = 1;
    setsockopt(listen_sock, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_in addr{}; addr.sin_family = AF_INET; addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK); addr.sin_port = htons(listen_port);
    if (bind(listen_sock, (sockaddr *)&addr, sizeof addr) || listen(listen_sock, 8)) { perror("bind/listen"); exit(3); }
    std::thread acceptor([&] {          // previous machine connects to me (through its tunnel)
        for (;;) {
            int s = accept(listen_sock, 0, 0);
            if (s < 0) { perror("accept"); exit(3); }
            if (!hello(s)) { close(s); continue; }
            tune(s); sock_prev = s; return;
        }
    });
    double t0 = now();                  // connect to the next machine; retry until its process listens
    for (;;) {
        int s = socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in next_addr = addr; next_addr.sin_port = htons(next_port);
        if (connect(s, (sockaddr *)&next_addr, sizeof next_addr) == 0 && hello(s)) { tune(s); sock_next = s; break; }
        close(s);
        if (now() - t0 > 180) { fprintf(stderr, "rank %d: cannot reach next machine\n", Rank); exit(3); }
        usleep(200000);
    }
    acceptor.join(); close(listen_sock);
}
// Ring all-gather: machine j owns bytes [off[j], off[j]+len[j]) of buf; afterwards everybody has all.
// N-1 steps; in every step each machine forwards one block to the next and receives one from the previous.
static void ring_allgather(char *buf, const std::vector<size_t> &off, const std::vector<size_t> &len) {
    for (int s = 0; s < N - 1; s++) {
        int send_blk = ((Rank - s) % N + N) % N, recv_blk = ((Rank - s - 1) % N + N) % N;
        std::thread sender([&] { sendall(sock_next, buf + off[send_blk], len[send_blk]); });
        recvall(sock_prev, buf + off[recv_blk], len[recv_blk]);
        sender.join();
    }
}
// every machine contributes k doubles; returns all N*k (machine order). Also serves as a barrier.
static std::vector<double> gather_d(const std::vector<double> &mine) {
    size_t k = mine.size(); std::vector<double> all(N * k);
    std::copy(mine.begin(), mine.end(), all.begin() + Rank * k);
    std::vector<size_t> off(N), len(N, k * 8);
    for (int j = 0; j < N; j++) off[j] = j * k * 8;
    ring_allgather((char *)all.data(), off, len);
    return all;
}
// split [0, total) over the G GPUs in proportion to W; returns the G+1 cut points
static std::vector<i64> wsplit(i64 total) {
    double w_total = 0;
    for (double w : W) w_total += w;
    std::vector<i64> cut(G + 1, 0); double acc = 0;
    for (int g = 0; g < G; g++) { acc += W[g]; cut[g + 1] = g == G - 1 ? total : (i64)llround(total * acc / w_total); }
    return cut;
}
static void sync_all() { for (int k = 0; k < GL; k++) { CK(cudaSetDevice(k)); CK(cudaStreamSynchronize(S[k])); } }
// End of setup: wait for all work on every local GPU. A cudaMemcpy from pageable memory can return before its copy
// has landed, and the default stream it uses is not ordered with the non-blocking streams S[k] (D-024).
static void sync_devices() { for (int k = 0; k < GL; k++) { CK(cudaSetDevice(k)); CK(cudaDeviceSynchronize()); } }
// "a;b;c" with each value printed by fmt
static std::string join(const std::vector<double> &v, const char *fmt) {
    std::string s; char item[32];
    for (size_t i = 0; i < v.size(); i++) { snprintf(item, sizeof item, fmt, v[i]); s += (i ? ";" : "") + std::string(item); }
    return s;
}
// Prints the MN line on rank 0. comp is the slowest machine's compute time; net and local copies are rank 0's.
// A check that says BAD (or replicas=DIFFER) makes the program exit with status 4 after the MN line.
static bool CHECK_FAILED = false;
static void report(const char *prog, const char *size, double setup, double tot, double comp, double net, double loc,
                   const std::string &check) {
    if (check.find("BAD") != std::string::npos || check.find("DIFFER") != std::string::npos) CHECK_FAILED = true;
    std::vector<double> times = gather_d({comp / ITERS * 1e3, net / ITERS * 1e3, loc / ITERS * 1e3});   // ms per step
    double comp_max = 0; std::vector<double> comp_ms(N);
    for (int j = 0; j < N; j++) { comp_ms[j] = times[3 * j]; comp_max = std::max(comp_max, comp_ms[j]); }
    if (Rank) return;
    std::string layout;
    for (int j = 0; j < N; j++) layout += (j ? ";" : "") + std::to_string(LAYOUT[j]);
    printf("MN,%s,%s,%d,%s,%s,%d,%d,%.4f,%.4f,%.4f,%.4f,%.3f,%s,%s\n", prog, size, N, layout.c_str(), join(W, "%.3g").c_str(), G,
           ITERS, tot / ITERS * 1e3, comp_max, times[1], times[2], setup, check.c_str(), join(comp_ms, "%.3f").c_str());
    fflush(stdout);
}

// ============================================================ 1) PageRank (kernels identical to pagerank.cu)
__global__ void pull_kernel(const i64 *rp, const unsigned *col, const float *x, float *rnew, int nloc, float base, float d) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
    int nwarps = (gridDim.x * blockDim.x) >> 5;
    for (int v = warp; v < nloc; v += nwarps) {
        float s = 0.f;
        for (i64 k = rp[v] + lane; k < rp[v + 1]; k += 32) s += __ldg(&x[col[k]]);
        for (int o = 16; o; o >>= 1) s += __shfl_down_sync(0xffffffff, s, o);
        if (lane == 0) rnew[v] = base + d * s;
    }
}
// x_out = r_new/outdeg for my vertices; per-block partial sums of dangling mass and |r_new - r_old|
__global__ void post_kernel(const float *rnew, const float *rold, const unsigned *od, float *xout, int nloc, double *partials) {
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
// graph file format: see pagerank.cu
struct Graph { i64 n = 0, m = 0; std::vector<i64> rp; std::vector<unsigned> col, od; };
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
// CPU reference in double precision (same as pagerank.cu)
static std::vector<double> cpu_pagerank(const Graph &g, int iters) {
    const double d = 0.85; i64 n = g.n;
    std::vector<double> r(n, 1.0 / n), x(n), r_next(n);
    for (int it = 0; it < iters; it++) {
        double D = 0;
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
    return r;
}
const int PB = 1024;                    // blocks of post_kernel (number of partial sums)
static void run_pr(const char *path) {
    Graph g = load(path); const i64 n = g.n; const float d = 0.85f;
    double t_setup_start = now();
    // vertex cut points: GPU gets a share of the in-edges proportional to its weight
    std::vector<i64> ecut = wsplit(g.m), cut(G + 1);
    for (int k = 0; k <= G; k++) cut[k] = k == G ? n : std::lower_bound(g.rp.begin(), g.rp.end(), ecut[k]) - g.rp.begin();
    // one local GPU: vertices [v0,v1), first edge e0, its part of the graph, the full x vector, and its rank arrays
    struct Dev { i64 v0, v1, e0; i64 *rp; unsigned *col, *od; float *x, *ra, *rb; double *part, *hpart; };
    std::vector<Dev> dv(GL);
    float *hx; CK(cudaMallocHost(&hx, n * 4));              // the full x vector on the host, exchanged between machines
    for (i64 v = 0; v < n; v++) hx[v] = g.od[v] ? (1.0f / n) / g.od[v] : 0.f;
    double D = 0;
    for (i64 v = 0; v < n; v++) if (!g.od[v]) D += 1.0 / n;
    for (int k = 0; k < GL; k++) {
        Dev &q = dv[k];
        q.v0 = cut[GLO + k]; q.v1 = cut[GLO + k + 1]; q.e0 = g.rp[q.v0];
        i64 nloc = q.v1 - q.v0, mloc = g.rp[q.v1] - q.e0;
        CK(cudaSetDevice(k));
        CK(cudaMalloc(&q.rp, (nloc + 1) * 8)); CK(cudaMalloc(&q.col, std::max<i64>(mloc, 1) * 4)); CK(cudaMalloc(&q.od, std::max<i64>(nloc, 1) * 4));
        CK(cudaMalloc(&q.x, n * 4)); CK(cudaMalloc(&q.ra, std::max<i64>(nloc, 1) * 4)); CK(cudaMalloc(&q.rb, std::max<i64>(nloc, 1) * 4));
        CK(cudaMalloc(&q.part, PB * 16)); CK(cudaMallocHost(&q.hpart, PB * 16));
        std::vector<i64> rp_local(nloc + 1);
        for (i64 v = 0; v <= nloc; v++) rp_local[v] = g.rp[q.v0 + v] - q.e0;
        CK(cudaMemcpy(q.rp, rp_local.data(), (nloc + 1) * 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(q.col, g.col.data() + q.e0, mloc * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(q.od, g.od.data() + q.v0, nloc * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(q.x, hx, n * 4, cudaMemcpyHostToDevice));
        std::vector<float> r0(nloc, 1.0f / n);
        CK(cudaMemcpy(q.ra, r0.data(), nloc * 4, cudaMemcpyHostToDevice));
    }
    std::vector<int> grid(GL);
    for (int k = 0; k < GL; k++) { int sm; CK(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, k)); grid[k] = sm * 8; }
    // machine j owns vertices [cut[first GPU of j], cut[first GPU of j+1])
    std::vector<size_t> off(N), len(N); int first_gpu = 0;
    for (int j = 0; j < N; j++) {
        off[j] = cut[first_gpu] * 4; len[j] = (cut[first_gpu + LAYOUT[j]] - cut[first_gpu]) * 4;
        first_gpu += LAYOUT[j];
    }
    sync_devices();
    gather_d({0.0});                                        // everybody ready
    double setup = now() - t_setup_start, comp = 0, net = 0, loc = 0, diff = 0;
    double t0 = now();
    for (int it = 0; it < ITERS; it++) {
        float base = (float)((1 - d) / n + d * D / n);
        double t_a = now();
        for (int k = 0; k < GL; k++) {
            Dev &q = dv[k]; int nloc = q.v1 - q.v0;
            CK(cudaSetDevice(k));
            pull_kernel<<<grid[k], 256, 0, S[k]>>>(q.rp, q.col, q.x, q.rb, nloc, base, d);
            post_kernel<<<PB, 256, 0, S[k]>>>(q.rb, q.ra, q.od, q.x + q.v0, nloc, q.part);
            CK(cudaGetLastError());
            if (G > 1) CK(cudaMemcpyAsync(hx + q.v0, q.x + q.v0, nloc * 4, cudaMemcpyDeviceToHost, S[k]));
            CK(cudaMemcpyAsync(q.hpart, q.part, PB * 16, cudaMemcpyDeviceToHost, S[k]));
        }
        sync_all();
        double t_b = now(); comp += t_b - t_a;
        double dang = 0, l1 = 0;                            // this machine's dangling mass and L1 change
        for (int k = 0; k < GL; k++)
            for (int i = 0; i < PB; i++) { dang += dv[k].hpart[2 * i]; l1 += dv[k].hpart[2 * i + 1]; }
        if (N > 1) {
            ring_allgather((char *)hx, off, len);
            std::vector<double> all = gather_d({dang, l1});
            dang = l1 = 0;
            for (int j = 0; j < N; j++) { dang += all[2 * j]; l1 += all[2 * j + 1]; }
        }
        double t_c = now(); net += t_c - t_b;
        if (G > 1) for (int k = 0; k < GL; k++) {             // upload everything this GPU does not own
            Dev &q = dv[k]; CK(cudaSetDevice(k));
            if (q.v0 > 0) CK(cudaMemcpyAsync(q.x, hx, q.v0 * 4, cudaMemcpyHostToDevice, S[k]));
            if (q.v1 < n) CK(cudaMemcpyAsync(q.x + q.v1, hx + q.v1, (n - q.v1) * 4, cudaMemcpyHostToDevice, S[k]));
        }
        sync_all(); loc += now() - t_c;
        D = dang; diff = l1;
        for (int k = 0; k < GL; k++) std::swap(dv[k].ra, dv[k].rb);
    }
    double tot = now() - t0;
    // checksum over all vertices (same value for every configuration up to summation order)
    std::vector<float> r(n, 0.f);
    for (int k = 0; k < GL; k++) {
        CK(cudaSetDevice(k));
        CK(cudaMemcpy(r.data() + dv[k].v0, dv[k].ra, (dv[k].v1 - dv[k].v0) * 4, cudaMemcpyDeviceToHost));
    }
    if (N > 1) ring_allgather((char *)r.data(), off, len);
    double sum = 0, wsum = 0;                               // wsum weights each vertex, so a misplaced rank shows up
    for (i64 v = 0; v < n; v++) { sum += r[v]; wsum += r[v] * (double)((v * 2654435761ll) % 1000); }
    char chk[160]; snprintf(chk, sizeof chk, "sum=%.8f;wsum=%.8e;L1change=%.2e", sum, wsum, diff);
    std::string check = chk;
    if (CHECK && Rank == 0) {
        std::vector<double> ref = cpu_pagerank(g, ITERS);
        double l1 = 0;
        for (i64 v = 0; v < n; v++) l1 += fabs(r[v] - ref[v]);
        snprintf(chk, sizeof chk, ";cpuL1=%.2e(%s)", l1, l1 < 1e-3 ? "OK" : "BAD"); check += chk;
    }
    std::string name = path; name = name.substr(name.find_last_of('/') + 1);
    report("pr", name.c_str(), setup, tot, comp, net, loc, check);
}

// ============================================================ 2) heat stencil (kernel identical to suite.cu)
__global__ void heat_kernel(const float *in, float *out, int rows, int Nn) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y + 1;
    if (x >= Nn || y > rows) return;
    i64 i = (i64)y * Nn + x;
    float c = in[i], l = x > 0 ? in[i - 1] : c, rr = x < Nn - 1 ? in[i + 1] : c;
    out[i] = c + 0.2f * (in[i - Nn] + in[i + Nn] + l + rr - 4 * c);
}
// The grid is split by rows over the GPUs in ring order; machine j's first GPU borders machine j-1's last GPU.
// Runs `iters` steps and returns the sum of the final grid over all machines; with grid != nullptr every machine
// also gets the whole final grid (row-major). Times (s) go to setup, comp, net, loc and tot.
static double heat_sim(int Nn, int iters, double &setup, double &comp, double &net, double &loc, double &tot,
                       std::vector<float> *grid) {
    std::vector<i64> first_row = wsplit(Nn);
    // same deterministic start values as suite.cu, made row by row so no machine needs the whole grid
    auto init = [&](i64 row, float *dst) {
        for (i64 x = 0; x < Nn; x++) { i64 i = row * Nn + x; dst[x] = (float)((i * 2654435761u) % 1000) * 1e-3f; }
    };
    double t_setup_start = now();
    std::vector<float *> a(GL), b(GL); size_t row_bytes = (size_t)Nn * 4;
    float *hrow; CK(cudaMallocHost(&hrow, row_bytes * 4));   // 0: my top row out, 1: my bottom row out, 2: top halo in, 3: bottom halo in
    for (int k = 0; k < GL; k++) {
        int g = GLO + k; i64 rows = first_row[g + 1] - first_row[g]; size_t bytes = (rows + 2) * row_bytes;
        std::vector<float> h((rows + 2) * (size_t)Nn);
        init(first_row[g] > 0 ? first_row[g] - 1 : 0, h.data());
        for (i64 y = 0; y < rows; y++) init(first_row[g] + y, h.data() + (y + 1) * Nn);
        init(first_row[g + 1] < Nn ? first_row[g + 1] : Nn - 1, h.data() + (rows + 1) * Nn);
        CK(cudaSetDevice(k)); CK(cudaMalloc(&a[k], bytes)); CK(cudaMalloc(&b[k], bytes));
        CK(cudaMemcpy(a[k], h.data(), bytes, cudaMemcpyHostToDevice)); CK(cudaMemcpy(b[k], h.data(), bytes, cudaMemcpyHostToDevice));
    }
    sync_devices();
    gather_d({0.0});
    setup = now() - t_setup_start; comp = 0; net = 0; loc = 0;
    auto rows_of = [&](int k) { return (int)(first_row[GLO + k + 1] - first_row[GLO + k]); };
    double t0 = now();
    for (int it = 0; it < iters; it++) {
        double t_a = now();
        for (int k = 0; k < GL; k++) {
            int rows = rows_of(k);
            CK(cudaSetDevice(k));
            dim3 blk(32, 8), grd((Nn + 31) / 32, (rows + 7) / 8);
            heat_kernel<<<grd, blk, 0, S[k]>>>(a[k], b[k], rows, Nn); CK(cudaGetLastError());
        }
        // boundary rows that leave this machine
        bool up = Rank > 0, down = Rank < N - 1;
        if (up) { CK(cudaSetDevice(0)); CK(cudaMemcpyAsync(hrow, b[0] + Nn, row_bytes, cudaMemcpyDeviceToHost, S[0])); }
        if (down) {
            int k = GL - 1;
            CK(cudaSetDevice(k)); CK(cudaMemcpyAsync(hrow + Nn, b[k] + (size_t)rows_of(k) * Nn, row_bytes, cudaMemcpyDeviceToHost, S[k]));
        }
        sync_all();
        double t_b = now(); comp += t_b - t_a;
        if (up || down) {                                     // send both rows while receiving both halos
            std::thread sender([&] { if (up) sendall(sock_prev, hrow, row_bytes); if (down) sendall(sock_next, hrow + Nn, row_bytes); });
            if (up) recvall(sock_prev, hrow + 2 * Nn, row_bytes);
            if (down) recvall(sock_next, hrow + 3 * Nn, row_bytes);
            sender.join();
        }
        double t_c = now(); net += t_c - t_b;
        if (up) { CK(cudaSetDevice(0)); CK(cudaMemcpyAsync(b[0], hrow + 2 * Nn, row_bytes, cudaMemcpyHostToDevice, S[0])); }
        if (down) {
            int k = GL - 1;
            CK(cudaSetDevice(k));
            CK(cudaMemcpyAsync(b[k] + (size_t)(rows_of(k) + 1) * Nn, hrow + 3 * Nn, row_bytes, cudaMemcpyHostToDevice, S[k]));
        }
        for (int k = 0; k + 1 < GL; k++) {                    // GPUs inside this machine: driver-chosen peer copy
            CK(cudaSetDevice(k));
            CK(cudaMemcpyPeerAsync(b[k + 1], k + 1, b[k] + (size_t)rows_of(k) * Nn, k, row_bytes, S[k]));
            CK(cudaMemcpyPeerAsync(b[k] + (size_t)(rows_of(k) + 1) * Nn, k, b[k + 1] + Nn, k + 1, row_bytes, S[k]));
        }
        sync_all(); loc += now() - t_c;
        for (int k = 0; k < GL; k++) std::swap(a[k], b[k]);
    }
    tot = now() - t0;
    double sum = 0;
    if (grid) grid->assign((size_t)Nn * Nn, 0.f);
    for (int k = 0; k < GL; k++) {
        std::vector<float> h((size_t)rows_of(k) * Nn);
        CK(cudaSetDevice(k)); CK(cudaMemcpy(h.data(), a[k] + Nn, h.size() * 4, cudaMemcpyDeviceToHost));
        for (float v : h) sum += v;
        if (grid) std::copy(h.begin(), h.end(), grid->begin() + (size_t)first_row[GLO + k] * Nn);
    }
    if (grid && N > 1) {                    // machine j owns rows [first_row[first GPU of j], first_row[first GPU of j+1])
        std::vector<size_t> off(N), len(N); int first_gpu = 0;
        for (int j = 0; j < N; j++) {
            off[j] = first_row[first_gpu] * row_bytes;
            len[j] = (first_row[first_gpu + LAYOUT[j]] - first_row[first_gpu]) * row_bytes;
            first_gpu += LAYOUT[j];
        }
        ring_allgather((char *)grid->data(), off, len);
    }
    std::vector<double> sums = gather_d({sum});
    sum = 0;
    for (double v : sums) sum += v;
    return sum;
}
// --check: elementwise check of the same code path (same machines, GPUs and split) against a CPU run, on a fixed small
// grid after the timed run: HEAT_CHECK_N^2 cells, HEAT_CHECK_STEPS steps, max |GPU - CPU| <= HEAT_CHECK_TOL.
// The tolerance covers float rounding (the GPU may fuse multiply-adds); a wrong or missing halo row moves cells by ~1e-2.
// Every rank runs the GPU part (it uses the ring); rank 0 computes the CPU reference.
const int HEAT_CHECK_N = 256, HEAT_CHECK_STEPS = 20; const double HEAT_CHECK_TOL = 1e-5;
static double heat_check() {
    const int Nn = HEAT_CHECK_N;
    double setup, comp, net, loc, tot; std::vector<float> gpu;
    heat_sim(Nn, HEAT_CHECK_STEPS, setup, comp, net, loc, tot, &gpu);
    if (Rank) return 0;
    std::vector<float> cur((size_t)Nn * Nn), next((size_t)Nn * Nn);
    for (i64 i = 0; i < (i64)Nn * Nn; i++) cur[i] = (float)((i * 2654435761u) % 1000) * 1e-3f;   // same start as heat_sim
    std::vector<float> top(cur.begin(), cur.begin() + Nn), bottom(cur.end() - Nn, cur.end());  // fixed outer rows
    for (int it = 0; it < HEAT_CHECK_STEPS; it++) {
        for (int y = 0; y < Nn; y++)
            for (int x = 0; x < Nn; x++) {
                size_t i = (size_t)y * Nn + x;
                float c = cur[i], l = x > 0 ? cur[i - 1] : c, r = x < Nn - 1 ? cur[i + 1] : c;
                float up = y > 0 ? cur[i - Nn] : top[x], down = y < Nn - 1 ? cur[i + Nn] : bottom[x];
                next[i] = c + 0.2f * (up + down + l + r - 4 * c);
            }
        cur.swap(next);
    }
    double max_err = 0;
    for (size_t i = 0; i < cur.size(); i++) max_err = std::max(max_err, (double)fabsf(gpu[i] - cur[i]));
    return max_err;
}
static void run_heat(int Nn) {
    double setup, comp, net, loc, tot;
    double sum = heat_sim(Nn, ITERS, setup, comp, net, loc, tot, nullptr);   // the timed run
    char chk[160]; snprintf(chk, sizeof chk, "checksum=%.10e", sum);
    std::string check = chk;
    if (CHECK) {
        double max_err = heat_check();
        if (Rank == 0) {
            snprintf(chk, sizeof chk, ";cpu_maxerr=%.2e(%s)", max_err, max_err <= HEAT_CHECK_TOL ? "OK" : "BAD");
            check += chk;
        }
    }
    report("heat", std::to_string(Nn).c_str(), setup, tot, comp, net, loc, check);
}

// ============================================================ 3) Monte Carlo (kernel identical to suite.cu)
__device__ __forceinline__ unsigned long long mix(unsigned long long z) {
    z += 0x9E3779B97F4A7C15ull; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31);
}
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
    i64 Np = (i64)(millions * 1e6); const int per = 16, TPB = 256;
    std::vector<i64> first = wsplit(Np);
    double t_setup_start = now();
    std::vector<double *> part(GL), hpart(GL); std::vector<int> nblocks(GL);
    for (int k = 0; k < GL; k++) {
        CK(cudaSetDevice(k));
        i64 n = first[GLO + k + 1] - first[GLO + k];
        nblocks[k] = std::max(1, (int)((n + (i64)per * TPB - 1) / ((i64)per * TPB)));
        CK(cudaMalloc(&part[k], nblocks[k] * 8)); CK(cudaMallocHost(&hpart[k], nblocks[k] * 8));
    }
    gather_d({0.0});
    double setup = now() - t_setup_start, comp = 0, net = 0, price = 0;
    double t0 = now();
    for (int it = 0; it < ITERS; it++) {
        double t_a = now();
        for (int k = 0; k < GL; k++) {
            CK(cudaSetDevice(k));
            int g = GLO + k;
            mc_kernel<<<nblocks[k], TPB, 0, S[k]>>>((i64)it * Np + first[g], first[g + 1] - first[g], per, part[k]);
            CK(cudaGetLastError());
            CK(cudaMemcpyAsync(hpart[k], part[k], nblocks[k] * 8, cudaMemcpyDeviceToHost, S[k]));
        }
        sync_all();
        double t_b = now(); comp += t_b - t_a;
        double sum = 0;
        for (int k = 0; k < GL; k++) for (int i = 0; i < nblocks[k]; i++) sum += hpart[k][i];
        if (N > 1) {
            std::vector<double> sums = gather_d({sum});
            sum = 0;
            for (double v : sums) sum += v;
        }
        price = expf(-0.05f) * sum / Np;                    // discount the mean payoff by e^(-rT)
        net += now() - t_b;
    }
    double tot = now() - t0;
    char chk[64]; snprintf(chk, sizeof chk, "%s(price=%.4f)", fabs(price - 8.0214) < 0.05 ? "OK" : "BAD", price);
    char sz[32]; snprintf(sz, sizeof sz, "%g", millions);
    report("mc", sz, setup, tot, comp, net, 0, chk);
}

// ============================================================ 4) n-body: all-pairs gravity, every GPU owns a contiguous slice
// of the bodies (D-021: n-body as a blind test of the multi-machine model). Tiling the j-loop through shared memory follows Nyland, Harris and Prins, "Fast N-Body Simulation
// with CUDA", GPU Gems 3, ch. 31 (2007); the code is our own. Bodies: float4 (x, y, z, mass); semi-implicit Euler.
const int NBT = 256; const float NB_DT = 0.01f, NB_EPS2 = 1e-4f;
// D-021: the j-loop is cut into P chunks (grid.y) so that even a small slice of bodies fills the GPU; partial
// accelerations go to part[P][nloc] and nb_update adds them in a fixed order (no atomics, so a run is repeatable).
__global__ void nb_force(const float4 *pos, int nb, int i0, int nloc, int chunk, float4 *part) {
    __shared__ float4 sh[NBT];
    int li = blockIdx.x * NBT + threadIdx.x; bool on = li < nloc;
    float4 me = pos[i0 + (on ? li : 0)];
    float ax = 0, ay = 0, az = 0;
    int j0 = blockIdx.y * chunk, j1 = min(nb, j0 + chunk);
    for (int t = j0; t < j1; t += NBT) {
        int j = t + threadIdx.x;
        sh[threadIdx.x] = j < j1 ? pos[j] : make_float4(0, 0, 0, 0);     // padding: mass 0, adds nothing
        __syncthreads();
#pragma unroll 8
        for (int k = 0; k < NBT; k++) {
            float4 o = sh[k]; float dx = o.x - me.x, dy = o.y - me.y, dz = o.z - me.z;
            float inv = rsqrtf(dx * dx + dy * dy + dz * dz + NB_EPS2), s = o.w * inv * inv * inv;
            ax += dx * s; ay += dy * s; az += dz * s;
        }
        __syncthreads();
    }
    if (on) part[(size_t)blockIdx.y * nloc + li] = make_float4(ax, ay, az, 0);
}
__global__ void nb_update(const float4 *part, int P, int nloc, int i0, const float4 *pin, float4 *pout, float4 *vel, int commit) {
    int li = blockIdx.x * blockDim.x + threadIdx.x; if (li >= nloc) return;
    float ax = 0, ay = 0, az = 0;
    for (int p = 0; p < P; p++) { float4 a = part[(size_t)p * nloc + li]; ax += a.x; ay += a.y; az += a.z; }
    float4 v = vel[li], x = pin[i0 + li];
    v.x += ax * NB_DT; v.y += ay * NB_DT; v.z += az * NB_DT;
    x.x += v.x * NB_DT; x.y += v.y * NB_DT; x.z += v.z * NB_DT;
    pout[i0 + li] = x;
    if (commit) vel[li] = v;                                     // the warm-up step leaves the state unchanged
}
static double nb_u(i64 i, int k) {                               // seeded uniform in [0,1): splitmix64 of (body, field)
    unsigned long long z = (unsigned long long)i * 8 + k + 0x9E3779B97F4A7C15ull;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; z ^= z >> 31;
    return (z >> 11) * (1.0 / 9007199254740992.0);
}
static void run_nbody(i64 nb) {
    double t_setup_start = now();
    std::vector<i64> cut = wsplit(nb);
    float4 *hx, *hv; CK(cudaMallocHost(&hx, nb * 16)); CK(cudaMallocHost(&hv, nb * 16));
    for (i64 i = 0; i < nb; i++) {      // positions in [-1,1)^3, velocities in [-0.5,0.5)^3, total mass 1
        hx[i] = make_float4(2 * nb_u(i, 0) - 1, 2 * nb_u(i, 1) - 1, 2 * nb_u(i, 2) - 1, 1.0f / nb);
        hv[i] = make_float4(nb_u(i, 3) - 0.5, nb_u(i, 4) - 0.5, nb_u(i, 5) - 0.5, 0);
    }
    // one local GPU: bodies [i0, i0+n), ib blocks of bodies x P chunks of the j-loop (chunk bodies each),
    // all positions in pa (current) and pb (next), its own velocities, and the partial accelerations
    struct Dev { i64 i0, n; int ib, P, chunk; float4 *pa, *pb, *vel, *part; };
    std::vector<Dev> dv(GL);
    for (int k = 0; k < GL; k++) {
        Dev &q = dv[k];
        q.i0 = cut[GLO + k]; q.n = cut[GLO + k + 1] - q.i0;
        CK(cudaSetDevice(k));
        int sm; CK(cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, k));
        int tiles = (int)((nb + NBT - 1) / NBT);
        q.ib = (int)std::max<i64>(1, (q.n + NBT - 1) / NBT);
        q.P = std::min(tiles, std::max(1, (sm * 8 + q.ib - 1) / q.ib));            // about sm x 8 blocks in all
        q.chunk = (tiles + q.P - 1) / q.P * NBT;                                    // whole tiles per chunk
        q.P = (int)((nb + q.chunk - 1) / q.chunk);                                  // chunks actually needed
        CK(cudaMalloc(&q.pa, nb * 16)); CK(cudaMalloc(&q.pb, nb * 16));
        CK(cudaMalloc(&q.vel, std::max<i64>(q.n, 1) * 16)); CK(cudaMalloc(&q.part, (size_t)q.P * std::max<i64>(q.n, 1) * 16));
        CK(cudaMemcpy(q.pa, hx, nb * 16, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(q.vel, hv + q.i0, q.n * 16, cudaMemcpyHostToDevice));
    }
    // machine j owns bodies [cut[first GPU of j], cut[first GPU of j+1])
    std::vector<size_t> off(N), len(N); int first_gpu = 0;
    for (int j = 0; j < N; j++) {
        off[j] = cut[first_gpu] * 16; len[j] = (cut[first_gpu + LAYOUT[j]] - cut[first_gpu]) * 16;
        first_gpu += LAYOUT[j];
    }
    double comp = 0, net = 0, loc = 0;
    auto step = [&](int commit) {
        double t_a = now();
        for (int k = 0; k < GL; k++) {
            Dev &q = dv[k];
            CK(cudaSetDevice(k));
            if (q.n == 0) continue;
            nb_force<<<dim3(q.ib, q.P), NBT, 0, S[k]>>>(q.pa, (int)nb, (int)q.i0, (int)q.n, q.chunk, q.part);
            nb_update<<<q.ib, NBT, 0, S[k]>>>(q.part, q.P, (int)q.n, (int)q.i0, q.pa, q.pb, q.vel, commit);
            CK(cudaGetLastError());
            if (G > 1) CK(cudaMemcpyAsync(hx + q.i0, q.pb + q.i0, q.n * 16, cudaMemcpyDeviceToHost, S[k]));
        }
        sync_all();
        double t_b = now();
        if (N > 1) ring_allgather((char *)hx, off, len);
        double t_c = now();
        if (G > 1) for (int k = 0; k < GL; k++) {             // upload every position this GPU does not own
            Dev &q = dv[k]; CK(cudaSetDevice(k));
            if (q.i0 > 0) CK(cudaMemcpyAsync(q.pb, hx, q.i0 * 16, cudaMemcpyHostToDevice, S[k]));
            if (q.i0 + q.n < nb) CK(cudaMemcpyAsync(q.pb + q.i0 + q.n, hx + q.i0 + q.n, (nb - q.i0 - q.n) * 16, cudaMemcpyHostToDevice, S[k]));
        }
        sync_all();
        double t_d = now();
        if (commit) {
            comp += t_b - t_a; net += t_c - t_b; loc += t_d - t_c;
            for (auto &q : dv) std::swap(q.pa, q.pb);
        }
    };
    sync_devices();
    step(0);                                                  // warm-up: a full step whose result is thrown away
    gather_d({0.0});                                          // everybody ready
    double setup = now() - t_setup_start;
    double t0 = now();
    for (int it = 0; it < ITERS; it++) step(1);
    double tot = now() - t0;
    // final positions and velocities of all bodies on every machine
    for (int k = 0; k < GL; k++) {
        Dev &q = dv[k]; CK(cudaSetDevice(k));
        CK(cudaMemcpy(hx + q.i0, q.pa + q.i0, q.n * 16, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hv + q.i0, q.vel, q.n * 16, cudaMemcpyDeviceToHost));
    }
    if (N > 1) { ring_allgather((char *)hx, off, len); ring_allgather((char *)hv, off, len); }
    double xs = 0, vs = 0;                                    // weighted sums: a swapped coordinate changes them
    for (i64 i = 0; i < nb; i++) { xs += hx[i].x + 2.0 * hx[i].y + 3.0 * hx[i].z; vs += hv[i].x + 2.0 * hv[i].y + 3.0 * hv[i].z; }
    char chk[160]; snprintf(chk, sizeof chk, "xsum=%.8e;vsum=%.8e", xs, vs);
    std::string check = chk;
    if (CHECK && Rank == 0) {          // CPU reference in double precision, same start, same steps
        std::vector<double> x(nb * 3), v(nb * 3), v0, a(nb * 3);
        for (i64 i = 0; i < nb; i++)
            for (int d = 0; d < 3; d++) { x[3 * i + d] = 2 * nb_u(i, d) - 1; v[3 * i + d] = nb_u(i, 3 + d) - 0.5; }
        v0 = v;
        const double m = (double)(1.0f / nb);                 // the same mass the GPU uses
        for (int it = 0; it < ITERS; it++) {
#pragma omp parallel for schedule(dynamic, 64)
            for (i64 i = 0; i < nb; i++) {
                double ax = 0, ay = 0, az = 0;
                for (i64 j = 0; j < nb; j++) {
                    double dx = x[3 * j] - x[3 * i], dy = x[3 * j + 1] - x[3 * i + 1], dz = x[3 * j + 2] - x[3 * i + 2];
                    double r2 = dx * dx + dy * dy + dz * dz + NB_EPS2, s = m / (r2 * sqrt(r2));
                    ax += dx * s; ay += dy * s; az += dz * s;
                }
                a[3 * i] = ax; a[3 * i + 1] = ay; a[3 * i + 2] = az;
            }
            for (i64 k = 0; k < nb * 3; k++) { v[k] += a[k] * NB_DT; x[k] += v[k] * NB_DT; }
        }
        // largest position error, largest velocity error, and largest velocity change (to scale the velocity error)
        double ex = 0, ev = 0, sv = 0;
        for (i64 i = 0; i < nb; i++) for (int d = 0; d < 3; d++) {
            ex = std::max(ex, fabs((&hx[i].x)[d] - x[3 * i + d]));
            ev = std::max(ev, fabs((&hv[i].x)[d] - v[3 * i + d]));
            sv = std::max(sv, fabs(v[3 * i + d] - v0[3 * i + d]));
        }
        // D-021 tolerance: float vs double moves positions by ~3e-7; a stale half of the positions moves them by ~5e-3
        bool ok = ex < 1e-5 && ev / sv < 1e-4;
        snprintf(chk, sizeof chk, ";cpu_dx=%.2e;cpu_dv_rel=%.2e(%s)", ex, ev / sv, ok ? "OK" : "BAD"); check += chk;
    }
    report("nbody", std::to_string(nb).c_str(), setup, tot, comp, net, loc, check);
}

// ============================================================ 5) network probe: ring all-gather of B bytes per machine
static void run_net(double bytes) {
    size_t per_machine = (size_t)bytes; std::vector<char> buf(per_machine * N, 1);
    std::vector<size_t> off(N), len(N, per_machine);
    for (int j = 0; j < N; j++) off[j] = j * per_machine;
    gather_d({0.0});
    double t0 = now();
    for (int it = 0; it < ITERS; it++) ring_allgather(buf.data(), off, len);
    double tot = now() - t0;
    char sz[32]; snprintf(sz, sizeof sz, "%zu", per_machine);
    report("net", sz, 0, tot, 0, tot, 0, "OK");
}

// ============================================================ 6) data-parallel training of a one-hidden-layer MLP (D-020: synchronous SGD,
// predicted blind before any multi-GPU run)
// Synchronous data-parallel SGD. One global batch of BATCH samples per step, split over all GPUs by --w; every GPU
// computes the SUM of its samples' gradients divided by BATCH, so the summed gradient is exactly the global-batch
// gradient (up to float summation order) and every GPU applies the same update: no stale weights.
// Inside a GPU the local batch is processed in chunks of at most CHUNK rows that add into the same gradient buffer
// (memory only; still one batch and one update per step).
// Model: x (1024) -> relu(x W1 + b1) (H) -> h W2 + b2 (16), MSE loss against a fixed random teacher y = tanh(x T).
// Sample i of step s is made from its global index s * BATCH + i, so the data do not depend on the split.
// Gradient exchange: GPUs of a machine add into GPU0 (peer copy), GPU0 -> host, ring all-reduce over the machines
// (reduce-scatter + all-gather), host -> GPU0, GPU0 -> other GPUs (peer copy). Matrix products use cuBLAS SGEMM.
static const int TD = 1024, TC = 16;           // inputs, outputs
static i64 BATCH = 8192, CHUNK = 8192;
static const int LB = 256;                     // blocks of the loss kernel (one partial sum each per step)
__device__ __forceinline__ float uni(unsigned long long seed, i64 i) {   // uniform in [-1, 1)
    return (float)(mix(seed ^ mix((unsigned long long)i)) >> 40) * (2.0f / 16777216.0f) - 1.0f;
}
__global__ void fill_uni(float *a, i64 n, unsigned long long seed, float scale) {
    for (i64 i = blockIdx.x * (i64)blockDim.x + threadIdx.x; i < n; i += (i64)gridDim.x * blockDim.x) a[i] = scale * uni(seed, i);
}
__global__ void make_x(float *X, i64 rows, i64 first) {          // row r is global sample first + r
    i64 n = rows * TD;
    for (i64 i = blockIdx.x * (i64)blockDim.x + threadIdx.x; i < n; i += (i64)gridDim.x * blockDim.x) X[i] = uni(0x5EED, first * TD + i);
}
__global__ void tanh_k(float *a, i64 n) {
    for (i64 i = blockIdx.x * (i64)blockDim.x + threadIdx.x; i < n; i += (i64)gridDim.x * blockDim.x) a[i] = tanhf(a[i]);
}
__global__ void bias_relu(float *Hh, const float *b1, i64 rows, int H) {
    i64 n = rows * H;
    for (i64 i = blockIdx.x * (i64)blockDim.x + threadIdx.x; i < n; i += (i64)gridDim.x * blockDim.x) Hh[i] = fmaxf(Hh[i] + b1[i % H], 0.f);
}
__global__ void relu_mask(float *dH, const float *Hh, i64 n) {
    for (i64 i = blockIdx.x * (i64)blockDim.x + threadIdx.x; i < n; i += (i64)gridDim.x * blockDim.x) if (Hh[i] <= 0.f) dH[i] = 0.f;
}
// O <- dLoss/dO = (O + b2 - Y) / BATCH; adds 0.5 * sum (O + b2 - Y)^2 of these rows to this block's partial
__global__ void loss_grad(float *O, const float *Y, const float *b2, i64 n, float inv_batch, double *part) {
    __shared__ double sh[256];
    double acc = 0;
    for (i64 i = blockIdx.x * (i64)blockDim.x + threadIdx.x; i < n; i += (i64)gridDim.x * blockDim.x) {
        float d = O[i] + b2[i % TC] - Y[i]; acc += 0.5 * (double)d * d; O[i] = d * inv_batch;
    }
    sh[threadIdx.x] = acc; __syncthreads();
    for (int s = 128; s; s >>= 1) { if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s]; __syncthreads(); }
    if (threadIdx.x == 0) part[blockIdx.x] += sh[0];
}
__global__ void add_k(float *a, const float *b, i64 n) {
    for (i64 i = blockIdx.x * (i64)blockDim.x + threadIdx.x; i < n; i += (i64)gridDim.x * blockDim.x) a[i] += b[i];
}
__global__ void sgd_k(float *w, const float *g, i64 n, float lr) {
    for (i64 i = blockIdx.x * (i64)blockDim.x + threadIdx.x; i < n; i += (i64)gridDim.x * blockDim.x) w[i] -= lr * g[i];
}
#define CB(x) do { cublasStatus_t cb_s = (x); if (cb_s != CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)cb_s, __FILE__, __LINE__); exit(1);} } while (0)
// row-major C (m x n) = op(A) (m x k) * op(B) (k x n) + beta C; cuBLAS is column-major, so compute C^T = op(B)^T op(A)^T
static void gemm_rm(cublasHandle_t h, bool ta, bool tb, int m, int n, int k, const float *A, int lda, const float *B, int ldb,
                    float *C, int ldc, float beta) {
    const float one = 1.f;
    CB(cublasSgemm(h, tb ? CUBLAS_OP_T : CUBLAS_OP_N, ta ? CUBLAS_OP_T : CUBLAS_OP_N, n, m, k, &one, B, ldb, A, lda, &beta, C, ldc));
}
struct TNet {                                  // one GPU's copy of the model and its work buffers
    int H; i64 P, rows, cap;                   // parameters, local batch, chunk rows
    float *w, *g, *tmp = nullptr, *T, *X, *Y, *O, *Hh, *dH, *ones; double *lp; cublasHandle_t cb; cudaStream_t st;
    float *W1() { return w; } float *B1() { return w + (i64)TD * H; } float *W2() { return B1() + H; } float *B2() { return W2() + (i64)H * TC; }
};
static i64 tparams(int H) { return (i64)TD * H + H + (i64)H * TC + TC; }
static void tnet_init(TNet &q, int dev, int H, i64 rows, int steps, bool need_tmp) {
    q.H = H; q.P = tparams(H); q.rows = rows; q.cap = std::max<i64>(1, std::min(rows, CHUNK));
    CK(cudaSetDevice(dev)); q.st = S[dev];
    CK(cudaMalloc(&q.w, q.P * 4)); CK(cudaMalloc(&q.g, q.P * 4)); if (need_tmp) CK(cudaMalloc(&q.tmp, q.P * 4));
    CK(cudaMalloc(&q.T, (i64)TD * TC * 4)); CK(cudaMalloc(&q.X, q.cap * TD * 4)); CK(cudaMalloc(&q.Y, q.cap * TC * 4));
    CK(cudaMalloc(&q.O, q.cap * TC * 4)); CK(cudaMalloc(&q.Hh, q.cap * H * 4)); CK(cudaMalloc(&q.dH, q.cap * H * 4));
    CK(cudaMalloc(&q.ones, q.cap * 4)); CK(cudaMalloc(&q.lp, (i64)steps * LB * 8)); CK(cudaMemset(q.lp, 0, (i64)steps * LB * 8));
    std::vector<float> one(q.cap, 1.f); CK(cudaMemcpy(q.ones, one.data(), q.cap * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(q.w, 0, q.P * 4));           // biases start at 0; weights uniform with variance 1 / fan-in (same on every GPU)
    fill_uni<<<1024, 256, 0, q.st>>>(q.W1(), (i64)TD * H, 1, sqrtf(3.f / TD));
    fill_uni<<<1024, 256, 0, q.st>>>(q.W2(), (i64)H * TC, 2, sqrtf(3.f / H));
    fill_uni<<<64, 256, 0, q.st>>>(q.T, (i64)TD * TC, 3, sqrtf(3.f / TD));
    CK(cudaGetLastError());
    CB(cublasCreate(&q.cb)); CB(cublasSetStream(q.cb, q.st));
    CK(cudaDeviceSynchronize());               // also waits for the cudaMemcpy calls above (default stream, D-024)
}
// gradient of this GPU's rows of step s (global samples first .. first + rows - 1), summed and divided by BATCH, into q.g
static void tnet_grad(TNet &q, int s, i64 first) {
    const int H = q.H; float *g = q.g, *gW1 = g, *gb1 = g + (i64)TD * H, *gW2 = gb1 + H, *gb2 = gW2 + (i64)H * TC;
    if (q.rows == 0) { CK(cudaMemsetAsync(g, 0, q.P * 4, q.st)); return; }
    for (i64 row0 = 0; row0 < q.rows; row0 += q.cap) {
        int b = (int)std::min(q.cap, q.rows - row0);                                  // rows in this chunk
        float beta = row0 ? 1.f : 0.f;                                                  // later chunks add into the gradient
        make_x<<<1024, 256, 0, q.st>>>(q.X, b, first + row0);
        gemm_rm(q.cb, false, false, b, TC, TD, q.X, TD, q.T, TC, q.Y, TC, 0.f);        // teacher: Y = tanh(X T)
        tanh_k<<<256, 256, 0, q.st>>>(q.Y, (i64)b * TC);
        gemm_rm(q.cb, false, false, b, H, TD, q.X, TD, q.W1(), H, q.Hh, H, 0.f);      // Hh = relu(X W1 + b1)
        bias_relu<<<1024, 256, 0, q.st>>>(q.Hh, q.B1(), b, H);
        gemm_rm(q.cb, false, false, b, TC, H, q.Hh, H, q.W2(), TC, q.O, TC, 0.f);     // O = Hh W2 (+ b2 in loss_grad)
        loss_grad<<<LB, 256, 0, q.st>>>(q.O, q.Y, q.B2(), (i64)b * TC, 1.f / BATCH, q.lp + (i64)s * LB);
        gemm_rm(q.cb, true, false, H, TC, b, q.Hh, H, q.O, TC, gW2, TC, beta);          // dW2 = Hh^T dO
        const float one = 1.f;                                                          // db2 = column sums of dO
        CB(cublasSgemv(q.cb, CUBLAS_OP_N, TC, b, &one, q.O, TC, q.ones, 1, &beta, gb2, 1));
        gemm_rm(q.cb, false, true, b, H, TC, q.O, TC, q.W2(), TC, q.dH, H, 0.f);       // dH = dO W2^T, masked by relu
        relu_mask<<<1024, 256, 0, q.st>>>(q.dH, q.Hh, (i64)b * H);
        gemm_rm(q.cb, true, false, TD, H, b, q.X, TD, q.dH, H, gW1, H, beta);          // dW1 = X^T dH
        CB(cublasSgemv(q.cb, CUBLAS_OP_N, H, b, &one, q.dH, H, q.ones, 1, &beta, gb1, 1));   // db1 = column sums of dH
        CK(cudaGetLastError());
    }
}
// Ring all-reduce (sum) of n floats over the N machines: reduce-scatter then all-gather, 2(N-1) steps of n/N floats.
// In the reduce-scatter the received block is added in 1 MB pieces as they arrive.
static void ring_allreduce(float *buf, i64 n) {
    std::vector<i64> off(N + 1);
    for (int j = 0; j <= N; j++) off[j] = n * j / N;
    const i64 PIECE = 1 << 18; std::vector<float> piece(PIECE);
    for (int s = 0; s < N - 1; s++) {
        int send_blk = ((Rank - s) % N + N) % N, recv_blk = ((Rank - s - 1) % N + N) % N;
        std::thread sender([&] { sendall(sock_next, buf + off[send_blk], (off[send_blk + 1] - off[send_blk]) * 4); });
        for (i64 i = off[recv_blk]; i < off[recv_blk + 1]; i += PIECE) {
            i64 m = std::min(PIECE, off[recv_blk + 1] - i);
            recvall(sock_prev, piece.data(), m * 4);
            // one thread: 1 MB adds in ~0.1 ms, the network needs ~9 ms to deliver it;
            // OpenMP here made small all-reduces 2x slower (idle threads spin)
            float *dst = buf + i;
            for (i64 j = 0; j < m; j++) dst[j] += piece[j];
        }
        sender.join();
    }
    for (int s = 0; s < N - 1; s++) {         // machine r now holds the full sum of block r + 1
        int send_blk = ((Rank + 1 - s) % N + N) % N, recv_blk = ((Rank - s) % N + N) % N;
        std::thread sender([&] { sendall(sock_next, buf + off[send_blk], (off[send_blk + 1] - off[send_blk]) * 4); });
        recvall(sock_prev, buf + off[recv_blk], (off[recv_blk + 1] - off[recv_blk]) * 4);
        sender.join();
    }
}
static double tloss(TNet &q, int dev, int s) { // this GPU's loss sum of step s
    std::vector<double> h(LB);
    CK(cudaSetDevice(dev)); CK(cudaMemcpy(h.data(), q.lp + (i64)s * LB, LB * 8, cudaMemcpyDeviceToHost));
    double sum = 0;
    for (double v : h) sum += v;
    return sum;
}
// weighted checksum of this GPU's weights (optionally keeps a host copy of them)
static double wsum_of(TNet &q, int dev, std::vector<float> *keep = nullptr) {
    std::vector<float> h(q.P);
    CK(cudaSetDevice(dev)); CK(cudaMemcpy(h.data(), q.w, q.P * 4, cudaMemcpyDeviceToHost));
    double sum = 0;
    for (i64 i = 0; i < q.P; i++) sum += h[i] * (double)((i * 2654435761ll) % 1000 + 1);
    if (keep) keep->swap(h);
    return sum;
}
static void run_train(int H) {
    const int steps = ITERS + 1;               // step 0 is the warm-up (cuBLAS picks its kernels), not timed
    const float lr = 3.f / (H + TD);           // keeps plain SGD stable for every H (both layers' effect on the output ~ lr (H + D) / 6)
    std::vector<i64> cut = wsplit(BATCH);      // D-014: global batch split by --w
    double t_setup_start = now();
    std::vector<TNet> dv(GL);
    for (int k = 0; k < GL; k++) tnet_init(dv[k], k, H, cut[GLO + k + 1] - cut[GLO + k], steps, k == 0 && GL > 1);
    const i64 P = dv[0].P; float *hg = nullptr;   // hg: pinned host copy of the gradient for the network all-reduce
    if (N > 1) CK(cudaMallocHost(&hg, P * 4));
    gather_d({0.0});
    double setup = now() - t_setup_start, comp = 0, net = 0, loc = 0, t0 = 0;
    for (int s = 0; s < steps; s++) {
        if (s == 1) { comp = net = loc = 0; t0 = now(); }
        double t_a = now();
        for (int k = 0; k < GL; k++) { CK(cudaSetDevice(k)); tnet_grad(dv[k], s, (i64)s * BATCH + cut[GLO + k]); }
        sync_all();
        double t_b = now(); comp += t_b - t_a;
        CK(cudaSetDevice(0));
        for (int k = 1; k < GL; k++) {        // GPUs of this machine add into GPU0
            CK(cudaMemcpyPeerAsync(dv[0].tmp, 0, dv[k].g, k, P * 4, S[0]));
            add_k<<<1024, 256, 0, S[0]>>>(dv[0].g, dv[0].tmp, P); CK(cudaGetLastError());
        }
        if (N > 1) { CK(cudaMemcpyAsync(hg, dv[0].g, P * 4, cudaMemcpyDeviceToHost, S[0])); CK(cudaStreamSynchronize(S[0])); }
        double t_c = now(); loc += t_c - t_b;
        if (N > 1) ring_allreduce(hg, P);
        double t_d = now(); net += t_d - t_c;
        CK(cudaSetDevice(0));                 // the summed gradient back to GPU0, then to the other GPUs of this machine
        if (N > 1) CK(cudaMemcpyAsync(dv[0].g, hg, P * 4, cudaMemcpyHostToDevice, S[0]));
        for (int k = 1; k < GL; k++) CK(cudaMemcpyPeerAsync(dv[k].g, k, dv[0].g, 0, P * 4, S[0]));
        sync_all();
        double t_e = now(); loc += t_e - t_d;
        for (int k = 0; k < GL; k++) {
            CK(cudaSetDevice(k));
            sgd_k<<<1024, 256, 0, S[k]>>>(dv[k].w, dv[k].g, P, lr); CK(cudaGetLastError());
        }
        sync_all(); comp += now() - t_e;
    }
    double tot = now() - t0;
    // global loss of the first and last step, and a weighted checksum of every GPU's weights (must all be equal)
    double l0 = 0, l1 = 0;
    for (int k = 0; k < GL; k++) { l0 += tloss(dv[k], k, 0); l1 += tloss(dv[k], k, steps - 1); }
    std::vector<float> w0;                     // rank 0 keeps GPU0's weights for the reference check
    double ws = wsum_of(dv[0], 0, Rank == 0 ? &w0 : nullptr);
    bool same = true;
    for (int k = 1; k < GL; k++) same = same && wsum_of(dv[k], k) == ws;
    std::vector<double> all = gather_d({l0, l1, ws, same ? 1.0 : 0.0});
    l0 = l1 = 0;
    for (int j = 0; j < N; j++) {
        l0 += all[4 * j]; l1 += all[4 * j + 1];
        same = same && all[4 * j + 2] == ws && all[4 * j + 3] == 1.0;
    }
    l0 /= BATCH; l1 /= BATCH;
    char chk[200]; snprintf(chk, sizeof chk, "B=%lld;P=%lld;loss=%.6f->%.6f;wsum=%.8e;replicas=%s", BATCH, P, l0, l1, ws, same ? "equal" : "DIFFER");
    std::string check = chk;
    if (CHECK && Rank == 0) {                  // reference: the whole global batch on GPU0 alone, same seed and steps
        TNet r; tnet_init(r, 0, H, BATCH, steps, false);
        for (int s = 0; s < steps; s++) {
            tnet_grad(r, s, (i64)s * BATCH);
            sgd_k<<<1024, 256, 0, S[0]>>>(r.w, r.g, P, lr); CK(cudaGetLastError());
        }
        CK(cudaStreamSynchronize(S[0]));
        std::vector<float> wr; wsum_of(r, 0, &wr);
        double diff2 = 0, norm2 = 0;
        for (i64 i = 0; i < P; i++) { diff2 += (double)(w0[i] - wr[i]) * (w0[i] - wr[i]); norm2 += (double)wr[i] * wr[i]; }
        double rel = sqrt(diff2 / norm2), rl1 = tloss(r, 0, steps - 1) / BATCH;
        bool ok = rel < 1e-4 && same && l1 < l0 && fabs(rl1 - l1) <= 1e-4 * rl1;
        snprintf(chk, sizeof chk, ";ref_relL2=%.2e;ref_loss=%.6f(%s)", rel, rl1, ok ? "OK" : "BAD"); check += chk;
    }
    char sz[48]; snprintf(sz, sizeof sz, "%dx%lld", H, BATCH);   // hidden size x global batch
    report("train", sz, setup, tot, comp, net, loc, check);
}

// ============================================================ main
// "1,2.5,3" -> {1, 2.5, 3}
static std::vector<double> parse_list(const char *s) {
    std::vector<double> v; const char *p = s; char *end;
    while (*p) {
        v.push_back(strtod(p, &end));
        if (end == p) break;
        p = *end ? end + 1 : end;
    }
    return v;
}
int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: see top of mn.cu\n"); return 1; }
    std::string prog = argv[1]; const char *arg = argv[2]; int listen_port = 0, next_port = 0;
    for (int i = 3; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--rank") Rank = atoi(argv[++i]);
        else if (a == "--nodes") N = atoi(argv[++i]);
        else if (a == "--listen") listen_port = atoi(argv[++i]);
        else if (a == "--next") next_port = atoi(argv[++i]);
        else if (a == "--layout") { LAYOUT.clear(); for (double x : parse_list(argv[++i])) LAYOUT.push_back((int)x); }
        else if (a == "--w") W = parse_list(argv[++i]);
        else if (a == "--iters") ITERS = atoi(argv[++i]);
        else if (a == "--check") CHECK = true;
        else if (a == "--bw") BW_LIMIT = atof(argv[++i]) * 1e6 / 8;
        else if (a == "--batch") BATCH = atoll(argv[++i]);
        else if (a == "--chunk") CHUNK = atoll(argv[++i]);
    }
    if ((int)LAYOUT.size() != N) { fprintf(stderr, "--layout needs %d entries\n", N); return 1; }
    G = 0;
    for (int j = 0; j < N; j++) { if (j == Rank) GLO = G; G += LAYOUT[j]; }
    GL = LAYOUT[Rank];
    if (ITERS < 1) { fprintf(stderr, "--iters must be at least 1\n"); return 1; }   // per-step times divide by ITERS
    if (W.empty()) W.assign(G, 1.0);
    if ((int)W.size() != G) { fprintf(stderr, "--w needs %d entries\n", G); return 1; }
    int have = 0; CK(cudaGetDeviceCount(&have));
    if (have < GL) { fprintf(stderr, "rank %d: needs %d GPUs, sees %d\n", Rank, GL, have); return 1; }
    double t_start = now();
    S.resize(GL);
    for (int k = 0; k < GL; k++) {
        CK(cudaSetDevice(k)); CK(cudaFree(0));
        CK(cudaStreamCreateWithFlags(&S[k], cudaStreamNonBlocking));
    }
    double t_ctx = now() - t_start;
    net_init(listen_port, next_port);
    char host[64]; gethostname(host, sizeof host);
    fprintf(stderr, "rank %d (%s): %d GPU(s), global GPUs %d..%d of %d, contexts %.3f s, ring up %.3f s\n", Rank, host, GL, GLO,
            GLO + GL - 1, G, t_ctx, now() - t_start);
    if (prog == "pr") run_pr(arg);
    else if (prog == "heat") run_heat(atoi(arg));
    else if (prog == "mc") run_mc(atof(arg));
    else if (prog == "net") run_net(atof(arg));
    else if (prog == "train") run_train(atoi(arg));
    else if (prog == "nbody") run_nbody(atoll(arg));
    else { fprintf(stderr, "unknown program\n"); return 1; }
    if (N > 1) { close(sock_next); close(sock_prev); }
    return CHECK_FAILED ? 4 : 0;
}
