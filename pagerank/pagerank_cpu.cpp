// pagerank_cpu.cpp: CPU-only PageRank for machines without CUDA (e.g. a Mac).
// Same graph file, same math and same iteration count as pagerank.cu; uses std::thread.
// Build: clang++ -O3 -std=c++17 -o pagerank_cpu pagerank_cpu.cpp
// Run:   ./pagerank_cpu <graph.bin> <iters> <threads>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <thread>
#include <chrono>
#include <algorithm>
typedef long long i64;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s graph.bin iters threads\n", argv[0]); return 1; }
    int iters = atoi(argv[2]), nthreads = atoi(argv[3]);

    // graph file (written by pagerank.cu): n, m, row pointers rp[n+1], in-neighbours col[m], out-degrees od[n]
    FILE *f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 1; }
    i64 n, m;
    if (fread(&n, 8, 1, f) != 1 || fread(&m, 8, 1, f) != 1) return 1;
    std::vector<i64> rp(n + 1);
    std::vector<unsigned> col(m), od(n);
    if (fread(rp.data(), 8, n + 1, f) != (size_t)n + 1 || fread(col.data(), 4, m, f) != (size_t)m ||
        fread(od.data(), 4, n, f) != (size_t)n) { fprintf(stderr, "short read\n"); return 1; }
    fclose(f);

    const double d = 0.85;
    std::vector<double> r(n, 1.0 / n), x(n), r_new(n), dangling_part(nthreads);
    // Give each thread a contiguous vertex range with about the same number of in-edges.
    std::vector<i64> cut(nthreads + 1);
    cut[nthreads] = n;
    for (int t = 1; t < nthreads; t++)
        cut[t] = std::lower_bound(rp.begin(), rp.end(), (i64)((double)t / nthreads * m)) - rp.begin();
    // Run fn(thread, first vertex, end vertex) on every thread and wait for all of them.
    auto run_threads = [&](auto fn) {
        std::vector<std::thread> threads;
        for (int t = 0; t < nthreads; t++) threads.emplace_back(fn, t, cut[t], cut[t + 1]);
        for (auto &th : threads) th.join();
    };

    double t0 = now();
    for (int it = 0; it < iters; it++) {
        // x = r / outdeg, and each thread's share of the dangling mass (summed in thread order below)
        run_threads([&](int t, i64 v_begin, i64 v_end) {
            double D = 0;
            for (i64 v = v_begin; v < v_end; v++) {
                x[v] = od[v] ? r[v] / od[v] : 0.0;
                if (!od[v]) D += r[v];
            }
            dangling_part[t] = D;
        });
        double D = 0;
        for (double part : dangling_part) D += part;
        double base = (1 - d) / n + d * D / n;
        run_threads([&](int, i64 v_begin, i64 v_end) {
            for (i64 v = v_begin; v < v_end; v++) {
                double s = 0;
                for (i64 k = rp[v]; k < rp[v + 1]; k++) s += x[col[k]];
                r_new[v] = base + d * s;
            }
        });
        r.swap(r_new);
    }
    double secs = now() - t0, sum = 0;
    for (double v : r) sum += v;
    printf("CPU %d threads: n=%lld m=%lld, %d iters in %.3f s = %.2f ms/iter, sum %.6f, r[0..2] = %.6e %.6e %.6e\n",
           nthreads, n, m, iters, secs, secs / iters * 1e3, sum, r[0], r[1], r[2]);
    return 0;
}
