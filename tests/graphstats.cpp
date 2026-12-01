// graphstats.cpp: program traits of a graph file for the model (reads only the CSR row pointers).
// For each split fraction F (share of edges on GPU0) prints the vertices, edges and maximum in-degree
// of both parts. The maximum in-degree matters because one warp walks a hub vertex alone (tail).
// Build: g++ -O2 -std=c++17 -o graphstats graphstats.cpp     Run: ./graphstats g1.bin g2.bin ...
// Output: GSPLIT,file,n,m,F,n0,m0,maxdeg0,n1,m1,maxdeg1
//         GWARP,file,F,warps,steps0,steps1   (busiest warp's dependent steps on each GPU, see below)
#include <cstdio>
#include <vector>
#include <algorithm>
typedef long long i64;
int main(int argc, char **argv) {
    const double Fs[] = {1.0, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9};
    for (int arg = 1; arg < argc; arg++) {
        const char *path = argv[arg];
        FILE *f = fopen(path, "rb");
        if (!f) { perror(path); continue; }
        i64 n, m;
        if (fread(&n, 8, 1, f) != 1 || fread(&m, 8, 1, f) != 1) return 1;
        std::vector<i64> rp(n + 1);
        if (fread(rp.data(), 8, n + 1, f) != (size_t)n + 1) return 1;
        fclose(f);
        // prefix maximum and suffix maximum of the degree, so any cut is O(1)
        std::vector<i64> max_deg_before(n + 1, 0), max_deg_from(n + 1, 0);
        for (i64 v = 0; v < n; v++) max_deg_before[v + 1] = std::max(max_deg_before[v], rp[v + 1] - rp[v]);
        for (i64 v = n - 1; v >= 0; v--) max_deg_from[v] = std::max(max_deg_from[v + 1], rp[v + 1] - rp[v]);
        for (double F : Fs) {
            // same cut as pagerank.cu: first vertex whose row starts at or after F*m (F = 1: everything on GPU0)
            i64 cut = F >= 1.0 ? n : std::lower_bound(rp.begin(), rp.end(), (i64)(F * m)) - rp.begin();
            printf("GSPLIT,%s,%lld,%lld,%.2f,%lld,%lld,%lld,%lld,%lld,%lld\n", path, n, m, F, cut, rp[cut],
                   max_deg_before[cut], n - cut, m - rp[cut], max_deg_from[cut]);
            // critical path of the pull kernel: warp w handles local vertices w, w+W, w+2W, ... (grid-stride),
            // each costing max(1, ceil(deg/32)) dependent steps. Busiest warp for the grids of our 3 GPUs.
            for (i64 W : {1536ll, 4352ll, 5120ll}) {          // 24, 68, 80 SMs x 8 blocks x 8 warps
                i64 crit[2] = {0, 0};
                for (int part = 0; part < 2; part++) {
                    i64 lo = part ? cut : 0, hi = part ? n : cut;
                    if (hi <= lo) continue;
                    std::vector<i64> warp_steps(W, 0);
                    for (i64 v = lo; v < hi; v++) {
                        i64 deg = rp[v + 1] - rp[v];
                        warp_steps[(v - lo) % W] += deg > 32 ? (deg + 31) / 32 : 1;
                    }
                    crit[part] = *std::max_element(warp_steps.begin(), warp_steps.end());
                }
                printf("GWARP,%s,%.2f,%lld,%lld,%lld\n", path, F, W, crit[0], crit[1]);
            }
        }
    }
    return 0;
}
