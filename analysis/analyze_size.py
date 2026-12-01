"""Summarize a PageRank size sweep (results/<host>/size.txt).

CSV columns written by pagerank.cu:
  CSV,path,n,m,ngpu,method,chunk,split,t_setup,t_iters,per_iter,comp,exch,red,t_cpu
Prints the median per (graph, ngpu, method), in ms per iteration.
Usage: python3 analyze_size.py results/cuda4/size.txt
"""
import sys, statistics, collections, os, re


def load(path):
    rows = []
    for line in open(path):
        if not line.startswith("CSV,"):
            continue
        f = line.strip().split(",")
        # straggler files carry a label (noise0, noise1, noise2: number of noise jobs) before the graph path,
        # which may be relative (g22.bin) or absolute
        if re.fullmatch(r"noise\d+", f[1]):
            label, f = f[1], [f[0]] + f[2:]
        else:
            label = ""
        rows.append(dict(label=label, graph=os.path.basename(f[1]).replace(".bin", ""), n=int(f[2]), m=int(f[3]),
                         ngpu=int(f[4]), method=f[5], chunk=int(f[6]), split=float(f[7]), setup=float(f[8]),
                         iters_s=float(f[9]), it=float(f[10]) * 1e3, comp=float(f[11]) * 1e3,
                         exch=float(f[12]) * 1e3, red=float(f[13]) * 1e3, cpu=float(f[14])))
    return rows


def med(xs):
    return statistics.median(xs) if xs else float("nan")


if __name__ == "__main__":
    rows = load(sys.argv[1])
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["graph"], r["ngpu"], r["method"])].append(r)
    graphs = sorted({(r["m"], r["graph"], r["n"]) for r in rows})
    methods = ["plain", "chunk", "peer", "p2p"]
    print(f"{'graph':10} {'edges':>13} {'CPU48':>8} {'1 GPU':>8} " + " ".join(f"{'2G-'+m:>9}" for m in methods)
          + f" {'best x':>7} {'exch% (plain/best)':>19} {'setup1':>7} {'setup2':>7}")
    for m, graph, n in graphs:
        one = groups[(graph, 1, "-")]
        t1 = med([r["it"] for r in one])
        cpu = [r["cpu"] for r in one if r["cpu"] > 0]
        cpu_ms = cpu[0] / 30 * 1e3 if cpu else float("nan")     # the sweeps run 30 iterations
        t2 = {mm: med([r["it"] for r in groups[(graph, 2, mm)]]) for mm in methods}
        best = min(t2, key=lambda k: t2[k])
        ex_plain = med([r["exch"] / r["it"] for r in groups[(graph, 2, "plain")]]) * 100
        ex_best = med([r["exch"] / r["it"] for r in groups[(graph, 2, best)]]) * 100
        s1 = med([r["setup"] for r in one])
        s2 = med([r["setup"] for r in groups[(graph, 2, best)]])
        print(f"{graph:10} {m:13,d} {cpu_ms:8.2f} {t1:8.3f} " + " ".join(f"{t2[mm]:9.3f}" for mm in methods)
              + f" {t1 / t2[best]:6.2f}x {ex_plain:8.0f}% / {ex_best:3.0f}% ({best}) {s1:6.2f}s {s2:6.2f}s")
