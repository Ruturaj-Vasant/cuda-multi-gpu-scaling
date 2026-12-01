"""Summarize benchmark-suite runs (SUITE lines from suite.cu).
SUITE,prog,size,ngpu,method,setup_s,iters,per_iter_ms,comp_ms,comm_ms,mem_B,flops,xchg_B,host_B,check
Usage: python3 analyze_suite.py <suite.txt> [...]
"""
import sys, statistics, collections


def load(path):
    rows = []
    for line in open(path):
        if not line.startswith("SUITE,"):
            continue
        f = line.strip().split(",")
        rows.append(dict(prog=f[1], size=float(f[2]), ngpu=int(f[3]), method=f[4], setup=float(f[5]),
                         iters=int(f[6]), it=float(f[7]), comp=float(f[8]), comm=float(f[9]), mem=float(f[10]),
                         flops=float(f[11]), xb=float(f[12]), hb=float(f[13]), check=f[14]))
    return rows


def summarize(rows):
    groups = collections.defaultdict(list)          # (prog, size, ngpu, method) -> runs
    for r in rows:
        groups[(r["prog"], r["size"], r["ngpu"], r["method"])].append(r)
    out = []
    for prog in ["mc", "sieve", "heat", "stream"]:
        for size in sorted({k[1] for k in groups if k[0] == prog}):
            one = {k[3]: statistics.median(r["it"] for r in v) for k, v in groups.items() if k[:3] == (prog, size, 1)}
            two = {k[3]: statistics.median(r["it"] for r in v) for k, v in groups.items() if k[:3] == (prog, size, 2)}
            bad = [r["check"] for k, v in groups.items() if k[:2] == (prog, size) for r in v
                   if r["check"].startswith("BAD")]
            # heat: 1- and 2-GPU checksums must agree
            if prog == "heat":
                sums = {round(float(r["check"].split("=")[1]), 1) for k, v in groups.items() if k[:2] == (prog, size) for r in v}
                if len(sums) > 1:
                    bad.append(f"checksums differ {sorted(sums)}")
            if not one or not two:
                continue
            best1, best2 = min(one, key=one.get), min(two, key=two.get)
            out.append((prog, size, one, two, one[best1] / two[best2], best2, bad))
    return out


if __name__ == "__main__":
    rows = []
    for f in sys.argv[1:]:
        rows += load(f)
    for prog, size, one, two, speedup, best2, bad in summarize(rows):
        t1 = " ".join(f"{m}={v:.3f}" for m, v in sorted(one.items()))
        t2 = " ".join(f"{m}={v:.3f}" for m, v in sorted(two.items()))
        print(f"{prog:6} {size:>8g} | 1 GPU: {t1:28} | 2 GPUs: {t2:58} | speedup {speedup:5.2f}x ({best2}) "
              f"{'CHECK FAILED ' + str(bad) if bad else ''}")
