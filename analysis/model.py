"""Analytical model: should a step-based GPU program use 1 GPU or 2, and how should the GPUs talk?

Per-step time on N GPUs (work split so every GPU gets an equal share, or a given share):
    T_N = c0 + max_k W_k / R_k  +  X_method(bytes swapped per GPU)  (+ host traffic for streaming)
Whole run of K steps:
    Total_N = S_1 + (N-1) * ctx + K * T_N
    -> 2 GPUs pay off when  K * (T_1 - T_2) > ctx, i.e. K > K* = ctx / (T_1 - T_2)

Inputs
  Task (kernel characteristics, counted from the code and the input):
    W  = work per step: for PageRank, edges m (each = 1 coalesced 4 B index read + 1 random 4 B
         gather from a table of n*4 bytes) and vertices n (about 28 coalesced bytes each)
    X  = bytes each GPU must send to the other per step (PageRank: its slice of x = 4 * n_k)
    c0 = fixed cost per step (kernel launches + one small result copy + sync)
    K  = number of steps
  Machine (measured ONCE per machine by tests/devprobe.cu and tests/swapprobe.cu, no application data):
    R  = streaming bandwidth, random-gather cost as a function of table size (L2 vs DRAM),
         launch+sync latency
    X_method(b) = measured two-way swap time for b bytes, per copy method
    ctx = cost of starting one more GPU (tests/commtest.cu setup)

Two variants are evaluated:
  "spec"  : compute time from the probes only (no run of the program at all)
  "calib" : compute time from ONE 1-GPU run of the same program (the "known on 1 GPU, predict 2" case)
"""
import sys, os, math, statistics, collections
sys.path.insert(0, os.path.dirname(__file__))
from analyze_size import load as load_runs


# ----------------------------------------------------------------------------- probes
def load_probe(path):
    """devprobe output -> dict(stream_GBs, gather=[(table_bytes, ns_per_elem)], launch_us, spec)"""
    p = dict(gather=[])
    for line in open(path):
        if not line.startswith("PROBE"):
            continue
        f = line.strip().split(",")
        if f[1] == "spec":
            p["spec"] = {k: v for k, v in (x.split("=") for x in f[4:])}
            p["name"] = f[2]
        elif f[1] == "stream_bw_GBs" and "stream_GBs" not in p:   # first GPU only
            p["stream_GBs"] = float(f[2])
        elif f[1] == "gather" and len(p["gather"]) < 7:
            tb = float(f[2].split("=")[1]) * 1048576
            p["gather"].append((tb, float(f[4].split("=")[1])))
        elif f[1] == "warprows" and len(p.setdefault("warprows", [])) < 16:
            kv = {k: float(v) for k, v in (x.split("=") for x in f[2:])}
            p["warprows"].append((kv["table_MB"] * 1048576, int(kv["deg"]), kv["ns_per_row"]))
        elif f[1] == "tail" and len(p.setdefault("tail", [])) < 4:
            kv = {k: float(v) for k, v in (x.split("=") for x in f[2:])}
            p["tail"].append((kv["table_MB"] * 1048576, int(kv["deg"]), kv["ns_per_step"]))
        elif f[1] == "launch_sync_us" and "launch_us" not in p:
            p["launch_us"] = float(f[2])
    return p


def gather_ns(p, table_bytes):
    """random-gather cost per element (ns) for a table of this size, log-interpolated"""
    g = p["gather"]
    if table_bytes <= g[0][0]:
        return g[0][1]
    if table_bytes >= g[-1][0]:
        return g[-1][1]
    for (b0, t0), (b1, t1) in zip(g, g[1:]):
        if b0 <= table_bytes <= b1:
            w = (math.log(table_bytes) - math.log(b0)) / (math.log(b1) - math.log(b0))
            return t0 + w * (t1 - t0)


def load_swap(path):
    """swapprobe output -> {method: [(bytes, seconds)]}"""
    s = collections.defaultdict(list)
    for line in open(path):
        if line.startswith("SWAP,"):
            _, m, b, us = line.strip().split(",")
            s[m].append((int(b), float(us) * 1e-6))
    return s


def swap_time(sw, method, b):
    """two-way swap time for b bytes per direction (piecewise-linear in bytes between probe points)"""
    pts = sw[method]
    if b <= pts[0][0]:
        return pts[0][1]
    for (b0, t0), (b1, t1) in zip(pts, pts[1:]):
        if b0 <= b <= b1:
            return t0 + (b - b0) / (b1 - b0) * (t1 - t0)
    (b0, t0), (b1, t1) = pts[-2], pts[-1]                      # extrapolate with the last slope
    return t1 + (b - b1) * (t1 - t0) / (b1 - b0)


def fit_alpha_beta(pts):
    """least-squares t = alpha + b / beta over the probe points (for reporting)"""
    xs = [b for b, _ in pts]
    ys = [t for _, t in pts]
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sl = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    return my - sl * mx, 1 / sl                                 # alpha [s], beta [B/s]


# ----------------------------------------------------------------------------- PageRank model
def warp_row_fit(p, table_bytes):
    """per-row overhead r0 [s] and per-entry cost e [s] of the warp-per-row gather, for a gathered table of
    this size. Fitted (least squares, t_row = r0 + deg*e) on the 16 MB-table probe rows, then the per-entry
    cost is scaled with the random-gather curve so that tables that fit in L2 become cheaper."""
    rows = [(d, t) for b, d, t in p["warprows"] if abs(b - 16 * 1048576) < 1]
    n = len(rows)
    mx, my = sum(d for d, _ in rows) / n, sum(t for _, t in rows) / n
    e16 = sum((d - mx) * (t - my) for d, t in rows) / sum((d - mx) ** 2 for d, _ in rows)
    r0 = my - e16 * mx
    e = e16 * gather_ns(p, table_bytes) / gather_ns(p, 16 * 1048576)
    return r0 * 1e-9, e * 1e-9


def tail_step(p, table_bytes):
    """seconds per 32-entry step when ONE warp walks a long row alone (hub vertex), for this table size
    (interpolated between the probe's L2-resident and DRAM-resident tables on a log scale)"""
    t = {b: ns for b, d, ns in p.get("tail", []) if d == 32768}
    if not t:
        return None
    (b0, t0), (b1, t1) = sorted(t.items())
    if table_bytes <= b0:
        return t0 * 1e-9
    if table_bytes >= b1:
        return t1 * 1e-9
    w = (math.log(table_bytes) - math.log(b0)) / (math.log(b1) - math.log(b0))
    return (t0 + w * (t1 - t0)) * 1e-9


def pr_step_spec(p, n, m, n_k, m_k, crit_k=None):
    """predicted compute seconds per step for one GPU holding n_k vertices / m_k edges (spec variant):
    throughput part = one warp task per vertex + one gathered entry per edge + ~28 streamed bytes/vertex;
    critical path = the busiest warp: crit_k dependent steps (sum over its vertices of max(1, ceil(deg/32)),
    computed from the graph for this GPU's grid by tests/graphstats.cpp), each costing one probed warp step.
    The kernel cannot finish before its critical path, so the compute time is the larger of the two."""
    r0, e = warp_row_fit(p, n * 4)
    bw = p["stream_GBs"] * 1e9
    thr = n_k * r0 + m_k * e + n_k * 28 / bw
    ts = tail_step(p, n * 4)
    if crit_k and ts:
        return max(thr, crit_k * ts)
    return thr


def pr_c0(p, ngpu):
    """fixed per-step cost: 2 launches + 1 small copy + sync per GPU, issued from one host thread"""
    return ngpu * 3 * p["launch_us"] * 1e-6


def predict_pr(p, sw, ctx, n, m, ngpu, method, K, calib_comp1=None, parts=None, slow=None, maxdeg1=None):
    """Predicted (per_step_s, total_s beyond the common setup).
    parts: [(n_k, m_k), ...] vertices/edges per GPU (default: an equal split of both).
    slow : per-GPU slowdown factors (>= 1) for GPUs shared with other work (default: none)."""
    if ngpu == 1:
        comp = calib_comp1 if calib_comp1 is not None else pr_c0(p, 1) + pr_step_spec(p, n, m, n, m, maxdeg1)
        return comp, K * comp
    parts = parts or [(n / 2, m / 2), (n / 2, m / 2)]
    parts = [tuple(x) + (None,) * (3 - len(x)) for x in parts]    # (n_k, m_k, critical steps or None)
    slow = slow or [1.0] * len(parts)
    if calib_comp1 is not None:                                # scale the measured 1-GPU work by the spec shares
        full = pr_step_spec(p, n, m, n, m, maxdeg1)
        work1 = calib_comp1 - pr_c0(p, 1)
        comp = pr_c0(p, 2) + max(sl * work1 * pr_step_spec(p, n, m, nk, mk, dk) / full for (nk, mk, dk), sl in zip(parts, slow))
    else:
        comp = pr_c0(p, 2) + max(sl * pr_step_spec(p, n, m, nk, mk, dk) for (nk, mk, dk), sl in zip(parts, slow))
    xbytes = max(x[0] for x in parts) * 4
    t = comp + swap_time(sw, method, xbytes)
    return t, ctx + K * t


def mape(pairs):
    return 100 * statistics.mean(abs(p - a) / a for p, a in pairs)


def evaluate_pagerank(runs, p, sw, ctx, K=30):
    groups = collections.defaultdict(list)
    for r in runs:
        groups[(r["graph"], r["n"], r["m"], r["ngpu"], r["method"])].append(r)
    graphs = sorted({(k[2], k[0], k[1]) for k in groups})
    out = dict(spec=[], calib=[], dec_spec=[], dec_calib=[], rows=[])
    methods = [mm for mm in ["plain", "chunk", "peer", "p2p"] if mm in sw]
    for m, g, n in graphs:
        meas = {}
        one = groups.get((g, n, m, 1, "-"))
        if not one:
            continue
        meas[("1", "-")] = statistics.median(r["it"] for r in one) / 1e3
        comp1 = statistics.median(r["comp"] for r in one) / 1e3
        for mm in methods:
            rr = groups.get((g, n, m, 2, mm))
            if rr:
                meas[("2", mm)] = statistics.median(r["it"] for r in rr) / 1e3
        pred_s, pred_c = {}, {}
        for key in meas:
            N = int(key[0])
            pred_s[key] = predict_pr(p, sw, ctx, n, m, N, key[1], K)[0]
            pred_c[key] = predict_pr(p, sw, ctx, n, m, N, key[1], K, calib_comp1=comp1)[0]
            out["spec"].append((pred_s[key], meas[key]))
            if N == 2:                                         # the 1-GPU point is the calibration itself
                out["calib"].append((pred_c[key], meas[key]))
        # decision over whole runs of K steps: total = K*T (+ ctx for 2 GPUs)
        tot = lambda d, k: K * d[k] + (ctx if k[0] == "2" else 0)
        best_meas = min(meas, key=lambda k: tot(meas, k))
        best_spec = min(meas, key=lambda k: tot(pred_s, k))
        best_cal = min(meas, key=lambda k: tot(pred_c, k))
        regret = lambda k: (tot(meas, k) - tot(meas, best_meas)) / tot(meas, best_meas) * 100
        out["dec_spec"].append((best_spec == best_meas, regret(best_spec), best_spec[0] == best_meas[0]))
        out["dec_calib"].append((best_cal == best_meas, regret(best_cal), best_cal[0] == best_meas[0]))
        out["rows"].append((g, m, meas, pred_s, pred_c, best_meas, best_spec, best_cal))
    return out


def print_eval(out, title):
    print(f"\n=== {title} ===")
    print(f"{'graph':18} {'edges':>13}  {'meas 1G':>8} {'spec 1G':>8} | {'meas 2G-best':>14} {'spec':>8} {'calib':>8} | best(meas) / spec / calib")
    for g, m, meas, ps, pc, bm, bs, bc in out["rows"]:
        k2 = min((k for k in meas if k[0] == "2"), key=lambda k: meas[k], default=None)
        if k2 is None:
            continue
        print(f"{g:18} {m:13,d}  {meas[('1','-')]*1e3:8.2f} {ps[('1','-')]*1e3:8.2f} | "
              f"{meas[k2]*1e3:8.2f} ({k2[1]:5}) {ps[k2]*1e3:8.2f} {pc[k2]*1e3:8.2f} | "
              f"{'/'.join(bm)} {'/'.join(bs)} {'/'.join(bc)}")
    for name in ["spec", "calib"]:
        if out[name]:
            d = out["dec_" + name]
            print(f"{name:6}: per-step MAPE {mape(out[name]):5.1f}%  | exact best setup {100*sum(x[0] for x in d)/len(d):5.1f}%"
                  f"  | right 1-vs-2 {100*sum(x[2] for x in d)/len(d):5.1f}%  | mean regret {statistics.mean(x[1] for x in d):4.1f}%")


if __name__ == "__main__":
    # usage: python3 model.py <probe.txt> <swap.txt> <ctx_seconds> <runs.txt> [more runs ...]
    p, sw, ctx = load_probe(sys.argv[1]), load_swap(sys.argv[2]), float(sys.argv[3])
    print(p.get("name"), "stream", p["stream_GBs"], "GB/s, launch", p["launch_us"], "us")
    print("gather ns/elem by table size:", [(round(b / 1048576, 2), t) for b, t in p["gather"]])
    for mm, pts in sw.items():
        a, b = fit_alpha_beta(pts)
        print(f"swap {mm:6}: alpha {a*1e6:7.1f} us, beta {b/1e9:5.2f} GB/s per direction")
    runs = []
    for f in sys.argv[4:]:
        runs += [r for r in load_runs(f) if r["label"] == "" and r["split"] < 0]
    print_eval(evaluate_pagerank(runs, p, sw, ctx), "PageRank, K=30 steps")
