"""Builds every number and figure of the report from results/<host>/*.

    python3 analysis/build_all.py          -> report/data.json and report/fig/*.png

Per machine it uses: probe.txt + swap.txt (one-time hardware probes, the model's machine inputs),
size.txt + ef.txt (PageRank runs), strag.txt (split / straggler runs), suite.txt, cpu runs.
"""
import os, sys, json, math, statistics, collections
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import model as M
from analyze_size import load as load_runs
from analyze_suite import load as load_suite
import vizstyle as V
import matplotlib.pyplot as plt

RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "report", "fig")
os.makedirs(FIG, exist_ok=True)
HOSTS = ["cuda2", "cuda3", "cuda4"]
# cost of starting the second GPU context (median of 3 fresh processes, tests/commtest.cu "setup")
CTX = {"cuda2": 0.235, "cuda3": 0.1065, "cuda4": 0.048}
K = 30                                                     # steps per PageRank run in all sweeps

# Runs disturbed by another user's GPU jobs (cuda2, from about 16:35): only their clean re-runs are used.
DISTURBED = {("cuda2", "ef.txt"), ("cuda2", "strag.txt"), ("cuda2", "suite.txt")}


def path(h, f):
    """result file; a *_clean.txt re-run (no other users on the GPUs, scripts/clean_rerun.sh) replaces the original"""
    names = ([f.replace(".txt", "_clean.txt")] if f.endswith(".txt") else []) + ([] if (h, f) in DISTURBED else [f])
    for name in names:
        p = os.path.join(RES, h, name)
        if os.path.exists(p) and os.path.getsize(p) > 0:
            return p
    return None


def med(xs):
    xs = list(xs)
    return statistics.median(xs) if xs else float("nan")


# --------------------------------------------------------------------------------------- graph splits
WARPS = {"cuda2": 4352, "cuda3": 5120, "cuda4": 1536}      # SMs x 8 blocks x 8 warps (pagerank.cu grid)


def load_gstats():
    """graph traits from tests/graphstats.cpp:
    split F -> [(n0, m0), (n1, m1)];  (F, warps) -> (critical steps on GPU0, on GPU1)"""
    out, crit = collections.defaultdict(dict), collections.defaultdict(dict)
    f = os.path.join(RES, "gstats.txt")
    if os.path.exists(f):
        for line in open(f):
            x = line.strip().split(",")
            g = os.path.basename(x[1]).replace(".bin", "") if len(x) > 1 else ""
            if line.startswith("GSPLIT,"):
                out[g][round(float(x[4]), 2)] = [(int(x[5]), int(x[6])), (int(x[8]), int(x[9]))]
            elif line.startswith("GWARP,"):
                crit[g][(round(float(x[2]), 2), int(x[3]))] = (int(x[4]), int(x[5]))
    return out, crit


GS, GCRIT = load_gstats()
HOST = None   # set while evaluating one machine (selects its warp count)


def gname(g):
    return {"soc-LiveJournal1": "lj"}.get(g, g)


def parts_for(graph, n, m, F=0.5):
    """[(vertices, edges, critical steps)] of both GPUs when GPU0 gets the share F of the edges: the exact
    counts from graphstats when it has this graph, otherwise a proportional estimate (no critical path)"""
    splits = GS.get(gname(graph))
    crit = GCRIT.get(gname(graph), {}).get((round(F, 2), WARPS.get(HOST, 0)))
    if splits and round(F, 2) in splits:
        (n0, m0), (n1, m1) = splits[round(F, 2)]
        return [(n0, m0, crit[0] if crit else None), (n1, m1, crit[1] if crit else None)]
    return [(n * F, m * F), (n * (1 - F), m * (1 - F))]


def maxdeg1(graph):
    """critical warp steps of the whole graph on one GPU of this machine"""
    crit = GCRIT.get(gname(graph), {}).get((1.0, WARPS.get(HOST, 0)))
    return crit[0] if crit else None


# --------------------------------------------------------------------------------------- PageRank eval
def pr_eval(h, p, sw):
    """measured and predicted (spec and calibrated) time per step of every graph, 1 GPU and 2 GPUs per method"""
    runs = []
    for f in ["size.txt", "ef.txt"]:
        if path(h, f):
            runs += [r for r in load_runs(path(h, f)) if r["label"] == "" and r["split"] < 0]
    if path(h, "size_rerun.txt"):          # disturbed runs were repeated with a no-other-process check
        rerun = [r for r in load_runs(path(h, "size_rerun.txt")) if r["split"] < 0]
        redone = {(r["graph"], r["ngpu"]) for r in rerun}
        runs = [r for r in runs if (r["graph"], r["ngpu"]) not in redone] + rerun
    groups = collections.defaultdict(list)
    for r in runs:
        groups[(r["graph"].replace("soc-LiveJournal1", "lj"), r["n"], r["m"], r["ngpu"], r["method"])].append(r)
    methods = [mm for mm in ["plain", "chunk", "peer", "p2p"] if mm in sw]
    rows = []
    for (graph, n, m) in sorted({k[:3] for k in groups}, key=lambda k: (k[2], k[0])):
        one = groups.get((graph, n, m, 1, "-"))
        if not one:
            continue
        meas = {"1": med(r["it"] for r in one) / 1e3}
        comp1 = med(r["comp"] for r in one) / 1e3
        setup1 = med(r["setup"] for r in one)
        brk = {}                                             # method -> (compute, exchange) per step
        for mm in methods:
            two = groups.get((graph, n, m, 2, mm))
            if two:
                meas[mm] = med(r["it"] for r in two) / 1e3
                brk[mm] = (med(r["comp"] for r in two) / 1e3, med(r["exch"] for r in two) / 1e3)
        if len(meas) < 2:
            continue
        parts = parts_for(graph, n, m)
        md = maxdeg1(graph)
        spec = {k: M.predict_pr(p, sw, CTX[h], n, m, 1 if k == "1" else 2, k, K, parts=parts, maxdeg1=md)[0] for k in meas}
        cal = {k: M.predict_pr(p, sw, CTX[h], n, m, 1 if k == "1" else 2, k, K, calib_comp1=comp1, parts=parts, maxdeg1=md)[0]
               for k in meas}
        rows.append(dict(graph=graph, n=n, m=m, meas=meas, spec=spec, calib=cal, comp1=comp1, setup1=setup1, brk=brk))
    return rows


def decisions(rows, h, which, K_steps=K):
    """pick the configuration with the lowest predicted whole-run time; compare with the measured best"""
    out = []
    for r in rows:
        tot = lambda d, k: K_steps * d[k] + (CTX[h] if k != "1" else 0)
        keys = list(r["meas"])
        bm = min(keys, key=lambda k: tot(r["meas"], k))
        bp = min(keys, key=lambda k: tot(r[which], k))
        regret = (tot(r["meas"], bp) - tot(r["meas"], bm)) / tot(r["meas"], bm) * 100
        out.append(dict(graph=r["graph"], best=bm, pick=bp, exact=bm == bp, n_ok=(bm == "1") == (bp == "1"), regret=regret))
    return out


def mape(pairs):
    pairs = [(p, a) for p, a in pairs if a > 0 and not math.isnan(p)]
    return 100 * statistics.mean(abs(p - a) / a for p, a in pairs) if pairs else float("nan")


# --------------------------------------------------------------------------------------- straggler eval
def load_sigma(h):
    """slowdown of GPU1 under 0, 1 and 2 noise jobs (triad time over the time alone), or None"""
    f = path(h, "sigma.txt")
    if not f:
        return None
    vals, lab = {}, None
    for line in open(f):
        if line.strip() in ("alone", "noise1", "noise2"):
            lab = line.strip()
        elif "triad on GPU" in line and lab:
            vals[lab] = float(line.split("median")[1].split("ms")[0])
    if "alone" in vals:
        return {"noise0": 1.0, "noise1": vals.get("noise1", float("nan")) / vals["alone"],
                "noise2": vals.get("noise2", float("nan")) / vals["alone"]}


def strag_eval(h, p, sw):
    """per graph and noise level: measured and predicted time per step for every split F of the edges"""
    f = path(h, "strag.txt")
    sig = load_sigma(h)
    if not f or not sig:
        return None
    rows = load_runs(f)
    out = {}
    for graph in sorted({r["graph"] for r in rows}):
        gn = gname(graph)
        gr = [r for r in rows if r["graph"] == graph]
        n, m = gr[0]["n"], gr[0]["m"]
        res = {}
        for lab in ["noise0", "noise1", "noise2"]:
            sl = [1.0, sig[lab]]
            one = med(r["it"] for r in gr if r["label"] == lab and r["ngpu"] == 1) / 1e3
            comp1 = med(r["comp"] for r in gr if r["label"] == "noise0" and r["ngpu"] == 1) / 1e3   # GPU0 alone
            curve = []                                       # (F, measured, spec, calibrated)
            for F in [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.9]:
                meas = med(r["it"] for r in gr if r["label"] == lab and r["ngpu"] == 2 and abs(r["split"] - F) < 1e-6) / 1e3
                pred = M.predict_pr(p, sw, CTX[h], n, m, 2, "peer", K, parts=parts_for(gn, n, m, F), slow=sl,
                                    maxdeg1=maxdeg1(gn))[0]
                predc = M.predict_pr(p, sw, CTX[h], n, m, 2, "peer", K, parts=parts_for(gn, n, m, F), slow=sl,
                                     maxdeg1=maxdeg1(gn), calib_comp1=comp1)[0]
                curve.append((F, meas, pred, predc))
            pred1 = M.predict_pr(p, sw, CTX[h], n, m, 1, "-", K, maxdeg1=maxdeg1(gn))[0]
            bm = min(curve, key=lambda c: c[1])              # best split: measured,
            bp = min(curve, key=lambda c: c[2])              # by the spec model,
            bc = min(curve, key=lambda c: c[3])              # by the calibrated model
            mt = dict((c[0], c[1]) for c in curve)
            res[lab] = dict(sigma=sig[lab], one=one, one_pred=pred1, curve=curve, best_meas_F=bm[0], best_pred_F=bp[0],
                            best_cal_F=bc[0], loss_cal_pct=(mt[bc[0]] - bm[1]) / bm[1] * 100,
                            loss_pct=(mt[bp[0]] - bm[1]) / bm[1] * 100,
                            even_loss_pct=(curve[0][1] - bm[1]) / bm[1] * 100)
        out[gn] = res
    return out


# --------------------------------------------------------------------------------------- suite eval
def suite_eval(h, p, sw):
    """measured and predicted 2-GPU time per step of every suite program, size and method"""
    f = path(h, "suite.txt")
    if not f:
        return None
    rows = load_suite(f)
    groups = collections.defaultdict(list)
    for r in rows:
        groups[(r["prog"], r["size"], r["ngpu"], r["method"])].append(r)
    out = []
    for (prog, size) in sorted({k[:2] for k in groups}):
        one = {k[3]: v for k, v in groups.items() if k[:3] == (prog, size, 1)}
        two = {k[3]: v for k, v in groups.items() if k[:3] == (prog, size, 2)}
        if not one or not two:
            continue
        ok = all(not r["check"].startswith("BAD") for v in list(one.values()) + list(two.values()) for r in v)
        if prog == "heat":
            sums = {round(float(r["check"].split("=")[1]), 0) for v in list(one.values()) + list(two.values()) for r in v}
            ok = ok and len(sums) == 1
        c0 = 2 * 3 * p["launch_us"] * 1e-6            # fixed cost per step on 2 GPUs, as model.pr_c0
        for meth, v2 in two.items():
            t2 = med(r["it"] for r in v2) / 1e3
            m1 = one.get(meth) or one.get("-") or next(iter(one.values()))
            t1 = med(r["it"] for r in m1) / 1e3
            comp1 = med(r["comp"] for r in m1) / 1e3
            if prog == "stream":
                # two GPUs use two independent PCIe links: the transfer-bound step halves
                pred = t1 / 2 + c0
            elif prog == "heat":
                xb = med(r["xb"] for r in v2) / 2
                pred = comp1 / 2 + c0 + M.swap_time(sw, meth if meth in sw else "plain", xb)
            else:   # mc, sieve: independent halves, one tiny result copy per GPU
                pred = comp1 / 2 + c0 + (t1 - comp1)
            out.append(dict(prog=prog, size=size, method=meth, t1=t1, t2=t2, pred2=pred, speedup=t1 / t2, ok=ok))
    return out


# --------------------------------------------------------------------------------------- figures
def fig_links(probes):
    V.setup()
    hs = [h for h in HOSTS if h in probes]
    fig, axes = plt.subplots(1, len(hs), figsize=(2.6 * len(hs), 2.5), sharey=True)
    for ax, h in zip(axes if len(hs) > 1 else [axes], hs):
        sw = probes[h]["swap"]
        for mm in ["plain", "chunk", "peer", "p2p"]:
            if mm in sw:
                xs = [b for b, _ in sw[mm]]; ys = [b / t / 1e9 for b, t in sw[mm]]
                V.line(ax, xs, ys, mm)
        ax.set_xscale("log", base=2); ax.set_title(V.MACHINE[h], color=V.TEXT)
        ax.set_xticks([4096, 65536, 1 << 20, 16 << 20, 256 << 20]); ax.set_xticklabels(["4K", "64K", "1M", "16M", "256M"])
        ax.set_xlabel("bytes sent by each GPU")
    (axes[0] if len(hs) > 1 else axes).set_ylabel("GB/s per direction (two-way swap)")
    (axes[-1] if len(hs) > 1 else axes).legend(loc="upper left")
    fig.savefig(os.path.join(FIG, "links.png")); plt.close(fig)


def fig_scaling(pr):
    V.setup()
    fig, ax = plt.subplots(figsize=(5.4, 2.8))
    for h in HOSTS:
        rows = [r for r in pr.get(h, []) if r["graph"].startswith("rmat") and "_ef" not in r["graph"]]
        if not rows:
            continue
        xs = [r["m"] for r in rows]
        ys = [r["meas"]["1"] / min(v for k, v in r["meas"].items() if k != "1") for r in rows]
        V.line(ax, xs, ys, h, label=V.MACHINE[h])
    ax.axhline(1, color="#9a9994", lw=0.8, ls="--"); ax.axhline(2, color="#9a9994", lw=0.8, ls=":")
    ax.set_xscale("log"); ax.set_xlabel("graph edges (R-MAT, 16 edges per vertex)"); ax.set_ylabel("speedup per step, 2 GPUs vs 1")
    ax.legend(loc="lower right")
    fig.savefig(os.path.join(FIG, "scaling.png")); plt.close(fig)


def fig_split(strag):
    V.setup()
    items = [(h, g) for h in HOSTS if strag.get(h) for g in strag[h]]
    if not items:
        return
    fig, axes = plt.subplots(1, len(items), figsize=(2.7 * len(items), 2.6))
    axes = axes if len(items) > 1 else [axes]
    cols = {"noise0": V.SLOT[0], "noise1": V.SLOT[1], "noise2": V.SLOT[2]}
    names = {"noise0": "GPU1 alone", "noise1": "GPU1 + 1 job", "noise2": "GPU1 + 2 jobs"}
    for ax, (h, g) in zip(axes, items):
        for lab, d in strag[h][g].items():
            F = [c[0] * 100 for c in d["curve"]]
            ax.plot(F, [c[1] * 1e3 for c in d["curve"]], "o", color=cols[lab], ms=4, label=names[lab] + " (measured)")
            ax.plot(F, [c[3] * 1e3 for c in d["curve"]], "-", color=cols[lab], lw=1.5, label=names[lab] + " (model)")
        ax.axhline(strag[h][g]["noise0"]["one"] * 1e3, color="#8a8984", lw=1, ls="--", label="1 GPU (GPU0 only)")
        ax.set_title(f"{V.MACHINE[h].split(' (')[0]}, {'LiveJournal' if g == 'lj' else g}", color=V.TEXT)
        ax.set_xlabel("% of edges on GPU0"); ax.set_ylim(bottom=0)
    axes[0].set_ylabel("ms per step")
    axes[-1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=7)
    fig.savefig(os.path.join(FIG, "split.png")); plt.close(fig)


def fig_accuracy(pr, suite):
    V.setup()
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    lo, hi = 1e9, 0
    for h in HOSTS:
        pts = [(r["spec"][k], r["meas"][k]) for r in pr.get(h, []) for k in r["meas"]]
        pts += [(s["pred2"], s["t2"]) for s in (suite.get(h) or [])]
        if not pts:
            continue
        ax.plot([a * 1e3 for _, a in pts], [p * 1e3 for p, _ in pts], V.MARK[h], color=V.COLOR[h], ms=3.5,
                ls="none", label=V.MACHINE[h], alpha=0.85)
        lo = min(lo, min(min(p, a) for p, a in pts)); hi = max(hi, max(max(p, a) for p, a in pts))
    ax.plot([lo * 1e3, hi * 1e3], [lo * 1e3, hi * 1e3], color="#8a8984", lw=1)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("measured ms per step"); ax.set_ylabel("predicted ms per step"); ax.legend(loc="upper left")
    fig.savefig(os.path.join(FIG, "accuracy.png")); plt.close(fig)


# --------------------------------------------------------------------------------------- main
def main():
    global HOST
    data = dict(hosts={}, pr={}, dec={}, strag={}, suite={}, acc={})
    probes = {}
    for h in HOSTS:
        if not (path(h, "probe.txt") and path(h, "swap.txt")):
            continue
        HOST = h
        p = M.load_probe(path(h, "probe2.txt") or path(h, "probe.txt"))
        sw = M.load_swap(path(h, "swap.txt"))
        ab = {mm: M.fit_alpha_beta(pts) for mm, pts in sw.items()}
        r0, e16 = M.warp_row_fit(p, 16 * 1048576)
        probes[h] = dict(p=p, swap=sw)
        data["hosts"][h] = dict(name=p.get("name"), spec=p.get("spec"), stream=p["stream_GBs"], launch_us=p["launch_us"],
                                gather=p["gather"], r0_ns=r0 * 1e9, e16_ns=e16 * 1e9, ctx=CTX[h],
                                alpha_beta={k: (a * 1e6, b / 1e9) for k, (a, b) in ab.items()})
        rows = pr_eval(h, p, sw)
        data["pr"][h] = rows
        data["dec"][h] = {w: decisions(rows, h, w) for w in ["spec", "calib"]}
        data["strag"][h] = strag_eval(h, p, sw)
        data["suite"][h] = suite_eval(h, p, sw)
        acc = {}
        for w in ["spec", "calib"]:
            pts = [(r[w][k], r["meas"][k]) for r in rows for k in r["meas"] if not (w == "calib" and k == "1")]
            d = data["dec"][h][w]
            acc[w] = dict(mape=mape(pts), n=len(pts), exact=100 * sum(x["exact"] for x in d) / max(1, len(d)),
                          nok=100 * sum(x["n_ok"] for x in d) / max(1, len(d)),
                          regret=statistics.mean(x["regret"] for x in d) if d else float("nan"), cases=len(d))
        s = data["suite"][h] or []
        acc["suite"] = dict(mape=mape([(x["pred2"], x["t2"]) for x in s]), n=len(s))
        data["acc"][h] = acc
    fig_links(probes)
    fig_scaling(data["pr"])
    fig_split({h: v for h, v in data["strag"].items() if v})
    fig_accuracy(data["pr"], data["suite"])
    json.dump(data, open(os.path.join(ROOT, "report", "data.json"), "w"), indent=1, default=str)
    for h, a in data["acc"].items():
        print(h, json.dumps(a))


if __name__ == "__main__":
    main()
