"""Multi-machine experiment (multinode/mn_all.sh): summary, model, accuracy and figures.

Model inputs, all measured once:
  - per GPU type and workload: the time of one step on ONE GPU (phase B), t1[w][host]
  - the network: ring all-gather time on N machines for B bytes per machine (phase A), fitted as
    T_net(N, B) = (N-1) * (alpha + B / beta)
  - PCIe host<->GPU bandwidth (12 GB/s, Table 1)
Model of one step on a configuration with GPUs k (shares s_k of the work):
  T = max_k t1[type_k] * s_k * (1 + d2h)  +  T_exchange(workload, N, shares)  +  T_local
The model picks the GPUs and the split before running anything on more than one GPU.

Usage: python3 analysis/mn_analyze.py results/multinode/mn.txt   -> report/mn_data.json, report/fig/mn_*.png
"""
import sys, os, json, statistics, math, gzip, subprocess
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(ROOT, "report", "fig")
sys.path.insert(0, HERE)
import model as M1

GPU = {"cuda2": "RTX 2080 Ti", "cuda3": "TITAN V", "cuda4": "GTX TITAN X", "cuda5": "RTX 4070"}
CDF = json.load(open(os.path.join(ROOT, "results", "multinode", "graph_cdf.json")))   # analysis/graph_cdf.py
PCIE = 12e9                                                            # host<->GPU bytes/s (Table 1)
WARPS = {"cuda2": 4352, "cuda3": 5120, "cuda4": 1536, "cuda5": 2944}   # SMs x 8 blocks x 8 warps (grid of mn.cu)
WL_ORDER = [("mc", "512"), ("heat", "16384"), ("heat", "4096"), ("pr", "rmat20_ef256.bin"),
            ("pr", "rmat20_ef64.bin"), ("pr", "rmat22.bin"), ("pr", "lj.bin")]
WL_NAME = {("mc", "512"): "Monte Carlo", ("heat", "16384"): "Heat 16384²", ("heat", "4096"): "Heat 4096²",
           ("pr", "rmat20_ef256.bin"): "PageRank, 256 edges/vertex", ("pr", "rmat20_ef64.bin"): "PageRank, 64 edges/vertex",
           ("pr", "rmat22.bin"): "PageRank, R-MAT 16 edges/vertex", ("pr", "lj.bin"): "PageRank, LiveJournal"}


def vcut(graph, F):
    """vertex index where the edge fraction F starts (as lower_bound(rp, F*m) in the code), interpolated"""
    c = CDF[graph]["cut"]
    x = min(max(F, 0.0), 1.0) * 10000
    i = min(int(x), 9999)
    return c[i] + (c[i + 1] - c[i]) * (x - i)


def prediction_commit(pred_file, section):
    """Short hash of the commit that added a blind-prediction file. From git when the repository is there; from the
    exported record results/multinode/provenance.txt (first hash after "Prediction commit:" in the section that starts
    with `section`) when it is not, as in the submission zip; "unknown" if neither has it."""
    git = subprocess.run(["git", "log", "--diff-filter=A", "-1", "--format=%h", "--", pred_file], cwd=ROOT,
                         capture_output=True, text=True)
    if git.returncode == 0 and git.stdout.strip():
        return git.stdout.strip()
    path = os.path.join(ROOT, "results", "multinode", "provenance.txt")
    if os.path.exists(path):
        lines = open(path).read().splitlines()
        for i, line in enumerate(lines):
            if line.startswith(section):
                for j in range(i + 1, len(lines) - 1):
                    if lines[j].strip() == "Prediction commit:":
                        return lines[j + 1].split()[0]
    return "unknown"


def layout(cfg):
    """"cuda3:0,1 cuda5:0" -> (host of every GPU in global order, machines in ring order)"""
    hosts, machines = [], []
    for nd in cfg.split():
        h, g = nd.split(":")
        machines.append(h)
        hosts += [h] * len(g.split(","))
    return hosts, machines


# ---- busiest-warp critical path (D-007: hub vertices are a serial part that a second GPU cannot shorten): exact cuts from each graph's in-degrees
_DEG, _CRIT, _TAIL = {}, {}, {}                     # caches: in-degrees per graph, critical steps, probes per host


def graph_rp(g):
    """in-degrees of graph g (results/multinode/deg/*.deg.gz) and the CSR row pointers built from them"""
    if g not in _DEG:
        d = np.frombuffer(gzip.open(os.path.join(ROOT, "results", "multinode", "deg", g.replace(".bin", ".deg.gz"))).read(), dtype=np.uint32)
        _DEG[g] = (d, np.concatenate([[0], np.cumsum(d, dtype=np.int64)]))
    return _DEG[g]


def exact_cuts(g, s):
    """vertex cut points exactly as mn.cu makes them: lower_bound(rp, llround(m * cumulative share))"""
    d, rp = graph_rp(g)
    m, n = int(rp[-1]), len(d)
    acc = np.cumsum([0.0] + list(s)) / sum(s)
    c = [int(np.searchsorted(rp, int(round(m * a)), "left")) for a in acc]
    c[-1] = n
    return c


def crit_steps(g, lo, hi, W):
    """dependent 32-edge steps of the busiest warp when warp w takes local vertices w, w+W, ... (grid-stride)"""
    k = (g, lo, hi, W)
    if k not in _CRIT:
        d, _ = graph_rp(g)
        x = d[lo:hi].astype(np.int64)
        st = np.where(x > 32, (x + 31) // 32, 1)             # a vertex takes ceil(deg / 32) steps, at least one
        _CRIT[k] = float(np.bincount(np.arange(hi - lo) % W, weights=st, minlength=W).max()) if hi > lo else 0.0
    return _CRIT[k]


def tail(h, table_bytes):
    """seconds per step of one warp walking a hub row alone (devprobe tail probe of that machine), or None"""
    if h not in _TAIL:
        f = [os.path.join(ROOT, "results", h, x) for x in ("probe2.txt", "probe.txt")]
        f = [x for x in f if os.path.exists(x)]
        _TAIL[h] = M1.load_probe(f[0]) if f else {}
    return M1.tail_step(_TAIL[h], table_bytes) if _TAIL[h].get("tail") else None


def parse(path):
    """RUN,<phase>,<config>,<split>,<rep>,<busy>,MN,... lines of a multinode results file"""
    rows = []
    for ln in open(path):
        f = ln.strip().split(",")
        if len(f) < 21 or f[0] != "RUN":
            continue
        # the config itself contains commas ("cuda3:0,1 cuda5:0"): it runs up to the split field
        i = next(i for i in range(2, len(f)) if f[i] in ("even", "speed", "model"))
        f = f[:2] + [",".join(f[2:i])] + f[i:]
        if len(f) < 21 or f[6] != "MN":
            continue
        cfg = f[2].split()
        gpus = []                                        # global GPU order: (host, local index)
        for nd in cfg:
            h, g = nd.split(":")
            gpus += [(h, int(x)) for x in g.split(",")]
        rows.append(dict(phase=f[1], cfg=f[2], split=f[3], rep=int(f[4]), busy=f[5], prog=f[7], size=f[8],
                         nodes=int(f[9]), w=[float(x) for x in f[11].split(";")], ngpu=int(f[12]),
                         t=float(f[14]) * 1e-3, comp=float(f[15]) * 1e-3, net=float(f[16]) * 1e-3,
                         loc=float(f[17]) * 1e-3, check=f[19], hosts=[h for h, _ in gpus],
                         machines=[nd.split(":")[0] for nd in cfg]))
    return rows


def med(xs):
    return statistics.median(xs) if xs else float("nan")


def pick(rs):
    """median over repeats; drop runs started while another user had a GPU process, if clean repeats exist"""
    clean = [r for r in rs if r["busy"] == "none"]
    use = clean if clean else rs
    return med([r["t"] for r in use]), len(clean), len(rs)


# ----------------------------------------------------------------------------- network fit
def fit_net(rows):
    """T(N, B) = (N-1) (alpha + B / beta), fitted on relative error so small messages count as much as big ones"""
    pts = [(r["nodes"], float(r["size"]), r["t"]) for r in rows if r["phase"] == "A"]
    X = np.array([[(n - 1) / t, (n - 1) * b / t] for n, b, t in pts]); y = np.ones(len(pts))
    (a, inv_b), *_ = np.linalg.lstsq(X, y, rcond=None)
    return dict(alpha=float(a), beta=float(1 / inv_b), pts=pts)


# ----------------------------------------------------------------------------- the model
def shares(cfg_hosts, split, t1w):
    """share of the work of every GPU: "even", "speed" (inverse of its 1-GPU time) or explicit shares"""
    if isinstance(split, (list, tuple)):              # explicit shares (model-guided split)
        return list(split)
    if split == "even":
        return [1 / len(cfg_hosts)] * len(cfg_hosts)
    sp = [1 / t1w[h] for h in cfg_hosts]
    return [s / sum(sp) for s in sp]


def predict(wl, hosts, machines, split, t1w, net, beta=None):
    """time of one step; hosts = host of every GPU (global order), machines = ring of machines"""
    a, b = net["alpha"], beta or net["beta"]
    N, G = len(machines), len(hosts)
    s = shares(hosts, split, t1w)
    prog, size = wl
    comp = max(t1w[h] * sk for h, sk in zip(hosts, s))
    ex = loc = 0.0
    per_machine = {}
    for h, sk in zip(hosts, s):
        per_machine[h] = per_machine.get(h, 0) + sk
    if prog == "pr":
        n = CDF[size]["n"]
        c = exact_cuts(size, s)
        nk = [c[k + 1] - c[k] for k in range(G)]                                      # vertices of every GPU
        crit = []
        for k, h in enumerate(hosts):                                                 # serial part on every GPU
            ts = tail(h, 4 * n)
            crit.append(crit_steps(size, c[k], c[k + 1], WARPS[h]) * ts if ts else 0.0)
        if G > 1:
            comp = max(max(t1w[h] * sk, cr) + 4 * v / PCIE for h, sk, v, cr in zip(hosts, s, nk, crit))  # + copy of my slice
            loc = max(4 * (n - v) / PCIE for v in nk)                                 # upload of the rest
        if N > 1:   # ring all-gather of every machine's vertices: N-1 steps, each as long as the biggest block
            blk = {}
            for h, v in zip(hosts, nk):
                blk[h] = blk.get(h, 0) + v
            ex = (N - 1) * (a + 4 * max(blk.values()) / b) + 2 * (N - 1) * a
    elif prog == "heat":
        row = 4 * int(size)
        if N > 1:
            ex = a + row / b if N == 2 else 2 * (a + row / b)
        if G > N:                                      # two GPUs in one machine swap rows over PCIe
            loc = 2 * (10e-6 + row / 6e9)
    elif prog == "mc":
        if N > 1:
            ex = (N - 1) * a
    return comp + ex + loc, dict(comp=comp, ex=ex, loc=loc)


# ----------------------------------------------------------------------------- main
def main(path):
    rows = parse(path)
    net = fit_net(rows)
    print(f"network: alpha = {net['alpha'] * 1e6:.0f} us per ring step, beta = {net['beta'] / 1e6:.1f} MB/s "
          f"({net['beta'] * 8 / 1e9:.2f} Gb/s)")
    out = dict(net=dict(alpha=net["alpha"], beta=net["beta"],
                        pts=[[n, b, t] for n, b, t in net["pts"]]), wl={})
    t1 = {}
    for wl in WL_ORDER:
        B = [r for r in rows if r["phase"] == "B" and (r["prog"], r["size"]) == wl]
        t1[wl] = {h: pick([r for r in B if r["hosts"][0] == h])[0] for h in GPU if any(r["hosts"][0] == h for r in B)}
    for wl in WL_ORDER:
        if len(t1[wl]) < 4:
            continue
        t1w = t1[wl]
        C = [r for r in rows if r["phase"] == "C" and (r["prog"], r["size"]) == wl]
        cfgs = {}
        for r in C:
            cfgs.setdefault((r["cfg"], r["split"]), []).append(r)
        res = []
        for (cfg, sp), rs in cfgs.items():
            t, nclean, nall = pick(rs)
            ts = [r["t"] for r in rs]
            pred, parts = predict(wl, rs[0]["hosts"], rs[0]["machines"], sp, t1w, net)
            res.append(dict(cfg=cfg, split=sp, ngpu=rs[0]["ngpu"], nodes=rs[0]["nodes"], t=t, pred=pred, parts=parts,
                            spread=(max(ts) - min(ts)) / min(ts), nclean=nclean, nall=nall,
                            comp=med([r["comp"] for r in rs]), net=med([r["net"] for r in rs]), loc=med([r["loc"] for r in rs]),
                            check=rs[0]["check"], checks=sorted(set(r["check"].split(";L1change")[0] for r in rs))))
        best1 = min(t1w.values()); best1h = min(t1w, key=t1w.get)
        out["wl"]["|".join(wl)] = dict(name=WL_NAME[wl], t1=t1w, best1=best1, best1h=best1h, runs=res)
        print(f"\n== {WL_NAME[wl]}: 1 GPU " + ", ".join(f"{GPU[h]} {t1w[h] * 1e3:.2f} ms" for h in GPU if h in t1w))
        for r in sorted(res, key=lambda r: (r["ngpu"], r["nodes"], r["split"])):
            print(f"  {r['cfg']:42s} {r['split']:5s} meas {r['t'] * 1e3:9.2f} ms  pred {r['pred'] * 1e3:9.2f} "
                  f"({(r['pred'] / r['t'] - 1) * 100:+5.0f}%)  speedup {best1 / r['t']:5.2f}  net {r['net'] * 1e3:7.2f} "
                  f"spread {r['spread'] * 100:3.0f}% clean {r['nclean']}/{r['nall']}")
    out["acc"] = accuracy(out)
    out["whatif"] = whatif(out, t1, net)
    ex = os.path.join(os.path.dirname(path), "mn_extra.txt")
    if os.path.exists(ex):
        out["extra"] = extra(ex, t1, net)
    json.dump(out, open(os.path.join(ROOT, "report", "mn_data.json"), "w"), indent=1)
    figures(out)
    return out


CFG_ORDER = ["cuda3:0,1", "cuda3:0 cuda5:0", "cuda3:0,1 cuda5:0", "cuda3:0,1 cuda2:0,1", "cuda3:0 cuda2:0 cuda5:0 cuda4:0",
             "cuda3:0,1 cuda2:0,1 cuda5:0", "cuda3:0,1 cuda2:0,1 cuda4:0,1", "cuda3:0,1 cuda2:0,1 cuda5:0 cuda4:0,1"]
CFG_LABEL = ["2 GPUs\n1 machine", "2 GPUs\n2 machines", "3 GPUs\n2 machines", "4 GPUs\n2 machines", "4 GPUs\n4 machines",
             "5 GPUs\n3 machines", "6 GPUs\n3 machines", "7 GPUs\n4 machines"]


def accuracy(out):
    """per-run error, and whether the model's choice (number of GPUs, which ones, split) is the measured best"""
    errs, dec = [], []
    for k, w in out["wl"].items():
        cands = [("1:" + h, "even", t, t) for h, t in w["t1"].items()]            # one GPU: measured = model input
        cands += [(r["cfg"], r["split"], r["t"], r["pred"]) for r in w["runs"]]
        errs += [abs(r["pred"] / r["t"] - 1) for r in w["runs"]]
        bm = min(cands, key=lambda c: c[2]); bp = min(cands, key=lambda c: c[3])
        multi_m, multi_p = not bm[0].startswith("1:"), not bp[0].startswith("1:")
        dec.append(dict(wl=w["name"], best=f"{bm[0]} {bm[1]}", chosen=f"{bp[0]} {bp[1]}", same=bm[:2] == bp[:2],
                        regret=bp[2] / bm[2] - 1, multi_right=multi_m == multi_p,
                        split_right=all((r["t"] <= o["t"]) == (r["pred"] <= o["pred"]) for r in w["runs"] for o in w["runs"]
                                        if r["cfg"] == o["cfg"] and r["split"] == "speed" and o["split"] == "even")))
    return dict(mape=100 * statistics.mean(errs) if errs else float("nan"), n=len(errs), dec=dec)


def whatif(out, t1, net):
    """model: best speedup over the best single GPU as a function of the machine-to-machine bandwidth"""
    bws = [x * 1e9 / 8 for x in (0.1, 0.25, 0.5, 1, 2.5, 10, 25, 100)]
    res = {}
    for k, w in out["wl"].items():
        wl = tuple(k.split("|"))
        t1w = t1[wl]

        def gain(b):
            """model speedup of the best multi-machine configuration over the best single GPU at link bandwidth b"""
            best = w["best1"]
            for r in w["runs"]:
                if r["nodes"] == 1:
                    continue
                hosts, machines = layout(r["cfg"])
                best = min(best, predict(wl, hosts, machines, "speed", t1w, net, beta=b)[0])
            return w["best1"] / best

        ys = [gain(b) for b in bws]
        # bandwidth at which the best multi-machine configuration starts to beat one GPU (bisection on the model)
        lo, hi = 1e6, 1e12
        be = None
        if gain(hi) > 1.0001:
            for _ in range(60):
                mid = math.sqrt(lo * hi)
                if gain(mid) > 1.0001:
                    hi = mid
                else:
                    lo = mid
            be = hi
        res[k] = dict(gbps=[b * 8 / 1e9 for b in bws], speedup=ys, breakeven_gbps=be * 8 / 1e9 if be else None)
    return res


def extra(path, t1, net):
    """D: model-guided split vs equal and speed-weighted; E: emulated slower links (mn --bw), measured vs model"""
    rows = parse(path)
    def med_t(rs):
        return statistics.median(r["t"] for r in rs) if rs else float("nan")
    D = [r for r in rows if r["phase"] == "D"]
    dres = []
    for g, cfg in sorted(set((r["size"], r["cfg"]) for r in D), key=lambda k: (WL_ORDER.index(("pr", k[0])), len(k[1]))):
        wl = ("pr", g)
        rs = [r for r in D if (r["size"], r["cfg"]) == (g, cfg)]
        e = dict(graph=g, name=WL_NAME[wl], cfg=cfg, machines=len(cfg.split()), gpus=rs[0]["ngpu"])
        for sp in ("even", "speed", "model"):
            x = [r for r in rs if r["split"] == sp]
            e[sp] = med_t(x)
            e["pred_" + sp] = predict(wl, x[0]["hosts"], x[0]["machines"], x[0]["w"] if sp == "model" else sp, t1[wl], net)[0]
        dres.append(e)
    E = [r for r in rows if r["phase"].startswith("E")]
    eres = []
    for wl in [w for w in WL_ORDER if any((r["prog"], r["size"]) == w for r in E)]:
        for cfg in sorted(set(r["cfg"] for r in E), key=len):
            pts = []
            for bw in sorted(set(int(r["phase"][1:]) for r in E)):
                x = [r for r in E if r["phase"] == f"E{bw}" and r["cfg"] == cfg and (r["prog"], r["size"]) == wl]
                if not x:
                    continue
                b = bw * 1e6 / 8 if bw else None             # phase E0 = the full-speed link (fitted beta)
                pts.append(dict(mbit=bw or net["beta"] * 8 / 1e6, full=bw == 0, t=med_t(x),
                                pred=predict(wl, x[0]["hosts"], x[0]["machines"], "speed", t1[wl], net, beta=b)[0]))
            hosts, machines = x[0]["hosts"], x[0]["machines"]
            curve = [(mb, predict(wl, hosts, machines, "speed", t1[wl], net, beta=mb * 1e6 / 8)[0]) for mb in
                     np.geomspace(30, 2000, 40)]
            eres.append(dict(key="|".join(wl), name=WL_NAME[wl], cfg=cfg, machines=len(machines), gpus=len(hosts),
                             best1=min(t1[wl].values()), pts=pts, curve=curve))
    errs = [abs(p["pred"] / p["t"] - 1) for e in eres for p in e["pts"]]
    return dict(split=dres, links=eres, links_mape=100 * statistics.mean(errs), links_n=len(errs))


def figures(out):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter
    from vizstyle import setup, SLOT, SURFACE, TEXT2
    setup()
    keys = [k for k in ["|".join(w) for w in WL_ORDER] if k in out["wl"]]
    col = {k: SLOT[i] for i, k in enumerate(keys)}
    mk = dict(zip(keys, "osD^v<>"))
    # 1) speedup over the best single GPU, speed-weighted split
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    xs = range(len(CFG_ORDER))
    for k in keys:
        w = out["wl"][k]
        d = {r["cfg"]: r["t"] for r in w["runs"] if r["split"] == "speed"}
        ys = [w["best1"] / d[c] if c in d else np.nan for c in CFG_ORDER]
        ax.plot(xs, ys, color=col[k], marker=mk[k], label=w["name"], markeredgecolor=SURFACE, markeredgewidth=0.8)
    ax.axhline(1, color=TEXT2, lw=0.8, ls="--")
    ax.set_yscale("log"); ax.set_xticks(list(xs)); ax.set_xticklabels(CFG_LABEL, fontsize=7)
    ax.set_ylabel("speedup over the fastest single GPU")
    ax.set_yticks([0.05, 0.1, 0.2, 0.5, 1, 2, 4]); ax.set_yticklabels(["0.05", "0.1", "0.2", "0.5", "1", "2", "4"]); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.savefig(os.path.join(FIG, "mn_scaling.png")); plt.close(fig)
    # 2) equal split vs speed-weighted split (7 GPUs)
    fig, ax = plt.subplots(figsize=(6.0, 2.4))
    names, vals = [], []
    for k in keys:
        w = out["wl"][k]
        d = {(r["cfg"], r["split"]): r["t"] for r in w["runs"]}
        c = CFG_ORDER[-1]
        if (c, "even") in d and (c, "speed") in d:
            names.append(w["name"]); vals.append(d[(c, "even")] / d[(c, "speed")])
    ax.barh(range(len(vals)), vals, color=SLOT[0], height=0.6)
    ax.axvline(1, color=TEXT2, lw=0.8, ls="--")
    for i, v in enumerate(vals):
        ax.text(v + 0.03, i, f"{v:.2f}×", va="center", fontsize=8, color=TEXT2)
    ax.set_yticks(range(len(vals))); ax.set_yticklabels(names); ax.invert_yaxis()
    ax.set_xlabel("time with equal split / time with speed-weighted split (all 7 GPUs)")
    ax.grid(axis="y", visible=False)
    fig.savefig(os.path.join(FIG, "mn_split.png")); plt.close(fig)
    # 3) what-if: link bandwidth
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    for k in keys:
        wi = out["whatif"][k]
        ax.plot(wi["gbps"], wi["speedup"], color=col[k], marker=mk[k], label=out["wl"][k]["name"], markeredgecolor=SURFACE, markeredgewidth=0.8)
    ax.axhline(1, color=TEXT2, lw=0.8, ls="--")
    ax.axvline(out["net"]["beta"] * 8 / 1e9, color=TEXT2, lw=0.8, ls=":")
    ax.text(out["net"]["beta"] * 8 / 1e9 * 1.08, 3.5, "CIMS network", fontsize=7, color=TEXT2)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("machine-to-machine bandwidth (Gb/s), model"); ax.set_ylabel("best speedup over one GPU")
    ax.set_yticks([0.5, 1, 2, 4, 6]); ax.set_yticklabels(["0.5", "1", "2", "4", "6"]); ax.yaxis.set_minor_formatter(NullFormatter())
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.savefig(os.path.join(FIG, "mn_link.png")); plt.close(fig)
    # 3b) emulated slower links: measured (markers) vs model (lines), 2 and 4 machines
    if "extra" in out:
        L = out["extra"]["links"]
        fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.0), sharey=True)
        for ax, nm in zip(axs, (2, 4)):
            for e in [e for e in L if e["machines"] == nm]:
                k = e["key"]
                ax.plot([c[0] / 1000 for c in e["curve"]], [e["best1"] / c[1] for c in e["curve"]], color=col[k], lw=1.5)
                ax.plot([p["mbit"] / 1000 for p in e["pts"]], [e["best1"] / p["t"] for p in e["pts"]], ls="none", marker=mk[k],
                        color=col[k], markeredgecolor=SURFACE, markeredgewidth=0.8, label=e["name"])
            ax.axhline(1, color=TEXT2, lw=0.8, ls="--")
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.set_xticks([0.05, 0.1, 0.2, 0.4, 0.89]); ax.set_xticklabels(["0.05", "0.1", "0.2", "0.4", "0.89"])
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_yticks([0.01, 0.03, 0.1, 0.3, 1, 2, 4]); ax.set_yticklabels(["0.01", "0.03", "0.1", "0.3", "1", "2", "4"])
            ax.yaxis.set_minor_formatter(NullFormatter())
            g = [e["gpus"] for e in L if e["machines"] == nm][0]
            ax.set_title(f"{nm} machines, {g} GPUs"); ax.set_xlabel("link bandwidth (Gb/s)")
        axs[0].set_ylabel("speedup over the fastest single GPU")
        axs[1].legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
        fig.savefig(os.path.join(FIG, "mn_slowlink.png")); plt.close(fig)
    # 4) model vs measurement
    fig, ax = plt.subplots(figsize=(3.6, 3.4))
    for k in keys:
        w = out["wl"][k]
        ax.scatter([r["t"] * 1e3 for r in w["runs"]], [r["pred"] * 1e3 for r in w["runs"]], s=14, color=col[k],
                   marker=mk[k], edgecolor=SURFACE, linewidth=0.5)
    lim = [0.2, 3000]; ax.plot(lim, lim, color=TEXT2, lw=0.8, ls="--")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("measured time per step (ms)"); ax.set_ylabel("model (ms)")
    fig.savefig(os.path.join(FIG, "mn_accuracy.png")); plt.close(fig)


def model_split(wl, hosts, machines, t1w, net):
    """Shares that minimise the model's step time (compute AND network), by coordinate search on the cut points.
    Starts from the speed-weighted split; the result is passed to mn as --w."""
    G = len(hosts)
    cuts = np.cumsum([0.0] + shares(hosts, "speed", t1w))       # G+1 cut points in edge/work fraction
    def cost(c):
        return predict(wl, hosts, machines, list(np.diff(c)), t1w, net)[0]
    best, step = cost(cuts), 0.05
    while step > 1e-4:
        improved = False
        for k in range(1, G):
            for d in (-step, step):
                c = cuts.copy(); c[k] += d
                if not (c[k - 1] < c[k] < c[k + 1]):
                    continue
                v = cost(c)
                if v < best - 1e-9:
                    best, cuts, improved = v, c, True
        if not improved:
            step /= 2
    return list(np.diff(cuts)), best


def plan(path):
    """print model-guided weights for the PageRank workloads on the 2-machine and 4-machine configurations"""
    rows = parse(path)
    net = fit_net(rows)
    for wl in [w for w in WL_ORDER if w[0] == "pr"]:
        B = [r for r in rows if r["phase"] == "B" and (r["prog"], r["size"]) == wl]
        t1w = {h: pick([r for r in B if r["hosts"][0] == h])[0] for h in GPU}
        for cfg in (CFG_ORDER[3], CFG_ORDER[7]):
            hosts, machines = layout(cfg)
            sh, t = model_split(wl, hosts, machines, t1w, net)
            ts = predict(wl, hosts, machines, "speed", t1w, net)[0]
            te = predict(wl, hosts, machines, "even", t1w, net)[0]
            print(f"PLAN|{wl[1]}|{cfg}|{','.join(f'{x:.5f}' for x in sh)}|model {t*1e3:.1f} ms (speed {ts*1e3:.1f}, even {te*1e3:.1f})")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "plan":
        plan(sys.argv[2])
    else:
        main(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "multinode", "mn_clean.txt"))
