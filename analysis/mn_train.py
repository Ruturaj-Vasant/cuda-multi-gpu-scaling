"""Data-parallel training (mn train, multinode/mn_train.sh): blind prediction, then comparison with the timed runs
(D-020: synchronous data-parallel SGD, predicted from 1-GPU runs before any multi-GPU run).

  python3 analysis/mn_train.py predict [results file]   phase B only -> results/multinode/train_pred.csv,
                                                        results/multinode/train_breakeven.csv  (commit BEFORE phase C)
  python3 analysis/mn_train.py [results file]           phase C vs the COMMITTED predictions -> report/train_data.json,
                                                        report/fig/train.png
Default results file: results/multinode/train.txt.

Model of one training step on GPUs k with shares s_k of the global batch (inputs fixed before any multi-GPU run):
  T = max_k t1[type_k] * s_k                        compute: phase-B time of the same workload on one GPU of that type
    + max over machines of local copies             2 GPUs in a machine: GPU1 -> GPU0 and back, 2 * Pb / 12 GB/s;
                                                    several machines: GPU0 -> host and back, another 2 * Pb / 12 GB/s
    + 2 (N - 1) (alpha + Pb / (N beta))             ring all-reduce over N machines, alpha = 470 us, beta = 111.4 MB/s
                                                    (the clean all-gather fit of analysis/mn_analyze.py fit_net)
  Pb = 4 * parameters (bytes of the gradient).
The prediction never reads a phase-C time; the comparison reads the committed prediction file, not the model.
"""
import sys, os, csv, json, math, statistics

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
FIG = os.path.join(ROOT, "report", "fig")
RES = os.path.join(ROOT, "results", "multinode")
sys.path.insert(0, HERE)

ALPHA, BETA, PCIE = 470e-6, 111.4e6, 12e9         # mn_analyze.py fit_net on mn_clean.txt (report/mn_data.json); Table 1
GPU = {"cuda2": "RTX 2080 Ti", "cuda3": "TITAN V", "cuda4": "GTX TITAN X", "cuda5": "RTX 4070"}
TD, TC = 1024, 16                                  # MLP input width and number of classes (1024-H-16)
SIZE_SWEEP = [(h, 8192) for h in (96, 480, 2400, 12288, 61440)]
BATCH_SWEEP = {h: [(h, b) for b in (8192, 32768, 131072, 524288)] for h in (480, 2400)}
CFG_ORDER = ["cuda3:0,1", "cuda3:0 cuda5:0", "cuda3:0,1 cuda5:0", "cuda3:0,1 cuda2:0,1", "cuda3:0 cuda2:0 cuda5:0 cuda4:0",
             "cuda3:0,1 cuda2:0,1 cuda5:0", "cuda3:0,1 cuda2:0,1 cuda4:0,1", "cuda3:0,1 cuda2:0,1 cuda5:0 cuda4:0,1"]
CFG_SHORT = ["2 GPUs, 1 machine", "2 GPUs, 2 machines", "3 GPUs, 2 machines", "4 GPUs, 2 machines", "4 GPUs, 4 machines",
             "5 GPUs, 3 machines", "6 GPUs, 3 machines", "7 GPUs, 4 machines"]


def params(h):
    """parameters of the 1024-H-16 MLP: both weight matrices and both bias vectors"""
    return TD * h + h + h * TC + TC


def layout(cfg):
    """"cuda3:0,1 cuda5:0" -> (host of every GPU in global order, machines in ring order)"""
    hosts, machines = [], []
    for nd in cfg.split():
        h, g = nd.split(":")
        machines.append(h)
        hosts += [h] * len(g.split(","))
    return hosts, machines


def parse(path):
    """RUN,<phase>,<config>,<split>,<rep>,<idle>,MN,train,<H>x<B>,nodes,layout,w,ngpu,iters,per_step_ms,comp,net,local,setup,check,..."""
    rows = []
    for ln in open(path):
        f = ln.strip().split(",")
        if f[0] != "RUN" or "MN" not in f:
            continue
        m = f.index("MN")
        if f[m + 1] != "train":
            continue
        # config and split may both contain commas; the split is "even", "speed" or one weight per GPU (check runs)
        pieces = f[2:m - 2]
        k = 1 if pieces[-1] in ("even", "speed") else int(f[m + 6])
        cfg, split = ",".join(pieces[:-k]), ",".join(pieces[-k:])
        h, b = f[m + 2].split("x")
        hosts, machines = layout(cfg)
        rows.append(dict(phase=f[1], cfg=cfg, split=split, rep=int(f[m - 2]), idle=f[m - 1], H=int(h), B=int(b),
                         nodes=int(f[m + 3]), ngpu=int(f[m + 6]), iters=int(f[m + 7]), t=float(f[m + 8]) * 1e-3,
                         comp=float(f[m + 9]) * 1e-3, net=float(f[m + 10]) * 1e-3, loc=float(f[m + 11]) * 1e-3,
                         check=f[m + 13], hosts=hosts, machines=machines))
    return rows


def clean(r):
    return not r["idle"].startswith("BUSY")


def med(xs):
    return statistics.median(xs) if xs else float("nan")


def t1_table(rows):
    """median phase-B step time per workload and GPU type (clean runs only, all runs if none is clean)"""
    t1 = {}
    for r in rows:
        if r["phase"] == "B":
            t1.setdefault((r["H"], r["B"]), {}).setdefault(r["hosts"][0], []).append(r)
    out = {}
    for wl, d in t1.items():
        out[wl] = {}
        for h, rs in d.items():
            c = [r for r in rs if clean(r)] or rs
            out[wl][h] = med([r["t"] for r in c])
    return out


def shares(hosts, split, t1w):
    """share of the global batch of every GPU: "even", or "speed" (inverse of its 1-GPU time)"""
    if split == "even":
        return [1 / len(hosts)] * len(hosts)
    sp = [1 / t1w[h] for h in hosts]
    return [s / sum(sp) for s in sp]


def predict(wl, cfg, split, t1w):
    """predicted step time and its parts (the model in the module docstring)"""
    hosts, machines = layout(cfg)
    N, s, Pb = len(machines), shares(hosts, split, t1w), 4 * params(wl[0])
    comp = max(t1w[h] * sk for h, sk in zip(hosts, s))
    loc = 0.0
    for m in machines:
        k = hosts.count(m)
        loc = max(loc, (2 * Pb / PCIE if k > 1 else 0) + (2 * Pb / PCIE if N > 1 else 0))
    net = 2 * (N - 1) * (ALPHA + Pb / (N * BETA)) if N > 1 else 0.0
    return dict(t=comp + loc + net, comp=comp, loc=loc, net=net, shares=s)


def crossings(xs, ys):
    """x values where y crosses 1, log-log interpolation between neighbouring points; also the side at each end"""
    out = []
    for (x0, y0), (x1, y1) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
        if (y0 - 1) * (y1 - 1) < 0:
            f = math.log(y0) / (math.log(y0) - math.log(y1))
            out.append(math.exp(math.log(x0) + f * (math.log(x1) - math.log(x0))))
    return out


def describe(xs, ys, unit_fmt):
    """where a speedup curve crosses 1, in words (for the break-even tables)"""
    c = crossings(xs, ys)
    if c:
        return "; ".join(("pays above " if ys[0] < 1 else "pays below ") + unit_fmt(x) if i == 0 else
                         ("pays again above " if ys[0] >= 1 else "stops paying above ") + unit_fmt(x) for i, x in enumerate(c))
    return "pays at every point" if ys[0] >= 1 else "never pays in range"


def batch_breakeven_extrap(H, cfg, split, t1):
    """break-even global batch beyond the measured range: compute grows linearly with the batch above 512K
    (t1(B) = t1(512K) * B / 512K, the same 8192-row chunks repeated), the exchange does not depend on the batch"""
    w = t1[(H, 524288)]
    best1 = min(w.values())
    p = predict((H, 524288), cfg, split, w)
    fixed = p["loc"] + p["net"]
    # speedup(k) = best1 * k / (comp * k + fixed) with k = B / 512K; reaches 1 when k (best1 - comp) = fixed
    if best1 <= p["comp"]:
        return None
    return 524288 * fixed / (best1 - p["comp"])


def do_predict(path):
    rows = parse(path)
    t1 = t1_table(rows)
    wls = SIZE_SWEEP + [w for v in BATCH_SWEEP.values() for w in v if w not in SIZE_SWEEP]
    miss = [(wl, h) for wl in wls for h in GPU if h not in t1.get(wl, {})]
    if miss:
        sys.exit(f"phase B incomplete, missing {miss}")
    with open(os.path.join(RES, "train_pred.csv"), "w", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(["H", "batch", "grad_MB", "config", "split", "ngpu", "machines", "shares", "pred_ms", "comp_ms", "local_ms",
                    "net_ms", "best1_ms", "best1_gpu", "pred_speedup", "pred_pays"])
        for wl in wls:
            t1w = t1[wl]
            b1 = min(t1w, key=t1w.get)
            for cfg in CFG_ORDER:
                for sp in ("even", "speed"):
                    p = predict(wl, cfg, sp, t1w)
                    w.writerow([wl[0], wl[1], f"{4 * params(wl[0]) / 1e6:.3f}", cfg, sp, len(p["shares"]), len(cfg.split()),
                                ";".join(f"{s:.4f}" for s in p["shares"]), f"{p['t'] * 1e3:.3f}", f"{p['comp'] * 1e3:.3f}",
                                f"{p['loc'] * 1e3:.3f}", f"{p['net'] * 1e3:.3f}", f"{t1w[b1] * 1e3:.3f}", b1,
                                f"{t1w[b1] / p['t']:.4f}", "yes" if p["t"] < t1w[b1] else "no"])
    # break-even: size sweep (gradient MB) and batch sweep (global batch), per config and split
    with open(os.path.join(RES, "train_breakeven.csv"), "w", newline="") as fo:
        w = csv.writer(fo)
        w.writerow(["sweep", "config", "split", "speedups_in_sweep_order", "breakeven", "beyond_range_breakeven_batch (compute grows with the batch, exchange fixed)"])
        for cfg in CFG_ORDER:
            for sp in ("even", "speed"):
                xs = [4 * params(h) / 1e6 for h, _ in SIZE_SWEEP]
                ys = [min(t1[wl].values()) / predict(wl, cfg, sp, t1[wl])["t"] for wl in SIZE_SWEEP]
                w.writerow(["size@8192", cfg, sp, ";".join(f"{y:.3f}" for y in ys), describe(xs, ys, lambda x: f"{x:.1f} MB"), ""])
                for H, wls_b in BATCH_SWEEP.items():
                    xs = [b for _, b in wls_b]
                    ys = [min(t1[wl].values()) / predict(wl, cfg, sp, t1[wl])["t"] for wl in wls_b]
                    # beyond the measured batches only when the speedup is still below 1 at the largest one
                    if crossings(xs, ys) or ys[-1] >= 1:
                        beyond = ""
                    else:
                        ex = batch_breakeven_extrap(H, cfg, sp, t1)
                        beyond = "never (compute share >= best single GPU)" if ex is None else f"{ex:,.0f}"
                    w.writerow([f"batch@H{H}", cfg, sp, ";".join(f"{y:.3f}" for y in ys), describe(xs, ys, lambda x: f"{x:,.0f}"),
                                beyond])
        # like with like: 2 TITAN V in one machine against one TITAN V alone (not the decision, which uses the fastest GPU)
        for sw, wls_s, fmt, xs in (("size@8192", SIZE_SWEEP, lambda x: f"{x:.1f} MB", [4 * params(h) / 1e6 for h, _ in SIZE_SWEEP]),
                                    *((f"batch@H{H}", v, lambda x: f"{x:,.0f}", [b for _, b in v]) for H, v in BATCH_SWEEP.items())):
            ys = [t1[wl]["cuda3"] / predict(wl, "cuda3:0,1", "even", t1[wl])["t"] for wl in wls_s]
            w.writerow([sw + " vs 1 TITAN V", "cuda3:0,1", "even", ";".join(f"{y:.3f}" for y in ys), describe(xs, ys, fmt), ""])
    print(open(os.path.join(RES, "train_breakeven.csv")).read())


def load_pred():
    """the committed predictions, keyed by (H, batch, config, split)"""
    P = {}
    for r in csv.DictReader(open(os.path.join(RES, "train_pred.csv"))):
        P[(int(r["H"]), int(r["batch"]), r["config"], r["split"])] = r
    return P


def do_compare(path):
    rows = parse(path)
    P = load_pred()
    t1 = t1_table(rows)
    C = {}
    for r in rows:
        if r["phase"] == "C" and "DIFFER" not in r["check"]:
            C.setdefault((r["H"], r["B"], r["cfg"], r["split"]), []).append(r)
    runs = []
    for k, rs in C.items():
        p = P.get(k)
        if p is None:
            continue
        c = [r for r in rs if clean(r)]
        use = c or rs
        ts = [r["t"] for r in use]
        runs.append(dict(H=k[0], B=k[1], cfg=k[2], split=k[3], t=med(ts), n=len(rs), nclean=len(c),
                         spread=(max(ts) - min(ts)) / min(ts), comp=med([r["comp"] for r in use]),
                         net=med([r["net"] for r in use]), loc=med([r["loc"] for r in use]),
                         pred=float(p["pred_ms"]) * 1e-3, pcomp=float(p["comp_ms"]) * 1e-3, pnet=float(p["net_ms"]) * 1e-3,
                         ploc=float(p["local_ms"]) * 1e-3, best1=float(p["best1_ms"]) * 1e-3))
    errs = [abs(r["pred"] / r["t"] - 1) for r in runs]
    # one-vs-many: does this configuration beat the fastest single GPU? (predicted vs measured; the 1-GPU times are the
    # model's own inputs, so the comparison is against the same phase-B medians)
    dec = [(r["pred"] < r["best1"]) == (r["t"] < r["best1"]) for r in runs]
    # per workload: the model's pick among all single GPUs and all multi-GPU runs vs the measured best
    picks = []
    for wl in sorted({(r["H"], r["B"]) for r in runs}):
        cand = [("1 GPU " + h, t, t) for h, t in t1[wl].items()] + [(f"{r['cfg']} {r['split']}", r["t"], r["pred"]) for r in runs
                                                                     if (r["H"], r["B"]) == wl]
        bm, bp = min(cand, key=lambda c: c[1]), min(cand, key=lambda c: c[2])
        picks.append(dict(H=wl[0], B=wl[1], best=bm[0], chosen=bp[0], multi_right=bm[0].startswith("1 GPU") == bp[0].startswith("1 GPU"),
                          regret=bp[1] / bm[1] - 1))
    # predicted break-even: quoted from the committed file, never recomputed
    BE = {}
    for b in csv.DictReader(open(os.path.join(RES, "train_breakeven.csv"))):
        k = {"size@8192": "size_pred", "batch@H480": "batch480_pred", "batch@H2400": "batch2400_pred"}.get(b["sweep"])
        if k:
            BE.setdefault((b["config"], b["split"]), {})[k] = b["breakeven"]
    be = []
    for cfg in CFG_ORDER:
        for sp in ("even", "speed"):
            d = {(r["H"], r["B"]): r for r in runs if r["cfg"] == cfg and r["split"] == sp}
            ent = dict(cfg=cfg, split=sp)
            if all(wl in d for wl in SIZE_SWEEP):
                xs = [4 * params(h) / 1e6 for h, _ in SIZE_SWEEP]
                ent["size_meas"] = describe(xs, [d[wl]["best1"] / d[wl]["t"] for wl in SIZE_SWEEP], lambda x: f"{x:.1f} MB")
            for H, wls_b in BATCH_SWEEP.items():
                if all(wl in d for wl in wls_b):
                    xs = [b for _, b in wls_b]
                    ent[f"batch{H}_meas"] = describe(xs, [d[wl]["best1"] / d[wl]["t"] for wl in wls_b], lambda x: f"{x:,.0f}")
            ent.update(BE.get((cfg, sp), {}))
            be.append(ent)
    # like with like: 2 TITAN V in one machine against one TITAN V (phase-B median), measured and predicted
    same = []
    for wl in sorted({(r["H"], r["B"]) for r in runs}):
        r = next((r for r in runs if (r["H"], r["B"]) == wl and r["cfg"] == "cuda3:0,1" and r["split"] == "even"), None)
        if r and "cuda3" in t1.get(wl, {}):
            same.append(dict(H=wl[0], B=wl[1], meas=t1[wl]["cuda3"] / r["t"], pred=t1[wl]["cuda3"] / r["pred"]))
    # POST-HOC, not a prediction: the 2-GPU-in-one-machine cases again, with the copy between cuda3's GPUs at the rate the
    # Section 5.1 swap probe measured (report/data.json, cuda3 peer) instead of the assumed 12 GB/s. Predictions unchanged.
    peer = json.load(open(os.path.join(ROOT, "report", "data.json")))["hosts"]["cuda3"]["alpha_beta"]["peer"][1] * 1e9
    ph = []
    for r in runs:
        if r["cfg"] == "cuda3:0,1":
            ph.append(abs((r["pcomp"] + 2 * 4 * params(r["H"]) / peer) / r["t"] - 1))
    posthoc = dict(peer_gbs=peer / 1e9, mape_one=100 * statistics.mean(ph) if ph else None, n=len(ph))
    # the commit that added the prediction file shows it was committed before the phase-C runs
    from mn_analyze import prediction_commit
    pc = prediction_commit("results/multinode/train_pred.csv", "Training")
    out = dict(posthoc=posthoc, pred_commit=pc, same_type=same, model=dict(alpha=ALPHA, beta=BETA, pcie=PCIE), t1={f"{k[0]}x{k[1]}": v for k, v in t1.items()},
               runs=runs, mape=100 * statistics.mean(errs) if errs else None, n=len(runs),
               mape_size=100 * statistics.mean([abs(r["pred"] / r["t"] - 1) for r in runs if r["B"] == 8192]) if runs else None,
               decisions_right=sum(dec), decisions=len(dec), picks=picks, breakeven=be,
               checks=[r["check"] for r in rows if r["phase"] == "check"],
               phases={p: sum(1 for r in rows if r["phase"] == p) for p in ("check", "B", "C")},
               busy={p: sum(1 for r in rows if r["phase"] == p and not clean(r)) for p in ("B", "C")})
    json.dump(out, open(os.path.join(ROOT, "report", "train_data.json"), "w"), indent=1)
    print(f"runs {len(runs)}  MAPE {out['mape']}  decisions {sum(dec)}/{len(dec)}")
    for p in picks:
        print(f"  H={p['H']:6d} B={p['B']:7d} best {p['best']:45s} chosen {p['chosen']:45s} regret {p['regret'] * 100:5.1f}%")
    for r in sorted(runs, key=lambda r: (r["B"], r["H"], CFG_ORDER.index(r["cfg"]), r["split"])):
        print(f"  {r['H']:6d}x{r['B']:<7d} {r['cfg']:38s} {r['split']:5s} meas {r['t'] * 1e3:9.2f} pred {r['pred'] * 1e3:9.2f} "
              f"({(r['pred'] / r['t'] - 1) * 100:+5.0f}%) net {r['net'] * 1e3:8.2f}/{r['pnet'] * 1e3:8.2f} spread {r['spread'] * 100:3.0f}%")
    figure(out)
    return out


def figure(out):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter, FuncFormatter
    from vizstyle import setup, SLOT, SURFACE, TEXT2
    setup()
    show = [(0, SLOT[0], "o"), (1, SLOT[1], "s"), (4, SLOT[2], "^"), (7, SLOT[4], "D")]   # configs drawn (index in CFG_ORDER)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3))
    for ax, sweep, H in ((axs[0], SIZE_SWEEP, None), (axs[1], BATCH_SWEEP[2400], 2400)):
        for i, col, mk in show:
            d = {(r["H"], r["B"]): r for r in out["runs"] if r["cfg"] == CFG_ORDER[i] and r["split"] == "speed"}
            pts = [wl for wl in sweep if wl in d]
            if not pts:
                continue
            xs = [4 * params(h) / 1e6 for h, _ in pts] if H is None else [b for _, b in pts]
            ax.plot(xs, [d[wl]["best1"] / d[wl]["pred"] for wl in pts], color=col, lw=1.2, ls="--")
            ax.plot(xs, [d[wl]["best1"] / d[wl]["t"] for wl in pts], color=col, marker=mk, lw=0, label=CFG_SHORT[i],
                    markeredgecolor=SURFACE, markeredgewidth=0.8)
        ax.axhline(1, color=TEXT2, lw=0.8, ls=":")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_ylabel("speedup over the fastest single GPU")
        ax.set_xlabel("gradient size (MB), global batch 8192" if H is None else "global batch (samples), H = 2400 (10 MB gradient)")
    axs[1].set_xticks([8192, 32768, 131072, 524288]); axs[1].set_xticklabels(["8K", "32K", "128K", "512K"])
    axs[1].xaxis.set_minor_formatter(NullFormatter())
    for ax in axs:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axs[0].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=7.5, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(os.path.join(FIG, "train.png")); plt.close(fig)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "predict":
        do_predict(args[1] if len(args) > 1 else os.path.join(RES, "train.txt"))
    else:
        do_compare(args[0] if args else os.path.join(RES, "train.txt"))
