"""n-body blind test of the multi-machine model (D-021: predictions from 1-GPU runs only, committed before any timed
multi-GPU run).

The model is the one already used for PageRank (analysis/mn_analyze.py), with no new terms and no fitted factor:
  compute  = max over GPUs of  t1[type, bodies] * share  (+ copy of my slice to the host, 16 B per body at 12 GB/s)
  network  = (N-1) * (alpha + B / beta), B = bytes of the biggest machine's block (16 B per body), alpha and beta
             fitted on the network probe of results/multinode/mn_clean.txt (fit_net)
  local    = upload of every position the GPU does not own, at 12 GB/s
t1 comes from the 1-GPU calibration (phase B of multinode/mn_nbody.sh); nothing from a multi-GPU n-body run.

  python3 analysis/mn_nbody.py predict   -> results/multinode/nbody_pred.csv, nbody_breakeven.csv  (before any timed run)
  python3 analysis/mn_nbody.py           -> report/nbody_data.json, report/fig/mn_nbody.png  (measured vs the committed csv)
"""
import sys, os, csv, json, math, statistics, re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import mn_analyze as A

RES = os.path.join(ROOT, "results", "multinode")
RUNS = os.path.join(RES, "nbody.txt")
PRED = os.path.join(RES, "nbody_pred.csv")
BE = os.path.join(RES, "nbody_breakeven.csv")
OUT = os.path.join(ROOT, "report", "nbody_data.json")
FIG = os.path.join(A.FIG, "mn_nbody.png")
PCIE, BPB = 12e9, 16                                   # host<->GPU bytes/s (Table 1); bytes per body (float4)
MULTI = ["cuda3:0,1", "cuda3:0 cuda5:0", "cuda3:0,1 cuda5:0", "cuda3:0,1 cuda2:0,1", "cuda3:0 cuda2:0 cuda5:0 cuda4:0",
         "cuda3:0,1 cuda2:0,1 cuda5:0 cuda4:0,1"]          # the configurations of multinode/mn_nbody.sh
LABEL = {c: l.replace("\n", ", ") for c, l in zip(A.CFG_ORDER, A.CFG_LABEL)}


def clean(r):
    """D-021 rule (which runs count as clean): no machine of the run was busy (other users' processes under 5% SM are logged, not excluded)"""
    return "busy:" not in r["busy"]


layout = A.layout                                      # "cuda3:0,1 cuda5:0" -> (GPU hosts, machines)


def calibration(rows):
    """t1[bodies][host] = median 1-GPU step time over the clean phase-B repeats"""
    t1 = {}
    for r in rows:
        if r["phase"] == "B" and r["prog"] == "nbody" and clean(r):
            t1.setdefault(int(r["size"]), {}).setdefault(r["hosts"][0], []).append(r["t"])
    return {n: {h: statistics.median(v) for h, v in d.items()} for n, d in t1.items()}


def counts(n, s):
    """bodies of every GPU, exactly as wsplit in mn.cu cuts them"""
    acc = np.cumsum([0.0] + list(s)) / sum(s)
    c = [int(round(n * a)) for a in acc]
    c[-1] = n
    return [c[k + 1] - c[k] for k in range(len(s))]


def predict(n, hosts, machines, split, t1n, net):
    """predicted step time and its parts (the model in the module docstring)"""
    a, b = net["alpha"], net["beta"]
    N, G = len(machines), len(hosts)
    s = A.shares(hosts, split, t1n)
    nk = counts(n, s)
    comp = max(t1n[h] * sk + (BPB * v / PCIE if G > 1 else 0) for h, sk, v in zip(hosts, s, nk))
    loc = max(BPB * (n - v) / PCIE for v in nk) if G > 1 else 0.0
    ex = 0.0
    if N > 1:                                          # ring all-gather: N-1 steps, each as long as the biggest block
        blk = {}
        for h, v in zip(hosts, nk):
            blk[h] = blk.get(h, 0) + v
        ex = (N - 1) * (a + BPB * max(blk.values()) / b)
    return comp + ex + loc, dict(comp=comp, ex=ex, loc=loc)


def t1_at(t1, h, n):
    """1-GPU time at any body count: piecewise power law through the calibrated sizes (end segments extended)"""
    ns = sorted(t1)
    xs, ys = np.log(ns), np.log([t1[k][h] for k in ns])
    x = math.log(n)
    i = int(min(max(np.searchsorted(xs, x) - 1, 0), len(xs) - 2))      # segment that holds x (or the nearest end)
    return math.exp(ys[i] + (ys[i + 1] - ys[i]) * (x - xs[i]) / (xs[i + 1] - xs[i]))


def gain_at(t1, cfg, split, n, net):
    """predicted speedup over the best single GPU at any body count"""
    hosts, machines = layout(cfg)
    t1n = {h: t1_at(t1, h, n) for h in A.GPU}
    return min(t1n.values()) / predict(n, hosts, machines, split, t1n, net)[0]


def crossing(xs, gains):
    """body count where the speedup over the best single GPU first passes 1 (log-log interpolation), or None"""
    for i in range(len(xs) - 1):
        g0, g1 = gains[i], gains[i + 1]
        if g0 < 1 <= g1:
            f = math.log(g0) / (math.log(g0) - math.log(g1))
            return math.exp(math.log(xs[i]) + f * (math.log(xs[i + 1]) - math.log(xs[i])))
    return None


def net_model():
    """alpha and beta of the network, fitted on the probe runs of mn_clean.txt"""
    return A.fit_net(A.parse(os.path.join(RES, "mn_clean.txt")))


def write_predictions():
    rows = A.parse(RUNS)
    if any(r["phase"] == "C" for r in rows):
        sys.exit("results/multinode/nbody.txt already has timed multi-GPU runs: the predictions must come first")
    t1, net = calibration(rows), net_model()
    sizes = sorted(t1)
    for n in sizes:
        if set(t1[n]) != set(A.GPU):
            sys.exit(f"calibration of {n} bodies is missing a GPU type: {sorted(t1[n])}")
    print(f"network (mn_clean.txt probe): alpha {net['alpha'] * 1e6:.0f} us, beta {net['beta'] / 1e6:.1f} MB/s")
    with open(PRED, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "split", "gpus", "machines", "bodies", "pred_ms", "comp_ms", "net_ms", "local_ms",
                    "best1_ms", "best1_host", "pred_speedup", "pred_outcome"])
        for n in sizes:
            t1n = t1[n]
            b1h = min(t1n, key=t1n.get)
            for cfg in MULTI:
                hosts, machines = layout(cfg)
                for sp in ("even", "speed"):
                    p, parts = predict(n, hosts, machines, sp, t1n, net)
                    w.writerow([cfg, sp, len(hosts), len(machines), n, f"{p * 1e3:.4f}", f"{parts['comp'] * 1e3:.4f}",
                                f"{parts['ex'] * 1e3:.4f}", f"{parts['loc'] * 1e3:.4f}", f"{t1n[b1h] * 1e3:.4f}", b1h,
                                f"{t1n[b1h] / p:.3f}", "win" if p < t1n[b1h] else "lose"])
    grid = np.geomspace(sizes[0], sizes[-1], 400)
    with open(BE, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "split", "gpus", "machines", "breakeven_bodies", "note"])
        for cfg in MULTI:
            hosts, machines = layout(cfg)
            for sp in ("even", "speed"):
                g = [gain_at(t1, cfg, sp, n, net) for n in grid]
                be = crossing(list(grid), g)
                note = ("" if be else "wins at every calibrated size" if g[0] >= 1 else
                        "loses at every calibrated size" if max(g) < 1 else "no loss-to-win crossing")
                w.writerow([cfg, sp, len(hosts), len(machines), f"{be:.0f}" if be else "", note])
                print(f"  {cfg:40s} {sp:5s} break-even {f'{be:,.0f} bodies' if be else note}")
    print(f"wrote {PRED} and {BE}")


# ----------------------------------------------------------------------------- measured vs predicted
def compare():
    rows = A.parse(RUNS)
    t1 = calibration(rows)
    pred = {(r["config"], r["split"], int(r["bodies"])): r for r in csv.DictReader(open(PRED))}
    be_pred = {(r["config"], r["split"]): r for r in csv.DictReader(open(BE))}
    C = [r for r in rows if r["phase"] == "C" and r["prog"] == "nbody"]
    groups = {}
    for r in C:
        groups.setdefault((r["cfg"], r["split"], int(r["size"])), []).append(r)
    # compute time of every machine (last field of the MN line), which parse() does not keep
    mcomp = {}
    for ln in open(RUNS):
        if ln.startswith("RUN,C,") and ",MN,nbody," in ln:
            head, mn = ln.strip().split(",MN,", 1)
            f = head.split(",")
            cfg = ",".join(f[2:-3])
            mcomp.setdefault((cfg, f[-3], int(mn.split(",")[1])), []).append([float(x) for x in mn.split(",")[-1].split(";")])
    runs = []
    for (cfg, sp, n), rs in sorted(groups.items(), key=lambda k: (MULTI.index(k[0][0]), k[0][1], k[0][2])):
        use = [r for r in rs if clean(r)] or rs
        ts = [r["t"] for r in use]
        p = pred[(cfg, sp, n)]
        best1, t = min(t1[n].values()), statistics.median(ts)
        runs.append(dict(cfg=cfg, label=LABEL.get(cfg, cfg), split=sp, bodies=n, gpus=rs[0]["ngpu"], machines=rs[0]["nodes"],
                         t=t, spread=(max(ts) - min(ts)) / min(ts), nclean=sum(clean(r) for r in rs), nall=len(rs),
                         others=sorted(set(r["busy"] for r in rs)),
                         comp=statistics.median(r["comp"] for r in use), net=statistics.median(r["net"] for r in use),
                         loc=statistics.median(r["loc"] for r in use),
                         pred=float(p["pred_ms"]) * 1e-3, pcomp=float(p["comp_ms"]) * 1e-3, pnet=float(p["net_ms"]) * 1e-3,
                         ploc=float(p["local_ms"]) * 1e-3, best1=best1, speedup=best1 / t,
                         pred_speedup=float(p["pred_speedup"]), win=t < best1, pred_win=p["pred_outcome"] == "win",
                         machine_names=rs[0]["machines"], gpu_hosts=rs[0]["hosts"], gpu_bodies=counts(n, rs[0]["w"]),
                         machine_comp=[statistics.median(m[j] for m in mcomp[(cfg, sp, n)]) * 1e-3
                                       for j in range(rs[0]["nodes"])]))
    errs = [abs(r["pred"] / r["t"] - 1) for r in runs]
    # break-even measured: where the measured speedup over the best single GPU first passes 1
    be = []
    for (cfg, sp), bp in be_pred.items():
        rs = sorted([r for r in runs if r["cfg"] == cfg and r["split"] == sp], key=lambda r: r["bodies"])
        if not rs:
            continue
        m = crossing([r["bodies"] for r in rs], [r["speedup"] for r in rs])
        note = "" if m else ("wins at every timed size" if all(r["win"] for r in rs) else
                             "loses at every timed size" if not any(r["win"] for r in rs) else "no loss-to-win crossing")
        be.append(dict(cfg=cfg, label=LABEL.get(cfg, cfg), split=sp, pred=float(bp["breakeven_bodies"]) if bp["breakeven_bodies"] else None,
                       pred_note=bp["note"], meas=m, meas_note=note))
    # one GPU or many: per size, the model's pick among all single GPUs and all timed configurations vs the measured best
    dec = []
    for n in sorted(set(r["bodies"] for r in runs)):
        cands = [("1 GPU " + A.GPU[h], t, t) for h, t in t1[n].items()]
        cands += [(f"{r['label']} {r['split']}", r["t"], r["pred"]) for r in runs if r["bodies"] == n]
        bm, bp = min(cands, key=lambda c: c[1]), min(cands, key=lambda c: c[2])
        dec.append(dict(bodies=n, best=bm[0], chosen=bp[0], same=bm[0] == bp[0], regret=bp[1] / bm[1] - 1,
                        multi_right=bm[0].startswith("1 GPU") == bp[0].startswith("1 GPU")))
    out = dict(t1={str(n): v for n, v in t1.items()}, runs=runs, breakeven=be, decisions=dec,
               mape=100 * statistics.mean(errs) if errs else None, n=len(errs),
               mape_cfg={c: 100 * statistics.mean(abs(r["pred"] / r["t"] - 1) for r in runs if r["cfg"] == c)
                         for c in MULTI if any(r["cfg"] == c for r in runs)},
               outcome_right=sum(r["win"] == r["pred_win"] for r in runs), outcome_n=len(runs))
    nm = net_model()
    out["net"] = dict(alpha=nm["alpha"], beta=nm["beta"])
    # runs that started with another user's process under 5% SM (allowed by the D-021 clean-run rule): how far from their clean repeats
    Bn = [r for r in rows if r["phase"] == "B" and r["prog"] == "nbody"]
    idle = []
    for r in [r for r in Bn if r["busy"] != "none"]:
        rest = [o["t"] for o in Bn if o is not r and o["hosts"] == r["hosts"] and o["size"] == r["size"] and o["busy"] == "none"]
        idle.append(dict(host=r["hosts"][0], bodies=int(r["size"]), others=r["busy"], dev=r["t"] / statistics.median(rest) - 1))
    out["others"] = dict(timed_with_others=sum(r["busy"] != "none" for r in C), timed=len(C),
                         calib_with_others=idle, calib=len(Bn))
    # the commit that added the prediction file shows it was committed before the timed runs
    out["pred_commit"] = A.prediction_commit(PRED, "n-body")
    chk = [l for l in open(os.path.join(RES, "nbody_check.txt")) if l.startswith("MN,")]
    dx = [float(re.search(r"cpu_dx=([0-9.e+-]+)", l).group(1)) for l in chk]
    out["check"] = dict(bodies=int(chk[0].split(",")[2]), runs=len(chk), dx=max(dx),
                        ok=all("(OK)" in l for l in chk))
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"MAPE {out['mape']:.1f}% over {out['n']} runs; win/lose right {out['outcome_right']}/{out['outcome_n']}")
    for r in runs:
        print(f"  {r['cfg']:40s} {r['split']:5s} {r['bodies']:7d}  meas {r['t'] * 1e3:8.2f} ms  pred {r['pred'] * 1e3:8.2f} "
              f"({(r['pred'] / r['t'] - 1) * 100:+4.0f}%)  speedup {r['speedup']:5.2f} (pred {r['pred_speedup']:5.2f})  "
              f"net {r['net'] * 1e3:6.2f}/{r['pnet'] * 1e3:6.2f}  spread {r['spread'] * 100:3.0f}%  clean {r['nclean']}/{r['nall']}")
    for b in be:
        print(f"  break-even {b['cfg']:40s} {b['split']:5s} pred {b['pred'] or b['pred_note']}  meas {b['meas'] or b['meas_note']}")
    for d in dec:
        print(f"  {d['bodies']:7d}: best {d['best']}; model picks {d['chosen']} (regret {d['regret'] * 100:.0f}%)")
    figure(out)
    return out


def figure(out):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullFormatter
    from vizstyle import setup, SLOT, SURFACE, TEXT2
    setup()
    show = [c for c in ("cuda3:0,1", "cuda3:0 cuda5:0", "cuda3:0 cuda2:0 cuda5:0 cuda4:0", "cuda3:0,1 cuda2:0,1 cuda5:0 cuda4:0,1")
            if any(r["cfg"] == c for r in out["runs"])]
    pred = list(csv.DictReader(open(PRED)))
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    for i, c in enumerate(show):
        p = sorted([r for r in pred if r["config"] == c and r["split"] == "speed"], key=lambda r: int(r["bodies"]))
        ax.plot([int(r["bodies"]) for r in p], [float(r["pred_speedup"]) for r in p], color=SLOT[i], lw=1.5, ls="--")
        m = sorted([r for r in out["runs"] if r["cfg"] == c and r["split"] == "speed"], key=lambda r: r["bodies"])
        ax.plot([r["bodies"] for r in m], [r["speedup"] for r in m], color=SLOT[i], marker="osD^"[i], ls="none",
                markeredgecolor=SURFACE, markeredgewidth=0.8, label=LABEL.get(c, c))
    ax.axhline(1, color=TEXT2, lw=0.8)
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xlabel("bodies"); ax.set_ylabel("speedup over the fastest single GPU")
    ns = sorted(set(int(r["bodies"]) for r in pred))
    ax.set_xticks(ns); ax.set_xticklabels([f"{n // 1024}K" for n in ns]); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_yticks([0.05, 0.1, 0.2, 0.5, 1, 2, 4]); ax.set_yticklabels(["0.05", "0.1", "0.2", "0.5", "1", "2", "4"])
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5), title="markers: measured\ndashed: prediction", title_fontsize=7)
    fig.savefig(FIG); plt.close(fig)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "predict":
        write_predictions()
    else:
        compare()
