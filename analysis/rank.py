"""Rank tool: every CIMS GPU setup for one job, ranked by the model's predicted time per step.

  python3 analysis/rank.py <program> <size> [--machines cuda2,cuda3,...] [--bw Mbit/s] [--split even|speed|model]
      program mc (size 512), heat (16384 or 4096), pr (graph: rmat20_ef256, rmat20_ef64, rmat22, lj),
      train (size = H, --batch B, default 8192), nbody (bodies, calibrated range 8192 to 262144)
  python3 analysis/rank.py <name> <label> --t1 cuda2=..,cuda3=..,cuda4=..,cuda5=.. --bytes B --pattern none|halo|allgather|allreduce
      a program we never ran: ms per step on one GPU of each type, and the bytes of its exchange per step
  python3 analysis/rank.py validate
      predicted ranking against the measured ranking for every measured workload -> report/rank_data.json
  python3 analysis/rank.py machines
      the machine cards of scripts/score_machine.sh (results/machines/<host>.json) as a short table (D-023: one-command machine cards)

Split score (D-023: a quick pay-off test next to the full prediction): S = 1-GPU time per step of the setup's fastest GPU / predicted exchange + local copies per step.
N equal GPUs with an even split pay only if S > N/(N-1) (T1/N + X < T1); exact only for that case, otherwise the
full prediction decides.

A setup is a set of GPUs: on each machine none, one or all of its GPUs (cuda2, cuda3, cuda4 have 2, cuda5 has 1),
written in the machine order of the measured runs (cuda3, cuda2, cuda5, cuda4), so 53 setups with all four machines.
The predicted times are the existing models, called, not copied:
  mc, heat, pr   analysis/mn_analyze.py predict, t1 = phase B of results/multinode/mn_clean.txt, network fit_net on it
  train          analysis/mn_train.py predict (alpha 470 us, beta 111.4 MB/s as committed), t1 = phase B of train.txt
  nbody          analysis/mn_nbody.py predict, t1 = phase B of nbody.txt (between calibrated sizes: mn_nbody.t1_at)
  new program    the same terms, chosen by --pattern (see generic below)
The time of a single GPU is its measured 1-GPU median, the model's own input.
"""
import sys, os, argparse, itertools, statistics, json, contextlib, csv
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(ROOT, "results", "multinode")
OUT = os.path.join(ROOT, "report", "rank_data.json")
sys.path.insert(0, HERE)
import mn_analyze as A
import mn_train as TR
import mn_nbody as NB

ORDER = ["cuda3", "cuda2", "cuda5", "cuda4"]           # machine order of every measured configuration (A.CFG_ORDER)
NGPU = {"cuda2": 2, "cuda3": 2, "cuda4": 2, "cuda5": 1}
BAND = 0.05                                            # verdict: within 5% of the fastest single GPU counts as "same"
PROGS = ("mc", "heat", "pr", "train", "nbody")


def setups(machines=ORDER):
    """every setup on these machines: 0, 1 or all GPUs of each machine, at least one GPU in all"""
    ms = [m for m in ORDER if m in machines]
    out = []
    for k in itertools.product(*[range(NGPU[m] + 1) for m in ms]):
        if sum(k):
            out.append(" ".join(f"{m}:{','.join(str(i) for i in range(n))}" for m, n in zip(ms, k) if n))
    return out


def layout(cfg):
    return NB.layout(cfg)                              # (host of every GPU, ring of machines)


# ----------------------------------------------------------------------------- jobs
_CACHE = {}


def rows(name, parser):
    if name not in _CACHE:
        _CACHE[name] = parser(os.path.join(RES, name))
    return _CACHE[name]


def net_fit():
    if "net" not in _CACHE:
        _CACHE["net"] = A.fit_net(rows("mn_clean.txt", A.parse))   # 470 us, 111.4 MB/s (report/mn_data.json)
    return _CACHE["net"]


def t1_mn(wl):
    """1-GPU medians of one mn_clean.txt workload, exactly as mn_analyze.main takes them"""
    B = [r for r in rows("mn_clean.txt", A.parse) if r["phase"] == "B" and (r["prog"], r["size"]) == wl]
    return {h: A.pick([r for r in B if r["hosts"][0] == h])[0] for h in A.GPU if any(r["hosts"][0] == h for r in B)}


@contextlib.contextmanager
def train_beta(beta):
    """mn_train.predict reads its module constant BETA; a --bw run swaps it for the call and puts it back"""
    old = TR.BETA
    TR.BETA = beta if beta else old
    try:
        yield
    finally:
        TR.BETA = old


def generic(hosts, machines, split, t1w, net, nbytes, pattern):
    """a program we never ran: the terms the measured programs use, picked by its exchange pattern (B = --bytes)
      none       a small result sum per step, as Monte Carlo: (N-1) alpha
      halo       B = one boundary row, as heat: a + B/b on 2 machines, 2 (a + B/b) on more; 2 GPUs in a machine swap
                 rows at 6 GB/s plus 10 us
      allgather  B = the whole state every GPU needs each step, as n-body: copy my slice to the host and the rest back
                 at 12 GB/s, ring all-gather (N-1)(a + biggest machine block / b)
      allreduce  B = the gradient, as training: 2 B / 12 GB/s for 2 GPUs in a machine, another 2 B / 12 GB/s across
                 machines, ring all-reduce 2(N-1)(a + B / (N b))"""
    a, b = net["alpha"], net["beta"]
    N, G = len(machines), len(hosts)
    s = A.shares(hosts, split, t1w)
    comp = max(t1w[h] * sk for h, sk in zip(hosts, s))
    ex = loc = 0.0
    if pattern == "none":
        ex = (N - 1) * a
    elif pattern == "halo":
        if N > 1:
            ex = a + nbytes / b if N == 2 else 2 * (a + nbytes / b)
        if G > N:
            loc = 2 * (10e-6 + nbytes / 6e9)
    elif pattern == "allgather":
        if G > 1:
            comp = max(t1w[h] * sk + nbytes * sk / A.PCIE for h, sk in zip(hosts, s))
            loc = max(nbytes * (1 - sk) / A.PCIE for sk in s)
        if N > 1:
            blk = {}
            for h, sk in zip(hosts, s):
                blk[h] = blk.get(h, 0) + sk
            ex = (N - 1) * (a + nbytes * max(blk.values()) / b)
    elif pattern == "allreduce":
        for m in machines:
            loc = max(loc, (2 * nbytes / A.PCIE if hosts.count(m) > 1 else 0) + (2 * nbytes / A.PCIE if N > 1 else 0))
        ex = 2 * (N - 1) * (a + nbytes / (N * b)) if N > 1 else 0.0
    else:
        raise ValueError(pattern)
    return comp + ex + loc, dict(comp=comp, ex=ex, loc=loc)


class Job:
    """t1: seconds per step on one GPU of each type; pred(cfg, split, beta) -> seconds per step"""

    def __init__(self, prog, size, batch=8192, t1=None, nbytes=None, pattern=None):
        self.prog, self.size, self.note = prog, size, ""
        if t1 is not None:                                       # a new program
            self.kind, self.t1, self.nbytes, self.pattern = "new", t1, nbytes, pattern
            self.name = f"{prog} {size} ({pattern}, {nbytes:,.0f} bytes)"
        elif prog in ("mc", "heat", "pr"):
            if prog == "pr" and not size.endswith(".bin"):
                size += ".bin"
            self.kind, self.wl = "mn", (prog, size)
            if self.wl not in A.WL_ORDER:
                sys.exit(f"{prog} {size}: no 1-GPU calibration; measured: "
                         + ", ".join(f"{p} {s}" for p, s in A.WL_ORDER) + ". Use --t1 for anything else.")
            self.t1, self.name = t1_mn(self.wl), A.WL_NAME[self.wl]
        elif prog == "train":
            self.kind, self.wl = "train", (int(size), int(batch))
            T = TR.t1_table(rows("train.txt", TR.parse))
            if self.wl not in T:
                sys.exit(f"train H={size} batch={batch}: no 1-GPU calibration; measured: "
                         + ", ".join(f"H={h} batch={b}" for h, b in sorted(T)) + ". Use --t1 for anything else.")
            self.t1, self.name = T[self.wl], f"Training, H = {size}, global batch {int(batch):,}"
        elif prog == "nbody":
            self.kind, self.n = "nbody", int(size)
            cal = NB.calibration(rows("nbody.txt", A.parse))
            if self.n in cal:
                self.t1 = cal[self.n]
            elif min(cal) < self.n < max(cal):
                self.t1 = {h: NB.t1_at(cal, h, self.n) for h in A.GPU}          # mn_nbody.py: power law between sizes
                self.note = "1-GPU times interpolated between the calibrated sizes (mn_nbody.t1_at), not measured"
            else:
                sys.exit(f"nbody {size}: outside the calibrated range {min(cal)} to {max(cal)} bodies; use --t1")
            self.name = f"n-body, {self.n:,} bodies"
        else:
            sys.exit(f"unknown program {prog}: use one of {', '.join(PROGS)}, or give --t1, --bytes and --pattern")

    def pred(self, cfg, split="speed", beta=None):
        return self.parts(cfg, split, beta)["t"]

    def parts(self, cfg, split="speed", beta=None):
        """predicted step time t, its exchange + local-copy part x (each model's own terms), and the shares"""
        hosts, machines = layout(cfg)
        missing = [h for h in set(hosts) if h not in self.t1]
        if missing:
            raise KeyError(f"no 1-GPU time for {missing}")
        if len(hosts) == 1:
            return dict(t=self.t1[hosts[0]], x=0.0, shares=[1.0])   # one GPU: the measured median itself
        net = dict(net_fit(), beta=beta) if beta else net_fit()
        if split == "model":
            if self.kind != "mn":
                sys.exit("--split model exists only for mc, heat and pr (mn_analyze.model_split, D-018: cut points chosen by a search on the model)")
            split = A.model_split(self.wl, hosts, machines, self.t1, net)[0]
        if self.kind == "mn":
            t, p = A.predict(self.wl, hosts, machines, split, self.t1, net)
        elif self.kind == "train":
            with train_beta(beta):
                q = TR.predict(self.wl, cfg, split, self.t1)
            t, p = q["t"], dict(ex=q["net"], loc=q["loc"])
        elif self.kind == "nbody":
            t, p = NB.predict(self.n, hosts, machines, split, self.t1, net)
        else:
            t, p = generic(hosts, machines, split, self.t1, net, self.nbytes, self.pattern)
        return dict(t=t, x=p["ex"] + p["loc"], shares=A.shares(hosts, split, self.t1))

    def split_score(self, cfg, split="speed", beta=None):   # D-023: S and the N/(N-1) rule for equal GPUs
        """S = 1-GPU time of the setup's fastest GPU / predicted exchange + local copies per step, and whether the
        rule 'N equal GPUs, even split: pays only if S > N/(N-1)' applies to this setup exactly"""
        hosts, _ = layout(cfg)
        q = self.parts(cfg, split, beta)
        if len(hosts) == 1:
            return None, None
        S = min(self.t1[h] for h in hosts) / q["x"] if q["x"] > 0 else float("inf")
        exact = len(set(hosts)) == 1 and max(q["shares"]) - min(q["shares"]) < 1e-9
        return S, exact


# ----------------------------------------------------------------------------- measured medians
def measured(job):
    """{(config, split): median seconds per step} of the timed multi-GPU runs, with each analysis's own rule for
    disturbed repeats; single GPUs are added as (config, 'even') with their 1-GPU medians"""
    m = {}
    if job.kind == "mn":
        C = {}
        for r in rows("mn_clean.txt", A.parse):
            if r["phase"] == "C" and (r["prog"], r["size"]) == job.wl:
                C.setdefault((r["cfg"], r["split"]), []).append(r)
        m = {k: A.pick(rs)[0] for k, rs in C.items()}
    elif job.kind == "train":
        C = {}
        for r in rows("train.txt", TR.parse):
            if r["phase"] == "C" and "DIFFER" not in r["check"] and (r["H"], r["B"]) == job.wl:
                C.setdefault((r["cfg"], r["split"]), []).append(r)
        m = {k: TR.med([r["t"] for r in ([r for r in rs if TR.clean(r)] or rs)]) for k, rs in C.items()}
    elif job.kind == "nbody":
        C = {}
        for r in rows("nbody.txt", A.parse):
            if r["phase"] == "C" and r["prog"] == "nbody" and int(r["size"]) == job.n:
                C.setdefault((r["cfg"], r["split"]), []).append(r)
        m = {k: statistics.median(r["t"] for r in ([r for r in rs if NB.clean(r)] or rs)) for k, rs in C.items()}
    if job.kind != "new" and not job.note:
        for h, t in job.t1.items():
            m[(f"{h}:0", "even")] = t
    return m


# ----------------------------------------------------------------------------- the ranked list
def rank(job, machines=ORDER, split="speed", beta=None):
    res = []
    for cfg in setups(machines):
        hosts, ms = layout(cfg)
        S, exact = job.split_score(cfg, split, beta)
        res.append(dict(cfg=cfg, gpus=len(hosts), machines=len(ms), pred=job.pred(cfg, split, beta), S=S, S_exact=exact,
                        S_need=len(hosts) / (len(hosts) - 1) if len(hosts) > 1 else None))
    res.sort(key=lambda r: r["pred"])
    singles = [r for r in res if r["gpus"] == 1]
    base = min(singles, key=lambda r: r["pred"])
    meas = measured(job) if beta is None else {}
    for i, r in enumerate(res):
        r["rank"], r["speedup"] = i + 1, base["pred"] / r["pred"]
        r["verdict"] = ("baseline" if r is base else "faster" if r["speedup"] > 1 + BAND else
                        "slower" if r["speedup"] < 1 - BAND else "same")
        sp = "even" if r["gpus"] == 1 else split
        r["meas"] = meas.get((r["cfg"], sp))
    return res, base


def fmt_ms(x):
    return "-" if x is None else f"{x * 1e3:.3f}" if x * 1e3 < 10 else f"{x * 1e3:.2f}" if x * 1e3 < 1000 else f"{x * 1e3:,.0f}"


def show(job, res, base, split, beta, top=None):
    lines = [f"{job.name}: {len(res)} setups ranked by predicted time per step "
             f"({'equal' if split == 'even' else 'speed-weighted' if split == 'speed' else 'model-guided'} split, "
             + (f"link {beta * 8 / 1e6:.0f} Mbit/s" if beta else f"measured link {net_fit()['beta'] * 8 / 1e6:.0f} Mbit/s") + ")",
             f"speedup is against the fastest single GPU, {A.GPU[base['cfg'].split(':')[0]]} ({fmt_ms(base['pred'])} ms); "
             f"verdict 'same' = within {BAND * 100:.0f}%"]
    if job.note:
        lines.append("note: " + job.note)
    lines.append(f"{'rank':>4}  {'setup':40s} {'GPUs':>4} {'mach':>4} {'pred ms':>9} {'speedup':>7}  {'verdict':8s} "
                 f"{'measured ms':>11} {'S':>8} {'N/(N-1)':>7}")
    for r in res[:top] if top else res:
        sc = "-" if r["S"] is None else "inf" if r["S"] == float("inf") else f"{r['S']:.3g}"
        need = "-" if r["S_need"] is None else f"{r['S_need']:.2f}" + ("" if r["S_exact"] else "*")
        lines.append(f"{r['rank']:4d}  {r['cfg']:40s} {r['gpus']:4d} {r['machines']:4d} {fmt_ms(r['pred']):>9} "
                     f"{r['speedup']:7.2f}  {r['verdict']:8s} {fmt_ms(r['meas']):>11} {sc:>8} {need:>7}")
    if top and len(res) > top:
        lines.append(f"  ... {len(res) - top} more")
    lines.append("S (split score) = 1-GPU time per step of the setup's fastest GPU / predicted exchange + local copies per "
                 "step. N equal GPUs with an even split pay only if S > N/(N-1). The rule is exact only for equal GPUs and "
                 "an even split (* = not that case: mixed GPU types or unequal shares); otherwise the full prediction "
                 "(pred ms) decides.")
    if beta is None and job.kind != "new":
        lines.append("measured: median step time where that setup and split was run (- = NOT MEASURED)")
    elif beta is not None:
        lines.append("measured times are not shown for a link speed other than the measured one")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- validation
def spearman(x, y):
    """Spearman rank correlation, ties get their average rank"""
    def rk(v):
        v = np.asarray(v, float); o = np.argsort(v, kind="stable"); r = np.empty(len(v)); r[o] = np.arange(len(v))
        for u in np.unique(v):
            i = v == u; r[i] = r[i].mean()
        return r
    return float(np.corrcoef(rk(x), rk(y))[0, 1])


def committed():
    """the predictions already in the analysis: report/mn_data.json, train_pred.csv, nbody_pred.csv"""
    P = {}
    mn = json.load(open(os.path.join(ROOT, "report", "mn_data.json")))
    for k, w in mn["wl"].items():
        for r in w["runs"]:
            P[(k, r["cfg"], r["split"])] = r["pred"]
    for r in csv.DictReader(open(os.path.join(RES, "train_pred.csv"))):
        P[(f"train|{r['H']}x{r['batch']}", r["config"], r["split"])] = float(r["pred_ms"]) * 1e-3
    for r in csv.DictReader(open(os.path.join(RES, "nbody_pred.csv"))):
        P[(f"nbody|{r['bodies']}", r["config"], r["split"])] = float(r["pred_ms"]) * 1e-3
    return P


def jobs_measured():
    out = [(f"{p}|{s}", Job(p, s)) for p, s in A.WL_ORDER]
    wls = sorted({(r["H"], r["B"]) for r in rows("train.txt", TR.parse) if r["phase"] == "C"}, key=lambda w: (w[1], w[0]))
    out += [(f"train|{h}x{b}", Job("train", str(h), b)) for h, b in wls]
    ns = sorted({int(r["size"]) for r in rows("nbody.txt", A.parse) if r["phase"] == "C" and r["prog"] == "nbody"})
    out += [(f"nbody|{n}", Job("nbody", str(n))) for n in ns]
    return out


def same_shares(job, x, y):
    hosts = layout(x["cfg"])[0]
    return np.allclose(A.shares(hosts, x["split"], job.t1), A.shares(hosts, y["split"], job.t1))


def validate():
    P = committed()
    checks, res, rule = [], [], []
    for key, job in jobs_measured():
        meas = measured(job)
        cands = []
        for (cfg, sp), t in meas.items():
            p = job.pred(cfg, sp)
            if len(layout(cfg)[0]) > 1:
                c = P.get((key, cfg, sp))
                checks.append(dict(wl=key, cfg=cfg, split=sp, tool=p, committed=c,
                                   rel=None if c is None else abs(p / c - 1)))
            cands.append(dict(cfg=cfg, split=sp, t=t, pred=p))
        bm = min(cands, key=lambda c: c["t"]); bp = min(cands, key=lambda c: c["pred"])
        multi = [c for c in cands if len(layout(c["cfg"])[0]) > 1]
        res.append(dict(wl=key, name=job.name, prog=job.prog, n=len(cands), nmulti=len(multi),
                        best=f"{bm['cfg']} {bm['split']}", chosen=f"{bp['cfg']} {bp['split']}",
                        top1=(bm["cfg"], bm["split"]) == (bp["cfg"], bp["split"]),
                        # on GPUs of one type (cuda3:0,1) both splits give equal shares: the same run, twice
                        top1_shares=bm["cfg"] == bp["cfg"] and same_shares(job, bm, bp),
                        top1_setup=bm["cfg"] == bp["cfg"],
                        rho=spearman([c["t"] for c in cands], [c["pred"] for c in cands]),
                        rho_multi=spearman([c["t"] for c in multi], [c["pred"] for c in multi]),
                        regret=bp["t"] / bm["t"] - 1, best_t=bm["t"], chosen_t=bp["t"],
                        multi_right=(len(layout(bm["cfg"])[0]) > 1) == (len(layout(bp["cfg"])[0]) > 1)))
        # split score of the measured best setup that spans machines (D-023: does S agree with what was measured)
        mm = [c for c in cands if len(layout(c["cfg"])[1]) > 1]
        if mm:
            b = min(mm, key=lambda c: c["t"]); S, exact = job.split_score(b["cfg"], b["split"]); G = len(layout(b["cfg"])[0])
            res[-1]["best_multi_machine"] = dict(cfg=b["cfg"], split=b["split"], gpus=G, machines=len(layout(b["cfg"])[1]),
                                                 S=S, need=G / (G - 1), rule_exact=exact, t=b["t"], pred=b["pred"],
                                                 speedup=min(job.t1.values()) / b["t"], pred_speedup=min(job.t1.values()) / b["pred"])
        # the rule where it is exact (one GPU type, equal shares): against the full model on all setups, and against the
        # measurement where that setup was run
        for cfg in setups():
            hosts = layout(cfg)[0]
            if len(hosts) < 2 or len(set(hosts)) > 1:
                continue
            S, exact = job.split_score(cfg, "even")
            t1 = job.t1[hosts[0]]; need = len(hosts) / (len(hosts) - 1)
            rule.append(dict(wl=key, cfg=cfg, S=S, need=need, rule_pays=S > need, model_pays=job.pred(cfg, "even") < t1,
                             meas_pays=None if (cfg, "even") not in meas else meas[(cfg, "even")] < t1))
    worst = max((c for c in checks if c["rel"] is not None), key=lambda c: c["rel"])
    nomatch = [c for c in checks if c["committed"] is None]
    summ = dict(workloads=len(res), top1=sum(r["top1"] for r in res), top1_shares=sum(r["top1_shares"] for r in res), top1_setup=sum(r["top1_setup"] for r in res),
                multi_right=sum(r["multi_right"] for r in res),
                rho_median=statistics.median(r["rho"] for r in res), rho_min=min(r["rho"] for r in res),
                rho_multi_median=statistics.median(r["rho_multi"] for r in res),
                regret_median=statistics.median(r["regret"] for r in res), regret_max=max(r["regret"] for r in res),
                within5=sum(r["regret"] <= 0.05 for r in res),
                checked=len(checks), check_max_rel=worst["rel"], check_worst=worst, check_missing=len(nomatch),
                rule_n=len(rule), rule_model_agree=sum(r["rule_pays"] == r["model_pays"] for r in rule),
                rule_meas_n=sum(r["meas_pays"] is not None for r in rule),
                rule_meas_agree=sum(r["rule_pays"] == r["meas_pays"] for r in rule if r["meas_pays"] is not None))
    # the new-program path fed with a measured program's own t1 and bytes must give that program's model (pr excepted:
    # its model adds exact vertex cuts (D-015: each GPU's vertex count from the graph) and the busiest-warp path
    # (D-007: hub vertices form a serial part that a second GPU cannot shorten))
    gen = {}
    for key, job, pat, nb in [("mc|512", Job("mc", "512"), "none", 0.0),
                              ("heat|16384", Job("heat", "16384"), "halo", 4 * 16384),
                              ("heat|4096", Job("heat", "4096"), "halo", 4 * 4096),
                              ("nbody|65536", Job("nbody", "65536"), "allgather", NB.BPB * 65536),
                              ("train|2400x8192", Job("train", "2400", 8192), "allreduce", 4 * TR.params(2400))]:
        g = Job(job.prog, job.size, t1=job.t1, nbytes=nb, pattern=pat)
        gen[key] = dict(pattern=pat, bytes=nb, max_rel=max(abs(g.pred(c, sp) / job.pred(c, sp) - 1)
                                                         for c in setups() for sp in ("even", "speed")))
    ex_job = Job("train", "2400", 524288)
    out = dict(summary=summ, workloads=res, checks=checks, band=BAND, generic=gen, rule=rule,
               example=dict(cmd="python3 analysis/rank.py train 2400 --batch 524288", name=ex_job.name),
               setups=len(setups()), never_run=min(len(setups()) - len({c for c, _ in measured(j)}) for _, j in jobs_measured()))
    exr, exb = rank(ex_job)
    out["example"].update(rows=[{k: r[k] for k in ("rank", "cfg", "gpus", "machines", "pred", "speedup", "verdict", "meas")}
                                for r in exr], base=exb["cfg"])
    json.dump(out, open(OUT, "w"), indent=1)
    print(f"tool vs committed predictions: {len(checks)} measured multi-GPU cases, largest difference "
          f"{worst['rel'] * 100:.4f}% ({worst['wl']} {worst['cfg']} {worst['split']}), {len(nomatch)} without a committed value")
    print(f"{summ['workloads']} workloads: top-1 exact {summ['top1']}, same setup and shares {summ['top1_shares']}, same setup {summ['top1_setup']}, one-vs-many right "
          f"{summ['multi_right']}; Spearman median {summ['rho_median']:.3f} (min {summ['rho_min']:.3f}, multi-GPU only "
          f"median {summ['rho_multi_median']:.3f}); regret median {summ['regret_median'] * 100:.1f}%, "
          f"max {summ['regret_max'] * 100:.1f}%, within 5% in {summ['within5']}")
    for r in res:
        print(f"  {r['wl']:24s} n={r['n']:2d} rho {r['rho']:6.3f} (multi {r['rho_multi']:6.3f})  "
              f"{'OK  ' if r['top1'] else 'same' if r['top1_shares'] else 'MISS'} regret {r['regret'] * 100:5.1f}%  best {r['best']:44s} model {r['chosen']}")
    print(f"split-score rule on one-type setups, even split: agrees with the full model in {summ['rule_model_agree']} of "
          f"{summ['rule_n']}, with the measurement in {summ['rule_meas_agree']} of {summ['rule_meas_n']}")
    for r in [r for r in rule if r["rule_pays"] != r["model_pays"]]:
        print(f"  rule and model differ: {r['wl']} {r['cfg']} S {r['S']:.3g} vs {r['need']:.2f}")
    for r in [r for r in rule if r["meas_pays"] is not None and r["rule_pays"] != r["meas_pays"]]:
        print(f"  rule and measurement differ: {r['wl']} {r['cfg']} S {r['S']:.3g} vs {r['need']:.2f}")
    for w in res:
        b = w.get("best_multi_machine")
        if b:
            print(f"  {w['wl']:24s} best across machines {b['cfg']:40s} {b['split']:5s} S {b['S']:8.3g} (N/(N-1) {b['need']:.2f}) "
                  f"speedup {b['speedup']:.2f} (pred {b['pred_speedup']:.2f})")
    for k, g in gen.items():
        print(f"  new-program path, {g['pattern']:9s} with the bytes of {k:16s}: largest difference {g['max_rel'] * 100:.3f}% over all setups")
    print(f"wrote {OUT}")
    return out


# ----------------------------------------------------------------------------- machine cards (D-023: GPUs, topology, CPU, probes)
def machines():
    """the machine cards of scripts/score_machine.sh (results/machines/<host>.json) as a short table"""
    d = os.path.join(ROOT, "results", "machines")
    cards = {h: json.load(open(os.path.join(d, h + ".json"))) for h in sorted(NGPU) if os.path.exists(os.path.join(d, h + ".json"))}
    def f(x, fmt="{:.1f}"):
        return "-" if x is None else fmt.format(x)
    lines = [f"{'host':5s} {'GPUs':24s} {'cc':>4} {'SMs':>4} {'mem GB':>6} {'stream GB/s':>11} {'H2D GB/s':>8} "
             f"{'GPU-GPU':>8} {'GPU link':>8} {'P2P':>4}  {'CPU':30s} {'date':10s}"]
    for h in sorted(NGPU):
        c = cards.get(h)
        if not c:
            lines.append(f"{h:5s} NOT MEASURED (run bash scripts/score_machine.sh on {h})")
            continue
        g, m, t = c["gpus"], c["measured"], c["topology"]
        g2g = max((v["GBs"] for v in (m["gpu_to_gpu"] or {}).values()), default=None)
        h2d = min((x["h2d_GBs"] for x in m["host_link"] or []), default=None)
        model = (c["cpu"]["model"] or "-").replace("Intel(R) Xeon(R) ", "Xeon ").replace("CPU ", "")
        cpu = f"{c['cpu']['sockets']:.0f} x {model}" if c["cpu"]["sockets"] else model
        lines.append(f"{h:5s} {f'{len(g)} x ' + g[0]['name'].replace('NVIDIA ', '').replace('GeForce ', ''):24s} "
                     f"{g[0]['compute_capability']:>4} {g[0]['sms'] or '-':>4} {g[0]['memory_MiB'] / 1024:6.1f} "
                     f"{f((m['device'] or {}).get('stream_GBs')):>11} {f(h2d):>8} {f(g2g):>8} {t['gpu0_gpu1_link'] or '-':>8} "
                     f"{'-' if t['p2p'] is None else 'yes' if t['p2p'] else 'no':>4}  {cpu[:30]:30s} {c['date'][:10]:10s}")
    n = next(iter(cards.values()), {}).get("network")
    if n:
        lines.append(f"network between machines: alpha {n['alpha_us']} us per ring step, beta {n['beta_MBs']} MB/s "
                     f"({n['Mbit_s']} Mbit/s), one fit for all machines ({n['source'].split(':')[0]})")
    lines.append("stream: devprobe triad on GPU0; H2D: linktest, slower GPU; GPU-GPU: best linktest path, 256 MB; "
                 "GPU link: nvidia-smi topo (SYS = across CPU sockets, PHB = same socket)")
    return "\n".join(lines)


# ----------------------------------------------------------------------------- command line
def parse_t1(s):
    d = {}
    for kv in s.split(","):
        h, v = kv.split("=")
        if h not in A.GPU:
            sys.exit(f"--t1: unknown machine {h}")
        d[h] = float(v) * 1e-3
    return d


def main(argv):
    if argv[:1] == ["validate"]:
        return validate()
    if argv[:1] == ["machines"]:
        return print(machines())
    ap = argparse.ArgumentParser(description="Rank every CIMS GPU setup for one job by predicted time per step.")
    ap.add_argument("program"); ap.add_argument("size")
    ap.add_argument("--machines", default=",".join(ORDER), help="comma list of cuda2..cuda5 (default all)")
    ap.add_argument("--bw", type=float, help="machine-to-machine link in Mbit/s (default: the measured fit)")
    ap.add_argument("--split", default="speed", choices=("even", "speed", "model"))
    ap.add_argument("--batch", type=int, default=8192, help="train: global batch")
    ap.add_argument("--t1", help="new program: ms per step on one GPU, cuda2=..,cuda3=..,cuda4=..,cuda5=..")
    ap.add_argument("--bytes", type=float, help="new program: bytes of the exchange per step (see --pattern)")
    ap.add_argument("--pattern", choices=("none", "halo", "allgather", "allreduce"))
    ap.add_argument("--top", type=int, help="print only the first N setups")
    a = ap.parse_args(argv)
    ms = [m.strip() for m in a.machines.split(",") if m.strip()]
    bad = [m for m in ms if m not in NGPU]
    if bad:
        sys.exit(f"--machines: unknown {bad}")
    if a.t1:
        if a.pattern is None or (a.bytes is None and a.pattern != "none"):
            sys.exit("a new program needs --t1, --pattern and (unless --pattern none) --bytes")
        t1 = parse_t1(a.t1)
        if set(ms) - set(t1):
            sys.exit(f"--t1 has no time for {sorted(set(ms) - set(t1))}; give one or drop it from --machines")
        job = Job(a.program, a.size, t1=t1, nbytes=a.bytes or 0.0, pattern=a.pattern)
    else:
        job = Job(a.program, a.size, batch=a.batch)
    beta = a.bw * 1e6 / 8 if a.bw else None
    res, base = rank(job, ms, a.split, beta)
    print(show(job, res, base, a.split, beta, a.top))


if __name__ == "__main__":
    main(sys.argv[1:])
