"""Report section on the rank tool (analysis/rank.py), built from report/rank_data.json ("rank.py validate").
Every number comes from that file, or from nbody_data.json and train_data.json for the causes of the misses."""
import os, json, statistics
from rl import P, H2, table, bullet
import numbering as N

HERE = os.path.dirname(os.path.abspath(__file__))
GPU = {"cuda2": "RTX 2080 Ti", "cuda3": "TITAN V", "cuda4": "GTX TITAN X", "cuda5": "RTX 4070"}
SECTION = {"mn": N.S["ring"], "accuracy": N.S["accuracy"], "train": N.S["train"], "nbody": N.S["nbody"]}   # report/numbering.py


def load(path=os.path.join(HERE, "rank_data.json")):
    return json.load(open(path))


def ms(x):
    return "NOT MEASURED" if x is None else f"{x * 1e3:.2f}" if x * 1e3 < 1000 else f"{x * 1e3:,.0f}"


def first_up(t):
    return t[0].upper() + t[1:]


def setup_words(cfg):
    """'cuda3:0,1 cuda5:0' -> '2 TITAN V + RTX 4070'"""
    parts = []
    for nd in cfg.split():
        h, g = nd.split(":"); n = len(g.split(","))
        parts.append(f"{n} {GPU[h]}" if n > 1 else GPU[h])
    return " + ".join(parts)


def pick_words(s):
    """'<config> <split>' as stored in rank_data.json, in words"""
    cfg, sp = s.rsplit(" ", 1)
    if len(cfg.split()) == 1 and "," not in cfg:
        return f"one {GPU[cfg.split(':')[0]]}"
    return f"{setup_words(cfg)}, {'equal' if sp == 'even' else 'speed-weighted'} split"


def wl_words(w):
    prog, size = w["wl"].split("|")
    if prog == "train":
        H, B = size.split("x")
        return f"training at H = {H}, batch {int(B):,}"
    if prog == "nbody":
        return f"n-body with {int(size):,} bodies"
    return w["name"].replace("PageRank, ", "PageRank on ").replace("edges/vertex", "edges per vertex").replace("Heat", "heat")


def peer_gbs(tr):
    """measured GPU1 -> GPU0 -> GPU1 gradient copy rate on cuda3 at H = 61440 (as in report/train_text.py)"""
    r = next((r for r in tr["runs"] if r["H"] == 61440 and r["cfg"] == "cuda3:0,1" and r["split"] == "even"), None) if tr else None
    return 2 * 4 * (1024 * 61440 + 61440 + 61440 * 16 + 16) / r["loc"] / 1e9 if r and r["loc"] > 0 else None


def cause(w, nb, tr):
    """why the pick missed by more than the band, from the measurements; None if no cause was analysed"""
    prog, size = w["wl"].split("|")
    if prog == "train" and w["chosen"].startswith("cuda3:0,1 ") and w["best"].startswith("cuda5:0"):
        g = peer_gbs(tr)
        return (f"the copy between cuda3's two GPUs ran at {g:.1f} GB/s, not the assumed 12 GB/s (Section {SECTION['train']})" if g else None)
    if prog == "pr":
        return f"the busiest warp on hub vertices is slower under full load than the probe says (Section {SECTION['accuracy']})"
    if w["chosen"].split()[:-1] == w["best"].split()[:-1]:          # same GPUs, other split
        cfg, sp = w["chosen"].rsplit(" ", 1)
        if prog == "nbody" and nb:
            x = next((x for x in nb["runs"] if x["cfg"] == cfg and x["split"] == sp and x["bodies"] == int(size)), None)
            if x:
                return (f"with this split the compute took {x['comp'] * 1e3:.1f} ms, not the predicted "
                        f"{x['pcomp'] * 1e3:.1f} ms (Section {SECTION['nbody']})")
        if w["top1_shares"]:
            return "both splits give the same shares here, so the two are the same run and differ only by run-to-run noise"
    return None


def split_score_text(R):
    """the split score S (D-023): the N/(N-1) rule, where it is exact, and S of each workload's best setup across machines"""
    S = R["summary"]
    if "rule_n" not in S:
        return []
    bm = [w["best_multi_machine"] for w in R["workloads"] if w.get("best_multi_machine")]
    wins = [b for b in bm if b["speedup"] > 1]
    lose_hi = [b for b in bm if b["speedup"] <= 1 and b["S"] > b["need"]]
    lo, hi = min(bm, key=lambda b: b["S"]), max(bm, key=lambda b: b["S"])
    return [P(
        f"<b>A quick test: the split score.</b> The tool also prints, for each setup, S = the 1-GPU time per step of the "
        f"setup's fastest GPU divided by the predicted exchange and local-copy time per step. With N equal GPUs and an even "
        f"split a step takes T<sub>1</sub>/N + X, which beats T<sub>1</sub> only if S = T<sub>1</sub>/X &gt; N/(N-1): "
        f"S &gt; 2 for two GPUs, S &gt; 1.33 for four. The rule is exact only for equal GPUs and an even split; otherwise "
        f"the full prediction decides. On the {S['rule_n']} setups of one GPU type with an even split (both GPUs of cuda2, "
        f"cuda3 or cuda4, in every workload) the rule agrees with the full model in {S['rule_model_agree']}, and with the "
        f"measurement in {S['rule_meas_agree']} of the {S['rule_meas_n']} that were run. Every setup across machines mixes "
        f"GPU types, so there S is only a guide: for the measured best such setup it ranged from {lo['S']:.2g} to "
        f"{hi['S']:.3g}. The {len(wins)} workloads where that setup beat the fastest single GPU all had S above N/(N-1), but "
        f"{len(lose_hi)} with S above N/(N-1) still lost, because the setup also holds slower GPUs and the fastest single "
        f"GPU need not be one of its own.")]


def rank_section(num=N.S["rank"], table_no=N.T["rank"], rk=None, nb=None, tr=None):
    R = rk or load()
    def side(name):
        f = os.path.join(HERE, name)
        return json.load(open(f)) if os.path.exists(f) else None
    nb = nb or side("nbody_data.json"); tr = tr or side("train_data.json")
    S, W, E = R["summary"], R["workloads"], R["example"]
    n = S["workloads"]
    nmn = sum(w["prog"] in ("mc", "heat", "pr") for w in W)
    ntr = sum(w["prog"] == "train" for w in W)
    nnb = sum(w["prog"] == "nbody" for w in W)
    cands = sorted({w["n"] for w in W})
    gen = max(g["max_rel"] for g in R["generic"].values()) * 100
    band = R["band"] * 100
    out = [P(f"{num} Using the model: ranking setups for a job", H2)]
    out.append(P(
        f"<b>Result.</b> Over the {n} workloads we timed, the tool's top pick was within {band:.0f}% of the measured best "
        f"in {S['within5']} of {n}, and was exactly the measured best (same GPUs, same split of the work) in "
        f"{S['top1_shares']}. The median Spearman rank correlation between predicted and measured order is "
        f"{S['rho_median']:.3f}."))
    out.append(P(
        f"<b>The tool.</b> <font face='Courier'>analysis/rank.py</font> takes a program and its input size and lists all "
        f"{R['setups']} setups of the four CIMS machines (one GPU, both GPUs of a machine, or any mix across machines), "
        f"ranked by the time per step that the models of Sections {SECTION['mn']} to {SECTION['nbody']} predict from the measured 1-GPU times. Each "
        f"line gives the speedup over the fastest single GPU and a verdict (faster, same within {band:.0f}%, slower). "
        f"Options restrict the machines, change the link speed, and choose the split. For a program we never ran, the user "
        f"gives its time per step on each GPU type, the bytes it exchanges per step, and the pattern (none, halo, all-gather, "
        f"all-reduce); given the measured programs' own times and bytes, this path reproduces their predictions within "
        f"{gen:.2f}%. At least {R['never_run']} of the {R['setups']} setups were never run for any workload, so most lines "
        f"of a ranking are predictions only."))
    rows = [["#", "Setup", "GPUs", "Pred. ms", "Speedup", "Verdict", "Meas. ms"]]
    top = E["rows"][:3]
    base = next(r for r in E["rows"] if r["cfg"] == E["base"])
    for r in top + ([base] if base not in top else []):
        rows.append([r["rank"], setup_words(r["cfg"]), r["gpus"], ms(r["pred"]), f"{r['speedup']:.2f}",
                     r["verdict"], ms(r["meas"])])
    nm = E["name"]
    out.append(table(rows, [0.35, 2.4, 0.55, 0.75, 0.7, 0.65, 1.0],
                     f"Table {table_no}. <font face='Courier'>{E['cmd']}</font>: the first {len(top)} of "
                     f"{len(E['rows'])} setups ({nm[0].lower() + nm[1:]}, speed-weighted split) and the fastest single "
                     f"GPU. Measured: median of 3 timed runs, where that setup was run.", align_right=(0, 2, 3, 4, 6)))
    lo = min(W, key=lambda w: w["rho"])
    miss = sorted([w for w in W if w["regret"] > R["band"]], key=lambda w: -w["regret"])
    out.append(P(
        f"<b>Checking the rankings.</b> For each workload and size we timed ({nmn} from Section {SECTION['mn']}, {ntr} training, {nnb} "
        f"n-body) we ranked the {' or '.join(map(str, cands))} setups that were measured: each single GPU, and each "
        f"multi-GPU setup with both splits. The tool's predictions equal those of the earlier sections in all "
        f"{S['checked']} multi-GPU cases (within {S['check_max_rel'] * 100:.2f}%, the rounding of the saved files). It "
        f"picked the right GPUs in {S['top1_setup']} of {n} workloads and chose correctly between one GPU and several in "
        f"{S['multi_right']}. The rank correlation was lowest, {lo['rho']:.3f}, for {wl_words(lo)}, where many setups are "
        f"within a few percent of each other; without the single GPUs (whose predicted time is their measured time) the "
        f"median is {S['rho_multi_median']:.3f}. The pick was more than {band:.0f}% slower than the best in {len(miss)} "
        f"workloads:"))
    groups = {}                                       # misses with the same pick, best and cause share one bullet
    for w in miss:
        c = cause(w, nb, tr) or "cause not analysed"
        groups.setdefault((pick_words(w["chosen"]), pick_words(w["best"]), c), []).append(w)
    for (chosen, best, c), ws in groups.items():
        names = [wl_words(w) for w in ws]
        if len(ws) > 1 and all(w["prog"] == "pr" for w in ws):
            names = ["PageRank on " + " and ".join(x.replace("PageRank on ", "").replace(" edges per vertex", "")
                                                   for x in names) + " edges per vertex"]
        pct = " and ".join(f"{w['regret'] * 100:.1f}%" for w in ws)
        out.append(bullet(f"{first_up(' and '.join(names))}: picked {chosen}; {best} was {pct} faster. {first_up(c)}."))
    out += split_score_text(R)
    out.append(P(
        "The ranking inherits these model errors, needs a measured 1-GPU time on every GPU type for the input in question, "
        "and leaves out one-time setup costs such as starting a second GPU or loading the data."))
    return out
