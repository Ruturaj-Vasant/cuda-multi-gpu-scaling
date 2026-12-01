"""Report section on data-parallel training (D-020), built from report/train_data.json (analysis/mn_train.py).
Every number comes from that file; a missing measurement is printed as NOT MEASURED."""
import os, json, statistics
from rl import P, H2, figure, table
from numbering import S, F, T as TN
import text_static as T

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "fig")
PATH = os.path.join(HERE, "train_data.json")
TR = json.load(open(PATH))
PEER3 = json.load(open(os.path.join(HERE, "data.json")))["hosts"]["cuda3"]["alpha_beta"]["peer"][1]   # swap probe of the links section, GB/s
GPU = {"cuda2": "RTX 2080 Ti", "cuda3": "TITAN V", "cuda4": "GTX TITAN X", "cuda5": "RTX 4070"}
CFG_SHORT = {"cuda3:0,1": "2 GPUs, 1 machine", "cuda3:0 cuda5:0": "2 GPUs, 2 machines", "cuda3:0,1 cuda5:0": "3 GPUs, 2 machines",
             "cuda3:0,1 cuda2:0,1": "4 GPUs, 2 machines", "cuda3:0 cuda2:0 cuda5:0 cuda4:0": "4 GPUs, 4 machines",
             "cuda3:0,1 cuda2:0,1 cuda5:0": "5 GPUs, 3 machines", "cuda3:0,1 cuda2:0,1 cuda4:0,1": "6 GPUs, 3 machines",
             "cuda3:0,1 cuda2:0,1 cuda5:0 cuda4:0,1": "7 GPUs, 4 machines"}

# references used only here: appended to the list at build time so the numbers never clash with other sections
REF_ADD = {
    "cuBLAS": "NVIDIA, \"cuBLAS library user guide,\" CUDA Toolkit 12.6 documentation, 2024.",
    "Patarasuk": "P. Patarasuk and X. Yuan, \"Bandwidth optimal all-reduce algorithms for clusters of workstations,\" "
                 "Journal of Parallel and Distributed Computing, 69(2), 2009.",
}


def ref(key):
    for i, r in enumerate(T.REFERENCES):
        if key in r:
            return i + 1
    T.REFERENCES.append(REF_ADD[key])
    return len(T.REFERENCES)


def run(H, B, cfg, split):
    return next((r for r in TR["runs"] if (r["H"], r["B"], r["cfg"], r["split"]) == (H, B, cfg, split)), None)


def train_section():
    return build_section()


def params(H):
    """weights and biases of the 1024-H-16 MLP (mn.cu tparams)"""
    return 1024 * H + H + H * 16 + 16


def nodes(cfg):
    return len(cfg.split())


def mape(rs):
    return 100 * sum(abs(r["pred"] / r["t"] - 1) for r in rs) / len(rs) if rs else float("nan")


def num(s):
    return float(s.split("above ")[1].replace(",", "").replace(" MB", "")) if "above" in s else None


def be_err():
    """largest relative difference between measured and predicted break-even batch, over configs that span machines"""
    e = []
    for b in TR["breakeven"]:
        if nodes(b["cfg"]) < 2:
            continue
        for k in ("batch480", "batch2400"):
            p, m = num(b.get(k + "_pred", "")), num(b.get(k + "_meas", ""))
            if p and m:
                e.append(abs(m / p - 1) * 100)
    return max(e)


def short(s):
    return (s.replace("pays above ", "&gt; ").replace("pays below ", "&lt; ").replace("never pays in range", "never")
            .replace("pays at every point", "always"))


def split_txt(splits):
    return "both splits" if len(set(splits)) > 1 else ("equal split" if splits[0] == "even" else "speed split")


def setup_txt(s):
    """'1 GPU cuda5' or '<config> <split>' in words"""
    if s.startswith("1 GPU "):
        return "the " + GPU[s.split()[-1]] + " alone"
    cfg, sp = s.rsplit(" ", 1)
    return CFG_SHORT[cfg] + ", " + split_txt([sp])


def build_section():
    rB, rM, rMatz = ref("cuBLAS"), ref("Patarasuk"), ref("Matz")
    rod = ref("Rodinia")
    runs = TR["runs"]
    multi = [r for r in runs if nodes(r["cfg"]) > 1]
    one = [r for r in runs if nodes(r["cfg"]) == 1]
    t1 = TR["t1"]
    rels = [float(c.split("ref_relL2=")[1].split(";")[0]) for c in TR["checks"] if "ref_relL2=" in c]
    nok = sum("(OK)" in c for c in TR["checks"])
    out = [P(f"{S['train']} Blind test: training a neural network on several GPUs", H2)]
    out.append(P(
        f"<b>The program.</b> To test the model on a program it was not built from, we added a fifth program to mn: "
        f"training a small neural network, a multilayer perceptron with 1024 inputs, H hidden units and 16 outputs, by "
        f"synchronous data-parallel stochastic gradient descent (SGD). Training is a standard GPU workload: back-propagation "
        f"is part of Rodinia [{rod}] and one of the applications Matz and Fr&ouml;ning partition across GPUs [{rMatz}]. "
        f"The data are synthetic: every sample is generated on the GPU from its index, and the target is a fixed random "
        f"function of it. Every step processes one <i>global batch</i> of B samples, split over all GPUs (equally or by "
        f"speed). Each GPU computes the gradient of its own samples (the matrix products use cuBLAS [{rB}]); the gradients "
        f"are summed, inside a machine on GPU0 and across machines by a ring all-reduce [{rM}] (a reduce-scatter, then an "
        f"all-gather: 2(N-1) steps that each send 1/N of the gradient); and every GPU applies the same update. The result "
        f"is therefore the same as one GPU training on the whole batch, with no stale weights. The built-in check confirms "
        f"it: in {nok} of {len(TR['checks'])} check runs on 1 to 4 machines the weights after 21 steps were within "
        f"{max(rels):.0e} (relative) of a 1-GPU run, and identical on every GPU. The hidden size H sets the size of the "
        f"gradient that must be exchanged (0.4 MB to 256 MB at H = 96 to 61440); the global batch sets the compute per "
        f"step (8192 to 524288 samples)."))
    out.append(P(
        f"<b>The protocol.</b> We first ran each of the 11 workloads on one GPU of each type (3 repeats, "
        f"{TR['phases']['B']} runs). From these times alone, the model of Section {S['model']} predicted every multi-GPU run, and "
        f"the predictions were committed to the repository (git commit {TR['pred_commit']}) before any "
        f"multi-GPU training run. The model adds three terms: each GPU's 1-GPU time multiplied by its share of the batch "
        f"(the slowest GPU counts), copies inside a machine at 12 GB/s, and the ring all-reduce, "
        f"2(N-1)(&alpha; + G/(N&beta;)) for a gradient of G bytes with the &alpha; and &beta; fitted in Section {S['ring']}. "
        f"Nothing was refitted afterwards. We then ran the 8 configurations of Section {S['ring']} with both splits, 3 repeats "
        f"({TR['phases']['C']} runs)."))
    out.append(figure(os.path.join(FIG, "train.png"),
                      f"Figure {F['train']}. Training: speedup over the fastest single GPU (an RTX 4070), measured (markers, median of 3) "
                      "and predicted blind (dashed). Left: model size at a global batch of 8192. Right: global batch at "
                      "H = 2400.", 6.6))
    dec, picks = TR["decisions_right"], TR["picks"]
    wrong = [r for r in runs if (r["pred"] < r["best1"]) != (r["t"] < r["best1"])]
    cases = {}                                   # wrong decisions grouped by setup and workload, with their splits
    for r in wrong:
        cases.setdefault((r["cfg"], r["H"], r["B"]), []).append(r["split"])
    wrong_txt = "; ".join(f"{CFG_SHORT[c]} at H = {h}, batch {b:,}, {split_txt(s)}" for (c, h, b), s in sorted(cases.items()))
    same_pick = sum(p["best"] == p["chosen"] for p in picks)
    close = [p for p in picks if p["regret"] <= 0.06]
    far_txt = "".join(f"; the exception is H = {p['H']} at batch {p['B']:,}, where its pick ({setup_txt(p['chosen'])}) was "
                      f"{p['regret'] * 100:.0f}% slower than the best ({setup_txt(p['best'])})" for p in picks if p["regret"] > 0.06)
    out.append(P(
        f"<b>Accuracy.</b> Over all {len(runs)} multi-GPU cases (median of 3 runs each), the blind prediction is off by "
        f"{mape(runs):.0f}% on average: {mape(multi):.0f}% for the {len(multi)} cases that span machines, where the ring "
        f"all-reduce takes most of the step, and {mape(one):.0f}% for the {len(one)} cases with two GPUs in one machine. "
        f"For {dec} of {TR['decisions']} cases the model says correctly whether the setup beats the fastest single GPU"
        + (f" (the wrong ones: {wrong_txt})" if wrong else "") +
        f". For {same_pick} of {len(picks)} workloads it picks exactly the measured best setup, and for {len(close)} its pick "
        f"is within {100 * max(p['regret'] for p in close):.1f}% of the best{far_txt}. In {sum(r['spread'] > 0.5 for r in runs)} "
        f"of the {len(runs)} cases one of the three repeats was much slower than the others (up to "
        f"{max(r['spread'] for r in runs) + 1:.1f}&times;, a stall of tens of milliseconds in the network on 3 or 4 machines "
        f"with the smallest gradients); the median of three ignores it."))
    # break-even table: speed split, measured vs predicted
    rows = [["Setup (speed split)", "Size, batch 8192: predicted", "measured",
             "Batch, H = 480: predicted", "measured", "Batch, H = 2400: predicted", "measured"]]
    for b in TR["breakeven"]:
        if b["split"] != "speed":
            continue
        rows.append([CFG_SHORT[b["cfg"]]] + [short(b.get(k, "NOT MEASURED")) for k in
                                              ("size_pred", "size_meas", "batch480_pred", "batch480_meas", "batch2400_pred", "batch2400_meas")])
    lo = [x for x in multi if x["B"] == 8192 and x["split"] == "speed"]
    sp_lo = [x["best1"] / x["t"] for x in lo]
    out.append(P(
        f"<b>When spreading pays.</b> At a global batch of 8192, no setup that spans machines comes close: measured speedups "
        f"over the RTX 4070 are {min(sp_lo):.2f} to {max(sp_lo):.2f}&times; at every model size, as predicted. Both the "
        f"compute and the gradient grow in proportion to the number of weights, so making the network bigger does not help; "
        f"what raises the compute per byte sent is the batch. Table {TN['train_breakeven']} compares the predicted and measured break-even points: "
        f"the model size below which two GPUs in one machine beat the RTX 4070, and the global batch above which each setup "
        f"beats it. Break-even points come from log-log interpolation between the measured points. Across machines the "
        f"measured break-even batch is within {be_err():.0f}% of the predicted one in every case where both exist, and "
        f"both say no for the same cases. For two GPUs in one machine the model was too optimistic, for the reason below."))
    out.append(table(rows, [1.4, 0.9, 0.85, 0.9, 0.85, 0.9, 0.85],
                     f"Table {TN['train_breakeven']}. Break-even against the fastest single GPU (RTX 4070), predicted blind and measured. "
                     "&gt; X: the setup is faster than the RTX 4070 for global batches above X samples; &lt; X MB: faster "
                     "only for gradients below X MB; never: slower at every measured point.", align_right=range(1, 7)))
    ne = sorted(r["net"] / r["pnet"] - 1 for r in multi)
    net_med = 100 * statistics.median(ne)
    net_mae = 100 * sum(abs(x) for x in ne) / len(ne)
    big = next((r for r in one if r["H"] == 61440 and r["split"] == "even"), None)
    if big:
        G = 4 * params(61440)
        bw = 2 * G / big["loc"] / 1e9 if big["loc"] > 0 else float("nan")
        st = TR["same_type"]
        out.append(P(
            f"<b>Where the model missed.</b> For two TITAN V in one machine the prediction is {mape(one):.0f}% too fast on "
            f"average. The model assumed that the gradient moves between the two GPUs at 12 GB/s, but at H = 61440 the "
            f"measured copies (GPU1 to GPU0 and back, {G * 2 / 1e6:.0f} MB) took {big['loc'] * 1e3:.0f} ms, "
            f"{bw:.1f} GB/s. cuda3's two GPUs sit on different CPU sockets, and the swap probe of Section {S['links']} had already "
            f"measured the driver's peer copy between them at {PEER3:.1f} GB/s per direction; the prediction used the "
            f"nominal 12 GB/s instead of this probe, a wrong input that a probe we already had would have fixed. "
            f"Post hoc (not part of the blind test): with the probe's {TR['posthoc']['peer_gbs']:.1f} GB/s, the error for "
            f"these {TR['posthoc']['n']} cases would be {TR['posthoc']['mape_one']:.0f}% instead of {mape(one):.0f}%. Even so, two TITAN V beat one TITAN V by "
            f"{min(s['meas'] for s in st):.2f} to {max(s['meas'] for s in st):.2f}&times; (predicted "
            f"{min(s['pred'] for s in st):.2f} to {max(s['pred'] for s in st):.2f}&times;). Across machines the measured "
            f"all-reduce took {abs(net_med):.0f}% {'less' if net_med < 0 else 'more'} time than predicted in the median "
            f"case ({net_mae:.0f}% mean absolute error), although &alpha; and &beta; were fitted on a different pattern (an "
            f"all-gather): the network model carried over to a program it had never seen."))
    out.append(P(
        "<b>Limits of this test.</b> We measure time per training step, not time to reach a given loss or accuracy. A "
        "larger global batch means fewer weight updates per pass over the data, and it can need more passes or a different "
        "learning rate to reach the same accuracy; that effect is outside this test, so a batch above the break-even point "
        "pays only if the training still converges with it. Our exchange starts after the whole backward pass; training "
        "frameworks overlap the two, which would move the break-even to smaller batches. The data are synthetic and the "
        "network is small and fully connected."))
    return out
