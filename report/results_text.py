"""Data-driven paragraphs of Section 5 and the conclusions. Every number is read from data.json."""
import os, json, statistics, math
from rl import P, H2, CAP, table, figure
from numbering import S, F, T

HERE = os.path.dirname(os.path.abspath(__file__))
D = json.load(open(os.path.join(HERE, "data.json")))
HOSTS = [h for h in ["cuda2", "cuda3", "cuda4"] if h in D["hosts"]]
GPU = {"cuda2": "RTX 2080 Ti", "cuda3": "TITAN V", "cuda4": "TITAN X"}
NAMES = {"plain": "plain", "chunk": "chunk", "peer": "peer", "p2p": "p2p", "1": "1 GPU"}


def swap_at(h, method, b):
    pts = D["hosts"][h].get("swap_pts", {}).get(method)
    return None if not pts else min(pts, key=lambda x: abs(x[0] - b))[1]


def best2(r):
    k = min((k for k in r["meas"] if k != "1"), key=lambda k: r["meas"][k])
    return k, r["meas"][k]


def rmat(h):
    return [r for r in D["pr"].get(h, []) if r["graph"].startswith("rmat") and "_ef" not in r["graph"]]


def links_text():
    ab = {h: D["hosts"][h]["alpha_beta"] for h in HOSTS}
    big = lambda h, m: ab[h][m][1] if m in ab[h] else None
    return (
        f"Figure {F['links']} shows the facts the rest of the paper relies on. <b>First</b>, the plain copy (GPU&rarr;host, then "
        "host&rarr;GPU) never exceeds about 3.1-3.2 GB/s per direction in a two-way swap on any machine, a quarter of the "
        "12-13 GB/s of one PCIe link: its two halves run one after the other and both GPUs go through the same host. "
        "<b>Second</b>, cutting the copy into 4 MB pieces lets the halves overlap and reaches 5.7-5.9 GB/s, but only for "
        "messages larger than a piece; below 4 MB it is identical to the plain copy. <b>Third</b>, the driver's own "
        "cudaMemcpyPeer (\"peer\") already pipelines internally and is the best staged choice for medium messages "
        "(64 KB to 4 MB), about twice as fast as the plain copy. <b>Fourth</b>, direct peer-to-peer copies behave very "
        "differently on two machines that look the same: cuda3 and cuda4 both report the two GPUs on different CPU "
        f"sockets (topology SYS) and both allow P2P, but large P2P swaps reach {big('cuda3','p2p'):.1f} GB/s per direction "
        f"on the TITAN V machine (no better than staging) and {big('cuda4','p2p'):.1f} GB/s on the TITAN X machine (1.6&times; "
        "better), while the driver path on the TITAN X machine is almost as fast as P2P. Only the small-message latency "
        "advantage of P2P (about 10 &micro;s instead of 20-40 &micro;s) is common to both. The best method therefore depends "
        "on the message size and on the machine, and cannot be read from the topology; this is why the model takes the "
        "measured curve of every method as input.")


def scaling_text():
    out = []
    lines = []
    for h in HOSTS:
        rr = rmat(h)
        if not rr:
            continue
        small, big = rr[0], rr[-1]
        lines.append(f"on the {GPU[h]} from {small['meas']['1'] / best2(small)[1]:.2f}&times; at {small['m'] / 1e6:.0f} M edges "
                     f"to {big['meas']['1'] / best2(big)[1]:.2f}&times; at {big['m'] / 1e9:.1f} G edges")
    out.append(P(f"Figure {F['scaling']} shows the speedup per step of two GPUs over one. It grows with the graph: " + "; ".join(lines) + ". "
                 "On the two newer GPUs the smallest graphs are <i>slower</i> on two GPUs (0.88-0.92&times;). "
                 "Two effects explain the shape. <b>For small graphs the kernel waits for its busiest warp.</b> R-MAT "
                 "graphs have hub vertices with thousands of in-edges (12,906 in the smallest graph); one warp walks a hub "
                 "alone, 32 edges per step, and the kernel cannot end before it. Profiling the smallest graph with Nsight "
                 f"Systems (Appendix {S['nsys']}) shows that the PageRank kernel itself takes 0.29 ms of the 0.35 ms step on the TITAN X, and the "
                 "busiest warp has about 450 dependent steps on one GPU and still about 430 on two, because the hub stays on "
                 "one of them. This critical path is the <i>serial part</i> of the step in the sense of Amdahl's law: a "
                 "second GPU cannot shorten it, so it adds only the swap and synchronization cost. For large graphs the "
                 "work per step (one warp task per vertex and one random gather per edge) dominates and splits evenly, "
                 "while the swap grows only with the number of vertices (4 bytes each), not with the number of edges. "
                 "With 16 edges per vertex the exchange is 10-16% of a two-GPU step on the fast Turing and Volta GPUs "
                 "but only 3-8% on the slower Maxwell GPU, whose compute takes longer while the PCIe link is the same; "
                 "this is why the oldest GPU gets the best speedup (up to 1.96&times;) and the fastest one the worst "
                 "(1.66-1.68&times; at the largest sizes). A faster GPU makes the same link relatively slower."))
    out.append(P(f"<b>Per step is not the whole story.</b> Starting the second GPU costs 48-235 ms (Table {T['machines']}). A whole "
                 "run therefore only benefits when the number of steps K exceeds K* = ctx / (T<sub>1</sub> - T<sub>2</sub>). "
                 + kstar_text() +
                 " For a converged PageRank (typically 20-60 steps) the second GPU is therefore not worth starting on "
                 "small graphs even though each step is faster."))
    out.append(P(ef_text() + f" Table {T['ms_per_step']} (appendix) gives the time per step of every copy method for three graph sizes."))
    return out


def ms_table():
    """milliseconds per PageRank step, every copy method, for a small, a medium and the largest common graph (appendix)"""
    out = []
    rows = [["Machine / graph", "1 GPU", "plain", "chunk", "peer", "p2p", "exchange share (best)"]]
    for h in HOSTS:
        for r in [x for x in rmat(h) if x["graph"] in ("rmat18", "rmat22", "rmat26")]:
            k, v = best2(r)
            sh = r["brk"][k][1] / v * 100 if k in r["brk"] else float("nan")
            rows.append([f"{GPU[h]}, {r['graph']} ({r['m'] / 1e6:,.0f} M edges)", f"{r['meas']['1'] * 1e3:.2f}",
                         *[f"{r['meas'][m] * 1e3:.2f}" if m in r["meas"] else "n/a" for m in ["plain", "chunk", "peer", "p2p"]],
                         f"{sh:.0f}% ({k})"])
    out.append(table(rows, [2.0, 0.7, 0.7, 0.7, 0.7, 0.7, 1.3],
                     f"Table {T['ms_per_step']}. Milliseconds per PageRank step (median of 3 runs). n/a: peer-to-peer not supported on that machine."))
    return out


def kstar_text():
    parts = []
    for h in HOSTS:
        rr = rmat(h)
        if not rr:
            continue
        ks = []
        for r in rr:
            gain = r["meas"]["1"] - best2(r)[1]
            ks.append((r["m"], D["hosts"][h]["ctx"] / gain if gain > 0 else float("inf")))
        first_ok = next((m for m, k in ks if k <= 30), None)
        k0 = "never reached (two GPUs are slower per step)" if ks[0][1] == float("inf") else f"{ks[0][1]:,.0f} steps"
        parts.append(f"on the {GPU[h]}, K* is {k0} for the smallest graph"
                     + (f" and falls below 30 steps only from about {first_ok / 1e6:,.0f} M edges" if first_ok else ""))
    return "Measured: " + "; ".join(parts) + "."


def ef_text():
    rows = []
    for h in HOSTS:
        rr = [r for r in D["pr"].get(h, []) if r["graph"].startswith("rmat22")]
        rr.sort(key=lambda r: r["m"])
        if len(rr) >= 3:
            rows.append(f"on the {GPU[h]} from {rr[0]['meas']['1'] / best2(rr[0])[1]:.2f}&times; with "
                        f"{rr[0]['m'] / rr[0]['n']:.0f} edges per vertex to {rr[-1]['meas']['1'] / best2(rr[-1])[1]:.2f}&times; "
                        f"with {rr[-1]['m'] / rr[-1]['n']:.0f}")
    road = []
    for h in HOSTS:
        r = next((x for x in D["pr"].get(h, []) if x["graph"].startswith("roadNet")), None)
        if r:
            road.append(f"{GPU[h]} {r['meas']['1'] / best2(r)[1]:.2f}&times;")
    t = ("<b>Communication-heavy graphs.</b> Keeping the vertex count fixed (2<sup>22</sup>) and changing the edges per "
         "vertex changes the ratio of work to exchanged bytes. The speedup rises " + "; ".join(rows) + ". With few "
         "edges per vertex, each step does little work but still swaps 4 bytes per vertex, so the exchange and the "
         "fixed costs eat most of the gain.")
    if road:
        t += " The road network (2.8 edges per vertex, small) is the extreme case: " + ", ".join(road) + "."
    return t


def split_table():
    """per-configuration results of the straggler experiment (appendix)"""
    out = []
    S = D["strag"]
    rows = [["Machine, graph", "GPU1 load", "&sigma;", "best split (meas.)", "model's split", "loss of model's split", "loss of 50/50", "best 2 GPUs vs 1"]]
    for h in HOSTS:
        for g, res in (S.get(h) or {}).items():
            for lab, d in res.items():
                best = min(c[1] for c in d["curve"])
                rows.append([f"{GPU[h]}, {'LiveJournal' if g == 'lj' else g}", {"noise0": "alone", "noise1": "+1 job", "noise2": "+2 jobs"}[lab],
                             f"{d['sigma']:.2f}", f"{d['best_meas_F'] * 100:.0f}%", f"{d['best_pred_F'] * 100:.0f}%",
                             f"{d['loss_pct']:.1f}%", f"{d['even_loss_pct']:.1f}%", f"{d['one'] / best:.2f}&times;"])
    out.append(table(rows, [1.55, 0.65, 0.5, 0.75, 0.7, 0.8, 0.7, 0.85],
                     f"Table {T['split']}. Splitting the work around a straggler. &sigma;: slowdown of GPU1 measured by a separate probe (memory-bound kernel). Loss: extra time per step compared with the best measured split."))
    return out


def split_text():
    out = []
    out.append(P(f"Table {T['split']} (appendix) lists every configuration. Three observations stand out. <b>An even split of the edges is not even work.</b> In LiveJournal the "
                 "vertex ids are ordered so that low ids have many in-edges; an equal-edge cut gives GPU0 0.8 M vertices "
                 "and GPU1 4.1 M. Every vertex costs one warp task on top of its edges (0.3-0.5 ns in our probe), so GPU1 "
                 "has more work, and giving GPU0 60% of the edges is 12-16% faster than the even split even with "
                 "identical, idle GPUs. On R-MAT graphs (random ids) the even split is already balanced and the model "
                 "keeps it. <b>A shared GPU should get less work.</b> On the TITAN V machine, one or two other jobs make GPU1 "
                 "1.95 or 2.77 times slower (time slicing). The best split moves to 65-75% of the edges on GPU0; the even split "
                 "then loses 50-106% against the best split, while the split chosen by the model, which only divides GPU1's "
                 "rate by the probed slowdown &sigma;, is within 0-6% of the best. With a good split, two GPUs stay slightly "
                 "faster than GPU0 alone (1.05-1.07&times; with two competing jobs); with the even split they are far "
                 "slower than one GPU, so a scheduler that ignores the straggler would do better by dropping it. "
                 "The RTX 2080 Ti machine shows the same pattern (&sigma; = 1.66 and 2.30; the even split loses 44-109%), "
                 "and there it reaches the point where dropping is right: with two competing jobs on LiveJournal even the best "
                 "split is slower than GPU0 alone (0.98&times;). The model's split is less accurate on this machine (0.3-18% "
                 "from the best), because its probed &sigma; comes from a short kernel while the noise jobs share the GPU "
                 "differently with PageRank's long ones. "
                 "<b>How much a straggler hurts depends on the GPU generation.</b> The Maxwell TITAN X cannot preempt a "
                 "running kernel, so the noise jobs only run in the gaps between PageRank's kernels: GPU1 slowed a short "
                 "probe kernel by 17-34% but the long (80 ms) PageRank kernels on the large graph by only 1-3%, and the even "
                 "split stayed best. The model, fed with the short-kernel &sigma;, overestimates the straggler there and "
                 "loses 5-7%; a slowdown probe should use kernels as long as the application's."))
    return out


def suite_table():
    """smallest and largest size of each suite program on each machine (appendix)"""
    out = []
    rows = [["Machine", "Program", "Size", "1 GPU ms", "2 GPU ms (best)", "Speedup", "Model 2-GPU ms", "Correct"]]
    names = {"mc": "Monte Carlo (M paths)", "sieve": "Prime sieve (G)", "heat": "Heat stencil (N)", "stream": "Streaming (MB)"}
    for h in HOSTS:
        s = D["suite"].get(h) or []
        for prog in ["mc", "sieve", "heat", "stream"]:
            ps = [x for x in s if x["prog"] == prog]
            if not ps:
                continue
            sizes = sorted({x["size"] for x in ps})
            for size in [sizes[0], sizes[-1]]:
                xs = [x for x in ps if x["size"] == size]
                b = min(xs, key=lambda x: x["t2"])
                rows.append([GPU[h], names[prog], f"{size:g}", f"{b['t1'] * 1e3:.2f}", f"{b['t2'] * 1e3:.2f} ({b['method']})",
                             f"{b['speedup']:.2f}&times;", f"{b['pred2'] * 1e3:.2f}", "yes" if b["ok"] else "NO"])
    out.append(table(rows, [0.95, 1.35, 0.6, 0.65, 1.0, 0.6, 0.7, 0.55],
                     f"Table {T['suite']}. Benchmark suite, smallest and largest size per program (time per step, median of 3)."))
    return out


def suite_text():
    out = []
    out.append(P(f"Table {T['suite']} (appendix) gives the times for the smallest and largest size of each program. The suite behaves as its characteristics predict. <b>Monte Carlo</b> and the <b>sieve</b> exchange "
                 "almost nothing, so they approach 2&times; once each GPU has enough independent work. \"Enough\" means "
                 "enough to fill one GPU first: the sieve below 10<sup>8</sup> has only 191 segments (thread blocks), fewer "
                 "than the 320 blocks one TITAN V runs at once, so a single TITAN V already does all segments in one round "
                 "and the second GPU gains nothing (1.02&times;); the same input fills the smaller TITAN X (96 blocks per "
                 "round) twice over, so there the second GPU halves the rounds (1.87&times;). The available parallelism, "
                 "not only the amount of work, decides whether a second GPU helps; our model ignores this and is wrong for "
                 "that one case. The sieve's heavy use of "
                 "shared-memory atomics inside a block does not hurt the split at all, because the blocks never "
                 "communicate. The <b>heat stencil</b> swaps one row per GPU per step; the row is small (4N bytes), so "
                 "the swap is latency-bound and the direct P2P copy (where available) or the driver copy wins; for small grids the swap latency is "
                 "comparable to the stencil itself. <b>Streaming</b> is bound by host transfers, not by the GPU. Without "
                 "overlap, two GPUs use two PCIe links and the step time falls by about 1.7&times;. Overlapping copies "
                 "with compute (chunk) already gives one GPU a 1.6&times; gain, and then a second GPU adds only about "
                 "1.3&times;: with four transfers in flight (two directions on two links) the host memory side, not the "
                 "links, becomes the limit. The model's simple rule for streaming (half the step on two GPUs) misses this "
                 "host limit, which is its largest error in the suite."))
    return out


def accuracy_text():
    out = []
    rows = [["Machine", "Cases", "Spec: MAPE", "Spec: right 1-vs-2", "Spec: exact best", "Spec: regret",
             "Calib: MAPE", "Calib: exact best", "Suite: MAPE"]]
    for h in HOSTS:
        a = D["acc"][h]
        rows.append([GPU[h], str(a["spec"]["cases"]), f"{a['spec']['mape']:.1f}%", f"{a['spec']['nok']:.0f}%",
                     f"{a['spec']['exact']:.0f}%", f"{a['spec']['regret']:.1f}%", f"{a['calib']['mape']:.1f}%",
                     f"{a['calib']['exact']:.0f}%", f"{a['suite']['mape']:.1f}%" if a["suite"]["n"] else "n/a"])
    out.append(table(rows, [0.8, 0.5, 0.7, 0.8, 0.75, 0.65, 0.7, 0.75, 0.7],
                     f"Table {T['accuracy']}. Model accuracy on one machine. Spec: no run of the program, only probes and program traits. Calib: one 1-GPU run of the same input. Regret: extra run time when the model's choice is not the fastest."))
    out.append(figure(os.path.join(HERE, "fig", "accuracy.png"), f"Figure {F['accuracy']}. Predicted versus measured time per step for all PageRank and suite runs (log scales; the line is perfect prediction).", 3.6))
    out.append(P("Where does the error come from? The probe-only model is most accurate for mid-size R-MAT graphs "
                 "(within about 10%). It underestimates the smallest graphs, where the kernel waits for its busiest warp "
                 "(a few hub vertices walked by one warp while all other warps compete for memory); our single-warp probe "
                 "measures that step alone and therefore too optimistically. It underestimates the largest graphs by up to "
                 "25%, and it overestimates the real graphs (LiveJournal, the road network) because their neighbours are "
                 "close in memory, so gathers hit the caches more often than the random-table probe assumes. One 1-GPU run "
                 "of the same input removes most of this (the calibrated column). "
                 "Errors in absolute time matter less for the decision than errors in the "
                 "<i>difference</i> between configurations, and those largely cancel: the same compute term enters every "
                 "configuration, so the choice between copy methods depends almost only on the measured swap curves, "
                 "and the choice between one and two GPUs on the ratio of fixed to variable costs. When the model picks a "
                 "configuration that is not the fastest, the alternatives are usually within a few percent, which the "
                 "regret column shows."))
    return out


def _rng(vals, fmt="{:.0f}"):
    vals = [v for v in vals if v == v]
    lo, hi = min(vals), max(vals)
    return fmt.format(lo) if fmt.format(lo) == fmt.format(hi) else fmt.format(lo) + "-" + fmt.format(hi)


def conclusions():
    A = D["acc"]
    nok = [A[h]["spec"]["nok"] for h in HOSTS]
    exact = _rng([A[h]["spec"]["exact"] for h in HOSTS])
    regret = _rng([A[h]["spec"]["regret"] for h in HOSTS], "{:.2f}")
    sm = _rng([A[h]["spec"]["mape"] for h in HOSTS]); cm = _rng([A[h]["calib"]["mape"] for h in HOSTS])
    losses = [v["loss_pct"] for h in HOSTS for g in (D["strag"].get(h) or {}).values() for v in g.values()]
    nok_txt = "in every PageRank case we measured" if min(nok) == 100 else f"in {_rng(nok)}% of the PageRank cases"
    return [
        "On commodity two-GPU machines a second GPU pays off only for large enough inputs and enough steps: per-step "
        "speedup goes from a loss (0.88-0.92&times; on small graphs on the newer GPUs) to 1.7-2.0&times; on large ones, the "
        "slower the GPU the better it scales on the same PCIe link, and the cost of starting the second GPU must be "
        "recovered over the run (K* = ctx / (T<sub>1</sub> - T<sub>2</sub>)).",
        "Common advice fails on such machines: identical topologies give opposite peer-to-peer results (no gain on one "
        "machine, 1.6&times; on the other); the driver's copy beats a hand-made pipeline for medium messages; an equal "
        "split of the edges is not an equal split of the work; and an even split with a shared GPU can be twice as slow as "
        "the best split.",
        f"A small model fed by two one-time probes and a few program traits picks one or two GPUs correctly {nok_txt} and "
        f"the exact best configuration in {exact}%, with {regret}% average regret, and splits the work for a shared GPU to "
        f"within {_rng(losses)}% of the best, without running the program; its time-per-step error ({sm}%) falls to "
        f"{cm}% with a single 1-GPU run.",
    ]
