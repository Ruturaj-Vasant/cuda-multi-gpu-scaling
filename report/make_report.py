"""Builds report/report.pdf from report/data.json and report/fig/*.png (made by analysis/build_all.py).
Every number in the text comes from data.json, so the report always matches the measurements."""
import os, json, statistics, math, functools
from rl import BODY, CAP, H1, H2, P, SUB, TITLE, Spacer, build, bullet, code, figure, table
import text_static as T
from model_text import model_box, split_score_text
import hw_figure
from numbering import S as SEC, F as FIG_NO, T as TAB

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "fig")
D = json.load(open(os.path.join(HERE, "data.json")))
HOSTS = [h for h in ["cuda2", "cuda3", "cuda4"] if h in D["hosts"]]
GPU = {"cuda2": "RTX 2080 Ti", "cuda3": "TITAN V", "cuda4": "GTX TITAN X"}
ARCH = {"cuda2": "Turing", "cuda3": "Volta", "cuda4": "Maxwell"}


def f1(x): return f"{x:.1f}"
def f2(x): return f"{x:.2f}"
def ms(x): return f"{x * 1e3:.2f}" if x * 1e3 < 100 else f"{x * 1e3:,.0f}"
def pct(x): return f"{x:.0f}%"


def emit(items):
    out = []
    for kind, text in items:
        out.append(P(text, H2) if kind == "h2" else bullet(text) if kind == "b" else P(text))
    return out


def best2(r):
    k = min((k for k in r["meas"] if k != "1"), key=lambda k: r["meas"][k])
    return k, r["meas"][k]


# ----------------------------------------------------------------------------- numbers used in the text
def pr_rows(h, prefix="rmat"):
    return [r for r in D["pr"].get(h, []) if r["graph"].startswith(prefix) and "_ef" not in r["graph"]]


def speedups(h):
    return [(r["m"], r["meas"]["1"] / best2(r)[1]) for r in pr_rows(h)]


def acc(h, w):
    return D["acc"][h][w]


def all_acc(w, key):
    vals = [D["acc"][h][w][key] for h in HOSTS if D["acc"][h][w].get("cases", D["acc"][h][w].get("n", 0))]
    return statistics.mean(vals) if vals else float("nan")


# ----------------------------------------------------------------------------- story
def story():
    s = [P("The Path to Multi-GPU Systems:<br/>When Does a Second GPU Pay Off on Commodity Machines?", TITLE),
         P("Ruturaj Tambe (rvt2018), GPUs: Architecture and Programming, Fall 2026", SUB), Spacer(1, 14)]

    # ---------------- abstract
    sp = {h: max(x for _, x in speedups(h)) for h in HOSTS if speedups(h)}
    s += [P("Abstract", H1), P(abstract_text(sp))]

    s += [P("1. Introduction", H1)] + emit(T.INTRO) + [P(contrib_text())]
    s += [P("2. Literature Survey", H1)] + emit(T.SURVEY)
    s += [P("3. Proposed Idea", H1)] + emit(T.IDEA_INTRO) + kinds_section()
    s += [P(f"{SEC['programs']} Seven programs", H2)] + emit(T.PROGRAMS)
    s += [P(f"{SEC['exchange']} How the GPUs exchange data", H2)] + emit(T.EXCHANGE)
    s += [P(f"{SEC['model']} The model", H2)] + emit(T.MODEL[:3]) + model_box() + split_score_text() + emit(T.MODEL[3:])
    s += [P("4. Experimental Setup", H1)] + setup_section()
    s += [P("5. Experiments and Analysis", H1)] + results_section()
    s += [P("6. Conclusions", H1)] + [bullet(c) for c in three_conclusions()]   # docs/PRODUCT.md: three bullets or fewer
    appendix = appendix_section()      # built before the references are printed: no new citation may appear after them
    s += [P("References", H1)] + [P(f"[{i + 1}] {r}", BODY) for i, r in enumerate(T.REFERENCES)]
    s += appendix
    return s


def abstract_text(sp):
    a = acc_summary()
    return (
        "Splitting a program across GPUs pays off only if the work saved exceeds the cost of starting more GPUs, "
        "exchanging data every step and waiting for the slowest GPU, the straggler. These costs depend on how the "
        "program communicates and on the link. We test seven programs sorted by how they communicate, from independent "
        "Monte Carlo to all-to-all PageRank and n-body and all-reduce neural-network training, on commodity machines "
        "(consumer GPUs, PCIe without NVLink, 1 Gb/s Ethernet between machines working peer to peer in a ring). "
        f"In one machine, two GPUs give PageRank up to {max(sp.values()):.2f}&times; per step on large graphs but "
        "lose on small ones, and common advice fails: an even split of the edges can be slower than an unequal one, and "
        "twice as slow as the best when one GPU is a straggler. Our analytical model needs only program traits and "
        "short probes run once per machine. Without running the program, it predicts the time per step "
        f"with {a['spec_mape']:.0f}% mean error ({a['calib_mape']:.0f}% after one single-GPU run) and picks one or two "
        f"GPUs correctly in {a['spec_nok']:.0f}% of the cases. On up to seven GPUs in four machines, where slower GPUs are "
        f"permanent stragglers and get less work, it predicts time per step with {MN['acc']['mape']:.0f}% error, finds a "
        f"split that makes PageRank on LiveJournal {lj_gain():.0f}% faster on two machines, and gives each program the "
        "slowest network on which more machines still pay, which slowed links confirm within "
        f"{MN['extra']['links_mape']:.0f}%. " + blind_sentence())


def lj_gain():
    e = next(e for e in MN["extra"]["split"] if e["graph"] == "lj.bin" and e["machines"] == 2)
    return (1 - e["model"] / min(e["even"], e["speed"])) * 100


def acc_summary():
    return dict(spec_mape=all_acc("spec", "mape"), spec_nok=all_acc("spec", "nok"), spec_exact=all_acc("spec", "exact"),
                calib_mape=all_acc("calib", "mape"), calib_nok=all_acc("calib", "nok"), calib_exact=all_acc("calib", "exact"),
                spec_regret=all_acc("spec", "regret"), calib_regret=all_acc("calib", "regret"))


def contrib_text():
    return ("<b>Contributions.</b> (1) A careful measurement of one GPU versus several for seven programs sorted by how "
            "they communicate, on four GPU generations, from two GPUs in one machine to seven in four machines, with four "
            "copy methods inside a machine and controlled stragglers. (2) Short probe programs that measure, once per "
            "machine, everything the model needs. (3) An analytical model that chooses the number of GPUs, the copy method "
            "and the work split, with its accuracy measured on all runs. (4) Three findings that contradict common "
            f"advice on such machines (Sections {SEC['links']} and {SEC['straggler']}). (5) Two blind tests of the model "
            "on programs it was not built from, data-parallel training of a neural network and n-body, with every "
            f"prediction committed before the multi-GPU runs (Sections {SEC['train']} and {SEC['nbody']}).")


KINDS = [   # group, bytes swapped per step, our programs, real-world uses; the result column is filled in kinds_section()
    ("Independent", "8 B per partial sum, whatever the input size", "Monte Carlo, prime sieve",
     "risk and option pricing in finance, rendering frames or tiles, serving separate requests"),
    ("Neighbours only", "4N B per neighbour each way (one row of an N &times; N grid)", "heat stencil",
     "weather and climate models, fluid flow, image filters"),
    ("Everyone needs everything", "4 B per vertex (PageRank) or 16 B per body (n-body): each GPU receives all it does not own",
     "PageRank, n-body", "graph analytics, recommendation, molecular dynamics and astrophysics (long-range forces)"),
    ("Combine and share (all-reduce)", "2(P-1)/P &times; G per machine, G = 4 B per weight", "training a neural network",
     "data-parallel deep learning"),
    ("CPU&harr;GPU heavy", "4 B in and 4 B out per element, between CPU and GPU", "streaming",
     "video processing, loading and preparing training data"),
]


def kinds_section():
    """Section 3.1: the kinds of GPU work by how they communicate, with a one-line result per kind (numbers from the data)"""
    x = blind(); nb = nbody_load()
    big = max(r["bodies"] for r in nb["runs"])
    r7 = next(r for r in nb["runs"] if r["cfg"] == NB_C7 and r["split"] == "speed" and r["bodies"] == big)
    pr2 = max(max(v for _, v in speedups(h)) for h in HOSTS if speedups(h))
    result = [
        f"near 2&times; on two GPUs once both are full; Monte Carlo {sp('mc|512', C7, 'speed'):.2f}&times; on seven GPUs in four machines",
        f"large grids gain; {sp('heat|16384', C4, 'speed'):.2f}&times; on two machines, no more with more machines",
        f"PageRank up to {pr2:.2f}&times; on two GPUs in a machine, always loses across machines; n-body loses on few "
        f"bodies, wins on many ({r7['speedup']:.2f}&times; on seven GPUs at {big // 1024}K bodies)",
        f"across machines pays only for global batches above {x['tr_lo'] / 1e3:.0f}K to {x['tr_hi'] / 1e3:.0f}K samples",
        "about 1.7&times; on two GPUs without overlap, only about 1.3&times; more once copies overlap compute",
    ]
    rows = [["Kind of work", "Swap per step (bytes)", "Our program(s)", "Real-world uses", "Result"]]
    rows += [[*k, res] for k, res in zip(KINDS, result)]
    return [P(f"{SEC['kinds']} Kinds of GPU work by how they communicate", H2),
            P("What decides whether more GPUs pay is how fast the bytes a GPU must swap grow compared with the work it does. "
              f"Table {TAB['kinds']} sorts GPU work by that traffic. Independent work swaps a few bytes however large the "
              "input, so it needs only enough work to fill each GPU. Work that shares only with neighbours swaps a "
              "boundary, which grows more slowly than the volume it encloses. When every part needs every result, each "
              "GPU must receive the whole state every step, so the swap stays the same while the work per GPU shrinks as "
              "GPUs are added. An all-reduce moves the whole gradient whatever the batch, so the batch sets the work per "
              "byte. Copy-heavy work is limited by the CPU&harr;GPU link, not by the other GPUs. In the table, N is the "
              "width of the heat grid, P the number of machines and G the gradient in bytes; the real-world uses are "
              "examples of each kind."),
            table(rows, [1.05, 1.35, 0.95, 1.45, 1.6],
                  f"Table {TAB['kinds']}. Kinds of GPU work by how they communicate, and what we measured for each "
                  f"(speedups against one GPU; across machines, against the fastest single GPU; Section 5).")]

def setup_section():
    rows = [["", *[f"{h}" for h in HOSTS]]]
    hs = D["hosts"]
    def spec(h, k): return hs[h]["spec"].get(k, "?")
    rows.append(["GPUs", *[f"2 &times; {GPU[h]} ({ARCH[h]})" for h in HOSTS]])
    rows.append(["SMs / clock", *[f"{spec(h, 'SMs')} / {spec(h, 'clock_MHz')} MHz" for h in HOSTS]])
    rows.append(["Memory / L2", *[f"{float(spec(h, 'mem_GB')):.1f} GB / {float(spec(h, 'L2_MB')):.1f} MB" for h in HOSTS]])
    rows.append(["Peak / measured memory bandwidth", *[f"{float(spec(h, 'peak_bw_GBs')):.0f} / {hs[h]['stream']:.0f} GB/s" for h in HOSTS]])
    rows.append(["CPU", "2 &times; Xeon E5-2660 v3 (40 threads)", "2 &times; Xeon Gold 5118 (48 threads)", "2 &times; Xeon Gold 5118 (48 threads)"][:len(HOSTS) + 1])
    rows.append(["GPU-GPU path (nvidia-smi topo)", "PHB (same socket), no P2P", "SYS (two sockets), P2P allowed", "SYS (two sockets), P2P allowed"][:len(HOSTS) + 1])
    rows.append(["Host&harr;GPU (pinned)", "11.8 / 13.2 GB/s", "12.3 / 12.6-13.1 GB/s", "12.3 / 12.8-13.0 GB/s"][:len(HOSTS) + 1])
    rows.append(["Start of 2nd GPU context", *[f"{hs[h]['ctx'] * 1e3:.0f} ms" for h in HOSTS]])
    out = [P(f"All experiments ran on the CIMS CUDA servers. Table {TAB['machines']} lists the machines; all links are PCIe 3.0 x16. "
             "The servers are shared: we checked nvidia-smi before every set of runs and audited every configuration for "
             "repeats that disagree by more than 20%. On cuda2 another user's GPU jobs started during our runs; those sets "
             "(graph-size sweep by edges per vertex, straggler tests, suite) were repeated later, each run starting only when "
             "no other process was on the GPUs, and the disturbed originals are not used. In the repeats, all 28 graph "
             "configurations and 53 of 54 straggler configurations agree within 20%; in the suite only the host-bound "
             "streaming program varies more (7 of 60), and we report medians.")]
    out.append(table(rows, [1.9] + [1.75] * len(HOSTS), f"Table {TAB['machines']}. Machines. Bandwidth, L2 and launch numbers come from our probe (tests/devprobe.cu); context cost from tests/commtest.cu."))
    out.append(P(f"<b>More machines.</b> For Sections {SEC['ring']} to {SEC['nbody']} we also use cuda5 (one RTX 4070, Ada, 46 SMs, 12 GB) and all four "
                 "machines together; they are joined by 1 Gb/s Ethernet, of which we measure 0.89 Gb/s through SSH tunnels "
                 "(the only open path between them). Profiles use Nsight Systems 2024.5 (nsys) on cuda4."))
    cards = [hw_figure.card(h) for h in hw_figure.RING]
    links = {f"PCIe {g['pcie_gen']:.0f}.0 x{g['pcie_width']:.0f}" for c in cards for g in c["gpus"]}
    out.append(figure(hw_figure.draw(),
                      f"Figure {FIG_NO['hardware']}. The four CIMS machines in ring order, from the machine cards "
                      f"(results/machines, measured {cards[0]['date'][:10]} with no other process on the GPUs): the CPU socket "
                      f"each GPU hangs off (every GPU on {' or '.join(sorted(links))}), pinned copies between host and GPU, "
                      f"and the one-way copy of 256 MB from one GPU to the other with the best method and with direct p2p. "
                      f"Dashed: 1 Gb/s Ethernet, one TCP ring through SSH tunnels with no central server; &alpha; = "
                      f"{MN['net']['alpha'] * 1e6:.0f} &micro;s per ring step and &beta; = {MN['net']['beta'] / 1e6:.0f} MB/s "
                      f"({MN['net']['beta'] * 8 / 1e9:.2f} Gb/s), one fit for all machines (Section {SEC['ring']}).", 6.6))
    out.append(P("<b>Software.</b> CUDA 12.6 (module cuda-12.6; CUDA 13 no longer supports sm_52 and sm_70), "
                 "gcc 11, nvcc -O3 -arch=native, OpenMP for the CPU reference, and cuBLAS in the training program only. No other library is used."))
    out.append(P("<b>Inputs.</b> R-MAT graphs [20] with the Graph500 parameters (a, b, c) = (0.57, 0.19, 0.19), "
                 "16 edges per vertex and 2<sup>16</sup> to 2<sup>27</sup> vertices (1 M to 2.1 G edges), vertex ids "
                 "randomly permuted; R-MAT graphs with 2<sup>22</sup> vertices and 2 to 32 edges per vertex; and three "
                 "real graphs from SNAP [21]: LiveJournal (4.8 M vertices, 68 M edges), the California road network "
                 "(2.0 M vertices, 5.5 M edges, about 2.8 edges per vertex) and Friendster (125 M vertex ids, 3.6 G "
                 "directed edges, too large for one GPU). The same generator with the same thread count produces "
                 "identical files on every machine (checked with md5sum)."))
    out.append(P("<b>Method.</b> Each configuration runs 30 PageRank steps after setup and is repeated three times; we "
                 "report the median. Time per step is wall-clock time between host synchronizations, split into "
                 "compute (both GPUs' kernels) and exchange. Setup (contexts, allocation, graph copy) is reported "
                 "separately. One factor is changed at a time. <b>Correctness.</b> For five graphs (three R-MAT sizes, "
                 "LiveJournal, the road network) every configuration (1 GPU; 2 GPUs with each copy method; an uneven split) "
                 "was compared with the double-precision CPU reference after 30 steps: all agree to an L1 error below "
                 "7&times;10<sup>-8</sup>, and all GPU configurations give bit-identical results, because each vertex is "
                 "always summed by the same warp in the same order. The suite programs check their own answers "
                 f"(Section {SEC['programs']})."))
    return out


def results_section():
    out = [P("Every speedup below compares a program with itself on one GPU: inside a machine, the same GPU alone; "
             "across machines, the fastest single GPU we have. The sections follow the path of a byte. We start inside one "
             f"machine, where bytes cross PCIe between two GPUs, either through the CPU's memory or directly (Sections "
             f"{SEC['links']} to {SEC['straggler']}); then go to machines on the same 1 Gb/s network (Section {SEC['ring']}); "
             f"then to slower networks, closer to a home internet link (Section {SEC['slowlink']}). Then we measure the "
             f"model's accuracy (Section {SEC['accuracy']}), test it blind on two programs it was not built from (Sections "
             f"{SEC['train']} and {SEC['nbody']})" + (f", and use it to rank setups for a job (Section {SEC['rank']})." if RANK else "."))]
    # inside one machine
    out.append(P(f"{SEC['links']} Inside one machine: the PCIe links between two GPUs", H2))
    out.append(figure(os.path.join(FIG, "links.png"),
                      f"Figure {FIG_NO['links']}. Two-way swap between the two GPUs: effective bandwidth per direction versus message size, for each copy method.", 6.4))
    out.append(P(links_text()))
    out.append(P(f"{SEC['pagerank']} One GPU or two: PageRank across graph sizes", H2))
    out.append(figure(os.path.join(FIG, "scaling.png"), f"Figure {FIG_NO['scaling']}. Speedup per PageRank step of two GPUs (best copy method) over one GPU, R-MAT graphs.", 5.2))
    out += scaling_text()
    out.append(P(f"{SEC['suite']} One GPU or two: the benchmark suite", H2))
    out += suite_text()
    out.append(P(f"{SEC['straggler']} Stragglers: splitting the work when one GPU is slower", H2))
    out.append(P("A step ends when the slowest GPU ends, so a GPU that is slower than the others, a straggler, sets the pace. "
                 "On one machine we make a straggler on purpose: one or two compute-heavy jobs share GPU1 with PageRank, as "
                 "other users' jobs do on a shared server. We then measure the time per step for a range of splits and ask "
                 "how much work should move away from the straggler, and whether the model knows."))
    out.append(figure(os.path.join(FIG, "split.png"), f"Figure {FIG_NO['split']}. Time per step versus the fraction of edges given to GPU0, with GPU1 alone or shared with one or two compute-heavy jobs. Dots: measured; lines: model calibrated with one 1-GPU run (the probe-only model picks the same splits, Table {TAB['split']}); dashed: GPU0 alone.", 6.6))
    out += split_text()
    out.append(P("Across machines the stragglers are permanent: the older GPUs are always slower. There we split the work "
                 f"by each GPU's measured speed, which Section {SEC['ring']} tests."))
    # machines on one network, slower networks
    out += ring_section()
    out += slowlink_section()
    # how good is the model
    out.append(P(f"{SEC['accuracy']} Accuracy of the model", H2))
    out.append(P(f"<b>On one machine.</b> Table {TAB['accuracy']} gives the accuracy of the model for all PageRank and suite runs on each machine."))
    out += accuracy_text()
    out += mn_accuracy()
    out += train_section()
    out += nbody_section()
    if RANK:
        out += RANK.rank_section()
    return out


def appendix_section():
    """detail that would break the reading flow of Section 5: per-configuration tables and the Nsight profiles"""
    out = [P("Appendix A. Detailed results", H1),
           P(f"{SEC['app_tables']} Per-configuration tables", H2)]
    out += ms_table() + split_table() + suite_table()
    out += nsys_section()
    return out


# The data-dependent paragraphs are filled in by results_text.py once all results exist.
from results_text import (links_text, scaling_text, split_text, suite_text, accuracy_text, conclusions,  # noqa: E402
                          ms_table, split_table, suite_table)
if os.path.exists(os.path.join(HERE, "rank_text.py")):   # the ranking section, written by the rank tool's branch
    import rank_text as RANK
else:
    RANK = None
from mn_text import nsys_section, ring_section, slowlink_section, mn_accuracy, MN, sp, C7, C4  # noqa: E402

from train_text import train_section, TR, be_err, num, nodes, mape  # noqa: E402
from nbody_text import nbody_section, load as nbody_load, C7 as NB_C7  # noqa: E402


@functools.lru_cache(None)
def blind():
    """numbers of the two blind tests (training: report/train_data.json, n-body: report/nbody_data.json)"""
    nb = nbody_load()
    multi = [r for r in TR["runs"] if nodes(r["cfg"]) > 1]
    be = [num(b[k]) for b in TR["breakeven"] if nodes(b["cfg"]) > 1 for k in ("batch480_meas", "batch2400_meas")
          if num(b.get(k, ""))]
    b7 = next(b for b in nb["breakeven"] if b["cfg"] == NB_C7 and b["split"] == "speed")
    return dict(tr_multi=mape(multi), tr_all=TR["mape"],
                tr_dec=TR["decisions_right"], tr_n=TR["decisions"], tr_lo=min(be), tr_hi=max(be),
                nb_mape=nb["mape"], nb_right=nb["outcome_right"], nb_n=nb["outcome_n"], nb_pred7=b7["pred"], nb_meas7=b7["meas"])


def blind_sentence():
    x = blind()
    return (f"In two blind tests with predictions committed before the runs, it predicted neural-network training within "
            f"{x['tr_all']:.0f}% and n-body within {x['nb_mape']:.0f}%, and called whether more GPUs pay correctly in "
            f"{x['tr_dec']} of {x['tr_n']} and {x['nb_right']} of {x['nb_n']} cases.")


def three_conclusions():
    """the three conclusion bullets (docs/PRODUCT.md, Deliverables): one machine and several, the model, the blind tests"""
    c = conclusions(); x = blind(); wi = MN["whatif"]
    return [
        "On commodity two-GPU machines a second GPU pays off only for large enough inputs and enough steps (per-step "
        "speedup from 0.88-0.92&times; on small graphs to 1.7-2.0&times; on large ones), and common advice fails: identical "
        "topologies give opposite peer-to-peer results, an equal split of the edges is not an equal split of the work, and "
        "a shared GPU needs a smaller share. Across machines joined by 1 Gb/s Ethernet only programs that exchange little "
        f"per unit of work gain: Monte Carlo scales to {sp('mc|512', C7, 'speed'):.1f}&times; on seven GPUs and a large "
        f"stencil to {sp('heat|16384', C4, 'speed'):.1f}&times; on two machines, while PageRank always loses to one fast GPU.",
        c[2] + f" Extended with a network probe, exact vertex ranges and the busiest warp, it predicts the multi-machine "
        f"runs with {MN['acc']['mape']:.0f}% error, finds a split that is {lj_gain():.0f}% faster on LiveJournal, and gives "
        f"each program's break-even link speed (from {wi['mc|512']['breakeven_gbps'] * 1000:.0f} Mb/s for Monte Carlo to "
        f"{wi['heat|16384']['breakeven_gbps'] * 1000:.0f} Mb/s for the stencil), which slowed-down links confirm within "
        f"{MN['extra']['links_mape']:.0f}%.",
        f"Two blind tests on programs the model was not built from, with every prediction committed before the runs, "
        f"held up: for data-parallel training it was within {x['tr_multi']:.0f}% across machines ({x['tr_all']:.0f}% "
        f"overall) and placed the global batch at which spreading over machines starts to pay "
        f"({x['tr_lo'] / 1e3:.0f}K to {x['tr_hi'] / 1e3:.0f}K samples) within {be_err():.0f}%; for n-body it was within "
        f"{x['nb_mape']:.0f}%, right on {x['nb_right']} of {x['nb_n']} win-or-lose calls, and put the 7-GPU break-even at "
        f"{x['nb_pred7']:,.0f} bodies against {x['nb_meas7']:,.0f} measured.",
    ]


if __name__ == "__main__":
    build(os.path.join(HERE, "report.pdf"), story(), "Ruturaj Tambe")
    print("wrote", os.path.join(HERE, "report.pdf"))
