"""Section 3.4: the model in a framed box, one exchange formula per communication pattern, the table of inputs,
and the split score. The formulas are those the code computes: analysis/mn_analyze.py predict (Monte Carlo, heat,
PageRank), analysis/mn_nbody.py predict and analysis/mn_train.py predict. Numbers come from report/mn_data.json and
report/rank_data.json."""
import os, json
from rl import P, BODY, boxed, table
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from numbering import S, T, BOX

HERE = os.path.dirname(os.path.abspath(__file__))
MN = json.load(open(os.path.join(HERE, "mn_data.json")))
EQ = ParagraphStyle("eq", parent=BODY, fontSize=12, leading=17, alignment=TA_CENTER, spaceBefore=2, spaceAfter=6)
SMALL = ParagraphStyle("boxtext", parent=BODY, fontSize=10, leading=13, spaceAfter=3)


def model_box():
    a, b = MN["net"]["alpha"], MN["net"]["beta"]
    lines = [
        P(f"<b>Box {BOX['model']}. The model, in the form used across machines and in the blind tests</b>", SMALL),
        P("T<sub>step</sub> = max<sub>k</sub> ( T1<sub>k</sub> &middot; s<sub>k</sub> ) + X(pattern, B, link) + L", EQ),
        P("T1<sub>k</sub>: time of one step of the whole input on GPU k alone (measured); s<sub>k</sub>: the share of the "
          "work GPU k gets; B: bytes the biggest machine sends per step; N: machines in the ring; &alpha;, &beta;: "
          "latency per ring step and bandwidth of the link; L: copies between GPU and host over PCIe. For PageRank the "
          "compute term of GPU k is the larger of T1<sub>k</sub> &middot; s<sub>k</sub> and its busiest warp's critical "
          "path.", SMALL),
        P("<b>Exchange per pattern</b> (X = 0 on one machine):", SMALL),
        P("&bull; none (Monte Carlo): X = (N-1)&alpha;, one number passed round the ring", SMALL),
        P("&bull; neighbours (heat): X = &alpha; + B/&beta; on two machines, 2(&alpha; + B/&beta;) on more; "
          "B = one grid row", SMALL),
        P("&bull; all-gather (PageRank, n-body): X = (N-1)(&alpha; + B/&beta;); PageRank adds 2(N-1)&alpha; for the "
          "two sums it also shares each step", SMALL),
        P("&bull; all-reduce (training): X = 2(N-1)(&alpha; + G/(N&beta;)), G = gradient bytes", SMALL),
        P("<b>Split score</b> S = T1 / X: N equal GPUs with an even split pay off only if S &gt; N/(N-1) "
          "(two GPUs: S &gt; 2).", SMALL),
    ]
    rows = [["Measured once per machine (probes)", "Measured or known once per program"],
            [f"&alpha; = {a * 1e6:.0f} &micro;s per ring step and &beta; = {b / 1e6:.0f} MB/s: network probe, a ring "
             "all-gather of 4 KB to 16 MB on 2 to 4 machines",
             "T1 on each GPU type: one 1-GPU run of the program and input on each type"],
            ["PCIe host&harr;GPU rate: pinned-copy probe (the model uses 12 GB/s)",
             "B and the pattern: from the program (4 B per vertex, 16 B per body, 4 B per weight, one row of 4 B per point)"],
            ["swap time between the two GPUs of a machine, per copy method: swap probe",
             "PageRank only: the exact vertex range of each GPU and its busiest warp, from the graph"],
            ["cost of starting a second GPU: context probe", "the number of steps K, when the run's total time matters"]]
    return [boxed(lines),
            P("", BODY),
            table(rows, [3.1, 3.1], f"Table {T['model_inputs']}. The model's inputs. None of them needs a run of the "
                  "program on more than one GPU.")]


WORDS = {1: "One", 2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six"}


def split_score_text():
    """the derivation of the split score, with example values when rank_data.json has them"""
    base = ("<b>The split score.</b> With N equal GPUs and an even split, a step takes T1/N + X instead of T1 (leaving out "
         "L), which is shorter only when T1(1 - 1/N) &gt; X, that is when S = T1/X &gt; N/(N-1). The score says in one "
         "number how much work a program does per byte it must exchange, measured in time. It is exact only for equal "
         "GPUs and an even split; with unequal GPUs or another split the full formula decides.")
    rk = os.path.join(HERE, "rank_data.json")
    W = [w for w in json.load(open(rk))["workloads"] if w.get("best_multi_machine")] if os.path.exists(rk) else []
    if W:                         # S of the measured best setup across machines (analysis/rank.py, D-023)
        bm = {w["wl"]: w["best_multi_machine"] for w in W}
        lose = [w for w in W if w["best_multi_machine"]["S"] > w["best_multi_machine"]["need"]
                and w["best_multi_machine"]["speedup"] <= 1]
        names = [w["name"][0].lower() + w["name"][1:] for w in lose]
        t = (f" Across machines the GPUs are never all equal, so there S is a guide, not a rule (Section {S['rank']}). "
             f"For the best measured setup across machines, S is {bm['mc|512']['S']:.3g} for Monte Carlo, which gains, "
             f"and {bm['pr|lj.bin']['S']:.2g} for PageRank on LiveJournal, which loses. {WORDS.get(len(lose), str(len(lose)))} workloads have S above "
             f"N/(N-1) and still lose ({'; '.join(names)}), because their best setups also hold slower GPUs.")
        return [P(base + t)]
    return [P(base)]
