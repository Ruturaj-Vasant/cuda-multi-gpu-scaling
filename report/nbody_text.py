"""Report section for the n-body blind test (D-021), built from report/nbody_data.json (analysis/mn_nbody.py).
Every number comes from that file; nothing is typed in by hand."""
import os, json, statistics
from rl import P, H2, figure
from numbering import S, F
import text_static as T

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "fig")
C7 = "cuda3:0,1 cuda2:0,1 cuda5:0 cuda4:0,1"
C2M = "cuda3:0 cuda5:0"
C1M = "cuda3:0,1"
C4M = "cuda3:0,1 cuda2:0,1"
GEMS = ("L. Nyland, M. Harris and J. Prins, \"Fast N-body simulation with CUDA,\" in GPU Gems 3, H. Nguyen, Ed., "
        "Addison-Wesley, 2007, ch. 31.")


def load(path=os.path.join(HERE, "nbody_data.json")):
    return json.load(open(path))


def k(n):
    return f"{n // 1024}K"


def be_text(b, which):
    v = b[which]
    return f"{v:,.0f} bodies" if v else (b["pred_note"] if which == "pred" else b["meas_note"])


def nbody_section(num=S["nbody"], fig_no=F["nbody"], nb=None, fig_dir=FIG):
    NB = nb or load()
    R = NB["runs"]
    def run(cfg, split, n): return next((r for r in R if r["cfg"] == cfg and r["split"] == split and r["bodies"] == n), None)
    def be(cfg, split): return next((b for b in NB["breakeven"] if b["cfg"] == cfg and b["split"] == split), None)
    if GEMS not in T.REFERENCES:        # appended when the section is built, so references follow first citation
        T.REFERENCES.append(GEMS)
    ref_gems = 1 + T.REFERENCES.index(GEMS)
    ref_matz = 1 + next(i for i, r in enumerate(T.REFERENCES) if "Matz" in r)
    sizes = sorted(set(r["bodies"] for r in R)); small, big = sizes[0], sizes[-1]
    n, c = NB["net"], NB["check"]
    out = [P(f"{num} A blind test: n-body", H2)]
    out.append(P(
        f"The multi-machine model was built from the programs it predicts. To test it on a program it had never seen we "
        f"added all-pairs n-body, which Matz and Fr&ouml;ning list among partitioned GPU applications [{ref_matz}]. Its work "
        f"grows as N&sup2; while its exchange (every position, every step) grows as N, so the model should predict a loss on "
        f"few bodies and a win on many. Each GPU owns a slice of the bodies and computes the forces on it from all bodies "
        f"(shared-memory tiles after Nyland, Harris and Prins [{ref_gems}]); the machines then swap positions with the same "
        f"ring all-gather as PageRank. The model is unchanged: one-GPU time &times; share, plus (N&minus;1)(&alpha; + B/&beta;) "
        f"with &alpha; = {n['alpha'] * 1e6:.0f} &micro;s and &beta; = {n['beta'] / 1e6:.0f} MB/s, plus PCIe copies at "
        f"12 GB/s. Its only n-body inputs were one-GPU runs of each size on each GPU type, and its predictions for every "
        f"configuration were committed (commit {NB['pred_commit']}) before any timed multi-GPU run. On {c['bodies']:,} "
        f"bodies, a size not timed, every configuration from 1 to 7 GPUs matched a double-precision CPU run within "
        f"{float(f'{c["dx"]:.1e}'.split('e')[0])} &times; 10<super>{int(f'{c["dx"]:.1e}'.split('e')[1])}</super> in position."))
    out.append(figure(os.path.join(fig_dir, "mn_nbody.png"),
                      f"Figure {fig_no}. N-body: speedup over the fastest single GPU (RTX 4070), speed-weighted split. "
                      "Dashed: the committed predictions; markers: measured (median of three).", 6.6))
    b7, b2, b4 = be(C7, "speed"), be(C2M, "speed"), be(C4M, "speed")
    r7s, r7b = run(C7, "speed", small), run(C7, "speed", big)
    dec = NB["decisions"]
    right = sum(d["multi_right"] for d in dec)
    worst = max(dec, key=lambda d: d["regret"])
    over = sum(r["pred"] > r["t"] for r in R)
    signed = 100 * statistics.mean(r["pred"] / r["t"] - 1 for r in R)
    wrong = [r for r in R if r["win"] != r["pred_win"]]
    txt = (f"<b>Result.</b> Over the {NB['n']} measured configurations (6 GPU sets, 2 splits, {len(sizes)} sizes from "
           f"{k(small)} to {k(big)} bodies) the model's mean error is {NB['mape']:.0f}%. It was pessimistic: it predicted "
           f"a longer time in {over} of {len(R)} cases (mean signed error {signed:+.0f}%). It called win or lose against "
           f"the fastest single GPU correctly in {NB['outcome_right']} of {NB['outcome_n']}")
    if wrong:
        lo = min(min(r["speedup"], r["pred_speedup"]) for r in wrong); hi = max(max(r["speedup"], r["pred_speedup"]) for r in wrong)
        txt += f"; every miss was a near tie, with predicted and measured speedups between {lo:.2f} and {hi:.2f}"
    txt += ". "
    if b7 and r7s and r7b:
        txt += (f"On all seven GPUs it predicted break-even at {be_text(b7, 'pred')}; measured, {be_text(b7, 'meas')}. "
                f"At {k(small)} bodies they are {1 / r7s['speedup']:.1f}&times; slower than one RTX 4070 (predicted "
                f"{1 / r7s['pred_speedup']:.1f}&times;); at {k(big)} they are {r7b['speedup']:.2f}&times; faster "
                f"(predicted {r7b['pred_speedup']:.2f}&times;). ")
    if b4:
        txt += f"On four GPUs in two machines: predicted {be_text(b4, 'pred')}, measured {be_text(b4, 'meas')}. "
    if b2:
        txt += (f"The worst break-even was TITAN V + RTX 4070 on two machines: predicted {be_text(b2, 'pred')}, "
                f"measured {be_text(b2, 'meas')}. ")
    txt += (f"Choosing between one GPU and many, it was right for all {right} of {len(dec)} sizes, and its pick was at "
            f"most {worst['regret'] * 100:.0f}% slower than the best configuration measured.")
    out.append(P(txt))
    # where the error comes from
    ms = [r for r in R if r["machines"] > 1 and r["split"] == "speed"]
    nr = [r["net"] / r["pnet"] for r in ms]
    ev = run(C2M, "even", big)
    lim = (f"<b>Where the model errs.</b> Two of its assumptions did not hold. First, it adds compute and exchange. With "
           f"the speed-weighted split the exchange time measured on the first machine (which also holds any wait for a slower "
           f"machine) was {min(nr):.2f} to {max(nr):.2f}&times; (median {statistics.median(nr):.2f}) the probe-based value. With an equal split on unequal "
           f"GPUs the error is larger: on TITAN V + RTX 4070 at {k(big)} bodies the TITAN V spent {ev['net'] * 1e3:.1f} ms "
           f"per step in the exchange against {ev['pnet'] * 1e3:.1f} ms predicted. Our reading (not profiled) is that the "
           f"faster GPU's idle time hides the transfer: a block fits in the 8 MB socket buffer, so the slower machine hands it "
           f"over and goes on. ")
    t1 = NB["t1"]; ns = sorted(t1, key=int)
    def rate(h): return [int(n) ** 2 / t1[n][h] / 1e9 for n in ns]
    r3, r4 = rate("cuda3"), rate("cuda4")
    lim += (f"We have not found why the probe overstates the exchange. Second, &lsquo;one-GPU time &times; share&rsquo; "
            f"assumes a GPU's speed per pair of bodies does not depend on how many bodies it holds. The calibration already "
            f"shows that it does: {min(r3):.0f} to {max(r3):.0f} billion pairs/s on the TITAN V and {min(r4):.0f} to "
            f"{max(r4):.0f} on the GTX TITAN X, depending on the size. ")
    if r7b and "cuda4" in r7b["machine_names"]:
        j = r7b["machine_names"].index("cuda4"); g = r7b["gpu_hosts"].index("cuda4")
        others = [x for i, x in enumerate(r7b["machine_comp"]) if i != j]
        rate4 = r7b["gpu_bodies"][g] * big / r7b["machine_comp"][j] / 1e9
        lim += (f"On all seven GPUs at {k(big)} bodies each GTX TITAN X held {r7b['gpu_bodies'][g]:,} bodies and ran at "
                f"{rate4:.0f} billion pairs/s, below every one-GPU calibration run of that GPU (not profiled), so its machine took "
                f"{r7b['machine_comp'][j] * 1e3:.0f} ms per step against {min(others) * 1e3:.0f} to {max(others) * 1e3:.0f} ms "
                f"for the other three, and the measured compute was {r7b['comp'] / r7b['pcomp']:.2f}&times; the predicted. ")
    lim += ("The extreme case is a slice too small to fill a GPU, where fixed costs do not shrink with the share at all. "
            "The force kernel splits each body's loop into chunks so that a small slice still gives every SM work; this was "
            "chosen when the program was written, before any prediction, but the model itself has no term for slice "
            "size, so this remains a known limit of the model. ")
    m1b = run(C1M, "even", big)
    if m1b:
        lim += (f"Copies inside a machine matched ({m1b['loc'] * 1e3:.2f} ms measured, {m1b['ploc'] * 1e3:.2f} ms predicted "
                f"at {k(big)} bodies): n-body copies through host memory, not GPU to GPU. ")
    o = NB["others"]
    lim += (f"These runs used a looser rule than Section {S['ring']}: a run went ahead if another user's GPU process used under 5% "
            f"of the GPU, and logged it. In the event no timed run had another user on its GPUs "
            f"({o['timed_with_others']} of {o['timed']})")
    if o["calib_with_others"]:
        lim += (f"; {len(o['calib_with_others'])} of {o['calib']} one-GPU calibration runs did, and they differ from their "
                f"clean repeats by at most {max(abs(x['dev']) for x in o['calib_with_others']) * 100:.1f}%")
    lim += "."
    out.append(P(lim))
    return out
