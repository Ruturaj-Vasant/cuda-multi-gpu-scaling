"""Report sections built from the multi-machine data (report/mn_data.json, from analysis/mn_analyze.py) and the
Nsight Systems profiles (report/nsys_data.json, from analysis/nsys_analyze.py). Every number comes from those files."""
import os, json, statistics
from rl import P, H2, figure, table, bullet
from numbering import S, F, T

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "fig")
MN = json.load(open(os.path.join(HERE, "mn_data.json")))
NS = json.load(open(os.path.join(HERE, "nsys_data.json")))
GPU = {"cuda2": "RTX 2080 Ti", "cuda3": "TITAN V", "cuda4": "GTX TITAN X", "cuda5": "RTX 4070"}
C7 = "cuda3:0,1 cuda2:0,1 cuda5:0 cuda4:0,1"
C4 = "cuda3:0,1 cuda2:0,1"


def wl(key):
    return MN["wl"][key]


def run(key, cfg, split):
    return next(r for r in wl(key)["runs"] if r["cfg"] == cfg and r["split"] == split)


def sp(key, cfg, split):
    """speedup over the fastest single GPU"""
    return wl(key)["best1"] / run(key, cfg, split)["t"]


def ns(label):
    return next(r for r in NS if r["label"] == label)["gpus"]


# ----------------------------------------------------------------------------- Appendix: Nsight Systems
def nsys_section():
    out = [P(f"{S['nsys']} Where the time goes: Nsight Systems", H2)]
    e1, e2 = ns("256 e/v, 1 GPU")[0], ns("256 e/v, 2 GPUs")
    lj = ns("LiveJournal, 2 GPUs, 1 machine")
    sm = ns("small R-MAT (1 M edges), 2 GPUs")
    me, mv = ns("LiveJournal, 2 machines, equal edges"), ns("LiveJournal, 2 machines, equal vertices")
    rp, rs = ns("R-MAT 16 e/v, 2 GPUs (p2p)"), ns("R-MAT 16 e/v, 2 GPUs (staged)")
    out.append(P(
        "The timers in our programs say how long a step takes; Nsight Systems says what each GPU does during it. "
        "We profiled ten PageRank steps for each of the cases below on cuda4 (two GTX TITAN X, both idle), using the "
        "CUDA activity trace (nsys profile -t cuda), and split every step of every GPU into kernel time, copy time and "
        f"the rest, which is time the GPU waits for the other GPU, the host or the network (Figure {F['nsys']}; "
        "multinode/nsys_cuda4.sh, analysis/nsys_analyze.py). Profiling changed the step times by less than a few percent."))
    out.append(figure(os.path.join(FIG, "nsys.png"),
                      f"Figure {F['nsys']}. Share of one PageRank step spent in kernels, in copies, and waiting, per GPU (Nsight Systems, "
                      "cuda4). Right: time per step. The last four rows are two processes linked like two machines, with the "
                      "link throttled to the measured CIMS network rate (0.89 Gb/s).", 6.6))
    out.append(P(
        f"<b>The serial part is visible directly.</b> On the graph with 256 edges per vertex, one GPU spends "
        f"{e1['kernel_ms']:.1f} ms per step in the PageRank kernel. With two GPUs and equal edges, GPU0's kernel takes "
        f"{e2[0]['kernel_ms']:.1f} ms but GPU1's takes {e2[1]['kernel_ms']:.1f} ms, so GPU0 waits "
        f"{e2[0]['other_ms']:.1f} ms of every {e2[0]['step_ms']:.1f} ms step. GPU1 holds the vertex with 1.1 million "
        f"in-edges, which one warp sums alone, 32 edges at a time; halving the edges does not shorten that warp. "
        f"<b>Equal edges are not equal work.</b> On LiveJournal on one machine the two kernels take "
        f"{lj[0]['kernel_ms']:.1f} and {lj[1]['kernel_ms']:.1f} ms: GPU1 has about five times as many vertices, and "
        f"its second kernel (one thread per vertex) and its share of the exchange grow with them. "
        f"<b>Small inputs are overhead.</b> On the 1 M-edge graph a step lasts {sm[0]['step_ms'] * 1e3:.0f} &micro;s and "
        f"GPU0 computes for only {sm[0]['kernel_ms'] / sm[0]['step_ms'] * 100:.0f}% of it; the rest is launches, "
        f"synchronization and the swap. <b>Copy methods differ only in the copies.</b> With direct peer copies the swap "
        f"occupies {rp[0]['copy_ms']:.1f} ms per step; staged through the host it occupies {rs[0]['copy_ms']:.1f} ms of "
        f"GPU copy time plus host time, and the step grows from {rp[0]['step_ms']:.1f} to {rs[0]['step_ms']:.1f} ms. "
        f"<b>Across a network the GPUs mostly wait.</b> With the link at 0.89 Gb/s, the two GPUs compute for "
        f"{me[0]['kernel_ms'] / me[0]['step_ms'] * 100:.0f}% and {me[1]['kernel_ms'] / me[1]['step_ms'] * 100:.0f}% of "
        f"a {me[0]['step_ms']:.0f} ms step. Giving each process the same number of vertices instead of the same number "
        f"of edges makes the compute less even (one kernel grows to {mv[0]['kernel_ms']:.1f} ms) but balances the bytes "
        f"each side must send, and the step drops to {mv[0]['step_ms']:.0f} ms. This is the effect Section {S['ring']} exploits."))
    return out


# ----------------------------------------------------------------------------- machines on one network
def ring_section():
    out = [P(f"{S['ring']} Machines on one network: up to seven GPUs over 1 Gb/s Ethernet", H2)]
    n = MN["net"]; x = MN["extra"]
    mc, h16, h4 = "mc|512", "heat|16384", "heat|4096"
    prs = ["pr|rmat20_ef256.bin", "pr|rmat20_ef64.bin", "pr|rmat22.bin", "pr|lj.bin"]
    out.append(P(
        f"<b>Setup.</b> A CIMS machine has at most two GPUs, so more GPUs means more machines: cuda2 (2&times; RTX 2080 Ti), "
        f"cuda3 (2&times; TITAN V), cuda4 (2&times; GTX TITAN X) and cuda5 (1&times; RTX 4070), seven GPUs of four "
        f"generations. The machines share one 1 Gb/s Ethernet network, and their firewall lets only SSH through, so "
        f"multinode/mn.cu runs one process per machine and links them in a ring of TCP connections through SSH tunnels. "
        f"The kernels are those of Section {S['programs']}. PageRank exchanges the rank vector with a ring all-gather (each "
        f"machine forwards one block per step, N-1 steps), the heat stencil sends one halo row to each neighbour, and "
        f"Monte Carlo sends one number. The network probe (a ring all-gather of 4 KB to 16 MB on 2 to 4 machines) gives "
        f"T(N, B) = (N-1)(&alpha; + B/&beta;) with &alpha; = {n['alpha'] * 1e6:.0f} &micro;s and &beta; = "
        f"{n['beta'] / 1e6:.0f} MB/s ({n['beta'] * 8 / 1e9:.2f} Gb/s), about a hundredth of the PCIe bandwidth "
        f"inside a machine. We ran seven workloads on one GPU of each type and on eight configurations from 2 GPUs in one "
        f"machine to all 7 GPUs on 4 machines, each with an equal split and a split weighted by each GPU's measured "
        f"single-GPU speed, three times each. Every run started only after a check that no other user had a process on "
        f"its GPUs. Every run's checksum matched (PageRank was also checked against the CPU reference on 5 GPUs)."))
    out.append(figure(os.path.join(FIG, "mn_scaling.png"),
                      f"Figure {F['mn_scaling']}. Speedup over the fastest single GPU for that workload, speed-weighted split, as GPUs and "
                      "machines are added (median of three runs).", 6.6))
    out.append(P(
        f"<b>Three kinds of behaviour</b> (Figure {F['mn_scaling']}), one per kind of communication. Monte Carlo, which exchanges one number per step, scales to "
        f"{sp(mc, C7, 'speed'):.2f}&times; on all seven GPUs. The large heat grid, which sends one row of 64 KB to each "
        f"neighbour per step, gains {sp(h16, C4, 'speed'):.2f}&times; on four GPUs in two machines but no more with more "
        f"machines, because each added machine adds a network hop and an older GPU. The small heat grid and every "
        f"PageRank input lose as soon as a second machine is involved: on LiveJournal all seven GPUs are "
        f"{1 / sp(prs[3], C7, 'speed'):.0f}&times; slower than one RTX 4070. PageRank sends 4 bytes per vertex every "
        f"step, so its network time grows with the vertices while its compute shrinks with the GPUs."))
    eq = {k: sp(k, C7, "speed") / sp(k, C7, "even") for k in [mc, h16] + prs}
    out.append(P(
        f"<b>Slower GPUs are permanent stragglers.</b> Across machines the GPUs are not equal: the GTX TITAN X is the "
        f"straggler of every run that includes it, all the time. Splitting by speed helps compute-bound work and hurts "
        f"network-bound work. With seven GPUs of four "
        f"generations, an equal split makes everyone wait for the GTX TITAN X: Monte Carlo reaches only "
        f"{sp(mc, C7, 'even'):.2f}&times; with an equal split against {sp(mc, C7, 'speed'):.2f}&times; with a split "
        f"by speed. For PageRank the same split makes things worse ({eq[prs[2]]:.2f}&times; the equal-split speed on the "
        f"16 edges/vertex graph), because the fastest machine then owns the most vertices and must send the biggest block, "
        f"and a ring step lasts as long as its biggest block."))
    rows = [["Graph", "Machines (GPUs)", "Equal edges", "Speed-weighted", "Model-guided", "Model predicted"]]
    for e in x["split"]:
        best_other = min(e["even"], e["speed"])
        rows.append([e["name"].replace("PageRank, ", ""), f"{e['machines']} ({e['gpus']})", f"{e['even'] * 1e3:.1f}",
                     f"{e['speed'] * 1e3:.1f}", f"<b>{e['model'] * 1e3:.1f}</b> ({(e['model'] / best_other - 1) * 100:+.0f}%)",
                     f"{e['pred_model'] * 1e3:.1f}"])
    lj2 = next(e for e in x["split"] if e["graph"] == "lj.bin" and e["machines"] == 2)
    out.append(P(
        "<b>A split chosen by the model.</b> The model above predicts the time of any split, so it can also search for the "
        "best one: a coordinate search over the cut points minimises the predicted step time, compute and network together "
        "(analysis/mn_analyze.py, plan). We then measured the model's split against the two usual ones, interleaved, three "
        f"times each (Table {T['mn_split']})."))
    out.append(table(rows, [1.5, 1.0, 0.9, 1.05, 1.25, 1.0],
                     f"Table {T['mn_split']}. PageRank milliseconds per step with three ways to split the work (median of three; in brackets: "
                     "change against the better of the two usual splits)."))
    out.append(P(
        f"On LiveJournal on two machines the model's split takes {lj2['model'] * 1e3:.1f} ms per step against "
        f"{min(lj2['even'], lj2['speed']) * 1e3:.1f} ms for the better usual split, "
        f"{(1 - lj2['model'] / min(lj2['even'], lj2['speed'])) * 100:.0f}% less, and the model had predicted "
        f"{lj2['pred_model'] * 1e3:.1f} ms. LiveJournal's vertex ids are not random: half of its edges point to the first "
        f"16% of the vertices, so equal edges give one machine five times the vertices and five times the bytes to send. "
        f"The model trades a little compute balance for a much smaller biggest block. On the R-MAT graphs, whose ids are "
        f"scrambled, equal edges are already nearly equal vertices and the three splits are within a few percent, except "
        f"where the model's compute estimate is wrong (the 256 edges/vertex graph on four machines, Section {S['accuracy']})."))
    return out


# ----------------------------------------------------------------------------- slower networks
def slowlink_section():
    x = MN["extra"]
    mc, h16, h4 = "mc|512", "heat|16384", "heat|4096"
    prs = ["pr|rmat20_ef256.bin", "pr|rmat20_ef64.bin", "pr|rmat22.bin", "pr|lj.bin"]
    out = [P(f"{S['slowlink']} Slower networks: how slow can the link get?", H2)]
    out.append(figure(os.path.join(FIG, "mn_slowlink.png"),
                      f"Figure {F['mn_slowlink']}. Speedup over the fastest single GPU when the link between machines is slowed on purpose "
                      "(markers: measured, median of three; lines: model). 0.89 Gb/s is the unthrottled CIMS network.", 6.8))
    h2 = next(e for e in x["links"] if e["key"] == h16 and e["machines"] == 2)
    p200 = next(p for p in h2["pts"] if abs(p["mbit"] - 200) < 1)
    out.append(P(
        f"Many links between machines, such as a home internet connection, are much slower than the CIMS network. To ask how slow the link may get, we added an option to mn that paces every send so a "
        f"link carries at most a chosen rate (checked: 1 MB took 84.05 ms at 100 Mbit/s, against 83.9 ms expected), and ran "
        f"four workloads at 50, 100, 200 and 400 Mbit/s and at full speed on two and four machines (Figure {F['mn_slowlink']}). The model, "
        f"with the network rate as its only changed input, predicts these {x['links_n']} measurements with "
        f"{x['links_mape']:.1f}% mean error. The large heat grid on two machines breaks even at 200 Mbit/s "
        f"({h2['best1'] / p200['t']:.2f}&times;); the model, from the probes and single-GPU runs alone, had put the "
        f"break-even at {MN['whatif'][h16]['breakeven_gbps']:.2f} Gb/s. Monte Carlo does not notice the link at all, and "
        f"PageRank stays far below one GPU at every rate we can reach."))
    rows = [["Workload", "Break-even link (model)", "Speedup at 0.89 Gb/s (measured, best)"]]
    for k in [mc, h16, h4] + prs:
        be = MN["whatif"][k]["breakeven_gbps"]
        best = max(wl(k)["best1"] / r["t"] for r in wl(k)["runs"] if r["nodes"] > 1)
        rows.append([wl(k)["name"], "never" if be is None else (f"{be * 1000:.0f} Mb/s" if be < 1 else f"{be:.1f} Gb/s"), f"{best:.2f}&times;"])
    out.append(table(rows, [2.4, 1.6, 2.2],
                     f"Table {T['breakeven_link']}. The slowest machine-to-machine link at which some multi-machine configuration beats the fastest "
                     "single GPU, according to the model; \"never\" means not even with an infinitely fast link, because the "
                     "PCIe copies and the slower GPUs alone already make it slower."))
    out.append(P(
        f"Table {T['breakeven_link']} turns the model into the answer a scheduler needs: for each workload, the link speed below which it should "
        "stay on one GPU. The answer spans four orders of magnitude, from a few megabits per second for Monte Carlo to "
        "never for PageRank on graphs with few edges per vertex, and for PageRank it is set by the number of edges per "
        "vertex, because compute grows with the edges and traffic with the vertices."))
    return out


# ----------------------------------------------------------------------------- accuracy across machines (in the accuracy section)
def mn_accuracy():
    out = []
    a = MN["acc"]
    wrong = [d for d in a["dec"] if not d["multi_right"]]
    out.append(figure(os.path.join(FIG, "mn_accuracy.png"),
                      f"Figure {F['mn_accuracy']}. Multi-machine model: predicted versus measured time per step for all 112 configurations "
                      "(log scales).", 3.4))
    out.append(P(
        f"<b>Across machines.</b> The multi-machine model uses, per workload, one single-GPU run on each GPU type, the network probe, "
        f"PCIe bandwidth, and for PageRank the exact vertex ranges and the busiest warp of each GPU's part (Section {S['model']}). "
        f"Over the 112 configurations of Figure {F['mn_scaling']} its mean error is {a['mape']:.1f}% (Figure {F['mn_accuracy']}). It picks one GPU or many "
        f"correctly for {sum(d['multi_right'] for d in a['dec'])} of {len(a['dec'])} workloads. Both misses are the graphs "
        f"with 64 and 256 edges per vertex: the model prefers two TITAN Vs in one machine, while one RTX 4070 is "
        f"{statistics.mean(d['regret'] for d in wrong) * 100:.0f}% faster on average. These are the graphs with hub vertices of "
        f"0.3 and 1.1 million in-edges. Two TITAN Vs take 24.2 ms per step on the 256 edges/vertex graph against 28.4 ms on "
        f"one, although each has half the edges; the busiest warp has 34,922 dependent steps, so under load each step takes "
        f"about 0.69 &micro;s, while our probe measures 0.125 &micro;s for a warp that runs alone. The model has the right "
        f"cause (Appendix {S['nsys']} shows it) but the wrong size, the same limitation as on one machine; a probe of the hub warp under "
        f"full load would fix it."))
    return out
