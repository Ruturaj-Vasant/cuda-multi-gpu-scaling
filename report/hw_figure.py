"""Figure in Section 4: the four CIMS machines, their CPU sockets, GPUs and PCIe links, and the Ethernet ring between
them, labelled with measured link speeds. Black and grey only, so it reads in grayscale.

Source: the machine cards results/machines/<host>.json (D-023), measured on every host with no other process on its
GPUs: CPU model and sockets, each GPU's name, SMs, memory and CPU socket (NUMA node), pinned host<->GPU copies and
the one-way GPU-to-GPU copy of 256 MB (linktest), and the network's alpha and beta, which are one fit for all
machines (report/mn_data.json), not a per-host measurement. Usage: python3 report/hw_figure.py -> report/fig/hardware.png"""
import os, json, textwrap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RING = ["cuda3", "cuda2", "cuda5", "cuda4"]          # ring order of the 7-GPU runs (multinode/mn_all.sh)
ARCH = {"5.2": "Maxwell", "7.0": "Volta", "7.5": "Turing", "8.9": "Ada"}
METHOD = {"staged": "staged", "peer": "driver", "p2p": "direct p2p"}


def card(h):
    return json.load(open(os.path.join(ROOT, "results", "machines", f"{h}.json")))


def short_cpu(m):
    """'Intel(R) Xeon(R) Gold 5118 CPU @ 2.30GHz' -> 'Xeon Gold 5118'"""
    m = m.replace("Intel(R) ", "").replace("(R)", "").split(" @")[0]
    return " ".join(w for w in m.split() if w != "CPU")


def rng(vals):
    lo, hi = f"{min(vals):.1f}", f"{max(vals):.1f}"
    return lo if lo == hi else f"{lo}-{hi}"


def box(ax, x, y, w, h, text=None, lw=1.0, fc="white", ec="black", ls="-", fs=7, bold=False, va="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.04", lw=lw, fc=fc, ec=ec, ls=ls))
    if text:
        ax.text(x + w / 2, y + h / 2 if va == "center" else y + h - 0.08, text, ha="center", va=va, fontsize=fs,
                fontweight="bold" if bold else "normal")


def subtitle(c):
    """the CPU line under a machine's name, wrapped so it fits the box"""
    cpu = c.get("cpu") or {}
    t = (f"{cpu['sockets']:.0f} \u00d7 {short_cpu(cpu['model'])}" if cpu.get("model") and cpu.get("sockets")
         else "CPU: not recorded")
    return textwrap.fill(t, 26)


def draw(path=os.path.join(HERE, "fig", "hardware.png")):
    cards = {h: card(h) for h in RING}
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.set_xlim(-0.05, 12.1); ax.set_ylim(-1.45, 5.4); ax.axis("off")
    W, X0, GAP, FS = 2.8, 0.05, 0.25, 6.4
    centers = {}
    for i, h in enumerate(RING):
        x = X0 + i * (W + GAP); cd = cards[h]; c = x + W / 2
        gpus = cd["gpus"]; ng = len(gpus)
        centers[h] = c
        box(ax, x, 0.0, W, 5.35, lw=1.3)
        ax.text(c, 5.07, h, ha="center", va="center", fontsize=9, fontweight="bold")
        ax.text(c, 4.72, subtitle(cd), ha="center", va="center", fontsize=FS)
        # CPU sockets
        ns = int((cd.get("cpu") or {}).get("sockets") or 1)
        sw = (W - 0.3 - 0.2 * (ns - 1)) / ns
        sx = [x + 0.15 + k * (sw + 0.2) for k in range(ns)]
        for k in range(ns):
            box(ax, sx[k], 3.85, sw, 0.5, f"socket {k}" if ns > 1 else "CPU", fc="0.85", fs=FS)
        if ns == 2:
            ax.plot([sx[0] + sw, sx[1]], [4.1, 4.1], color="black", lw=1.0)
        # GPUs and their PCIe links: straight up to their own socket, or an elbow to a shared one
        gw = (W - 0.3 - 0.2 * (ng - 1)) / ng
        sock = [int(g["numa_node"]) if g.get("numa_node") is not None else 0 for g in gpus]
        for k, g in enumerate(gpus):
            gx = x + 0.15 + k * (gw + 0.2); gc = gx + gw / 2
            name = g["name"].replace("NVIDIA ", "").replace("GeForce ", "")
            box(ax, gx, 1.65, gw, 1.3, f"GPU{g['index']}\n{name}\n{ARCH.get(g['compute_capability'], '')}\n"
                                       f"{g['sms']} SMs\n{g['memory_MiB'] / 1024:.0f} GiB", fs=FS - 0.4)
            tc = sx[sock[k]] + sw / 2
            if abs(gc - tc) < 0.3:
                ax.plot([gc, gc], [2.95, 3.85], color="black", lw=1.8)
            else:
                end = tc + (0.12 if gc > tc else -0.12)
                ax.plot([gc, gc, end, end], [2.95, 3.4, 3.4, 3.85], color="black", lw=1.8)
        note = ("GPUs on different sockets" if ng == 2 and sock[0] != sock[1]
                else f"both GPUs on socket {sock[0]}" if ng == 2 else f"one GPU, on socket {sock[0]}")
        ax.text(c, 1.42, note, ha="center", va="center", fontsize=FS - 0.3, style="italic")
        hl = cd["measured"]["host_link"]
        ax.text(c, 0.95, f"host\u2192GPU / GPU\u2192host:\n{rng([x['h2d_GBs'] for x in hl])} / "
                         f"{rng([x['d2h_GBs'] for x in hl])} GB/s", ha="center", va="center", fontsize=FS)
        g2g = cd["measured"].get("gpu_to_gpu")
        if g2g:
            best = max(g2g, key=lambda m: g2g[m]["GBs"])
            t = f"GPU\u2192GPU: {g2g[best]['GBs']:.1f} GB/s\nbest {METHOD[best]}; " + (
                f"p2p {g2g['p2p']['GBs']:.1f} GB/s" if "p2p" in g2g and best != "p2p" else "no p2p" if "p2p" not in g2g else "")
            ax.text(c, 0.35, t, ha="center", va="center", fontsize=FS)
    # Ethernet ring: forward arrows between neighbours, and the return from the last machine to the first
    y = -0.45
    for h in RING:
        ax.plot([centers[h], centers[h]], [0.0, y], color="black", lw=1.0, ls="--")
    for a, b in zip(RING, RING[1:]):
        ax.add_patch(FancyArrowPatch((centers[a], y), (centers[b], y), arrowstyle="-|>", mutation_scale=10,
                                     lw=1.2, color="black", ls="--", shrinkA=0, shrinkB=0))
    ax.plot([centers[RING[-1]], centers[RING[-1]]], [y, y - 0.8], color="black", lw=1.2, ls="--")
    ax.plot([centers[RING[-1]], centers[RING[0]]], [y - 0.8, y - 0.8], color="black", lw=1.2, ls="--")
    ax.add_patch(FancyArrowPatch((centers[RING[0]], y - 0.8), (centers[RING[0]], y), arrowstyle="-|>", mutation_scale=10,
                                 lw=1.2, color="black", ls="--", shrinkA=0, shrinkB=0))
    ax.text(6.0, y - 0.4, "1 Gb/s Ethernet, ring order " + " \u2192 ".join(RING + RING[:1]) +
            "\n\u03b1 and \u03b2 are one fit for all machines, not per machine", ha="center", va="center",
            fontsize=FS, bbox=dict(fc="white", ec="none", pad=0.5))
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return path


if __name__ == "__main__":
    print("wrote", draw())
