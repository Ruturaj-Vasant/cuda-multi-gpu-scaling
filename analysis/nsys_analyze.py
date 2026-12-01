"""Nsight Systems profiles (multinode/nsys_cuda4.sh, cuda4, 2x GTX TITAN X): where the time of one step goes.
Reads results/nsys/*.sqlite (nsys export) and writes report/nsys_data.json and report/fig/nsys.png.
For every GPU: kernel time, copy time and the rest (waiting) per step, from the CUDA activity tables."""
import os, sys, json, sqlite3, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
NS = os.path.join(ROOT, "results", "nsys")
sys.path.insert(0, HERE)

# (label, profile) in figure order; an mn_ profile has one file per rank (_r0, _r1)
ROWS = [("R-MAT 16 e/v, 1 GPU", "pr_rmat22_1gpu"), ("R-MAT 16 e/v, 2 GPUs (p2p)", "pr_rmat22_2gpu_p2p"),
        ("R-MAT 16 e/v, 2 GPUs (staged)", "pr_rmat22_2gpu_plain"), ("small R-MAT (1 M edges), 2 GPUs", "pr_rmat16_2gpu_p2p"),
        ("256 e/v, 1 GPU", "pr_ef256_1gpu"), ("256 e/v, 2 GPUs", "pr_ef256_2gpu_p2p"),
        ("LiveJournal, 2 GPUs, 1 machine", "pr_lj_2gpu_p2p"),
        ("LiveJournal, 2 machines, equal edges", "mn_lj_edge"), ("LiveJournal, 2 machines, equal vertices", "mn_lj_vertex")]


def per_gpu(path):
    """per device: step time, kernel and copy time per step (median over the steps between pull kernels)"""
    db = sqlite3.connect(path)
    names = dict(db.execute("select id, value from StringIds"))
    kernels = db.execute("select start, end, deviceId, shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
    copies = db.execute("select start, end, deviceId from CUPTI_ACTIVITY_KIND_MEMCPY order by start").fetchall()
    out = {}
    for dev in sorted(set(k[2] for k in kernels)):
        pulls = [s for s, e, dv, n in kernels if dv == dev and "pull" in names[n]]
        steps = []
        for a, b in zip(pulls[:-1], pulls[1:]):              # one step = from one pull kernel to the next
            # busy time inside [a, b): activities that straddle a step boundary count only their overlap
            kern = sum(min(e, b) - max(s, a) for s, e, dv, n in kernels if dv == dev and e > a and s < b)
            copy = sum(min(e, b) - max(s, a) for s, e, dv in copies if dv == dev and e > a and s < b)
            steps.append((b - a, kern, copy))
        t = st.median(x[0] for x in steps)
        k = st.median(x[1] for x in steps)
        cp = st.median(x[2] for x in steps)
        out[dev] = dict(step_ms=t / 1e6, kernel_ms=k / 1e6, copy_ms=cp / 1e6, other_ms=max(t - k - cp, 0) / 1e6)
    return out


def main():
    data = []
    for label, prof in ROWS:
        files = [os.path.join(NS, prof + ".sqlite")] if not prof.startswith("mn_") else \
                [os.path.join(NS, f"{prof}_r{r}.sqlite") for r in (0, 1)]
        gpus = []
        for f in files:
            gpus.extend(per_gpu(f).values())
        data.append(dict(label=label, profile=prof, gpus=gpus))
        print(f"{label:42s} " + " | ".join(f"GPU{i}: step {g['step_ms']:7.2f} kernel {g['kernel_ms']:7.2f} copy {g['copy_ms']:6.2f} "
                                             f"wait {g['other_ms']:7.2f} ms" for i, g in enumerate(gpus)))
    json.dump(data, open(os.path.join(ROOT, "report", "nsys_data.json"), "w"), indent=1)
    figure(data)


def figure(data):
    import matplotlib.pyplot as plt
    from vizstyle import setup, SLOT, SURFACE, TEXT2
    setup()
    labels, parts = [], []
    for r in data:
        for i, g in enumerate(r["gpus"]):
            labels.append(f"{r['label']}  ·  GPU{i}" if len(r["gpus"]) > 1 else r["label"])
            parts.append((g["kernel_ms"] / g["step_ms"], g["copy_ms"] / g["step_ms"], g["other_ms"] / g["step_ms"], g["step_ms"]))
    fig, ax = plt.subplots(figsize=(6.8, 0.26 * len(labels) + 0.8))
    y = range(len(labels))
    kern = [p[0] * 100 for p in parts]
    copy = [p[1] * 100 for p in parts]
    wait = [p[2] * 100 for p in parts]
    ax.barh(y, kern, color=SLOT[0], height=0.62, label="kernels", edgecolor=SURFACE, linewidth=1)
    ax.barh(y, copy, left=kern, color=SLOT[1], height=0.62, label="copies (PCIe)", edgecolor=SURFACE, linewidth=1)
    ax.barh(y, wait, left=[a + b for a, b in zip(kern, copy)], color="#c9c8c3", height=0.62, label="waiting",
            edgecolor=SURFACE, linewidth=1)
    for i, p in enumerate(parts):
        ax.text(101, i, f"{p[3]:.1f} ms", va="center", fontsize=7, color=TEXT2)
    ax.set_yticks(list(y)); ax.set_yticklabels(labels, fontsize=7); ax.invert_yaxis()
    ax.set_xlim(0, 112); ax.set_xticks([0, 25, 50, 75, 100]); ax.set_xlabel("share of one PageRank step (%)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3)
    fig.savefig(os.path.join(ROOT, "report", "fig", "nsys.png")); plt.close(fig)


if __name__ == "__main__":
    main()
