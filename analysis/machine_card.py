"""Machine card (D-023: one JSON record of a host's GPUs, topology, CPU and probe results): raw output of scripts/score_machine.sh -> JSON on stdout. Python 3 standard library only,
so it runs on the CIMS hosts.

  python3 analysis/machine_card.py results/machines/<host>.raw.txt report/mn_data.json > results/machines/<host>.json

Every value is read from the raw file (nvidia-smi, lscpu, tests/linktest, tests/devprobe on GPU0, tests/swapprobe), except
the network, which is the one fit for all four machines in report/mn_data.json (fit_net of the ring probe in
results/multinode/mn_clean.txt). A value the raw file does not have is null.
"""
import sys, json, re


def sections(path):
    out, cur = {}, None
    for ln in open(path, errors="replace"):
        ln = ln.rstrip("\n")
        if ln.startswith("=== "):
            k, _, rest = ln[4:].partition(" ")
            cur = k
            out[cur] = [rest] if rest else []
        elif cur:
            out[cur].append(ln)
    return out


def num(s):
    try:
        return float(re.sub(r"[^0-9.eE+-]", "", s))
    except ValueError:
        return None


def kv(fields):
    return {k: v for k, v in (f.split("=", 1) for f in fields if "=" in f)}


def card(raw, mn_json):
    S = sections(raw)
    one = lambda k: (S.get(k) or [""])[0].strip()
    c = dict(host=one("host"), date=one("date"), commit=one("commit"), raw=f"results/machines/{one('host')}.raw.txt",
             others_before=one("others_before") or "none", others_after=one("others_after") or "none")
    # GPUs: nvidia-smi query, SM count and memory bus from linktest
    gpus = []
    for ln in S.get("query", []):
        f = [x.strip() for x in ln.split(",")]
        if len(f) < 9 or not f[0].isdigit():
            continue
        gpus.append(dict(index=int(f[0]), name=f[1], compute_capability=f[2], memory_MiB=num(f[3]),
                         max_sm_clock_MHz=num(f[4]), max_mem_clock_MHz=num(f[5]), pcie_gen=num(f[6]),
                         pcie_width=num(f[7]), driver=f[8], sms=None, bus_bits=None))
    for ln in S.get("linktest", []):
        m = re.match(r"\s*GPU(\d+): .*, sm_\d+, (\d+) SMs, .*bus (\d+)-bit", ln)
        if m and int(m.group(1)) < len(gpus):
            gpus[int(m.group(1))].update(sms=int(m.group(2)), bus_bits=int(m.group(3)))
    # topology: GPU-GPU link type, CPU and NUMA affinity per GPU, P2P status
    topo, head = {}, None
    for ln in S.get("topo", []):
        t = ln.split("\t")
        if "CPU Affinity" in ln and head is None:
            head = [x.strip() for x in t if x.strip()]
            continue
        if head and t and t[0].strip().startswith("GPU"):
            vals = [x.strip() for x in t[1:]]
            ng = sum(bool(re.fullmatch(r"GPU\d+", h)) for h in head)      # not the "GPU NUMA ID" column
            g = int(t[0].strip()[3:])
            topo[g] = dict(links=vals[:ng], cpu_affinity=vals[ng] if len(vals) > ng else None,
                           numa_node=vals[ng + 1] if len(vals) > ng + 1 else None)
    for g in gpus:
        t = topo.get(g["index"], {})
        g.update(cpu_affinity=t.get("cpu_affinity"), numa_node=num(t["numa_node"]) if t.get("numa_node") else None)
    pair = None
    if len(gpus) >= 2 and 0 in topo:
        pair = topo[0]["links"][1]
    p2p = None
    for ln in S.get("linktest", []):
        m = re.match(r"P2P supported: GPU0->GPU1 (\w+), GPU1->GPU0 (\w+)", ln.strip())
        if m:
            p2p = m.group(1) == "YES" and m.group(2) == "YES"
    c["gpus"] = gpus
    c["topology"] = dict(gpu_count=len(gpus), gpu0_gpu1_link=pair, p2p=p2p,
                         same_socket=None if pair is None else pair in ("PIX", "PXB", "PHB", "NODE"),
                         legend="SYS: through PCIe and the link between CPU sockets; PHB: through one CPU's PCIe host bridge")
    # CPU
    L = {}
    for ln in S.get("lscpu", []):
        k, _, v = ln.partition(":")
        L[k.strip()] = v.strip()
    c["cpu"] = dict(model=L.get("Model name"), sockets=num(L.get("Socket(s)", "")), cores_per_socket=num(L.get("Core(s) per socket", "")),
                    threads_per_core=num(L.get("Thread(s) per core", "")), numa_nodes=num(L.get("NUMA node(s)", "")))
    # measured: linktest (host <-> GPU, GPU -> GPU)
    host_link, g2g = [], {}
    for ln in S.get("linktest", []):
        m = re.match(r"\s*GPU(\d+): H2D ([\d.]+) GB/s, D2H ([\d.]+) GB/s, H2D latency ([\d.]+) us", ln)
        if m:
            host_link.append(dict(gpu=int(m.group(1)), h2d_GBs=float(m.group(2)), d2h_GBs=float(m.group(3)),
                                  h2d_latency_us=float(m.group(4))))
        m = re.match(r"\s*(cudaMemcpyPeer, P2P NOT enabled|cudaMemcpyPeer, P2P enabled|staged via pinned host)[^:]*:\s+([\d.]+) GB/s, latency ([\d.]+) us", ln)
        if m:
            k = {"cudaMemcpyPeer, P2P NOT enabled": "peer", "cudaMemcpyPeer, P2P enabled": "p2p", "staged via pinned host": "staged"}[m.group(1)]
            g2g[k] = dict(GBs=float(m.group(2)), latency_us=float(m.group(3)))
    # measured: devprobe on GPU0
    d = {}
    for ln in S.get("devprobe", []):
        f = ln.strip().split(",")
        if not ln.startswith("PROBE"):
            continue
        if f[1] == "spec":
            s = kv(f[4:]); d.update(peak_bw_GBs=num(s.get("peak_bw_GBs", "")), l2_MB=num(s.get("L2_MB", "")))
        elif f[1] == "stream_bw_GBs":
            d.update(stream_GBs=float(f[2]), stream_eff=num(f[3]))
        elif f[1] == "gather":
            s = kv(f[2:]); d.setdefault("gather_ns_per_elem", {})[s["table_MB"]] = num(s["ns_per_elem"])
        elif f[1] == "tail":
            s = kv(f[2:]); d.setdefault("lone_warp_ns_per_step", {})[f"{s['table_MB']}MB_deg{s['deg']}"] = num(s["ns_per_step"])
        elif f[1] == "hubload":
            s = kv(f[2:]); d.setdefault("hub_under_load_ns_per_step", {})[s["rows"]] = num(s["ns_per_step"])
        elif f[1] == "launch_sync_us":
            d["launch_sync_us"] = float(f[2])
    # measured: swapprobe (two-way swap GPU0 <-> GPU1)
    sw = {}
    for ln in S.get("swapprobe", []):
        f = ln.strip().split(",")
        if f[0] == "SWAP" and len(f) == 4:
            sw.setdefault(f[1], []).append([int(f[2]), float(f[3])])
    c["measured"] = dict(
        devprobe_gpu=0 if d else None, device=d or None, host_link=host_link or None, gpu_to_gpu=g2g or None,
        swap_us=sw or None,
        swap_GBs_per_direction_largest={m: round(v[-1][0] / (v[-1][1] * 1e-6) / 1e9, 2) for m, v in sw.items()} or None)
    # network: the single fit for all machines (not per host)
    try:
        net = json.load(open(mn_json))["net"]
        c["network"] = dict(alpha_us=round(net["alpha"] * 1e6, 1), beta_MBs=round(net["beta"] / 1e6, 1),
                            Mbit_s=round(net["beta"] * 8 / 1e6), per_host=False,
                            source="report/mn_data.json: fit_net of the ring all-gather probe in results/multinode/mn_clean.txt, one fit for all four machines")
    except (OSError, KeyError, ValueError) as e:
        c["network"] = dict(alpha_us=None, beta_MBs=None, Mbit_s=None, per_host=False, source=f"unavailable: {e}")
    return c


if __name__ == "__main__":
    json.dump(card(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "report/mn_data.json"), sys.stdout, indent=1)
    print()
