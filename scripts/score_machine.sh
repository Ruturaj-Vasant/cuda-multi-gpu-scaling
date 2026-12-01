#!/bin/bash
# score_machine.sh: the machine card of this CIMS host (D-023: one JSON card per host with its GPUs, topology, CPU and
# probe results) -> results/machines/<host>.json and <host>.raw.txt
# Run on a CIMS host, from the repository root:   bash scripts/score_machine.sh [build folder]
# It builds the existing one-time probes (tests/linktest.cu, devprobe.cu, swapprobe.cu) in its own folder
# (default ~/p4/rank/node/<host>, never the shared ~/p4/node; D-010: every host builds its own binaries, since home is
# shared), waits until no process uses a GPU of this host (up to 10 minutes; D-009: never measure on a GPU someone else
# uses), runs them (a few minutes), and turns the raw output into the JSON card with
# analysis/machine_card.py (Python 3 standard library only). Nothing is sent anywhere.
set -u
H=$(hostname -s)
ROOT=$(cd "$(dirname "$0")/.." && pwd)
B=${1:-$HOME/p4/rank/node/$H}
OUT=$ROOT/results/machines
RAW=$OUT/$H.raw.txt
mkdir -p "$B" "$OUT"
type module >/dev/null 2>&1 && module load cuda-12.6        # CUDA 13 dropped sm_52 (cuda4) and sm_70 (cuda3)
command -v nvcc >/dev/null || { echo "nvcc not found: run 'module load cuda-12.6' first" >&2; exit 2; }

busy() { nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c '[0-9]'; }
procs() { for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do ps -o pid=,user=,comm= -p "$p"; done | tr '\n' ';'; }

echo "building in $B"
for p in linktest devprobe swapprobe; do
    rm -f "$B/$p"
    nvcc -O3 -std=c++17 -arch=native -o "$B/$p" "$ROOT/tests/$p.cu" 2>&1 | grep -v -i deprecat
    [ -x "$B/$p" ] || { echo "build of $p failed" >&2; exit 2; }
done

for i in $(seq 20); do                                     # D-009: never probe a GPU another process is using
    [ "$(busy)" -eq 0 ] && break
    echo "GPU in use ($(procs)); waiting 30 s ($i/20)"; sleep 30
done
[ "$(busy)" -eq 0 ] || { echo "GPUs still in use after 10 minutes: no card written" >&2; exit 3; }

NG=$(nvidia-smi --query-gpu=index --format=csv,noheader | wc -l)
{
    echo "=== host $H"
    echo "=== date $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "=== commit ${SCORE_COMMIT:-unknown}"
    echo "=== others_before $(procs)"
    echo "=== query"
    nvidia-smi --query-gpu=index,name,compute_cap,memory.total,clocks.max.sm,clocks.max.memory,pcie.link.gen.max,pcie.link.width.max,driver_version --format=csv,noheader
    echo "=== topo"
    nvidia-smi topo -m | sed 's/\x1b\[[0-9;]*m//g'
    echo "=== p2p"
    nvidia-smi topo -p2p r | sed 's/\x1b\[[0-9;]*m//g'
    echo "=== lscpu"
    lscpu
    echo "=== linktest"
    "$B/linktest"
    echo "=== devprobe 0"
    "$B/devprobe" 0
    if [ "$NG" -ge 2 ]; then
        echo "=== swapprobe"
        "$B/swapprobe"
    fi
    echo "=== others_after $(procs)"
} > "$RAW" 2>&1
python3 "$ROOT/analysis/machine_card.py" "$RAW" "$ROOT/report/mn_data.json" > "$OUT/$H.json" || { echo "card failed, raw output in $RAW" >&2; exit 4; }
echo "wrote $OUT/$H.json and $RAW"
