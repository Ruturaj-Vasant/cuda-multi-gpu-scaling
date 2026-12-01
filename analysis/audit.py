"""Flags configurations whose repeated runs disagree (max/min > 1.2): a sign that another user's
GPU job time-shared the GPU during some repeats.  Usage: python3 analysis/audit.py results/<host>/*.txt"""
import sys, collections
from analyze_size import load as load_pr
from analyze_suite import load as load_suite

for path in sys.argv[1:]:
    repeats = collections.defaultdict(list)          # configuration -> ms per step of every repeat
    for r in load_pr(path):
        repeats[(r["label"], r["graph"], r["ngpu"], r["method"], r["split"])].append(r["it"])
    for r in load_suite(path):
        repeats[(r["prog"], r["size"], r["ngpu"], r["method"])].append(r["it"])
    bad = [(cfg, times) for cfg, times in repeats.items() if len(times) > 1 and max(times) / min(times) > 1.2]
    print(f"{path}: {len(repeats)} configs, {len(bad)} with repeats differing > 20%")
    for cfg, times in sorted(bad)[:12]:
        print("   ", cfg, [round(t, 3) for t in times])
