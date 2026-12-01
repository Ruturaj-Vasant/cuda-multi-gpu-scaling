"""Vertex index at every 1/10000 of the edges, for each graph (runs where the graph files are).
The model uses it to find how many vertices each GPU owns when the edges are split by a given share
(pagerank.cu and mn.cu cut at lower_bound(rp, F*m)). Usage: python3 graph_cdf.py g1.bin ... > graph_cdf.json"""
import sys, json, struct, bisect
from array import array

out = {}
for path in sys.argv[1:]:
    with open(path, "rb") as f:
        n, m = struct.unpack("<qq", f.read(16))          # graph file header: vertices, edges (int64 each)
        rp = array("q")
        rp.fromfile(f, n + 1)                            # CSR row pointers; the edge arrays are not needed
    cuts = [bisect.bisect_left(rp, int(i / 10000 * m)) for i in range(10001)]
    out[path.split("/")[-1]] = dict(n=n, m=m, cut=cuts)
json.dump(out, sys.stdout)
