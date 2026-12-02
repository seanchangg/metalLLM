"""Summarize sweep logs into a markdown table. Usage: summarize.py results_dir"""
import re, sys, glob, os, statistics as st
from collections import defaultdict
out = sys.argv[1]
pat_m = re.compile(r"iter (\d+) \| loss ([\d.]+) \| ([\d.]+) ms")
pat_p = re.compile(r"iter (\d+) \| loss ([\d.]+) \| fwd ([\d.]+) \| bwd ([\d.]+) \| opt ([\d.]+) \| ([\d.]+) ms")
data = defaultdict(lambda: defaultdict(list))   # impl -> size -> totals
phase = defaultdict(lambda: defaultdict(list))  # impl -> size -> (fwd,bwd,opt)
for path in sorted(glob.glob(f"{out}/*_r*.log")):
    impl, size, _ = os.path.basename(path)[:-4].rsplit("_", 2); size = int(size)
    rows = []
    for line in open(path):
        m = pat_p.match(line) or pat_m.match(line)
        if m: rows.append([float(x) for x in m.groups()])
    if not rows: continue
    skip = min(10, len(rows) // 4)
    for r in rows[skip:]:
        data[impl][size].append(r[-1])
        if len(r) == 6: phase[impl][size].append(r[2:5])
labels = {"metal": "metalLLM", "mlxnew": "MLX (new)", "mlxold": "MLX (old)", "torch": "PyTorch eager"}
versions = open(f"{out}/power.txt").read() if os.path.exists(f"{out}/power.txt") else ""
for k, v in re.findall(r"(mlx_new|mlx_old|torch) ([\d.]+)", versions):
    labels[{"mlx_new": "mlxnew", "mlx_old": "mlxold", "torch": "torch"}[k]] = {"mlx_new": "MLX", "mlx_old": "MLX", "torch": "PyTorch eager"}[k] + f" {v}"
impls = [i for i in ["metal", "mlxnew", "mlxold", "torch"] if i in data]
sizes = sorted({s for i in impls for s in data[i]})
def fmt(ms): return f"{ms:.1f} ms" if ms < 1000 else f"{ms/1000:.2f} s"
print(versions.strip()); print()
print("| BLOCK_SIZE | " + " | ".join(labels[i] for i in impls) + " | vs " + labels.get("mlxnew", "MLX") + " | vs PyTorch |")
print("|---|" + "---|" * (len(impls) + 2))
for s in sizes:
    med = {i: st.median(data[i][s]) for i in impls if data[i].get(s)}
    cells = [fmt(med[i]) if i in med else "—" for i in impls]
    r1 = f"{med['mlxnew']/med['metal']:.2f}x" if "mlxnew" in med and "metal" in med else "—"
    r2 = f"{med['torch']/med['metal']:.2f}x" if "torch" in med and "metal" in med else "—"
    print(f"| {s} | " + " | ".join(cells) + f" | {r1} | {r2} |")
print("\nPhase medians (fwd / bwd / opt ms) for the Python twins:")
for i in impls:
    for s in sizes:
        if phase[i].get(s):
            c = list(zip(*phase[i][s])); print(f"  {labels[i]} @ {s}: {st.median(c[0]):.1f} / {st.median(c[1]):.1f} / {st.median(c[2]):.1f}")
