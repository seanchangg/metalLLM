"""Parity test: metalLLM against PyTorch, from one PARITY_DUMP run.

    cmake -S . -B parity/build -DCMAKE_BUILD_TYPE=Release -DPARITY_DUMP=ON -DMAX_ITERS=100
    cmake --build parity/build && cp drake_lyrics.txt parity/build/
    mkdir -p /some/dir && (cd parity/build && PARITY_DIR=/some/dir ./metalLLM)
    python3 parity/parity_torch.py /some/dir

The dump holds the initial weights, every batch, every per-row loss, every
gradient buffer that MetalStep read, and the Adam state at steps 1, 10, 100.
PyTorch starts from the same weights and sees the same batches.

Part A  one step: loss and gradients, metalLLM against fp32 PyTorch autograd.
Part B  the Adam step alone: metalLLM's own gradients go through
        torch.optim.Adam and through two models of the MetalStep source.
Part C  100 free steps: each implementation uses its own gradients.

The weights use the metalLLM layout: every linear map is x @ W with W stored
(in, out), row-major. The reference model below is written in that layout, so
no tensor needs a transpose.
"""
import argparse, json, os
import numpy as np
import torch
import torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("--verbose", action="store_true", help="print every tensor in Part A")
ap.add_argument("--no-bf16", action="store_true", help="skip the bf16 MPS run in Part C")
args = ap.parse_args()
D = args.dir
meta = json.load(open(os.path.join(D, "meta.json")))
T, V, E, L = meta["block_size"], meta["vocab_size"], meta["n_embed"], meta["n_layers"]
H, S, HS, LR = meta["n_embed"] // meta["head_size"], meta["mlp_scale"], meta["head_size"], meta["lr"]
B1, B2, EPS = 0.9, 0.999, 1e-8
CHECKPOINTS = [c for c in (1, 10, 100) if os.path.exists(os.path.join(D, f"master_{c:04d}.f32"))]


def f32(name):
    return torch.from_numpy(np.fromfile(os.path.join(D, name), dtype=np.float32))

def bf16(name):
    u = np.fromfile(os.path.join(D, name), dtype=np.uint16)
    return torch.from_numpy((u.astype(np.uint32) << 16).view(np.float32))

def round_rne(t):  # float32 -> bf16 -> float32, round to nearest even
    return t.to(torch.bfloat16).to(torch.float32)

def round_trunc(t):  # float32 -> bf16 -> float32, drop the low 16 bits
    return torch.from_numpy((t.numpy().view(np.uint32) & np.uint32(0xFFFF0000)).view(np.float32))

# flat layout: the registration order in Model's constructor (model.h)
NAMES, SHAPES = ["embed", "pos"], [(V, E), (T, E)]
for n in range(L):
    for k, s in (("ln1_gamma", (E,)), ("ln1_beta", (E,)), ("qw", (E, E)), ("kw", (E, E)), ("vw", (E, E)),
                 ("proj", (E, E)), ("ln2_gamma", (E,)), ("ln2_beta", (E,)), ("mlp_up", (E, S * E)), ("mlp_down", (S * E, E))):
        NAMES.append(f"b{n}.{k}"); SHAPES.append(s)
NAMES += ["lnf_gamma", "lnf_beta", "out_proj"]; SHAPES += [(E,), (E,), (E, V)]
OFFS = [p["offset"] for p in meta["params"]]
assert len(NAMES) == len(meta["params"])
assert all(int(np.prod(s)) == p["count"] for s, p in zip(SHAPES, meta["params"])), "layout does not match meta.json"
N_REAL = OFFS[-1] + meta["params"][-1]["count"]  # the flat buffer has a zero tail after this

def split(flat):
    return [flat[o:o + int(np.prod(s))].reshape(s) for o, s in zip(OFFS, SHAPES)]

def join(tensors):
    return torch.cat([t.detach().float().cpu().reshape(-1) for t in tensors])

def forward(ps, x, y):
    """Per-row losses. Same graph as Model::forward in model.h."""
    it = iter(ps)
    h = next(it)[x] + next(it)
    for _ in range(L):
        g1, b1, qw, kw, vw, pw, g2, b2, up, down = (next(it) for _ in range(10))
        a = F.layer_norm(h, (E,), g1, b1, 1e-5)
        q, k, v = ((a @ w).view(T, H, HS).transpose(0, 1) for w in (qw, kw, vw))  # head h = columns h*64 ..
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(0, 1).reshape(T, E)
        h = h + o @ pw
        h = h + F.relu(F.layer_norm(h, (E,), g2, b2, 1e-5) @ up) @ down
    gf, bf, ow = next(it), next(it), next(it)
    logits = F.layer_norm(h, (E,), gf, bf, 1e-5) @ ow
    return F.cross_entropy(logits.float() if logits.dtype == torch.bfloat16 else logits, y, reduction="none")

def rel(a, b):  # relative L2 error of a against the reference b
    a, b = a.double(), b.double()
    return ((a - b).norm() / b.norm().clamp_min(1e-300)).item()

def cos(a, b):
    a, b = a.double(), b.double()
    return (torch.dot(a, b) / (a.norm() * b.norm()).clamp_min(1e-300)).item()

master0 = f32("master_0000.f32")
batches = torch.from_numpy(np.fromfile(os.path.join(D, "batches.u32"), dtype=np.uint32).astype(np.int64)).view(-1, 2, T)
metal_loss_rows = f32("loss.f32").view(-1, T)
metal_loss = metal_loss_rows.mean(1)
STEPS = batches.shape[0]
print(f"dump: {D}\nconfig: BLOCK_SIZE {T}, N_EMBED {E}, vocab {V}, {L} layers, {N_REAL} parameters, {STEPS} steps, torch {torch.__version__}")

# ---------------------------------------------------------------- Part A
print("\n== Part A. One step: loss and gradients (reference: PyTorch fp32 autograd, CPU) ==")
ps = [p.clone().requires_grad_(True) for p in split(master0)]
rows = forward(ps, batches[0, 0], batches[0, 1])
rows.mean().backward()
g_ref = [p.grad for p in ps]
g_metal = split(bf16("grad_0001.bf16"))
print(f"loss      metalLLM {metal_loss[0].item():.6f}   PyTorch {rows.mean().item():.6f}   "
      f"difference {abs(metal_loss[0].item() - rows.mean().item()):.2e}   largest per-row difference {(metal_loss_rows[0] - rows.detach()).abs().max().item():.2e}")
gr, gm = join(g_ref)[:N_REAL], join(g_metal)[:N_REAL]
print(f"gradient  all tensors: relative error {rel(gm, gr):.4f}, cosine {cos(gm, gr):.6f}")
print(f"          yardstick: the reference gradient rounded to bf16 has relative error {rel(round_rne(gr), gr):.4f}")
print(f"\n{'tensor kind':<12} {'worst rel err':>14} {'lowest cosine':>14} {'|grad| ratio':>13}   (worst over the {L} layers)")
kinds = {}
for name, a, b in zip(NAMES, g_metal, g_ref):
    a, b = a.reshape(-1), b.reshape(-1)
    r = (rel(a, b), cos(a, b), (a.norm() / b.norm().clamp_min(1e-30)).item())
    if args.verbose:
        print(f"  {name:<16} rel {r[0]:.4f}  cos {r[1]:.6f}  ratio {r[2]:.4f}")
    kinds.setdefault(name.split(".")[-1], []).append(r)
for k, rs in kinds.items():
    worst = max(rs, key=lambda r: r[0])
    print(f"{k:<12} {worst[0]:>14.4f} {min(r[1] for r in rs):>14.6f} {worst[2]:>13.4f}")

# ---------------------------------------------------------------- Part B
print("\n== Part B. The Adam step alone: metalLLM's gradients replayed through each optimizer ==")
f = np.float32
def lr_t(t):  # as model.h computes it, in float
    return f(LR) * np.sqrt(f(1) - f(B2) ** f(t)) / (f(1) - f(B1) ** f(t))
def eps_t(t):
    return f(EPS) * np.sqrt(f(1) - f(B2) ** f(t))

class KernelModel:
    """The arithmetic in optimstep.metal. `rnd` is the float -> bfloat store of m and v."""
    def __init__(self, rnd):
        self.p, self.m, self.v, self.rnd = master0.clone(), torch.zeros_like(master0), torch.zeros_like(master0), rnd
    def step(self, g, t):
        vi = f(B2) * self.v + f(1e-3) * (g * g)
        mi = f(B1) * self.m + f(0.1) * g
        self.p -= lr_t(t) * mi / (torch.sqrt(vi) + eps_t(t))
        self.v, self.m = self.rnd(vi), self.rnd(mi)

# which rounding does the GPU use for float -> bfloat? m after step 1 is 0.1 * g, rounded once.
g1 = bf16("grad_0001.bf16")
m1 = bf16("m_0001.bf16")
match = {n: (r(f(0.1) * g1) == m1).float().mean().item() for n, r in (("nearest-even", round_rne), ("truncate", round_trunc))}
rnd_name = max(match, key=match.get)
print(f"float -> bfloat store on the GPU: m after step 1 equals the {rnd_name} model on {100 * match[rnd_name]:.3f}% of elements "
      f"(the other model: {100 * min(match.values()):.3f}%)")

p_torch = master0.clone().requires_grad_(True)
adam = torch.optim.Adam([p_torch], lr=LR, betas=(B1, B2), eps=EPS)
k32 = KernelModel(lambda t: t)
k16 = KernelModel(round_rne if rnd_name == "nearest-even" else round_trunc)
v_exact = torch.zeros_like(master0)  # v with no rounding at all, for the decay question
print(f"\nerror of metalLLM's weight change (master - initial) against each model, as ||difference|| / ||model change||")
print(f"{'step':>5} {'torch.optim.Adam fp32':>24} {'MetalStep source, fp32 m,v':>28} {'MetalStep source, bf16 m,v':>28}")
vstats = []
for t in range(1, STEPS + 1):
    g = bf16(f"grad_{t:04d}.bf16")
    p_torch.grad = g
    adam.step()
    k32.step(g, t)
    k16.step(g, t)
    if t in CHECKPOINTS:
        d_metal = f32(f"master_{t:04d}.f32") - master0
        errs = [rel(d_metal, x.detach() - master0) for x in (p_torch, k32.p, k16.p)]
        print(f"{t:>5} {errs[0]:>24.5f} {errs[1]:>28.5f} {errs[2]:>28.5f}")
        v_metal = bf16(f"v_{t:04d}.bf16")[:N_REAL]
        ok = k32.v[:N_REAL] > 1e-30
        ratio = (v_metal[ok] / k32.v[:N_REAL][ok])
        lo_hi = np.quantile(ratio.numpy(), [0.1, 0.9]).tolist()
        vstats.append((t, ratio.median().item(), lo_hi, (v_metal == k16.v[:N_REAL]).float().mean().item()))
        if t == 1:
            d_torch = p_torch.detach() - master0
            size_ratio = (d_metal.double().norm() / d_torch.double().norm()).item()
print(f"step 1: metalLLM's weight change is {size_ratio:.4f} times the size of PyTorch's (median |g| {g1[:N_REAL].abs().median().item():.2e})")
print("\nthe second moment v: metalLLM's stored bf16 value divided by the fp32 value from the same gradients")
print(f"{'step':>5} {'median ratio':>13} {'10th pct':>10} {'90th pct':>10} {'equal to bf16 model':>21}")
for t, med, (lo, hi), eq in vstats:
    print(f"{t:>5} {med:>13.4f} {lo:>10.4f} {hi:>10.4f} {100 * eq:>20.2f}%")

# ---------------------------------------------------------------- Part C
print(f"\n== Part C. {STEPS} free steps from the same weights on the same batches ==")
def train(device, dtype):
    ps = [p.clone().to(device, dtype).requires_grad_(True) for p in split(master0)]
    opt = torch.optim.Adam(ps, lr=LR, betas=(B1, B2), eps=EPS)
    losses, snaps = [], {}
    for t in range(1, STEPS + 1):
        x, y = batches[t - 1, 0].to(device), batches[t - 1, 1].to(device)
        loss = forward(ps, x, y).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if t in CHECKPOINTS:
            snaps[t] = join(ps)
    return torch.tensor(losses), snaps

# fp64 is a yardstick: it shows how far a change of precision alone moves a free run
runs = {"PyTorch fp32": train("cpu", torch.float32), "PyTorch fp64": train("cpu", torch.float64)}
if not args.no_bf16 and torch.backends.mps.is_available():
    try:
        runs["PyTorch bf16 MPS"] = train("mps", torch.bfloat16)  # weights and Adam state all bf16, as bench_torch.py
    except Exception as e:
        print(f"(bf16 MPS run skipped: {type(e).__name__}: {str(e)[:120]})")
ref_loss, ref_snaps = runs["PyTorch fp32"]
cols = ["metalLLM"] + list(runs)
loss_of = {"metalLLM": metal_loss, **{k: v[0] for k, v in runs.items()}}
print("loss per step")
print(f"{'step':>5} " + " ".join(f"{c:>17}" for c in cols))
for t in [s for s in (1, 2, 5, 10, 20, 50, 100) if s <= STEPS]:
    print(f"{t:>5} " + " ".join(f"{loss_of[c][t - 1].item():>17.4f}" for c in cols))
tail = slice(max(0, STEPS - 20), STEPS)
print("last 20 mean " + " ".join(f"{loss_of[c][tail].mean().item():>17.4f}" for c in cols)[8:])
print("mean |loss - PyTorch fp32 loss| over all steps: " +
      ", ".join(f"{c} {(loss_of[c] - ref_loss).abs().mean().item():.4f}" for c in cols if c != "PyTorch fp32"))

print("\nweight change (weights - initial) against the PyTorch fp32 run")
snap_of = {"metalLLM": {t: f32(f"master_{t:04d}.f32")[:N_REAL] for t in CHECKPOINTS},
           **{k: v[1] for k, v in runs.items() if k != "PyTorch fp32"}}
print(f"{'step':>5} " + " ".join(f"{c + ' rel err':>26} {'cosine':>9}" for c in snap_of))
w0 = master0[:N_REAL]
for t in CHECKPOINTS:
    d_ref = ref_snaps[t] - w0
    print(f"{t:>5} " + " ".join(f"{rel(s[t] - w0, d_ref):>26.4f} {cos(s[t] - w0, d_ref):>9.5f}" for s in snap_of.values()))
