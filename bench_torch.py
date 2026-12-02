"""PyTorch-MPS twin of metalLLM's training loop, for the benchmark in README.md.

Matches the Metal implementation: char-level vocab (padded to a multiple of 64),
learned positional embeddings, 6 pre-LN blocks (causal MHA with head_size=64,
2x ReLU MLP, no biases anywhere), final LN + untied output projection,
batch = 1 sequence, Adam(lr=3e-3, betas=(0.9, 0.999), eps=1e-8), bf16
weights/compute. Each iteration syncs on loss.item(), mirroring the Metal
loop reading the loss back every step.

Usage:
    python3 bench_torch.py BLOCK_SIZE N_EMBED [compile|onesync|compile_onesync|fused|fused_onesync]

    python3 bench_torch.py 256 384                  # eager, phase-split syncs
    python3 bench_torch.py 256 384 compile          # torch.compile (Inductor MPS)
    python3 bench_torch.py 256 384 onesync          # eager, one sync per iteration
    python3 bench_torch.py 256 384 compile_onesync  # both

Expects drake_lyrics.txt in the working directory. Prints one line per iter in
the same format as metalLLM. All runs do 100 iters; steady-state averages skip
the first 10 (eager/metalLLM) or 40 (compiled, so all compilation is excluded).
"""
import sys, time, random
import torch
import torch.nn as nn
import torch.nn.functional as F

BLOCK = int(sys.argv[1])
EMBED = int(sys.argv[2])
MODE = sys.argv[3] if len(sys.argv) > 3 else ""
COMPILE = MODE in ("compile", "compile_onesync")
# "onesync": one sync per iteration (the loss readback every implementation must
# do anyway) instead of a torch.mps.synchronize() at each phase boundary. The
# phase-split default exists to report a fwd/bwd/opt breakdown; it also serializes
# the queue three times per step, which is not how this loop would be written.
ONESYNC = MODE in ("onesync", "compile_onesync", "fused_onesync")
# "fused": torch.optim.Adam(fused=True), one MPS kernel per parameter tensor
# instead of the default chain of about nine ops per tensor. Not the default
# in PyTorch 2.9.1, so the other modes measure the default path.
FUSED = MODE in ("fused", "fused_onesync")
HEADS = EMBED // 64
LAYERS = 6
MLP_SCALE = 2
ITERS = 100
LR = 0.003

torch.manual_seed(0)
random.seed(0)
dev = torch.device("mps")
dtype = torch.bfloat16

text = open("drake_lyrics.txt").read()
chars = sorted(set(text))
vocab = len(chars)
padded_vocab = (vocab + 63) // 64 * 64
stoi = {c: i for i, c in enumerate(chars)}
data = torch.tensor([stoi[c] for c in text], dtype=torch.long)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(EMBED)
        self.qkv = nn.Linear(EMBED, 3 * EMBED, bias=False)
        self.proj = nn.Linear(EMBED, EMBED, bias=False)
        self.ln2 = nn.LayerNorm(EMBED)
        self.up = nn.Linear(EMBED, MLP_SCALE * EMBED, bias=False)
        self.down = nn.Linear(MLP_SCALE * EMBED, EMBED, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        h = self.ln1(x)
        q, k, v = self.qkv(h).split(EMBED, dim=2)
        q = q.view(B, T, HEADS, 64).transpose(1, 2)
        k = k.view(B, T, HEADS, 64).transpose(1, 2)
        v = v.view(B, T, HEADS, 64).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = a.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.proj(a)
        x = x + self.down(F.relu(self.up(self.ln2(x))))
        return x


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(padded_vocab, EMBED)
        self.pos = nn.Embedding(BLOCK, EMBED)
        self.blocks = nn.ModuleList([Block() for _ in range(LAYERS)])
        self.ln_f = nn.LayerNorm(EMBED)
        self.head = nn.Linear(EMBED, padded_vocab, bias=False)

    def forward(self, idx):
        T = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln_f(x))


model = Model().to(dev, dtype)
opt = torch.optim.Adam(model.parameters(), lr=LR, betas=(0.9, 0.999), eps=1e-8, fused=FUSED)
if COMPILE:
    model = torch.compile(model)

for it in range(1, ITERS + 1):
    t0 = time.perf_counter()
    i = random.randint(0, len(data) - BLOCK - 2)
    x = data[i:i + BLOCK].unsqueeze(0).to(dev)
    y = data[i + 1:i + BLOCK + 1].unsqueeze(0).to(dev)
    # phase syncs mirror metalLLM, which commits+waits one command buffer per phase
    if ONESYNC:
        logits = model(x)
        loss = F.cross_entropy(logits.float().view(-1, padded_vocab), y.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        torch.mps.synchronize()  # the single sync: covers fwd, bwd and the update
        lv = loss.item()         # already materialized, so this is free
        t1 = t2 = t3 = time.perf_counter()
        fwd = bwd = op = 0.0
        tot = (t3 - t0) * 1000
    else:
        logits = model(x)
        loss = F.cross_entropy(logits.float().view(-1, padded_vocab), y.view(-1))
        lv = loss.item()  # forces MPS sync, same as Metal reading the loss
        t1 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.mps.synchronize()
        t2 = time.perf_counter()
        opt.step()
        torch.mps.synchronize()
        t3 = time.perf_counter()
        fwd, bwd, op, tot = (t1 - t0) * 1000, (t2 - t1) * 1000, (t3 - t2) * 1000, (t3 - t0) * 1000
    print(f"iter {it} | loss {lv:.4f} | fwd {fwd:.2f} | bwd {bwd:.2f} | opt {op:.2f} | {tot:.2f} ms", flush=True)
