"""MLX twin of metalLLM's training loop, for the benchmark in README.md.

Architecturally identical to bench_torch.py (and to the Metal implementation):
char-level vocab (padded to a multiple of 64), learned positional embeddings,
6 pre-LN blocks (causal MHA with head_size=64, 2x ReLU MLP, no biases anywhere),
final LN + untied output projection, batch = 1 sequence,
Adam(lr=3e-3, betas=(0.9, 0.999), eps=1e-8), bf16 weights/compute.

MLX is lazy, so the phase boundaries are forced explicitly: mx.eval(loss)
evaluates only the forward subgraph, mx.eval(grads) then evaluates the backward
reusing the cached forward arrays, and mx.eval(params, opt.state) forces the
update. That gives the same three syncs per iteration as bench_torch.py and as
the Metal loop, which commits+waits one command buffer per phase.

Usage:
    python3 bench_mlx.py BLOCK_SIZE N_EMBED [compile|onesync]

    python3 bench_mlx.py 256 384            # eager, phase-split syncs
    python3 bench_mlx.py 256 384 compile    # mx.compile'd train step
    python3 bench_mlx.py 256 384 onesync    # eager, one eval for the whole step

Expects drake_lyrics.txt in the working directory. Prints one line per iter in
the same format as metalLLM/bench_torch.py. The compiled path fuses the whole
step, so its fwd/bwd/opt split is not meaningful and only the total is reported
(printed as fwd=total, bwd=opt=0).
"""
import sys, time, random
from functools import partial

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim

BLOCK = int(sys.argv[1])
EMBED = int(sys.argv[2])
MODE = sys.argv[3] if len(sys.argv) > 3 else ""
COMPILE = MODE == "compile"
# "onesync": evaluate the whole iteration in a single mx.eval instead of forcing a
# sync at each phase boundary. The phase-split default matches how metalLLM and
# bench_torch.py count dispatch overhead, but it also forces MLX to materialize and
# retain every forward activation across the eval boundary, which distorts its
# memory behaviour at larger dims. This mode is the control for that.
ONESYNC = MODE == "onesync"
HEADS = EMBED // 64
LAYERS = 6
MLP_SCALE = 2
ITERS = int(__import__("os").environ.get("ITERS", 100))
LR = 0.003

mx.random.seed(0)
random.seed(0)
mx.set_default_device(mx.gpu)
dtype = mx.bfloat16

text = open("drake_lyrics.txt").read()
chars = sorted(set(text))
vocab = len(chars)
padded_vocab = (vocab + 63) // 64 * 64
stoi = {c: i for i, c in enumerate(chars)}
data = mx.array([stoi[c] for c in text], dtype=mx.uint32)


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(EMBED)
        self.qkv = nn.Linear(EMBED, 3 * EMBED, bias=False)
        self.proj = nn.Linear(EMBED, EMBED, bias=False)
        self.ln2 = nn.LayerNorm(EMBED)
        self.up = nn.Linear(EMBED, MLP_SCALE * EMBED, bias=False)
        self.down = nn.Linear(MLP_SCALE * EMBED, EMBED, bias=False)

    def __call__(self, x):
        B, T, C = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h)
        q, k, v = mx.split(qkv, [EMBED, 2 * EMBED], axis=2)
        q = q.reshape(B, T, HEADS, 64).transpose(0, 2, 1, 3)
        k = k.reshape(B, T, HEADS, 64).transpose(0, 2, 1, 3)
        v = v.reshape(B, T, HEADS, 64).transpose(0, 2, 1, 3)
        a = mx.fast.scaled_dot_product_attention(q, k, v, scale=64 ** -0.5, mask="causal")
        a = a.transpose(0, 2, 1, 3).reshape(B, T, C)
        x = x + self.proj(a)
        x = x + self.down(nn.relu(self.up(self.ln2(x))))
        return x


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.tok = nn.Embedding(padded_vocab, EMBED)
        self.pos = nn.Embedding(BLOCK, EMBED)
        self.blocks = [Block() for _ in range(LAYERS)]
        self.ln_f = nn.LayerNorm(EMBED)
        self.head = nn.Linear(EMBED, padded_vocab, bias=False)

    def __call__(self, idx):
        T = idx.shape[1]
        x = self.tok(idx) + self.pos(mx.arange(T))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln_f(x))


model = Model()
model.set_dtype(dtype)
mx.eval(model.parameters())
opt = optim.Adam(learning_rate=LR, betas=[0.9, 0.999], eps=1e-8)


def loss_fn(model, x, y):
    logits = model(x).astype(mx.float32)
    return nn.losses.cross_entropy(
        logits.reshape(-1, padded_vocab), y.reshape(-1), reduction="mean"
    )


loss_and_grad = nn.value_and_grad(model, loss_fn)

if COMPILE:
    state = [model.state, opt.state, mx.random.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step(x, y):
        loss, grads = loss_and_grad(model, x, y)
        opt.update(model, grads)
        return loss

for it in range(1, ITERS + 1):
    t0 = time.perf_counter()
    i = random.randint(0, data.size - BLOCK - 2)
    x = data[i:i + BLOCK][None]
    y = data[i + 1:i + BLOCK + 1][None]

    if COMPILE:
        loss = step(x, y)
        mx.eval(loss, model.parameters(), opt.state)
        lv = loss.item()
        t1 = t2 = t3 = time.perf_counter()
        fwd = bwd = op = 0.0
        tot = (t3 - t0) * 1000
    elif ONESYNC:
        loss, grads = loss_and_grad(model, x, y)
        opt.update(model, grads)
        mx.eval(loss, model.parameters(), opt.state)
        lv = loss.item()
        t1 = t2 = t3 = time.perf_counter()
        fwd = bwd = op = 0.0
        tot = (t3 - t0) * 1000
    else:
        # phase syncs mirror metalLLM/bench_torch.py: one forced eval per phase
        loss, grads = loss_and_grad(model, x, y)
        mx.eval(loss)  # forward subgraph only
        lv = loss.item()
        t1 = time.perf_counter()
        mx.eval(grads)  # backward, reusing the cached forward
        t2 = time.perf_counter()
        opt.update(model, grads)
        mx.eval(model.parameters(), opt.state)
        t3 = time.perf_counter()
        fwd, bwd, op = (t1 - t0) * 1000, (t2 - t1) * 1000, (t3 - t2) * 1000
        tot = (t3 - t0) * 1000

    print(f"iter {it} | loss {lv:.4f} | fwd {fwd:.2f} | bwd {bwd:.2f} | opt {op:.2f} | {tot:.2f} ms", flush=True)
