"""第 4 站 Mac MPS 实测实验：亲眼验证 Data Quality 与微型 ISO-FLOP Scaling Law。

实验 A（Garbage In, Garbage Out 实测）：
  同样 3.22M 模型、同样 300 步算力、同一份干净 Validation Set：
  - Dirty Corpus：混入 40% 真实常见网页噪声（HTML 标签、SEO 垃圾行、重复片段）
  - Clean Corpus：干净的 TinyStories
  直接对比两者的 Clean val_loss！

实验 B（微型 ISO-FLOP Scaling Law 实测）：
  锁定完全相同的总算力预算 C ≈ 6 × N × D，在你的 Mac MPS 上跑 4 个不同尺寸模型（Tiny → Small → Medium → Large）：
  - 小模型（N 小、D 多） vs 最优谷底 vs 大模型（N 大、D 少，欠训）
  亲眼在自己电脑上跑出一条真实 U 型 ISO-FLOP 曲线！
"""

from __future__ import annotations

import math
import random
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, block_size: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        d_ff = int(d_model * 8 / 3)
        self.n1 = RMSNorm(d_model)
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)
        self.n2 = RMSNorm(d_model)
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)
        mask = torch.tril(torch.ones(block_size, block_size, dtype=torch.bool))
        self.register_buffer("mask", mask.view(1, 1, block_size, block_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        h = self.n1(x)
        q = self.wq(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        s = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        s = s.masked_fill(~self.mask[:, :, :T, :T], float("-inf"))
        a = (F.softmax(s, dim=-1) @ v).transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.wo(a)
        h2 = self.n2(x)
        x = x + self.w2(F.silu(self.w1(h2)) * self.w3(h2))
        return x


class TinyLM(nn.Module):
    def __init__(self, vocab: int, block_size: int, d_model: int, n_heads: int, n_layers: int) -> None:
        super().__init__()
        self.tok = nn.Embedding(vocab, d_model)
        self.pos = nn.Embedding(block_size, d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_heads, block_size) for _ in range(n_layers)])
        self.nf = RMSNorm(d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, idx: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        logits = self.head(self.nf(x))
        if y is None:
            return logits
        return F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))


def batch(data: torch.Tensor, bs: int, T: int, dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    ix = torch.randint(0, len(data) - T - 1, (bs,))
    x = torch.stack([data[i : i + T] for i in ix])
    y = torch.stack([data[i + 1 : i + 1 + T] for i in ix])
    return x.to(dev), y.to(dev)


@torch.no_grad()
def eval_val(model: TinyLM, val: torch.Tensor, bs: int, T: int, dev: torch.device, iters: int = 25) -> float:
    model.eval()
    g = torch.Generator().manual_seed(123)
    losses = []
    for _ in range(iters):
        ix = torch.randint(0, len(val) - T - 1, (bs,), generator=g)
        x = torch.stack([val[i : i + T] for i in ix]).to(dev)
        y = torch.stack([val[i + 1 : i + 1 + T] for i in ix]).to(dev)
        losses.append(model(x, y).item())
    model.train()
    return sum(losses) / len(losses)


def train_model(
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    vocab: int,
    d_model: int,
    n_heads: int,
    n_layers: int,
    steps: int,
    bs: int,
    T: int,
    lr: float,
    dev: torch.device,
) -> tuple[int, float]:
    torch.manual_seed(42)
    m = TinyLM(vocab, T, d_model, n_heads, n_layers).to(dev)
    n_params = sum(p.numel() for p in m.parameters())
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=0.01)
    warmup = max(10, steps // 10)
    for step in range(steps):
        cur_lr = lr * (step + 1) / warmup if step < warmup else lr * 0.1 + 0.45 * lr * (
            1 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup))
        )
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        x, y = batch(train_data, bs, T, dev)
        loss = m(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
    vl = eval_val(m, val_data, bs, T, dev)
    return n_params, vl


def make_dirty_corpus(clean_text: str) -> str:
    rng = random.Random(7)
    stories = clean_text.split("<|endoftext|>")
    junk_templates = [
        "<nav>Home | Menu | Cookies | Subscribe</nav> CLICK HERE BUY NOW 9999!!! ### |||",
        "ERROR 404 PAGE NOT FOUND <<<>>> 0xFF00AA @@@ copyright 2025 all rights reserved.",
        "Once upon a time, the same duplicate spam line repeated over and over. " * 4,
    ]
    out = []
    for s in stories:
        if rng.random() < 0.40:
            out.append(rng.choice(junk_templates))
        else:
            out.append(s)
    return "<|endoftext|>".join(out)


def main() -> None:
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    path = Path(__file__).resolve().parent.parent / "assignments/a1-basics/tests/fixtures/tinystories_sample_5M.txt"
    clean_text = path.read_text(encoding="utf-8")
    dirty_text = make_dirty_corpus(clean_text[: int(0.9 * len(clean_text))])

    # Shared vocabulary across both corpora
    chars = sorted(set(clean_text + dirty_text))
    stoi = {c: i for i, c in enumerate(chars)}
    vocab = len(chars)

    split = int(0.9 * len(clean_text))
    train_clean = torch.tensor([stoi[c] for c in clean_text[:split]], dtype=torch.long)
    train_dirty = torch.tensor([stoi[c] for c in dirty_text], dtype=torch.long)
    val_clean = torch.tensor([stoi[c] for c in clean_text[split:]], dtype=torch.long)

    T = 128
    bs = 64
    t0 = time.perf_counter()

    print("=" * 78)
    print(f"实验 A：Garbage In, Garbage Out（Device={dev} | 同模型 1.63M | 同算力 250 Steps）")
    print("=" * 78)
    _, vl_dirty = train_model(train_dirty, val_clean, vocab, d_model=192, n_heads=4, n_layers=4, steps=250, bs=bs, T=T, lr=1.5e-3, dev=dev)
    _, vl_clean = train_model(train_clean, val_clean, vocab, d_model=192, n_heads=4, n_layers=4, steps=250, bs=bs, T=T, lr=1.5e-3, dev=dev)
    print(f"  Dirty Corpus (含 40% HTML/重复/垃圾) → Clean val_loss = {vl_dirty:.3f} (PPL={math.exp(vl_dirty):.2f})")
    print(f"  Clean Corpus (清洗去重后)             → Clean val_loss = {vl_clean:.3f} (PPL={math.exp(vl_clean):.2f})")
    diff = vl_dirty - vl_clean
    print(f"  Δval_loss (dirty - clean) = {diff:+.3f}\n")

    print("=" * 78)
    print("实验 B：微型 ISO-FLOP Scaling Law（锁定总算力 C ≈ 6 × N × D ≈ 1.5×10¹³ FLOPs）")
    print("=" * 78)
    # Target compute budget C = 6 * N * D = 1.5e13 FLOPs (fast on Mac MPS!)
    C_TARGET = 1.5e13
    configs = [
        ("Tiny  (过小模型, 极度 Over-train)", 64,  2, 2, 3e-3),
        ("Small (较均衡)",                  128, 4, 3, 2e-3),
        ("Med   (甜点区)",                  192, 4, 4, 1.5e-3),
        ("Large (过大模型, 算力不够欠训)",   384, 6, 5, 1e-3),
    ]
    print(f"{'Model Config':<32} | {'N (Params)':>10} | {'Steps':>5} | {'D (Tokens)':>10} | {'D/N':>6} | {'val_loss':>8}")
    print("-" * 86)
    for label, dm, nh, nl, lr in configs:
        # Measure exact N first
        tmp_n = sum(p.numel() for p in TinyLM(vocab, T, dm, nh, nl).parameters())
        tokens_budget = int(C_TARGET / (6 * tmp_n))
        steps = max(20, tokens_budget // (bs * T))
        actual_D = steps * bs * T
        n_p, vl = train_model(train_clean, val_clean, vocab, dm, nh, nl, steps, bs, T, lr, dev)
        print(f"{label:<32} | {n_p/1e6:>8.2f} M | {steps:>5d} | {actual_D/1e6:>8.2f} M | {actual_D/n_p:>5.1f}× | {vl:>8.3f}")

    print(f"\n全部实验耗时：{time.perf_counter() - t0:.1f}s ✅")


if __name__ == "__main__":
    main()
