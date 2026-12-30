"""第 3 站 Mac 实测实验：No KV Cache vs With KV Cache 真实推理速度与等价性验证。

在你的 Mac MPS 上用同一个 6 层 Transformer（d_model=384, n_heads=6）：
1. 验证 No KV Cache 与 With KV Cache 每一步吐出的 Logits 数学完全一致（max_abs_diff < 1e-4）；
2. 实测生成 64 / 128 / 256 / 384 个 Token 时的真实耗时、tokens/s 与加速比；
3. 打印相同配置下 Prefill (Matrix×Matrix) vs Decode (Vector×Matrix) 的吞吐差距！
"""

from __future__ import annotations

import math
import time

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


class CachedCausalAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, T, C = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        if kv_cache is not None:
            k_prev, v_prev = kv_cache
            k = torch.cat([k_prev, k], dim=2)
            v = torch.cat([v_prev, v], dim=2)

        # Scaled Dot-Product Attention
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if T > 1:
            # Prefill or No-Cache: apply causal mask aligned to right edge of KV
            total_k = k.size(2)
            mask = torch.ones(T, total_k, device=x.device, dtype=torch.bool).tril(diagonal=total_k - T)
            scores = scores.masked_fill(~mask, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        out = (weights @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.wo(out), (k, v)


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        d_ff = int(d_model * 8 / 3)
        self.n1 = RMSNorm(d_model)
        self.attn = CachedCausalAttention(d_model, n_heads)
        self.n2 = RMSNorm(d_model)
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        a, new_kv = self.attn(self.n1(x), kv_cache=kv_cache)
        x = x + a
        h = self.n2(x)
        x = x + self.w2(F.silu(self.w1(h)) * self.w3(h))
        return x, new_kv


class BenchmarkLLM(nn.Module):
    def __init__(self, vocab: int = 4096, max_len: int = 1024, d_model: int = 384, n_heads: int = 6, n_layers: int = 6) -> None:
        super().__init__()
        self.tok_emb = nn.Embedding(vocab, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_heads) for _ in range(n_layers)])
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab, bias=False)

    def forward(
        self,
        idx: torch.Tensor,
        past_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        B, T = idx.shape
        past_len = past_kvs[0][0].size(2) if past_kvs is not None else 0
        pos = torch.arange(past_len, past_len + T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)
        new_kvs = []
        for i, blk in enumerate(self.blocks):
            x, kv = blk(x, kv_cache=None if past_kvs is None else past_kvs[i])
            new_kvs.append(kv)
        return self.lm_head(self.norm_f(x)), new_kvs


def sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def gen_no_cache(model: BenchmarkLLM, prompt: torch.Tensor, new_tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
    idx = prompt.clone()
    last_logits = None
    for _ in range(new_tokens):
        logits, _ = model(idx, past_kvs=None)
        last_logits = logits[:, -1, :]
        nxt = last_logits.argmax(dim=-1, keepdim=True)
        idx = torch.cat([idx, nxt], dim=1)
    return idx, last_logits


@torch.no_grad()
def gen_with_cache(model: BenchmarkLLM, prompt: torch.Tensor, new_tokens: int) -> tuple[torch.Tensor, torch.Tensor]:
    # Phase 1: Prefill whole prompt once, populate KV Cache
    logits, kvs = model(prompt, past_kvs=None)
    last_logits = logits[:, -1, :]
    nxt = last_logits.argmax(dim=-1, keepdim=True)
    generated = [prompt, nxt]
    # Phase 2: Decode 1 token at a time using KV Cache
    for _ in range(new_tokens - 1):
        logits, kvs = model(nxt, past_kvs=kvs)
        last_logits = logits[:, -1, :]
        nxt = last_logits.argmax(dim=-1, keepdim=True)
        generated.append(nxt)
    return torch.cat(generated, dim=1), last_logits


def main() -> None:
    torch.manual_seed(0)
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    )
    model = BenchmarkLLM(vocab=4096, max_len=1024, d_model=384, n_heads=6, n_layers=6).to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Device={device} | Model={n_params/1e6:.2f}M params (6L, d=384, H=6)")

    # 1. Exact Mathematical Equivalence Check
    prompt = torch.randint(0, 4096, (1, 32), device=device)
    out_no, log_no = gen_no_cache(model, prompt, new_tokens=16)
    out_yes, log_yes = gen_with_cache(model, prompt, new_tokens=16)
    max_diff = (log_no - log_yes).abs().max().item()
    assert torch.equal(out_no, out_yes), "Generated tokens mismatch!"
    assert max_diff < 1e-4, f"Logits mismatch: {max_diff}"
    print(f"数学等价校验: Tokens 100% 相同 | max |logits_no - logits_kv| = {max_diff:.2e} ✅\n")

    # 2. Prefill vs Decode Throughput
    long_prompt = torch.randint(0, 4096, (1, 256), device=device)
    sync(device)
    t0 = time.perf_counter()
    for _ in range(5):
        model(long_prompt)
    sync(device)
    prefill_tok_s = (5 * 256) / (time.perf_counter() - t0)

    # 3. Scaling Benchmark: No KV Cache vs With KV Cache
    print(f"{'Gen Tokens':>10} | {'No Cache (ms)':>14} | {'With KV (ms)':>13} | {'No Cache tok/s':>14} | {'With KV tok/s':>13} | {'Speedup':>8}")
    print("-" * 86)
    for gen_len in [64, 128, 256, 384]:
        # Warmup
        gen_no_cache(model, prompt, 4)
        gen_with_cache(model, prompt, 4)

        sync(device)
        t0 = time.perf_counter()
        gen_no_cache(model, prompt, gen_len)
        sync(device)
        dt_no = time.perf_counter() - t0

        sync(device)
        t0 = time.perf_counter()
        gen_with_cache(model, prompt, gen_len)
        sync(device)
        dt_yes = time.perf_counter() - t0

        print(
            f"{gen_len:>10d} | {dt_no*1000:>11.1f} ms | {dt_yes*1000:>10.1f} ms "
            f"| {gen_len/dt_no:>14.1f} | {gen_len/dt_yes:>13.1f} | {dt_no/dt_yes:>7.2f}×"
        )

    print(f"\n参考：同一模型 Prefill (T=256 并行) 吞吐 = {prefill_tok_s:,.0f} tokens/s（远高于 Decode 逐字吐字！）")


if __name__ == "__main__":
    main()
