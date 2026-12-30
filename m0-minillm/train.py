"""M0 极速最小闭环：从 0 到 1 造一个可训练、会吐字的 Mini-LLM（纯 PyTorch，无黑盒封装）。

只做最本质的 5 件事：
1. Tokenizer：最简字符级映射（0→1 占位，M1 再替换成手写 BPE）
2. Architecture：Embedding + Causal Self-Attention + SwiGLU FFN + RMSNorm
3. Objective：Next-Token Prediction（y = x 右移 1 位 + Cross-Entropy Loss）
4. Training Loop：AdamW + Cosine LR + 梯度裁剪
5. Generation：自回归采样（Temperature + Top-k）
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 1. 分词器（0→1 极简字符级，M1 再换手写 BPE）
# ==============================================================================
class CharTokenizer:
    def __init__(self, text: str) -> None:
        chars = sorted(set(text))
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}
        self.vocab_size = len(chars)

    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s if c in self.stoi]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[i] for i in ids)


# ==============================================================================
# 2. 模型零件：RMSNorm / Causal Self-Attention / SwiGLU FFN / Transformer Block
# ==============================================================================
class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 均方根归一化：稳住激活值尺度，比 LayerNorm 更简洁
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, block_size: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)

        # 下三角因果掩码：第 t 个位置只能看 <= t 的历史，严禁偷看未来
        mask = torch.tril(torch.ones(block_size, block_size, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, block_size, block_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        # (B, T, C) -> (B, n_heads, T, head_dim)
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        # 注意力分数：每个位置对历史所有位置的“相关性打分”
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(~self.causal_mask[:, :, :T, :T], float("-inf"))
        weights = F.softmax(scores, dim=-1)

        # 按权重汇聚历史信息，再拼回 (B, T, C)
        out = weights @ v
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.wo(out)


class SwiGLUFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d_model, bias=False)
        self.w3 = nn.Linear(d_model, d_ff, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 现代 LLM 标配门控前馈层：逐 token 做非线性特征加工
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, block_size: int) -> None:
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, block_size)
        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-Norm + 残差连接：Attention 负责跨位置交互，FFN 负责单位置计算
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


class MiniLLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        block_size: int,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 4,
    ) -> None:
        super().__init__()
        self.block_size = block_size
        d_ff = int(d_model * 8 / 3)

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)  # M1 再升级为 RoPE
        self.blocks = nn.ModuleList(
            [
                TransformerBlock(d_model, n_heads, d_ff, block_size)
                for _ in range(n_layers)
            ]
        )
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)

        for block in self.blocks:
            x = block(x)

        logits = self.lm_head(self.norm_f(x))  # (B, T, vocab_size)

        loss = None
        if targets is not None:
            # Next-Token Prediction：把每个位置的预测分布与真实下一个 token 算交叉熵
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        top_k: int = 40,
    ) -> torch.Tensor:
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-5)

            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        self.train()
        return idx


# ==============================================================================
# 3. 数据采样、评估与训练循环
# ==============================================================================
def get_batch(
    data: torch.Tensor, batch_size: int, block_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    ix = torch.randint(0, len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack(
        [data[i + 1 : i + 1 + block_size] for i in ix]
    )  # 右移 1 位就是目标！
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(
    model: MiniLLM,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    batch_size: int,
    block_size: int,
    device: torch.device,
    eval_iters: int = 20,
) -> dict[str, float]:
    model.eval()
    out = {}
    for split, data in [("train", train_data), ("val", val_data)]:
        losses = []
        for _ in range(eval_iters):
            x, y = get_batch(data, batch_size, block_size, device)
            _, loss = model(x, y)
            losses.append(loss.item())
        out[split] = sum(losses) / len(losses)
    model.train()
    return out


def get_lr(
    step: int, max_steps: int, max_lr: float, min_lr: float, warmup: int
) -> float:
    if step < warmup:
        return max_lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, max_steps - warmup)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def sample_text(
    model: MiniLLM,
    tokenizer: CharTokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int,
    temperature: float,
    top_k: int,
) -> str:
    ids = tokenizer.encode(prompt)
    ctx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(
        ctx, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k
    )
    return tokenizer.decode(out[0].tolist())


def main() -> None:
    default_data = (
        Path(__file__).resolve().parent.parent
        / "assignments/a1-basics/tests/fixtures/tinystories_sample_5M.txt"
    )
    parser = argparse.ArgumentParser(description="M0 极速最小闭环 Mini-LLM")
    parser.add_argument("--data", type=Path, default=default_data, help="训练文本路径")
    parser.add_argument("--steps", type=int, default=800, help="训练步数")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--prompt", type=str, default="Once upon a time, ")
    parser.add_argument("--gen-tokens", type=int, default=200)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    text = args.data.read_text(encoding="utf-8")
    tokenizer = CharTokenizer(text)
    all_ids = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    split = int(0.9 * len(all_ids))
    train_data, val_data = all_ids[:split], all_ids[split:]

    model = MiniLLM(
        vocab_size=tokenizer.vocab_size,
        block_size=args.block_size,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"device={device} | corpus={len(text):,} chars | vocab={tokenizer.vocab_size} "
        f"| params={n_params / 1e6:.2f}M | random_loss≈{math.log(tokenizer.vocab_size):.2f}"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warmup = max(20, args.steps // 10)
    eval_every = max(1, args.steps // 4)

    t0 = time.perf_counter()
    for step in range(args.steps + 1):
        if step % eval_every == 0 or step == args.steps:
            losses = estimate_loss(
                model, train_data, val_data, args.batch_size, args.block_size, device
            )
            elapsed = time.perf_counter() - t0
            print(
                f"\n[step {step:4d}/{args.steps}] "
                f"train_loss={losses['train']:.3f} | val_loss={losses['val']:.3f} | {elapsed:.1f}s"
            )
            sample = sample_text(
                model,
                tokenizer,
                args.prompt,
                device,
                max_new_tokens=args.gen_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
            )
            print("--- sample ---")
            print(sample.replace("\n", " "))
            print("--------------")
            if step == args.steps:
                break

        lr = get_lr(
            step, args.steps, max_lr=args.lr, min_lr=args.lr * 0.1, warmup=warmup
        )
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        x, y = get_batch(train_data, args.batch_size, args.block_size, device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()


if __name__ == "__main__":
    main()
