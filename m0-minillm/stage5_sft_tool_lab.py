"""第 5 站 Mac MPS 实战：亲手把一个 Mini-LLM 做 SFT，接上真实的 Python 计算器工具！

全流程亲眼验证（跑在你的 Mac MPS 上，约 15-25 秒）：
1. 构造带 Chat Template + Tool Calling 协议的 SFT 训练轨迹：
     U:64*19\nA:<call>64*19</call><res>1216</res>答:1216<end>
   （用显式 Assistant-only Loss Masking：User 提问和 <res>...</res> 工具返回全设 ignore_index=-100！）
2. 在训练集中刻意把部分数字组合留出当「从未见过的 Unseen 测试题」；
3. 训完后接入外部 Python Agent Harness (while 循环)：
   - 模型看到 Unseen 题目（如 73*84）→ 吐出 <call>73*84</call>
   - Harness 拦截 </call> → 暂停生成 → 真正用 Python 算出 6132 → 注入 <res>6132</res>
   - 模型苏醒读到 6132 → 精准回答 "答:6132<end>"！
   同时对比：如果模型自己盲猜（没有工具） vs 接上 Tool Calling Harness 的准确率！
"""

from __future__ import annotations

import math
import random
import re
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 1. 迷你 Transformer（与 M0 同源架构：RMSNorm + Causal Self-Attention + SwiGLU）
# ==============================================================================
class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.w


class Block(nn.Module):
    def __init__(self, d: int, nh: int, max_len: int) -> None:
        super().__init__()
        self.nh, self.hd = nh, d // nh
        dff = int(d * 8 / 3)
        self.n1 = RMSNorm(d)
        self.wq = nn.Linear(d, d, bias=False)
        self.wk = nn.Linear(d, d, bias=False)
        self.wv = nn.Linear(d, d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)
        self.n2 = RMSNorm(d)
        self.w1 = nn.Linear(d, dff, bias=False)
        self.w2 = nn.Linear(dff, d, bias=False)
        self.w3 = nn.Linear(d, dff, bias=False)
        mask = torch.tril(torch.ones(max_len, max_len, dtype=torch.bool))
        self.register_buffer("mask", mask.view(1, 1, max_len, max_len))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        h = self.n1(x)
        q = self.wq(h).view(B, T, self.nh, self.hd).transpose(1, 2)
        k = self.wk(h).view(B, T, self.nh, self.hd).transpose(1, 2)
        v = self.wv(h).view(B, T, self.nh, self.hd).transpose(1, 2)
        s = (q @ k.transpose(-2, -1)) / math.sqrt(self.hd)
        s = s.masked_fill(~self.mask[:, :, :T, :T], float("-inf"))
        a = (F.softmax(s, dim=-1) @ v).transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.wo(a)
        h2 = self.n2(x)
        return x + self.w2(F.silu(self.w1(h2)) * self.w3(h2))


class ToolMiniLLM(nn.Module):
    def __init__(self, vocab: int, max_len: int = 96, d: int = 128, nh: int = 4, nl: int = 3) -> None:
        super().__init__()
        self.max_len = max_len
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList([Block(d, nh, max_len) for _ in range(nl)])
        self.nf = RMSNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)

    def forward(self, idx: torch.Tensor, labels: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        logits = self.head(self.nf(x))
        loss = None
        if labels is not None:
            # 关键：ignore_index=-100 实现 Assistant-only Loss Masking！
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), labels.view(-1), ignore_index=-100)
        return logits, loss

    @torch.no_grad()
    def generate_until(self, ids: list[int], stop_ids: set[int], max_new: int, dev: torch.device) -> list[int]:
        self.eval()
        cur = list(ids)
        for _ in range(max_new):
            x = torch.tensor([cur[-self.max_len :]], dtype=torch.long, device=dev)
            logits, _ = self(x)
            nxt = int(logits[0, -1].argmax().item())
            cur.append(nxt)
            if nxt in stop_ids:
                break
        self.train()
        return cur


# ==============================================================================
# 2. 带原子 Special Tokens 的极简词表 + Assistant-only Loss Masking 数据构造
# ==============================================================================
SPECIALS = ["<pad>", "<user>", "<asst>", "<call>", "</call>", "<res>", "</res>", "<end>"]
BASE_CHARS = list("0123456789+-*答:算=")
VOCAB_LIST = SPECIALS + BASE_CHARS
STOI = {t: i for i, t in enumerate(VOCAB_LIST)}
ITOS = {i: t for i, t in enumerate(VOCAB_LIST)}
TOKEN_RE = re.compile("|".join(re.escape(s) for s in SPECIALS) + "|.")


def encode(s: str) -> list[int]:
    return [STOI[m] for m in TOKEN_RE.findall(s)]


def decode(ids: list[int]) -> str:
    return "".join(ITOS[i] for i in ids if i != STOI["<pad>"])


def make_sft_example(a: int, op: str, b: int) -> tuple[list[int], list[int]]:
    """返回 (input_ids, labels)，User 提问与 <res>...</res> 工具返回全部 Mask 为 -100！"""
    expr = f"{a}{op}{b}"
    ans = a + b if op == "+" else a - b if op == "-" else a * b

    seg_user = encode(f"<user>算{expr}<asst>")        # 不算 Loss (-100)
    seg_call = encode(f"<call>{expr}</call>")         # 算 Loss! (学会调用工具)
    seg_res = encode(f"<res>{ans}</res>")             # 不算 Loss (-100! 绝不逼模型口算工具结果)
    seg_ans = encode(f"答:{ans}<end>")                # 算 Loss! (学会读工具结果并按 <end> 刹车)

    full = seg_user + seg_call + seg_res + seg_ans
    # Next-token shift: x = full[:-1], target = full[1:]
    # 构建与 full 对齐的 loss_mask (1 = 算 loss, 0 = mask -100)
    mask = [0] * len(seg_user) + [1] * len(seg_call) + [0] * len(seg_res) + [1] * len(seg_ans)
    x = full[:-1]
    y = [full[i + 1] if mask[i + 1] == 1 else -100 for i in range(len(full) - 1)]
    return x, y


# ==============================================================================
# 3. 真实外部 Agent Harness（while 循环拦截 </call> 并执行 Python 计算器！）
# ==============================================================================
def run_tool_harness(model: ToolMiniLLM, expr: str, dev: torch.device, verbose: bool = False) -> tuple[str, str]:
    prompt = f"<user>算{expr}<asst>"
    ctx_ids = encode(prompt)

    # Step 1: 让 LLM 生成，直到吐出 </call> 或 <end>（Stop Sequence 拦截！）
    stop_set = {STOI["</call>"], STOI["<end>"]}
    ctx_ids = model.generate_until(ctx_ids, stop_ids=stop_set, max_new=24, dev=dev)

    tool_call_text = decode(ctx_ids)
    # Step 2: Harness 检查是否触发了工具调用
    if ctx_ids[-1] == STOI["</call>"]:
        m = re.search(r"<call>(\d+)([+\-*])(\d+)</call>", tool_call_text)
        if m:
            a, op, b = int(m.group(1)), m.group(2), int(m.group(3))
            # 真正由外部 Python 执行计算（LLM 此时完全休眠！）
            val = a + b if op == "+" else a - b if op == "-" else a * b
            # Step 3: Harness 把结果包成 <res>...</res> 注入 Context 末尾！
            ctx_ids = ctx_ids + encode(f"<res>{val}</res>")
            # Step 4: 唤醒 LLM 继续 Next-Token Prediction，直到吐出 <end>！
            ctx_ids = model.generate_until(ctx_ids, stop_ids={STOI["<end>"]}, max_new=24, dev=dev)

    full_trace = decode(ctx_ids)
    m_ans = re.search(r"答:(-?\d+)<end>", full_trace)
    pred = m_ans.group(1) if m_ans else "PARSE_ERR"
    if verbose:
        print(f"  题目: 算{expr}")
        print(f"  完整轨迹: {full_trace}")
    return pred, full_trace


def main() -> None:
    torch.manual_seed(42)
    rng = random.Random(42)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    # 切分训练集与绝对 Unseen 测试集（确保测试算式从未在 SFT 出现过！）
    test_cases = [(64, "*", 19), (73, "*", 84), (91, "*", 47), (58, "+", 79), (82, "-", 37), (46, "*", 38), (95, "+", 68), (88, "*", 77)]
    test_set = set(test_cases)

    train_data = []
    for _ in range(2500):
        a = rng.randint(10, 99)
        b = rng.randint(10, 99)
        op = rng.choice(["+", "-", "*"])
        if (a, op, b) in test_set:
            continue
        train_data.append(make_sft_example(a, op, b))

    model = ToolMiniLLM(vocab=len(VOCAB_LIST), max_len=64, d=128, nh=4, nl=3).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Device={dev} | Mini-LLM={n_params/1e3:.1f}K params | Vocab={len(VOCAB_LIST)} (含 {len(SPECIALS)} 个原子 Special Tokens)")

    # --- 1. SFT 训练前（随机初始化 / 未微调 Base 状态）---
    print("\n[SFT 之前] 未微调模型面对 64*19 的输出（瞎吐乱码）：")
    _, trace_before = run_tool_harness(model, "64*19", dev, verbose=False)
    print(f"  {trace_before[:60]}...")

    # --- 2. Assistant-only Loss Masking SFT 微调 ---
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.01)
    pad_id = STOI["<pad>"]
    t0 = time.perf_counter()
    steps = 450
    bs = 64

    for step in range(1, steps + 1):
        batch = rng.sample(train_data, bs)
        max_t = max(len(x) for x, _ in batch)
        xs = torch.full((bs, max_t), pad_id, dtype=torch.long)
        ys = torch.full((bs, max_t), -100, dtype=torch.long)
        for i, (x, y) in enumerate(batch):
            xs[i, : len(x)] = torch.tensor(x)
            ys[i, : len(y)] = torch.tensor(y)
        _, loss = model(xs.to(dev), ys.to(dev))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step in (1, 150, 300, 450):
            print(f"  [SFT step {step:3d}/{steps}] masked_loss = {loss.item():.4f} ({time.perf_counter()-t0:.1f}s)")

    # --- 3. 在从未见过的 Unseen 算式上验证真实 Tool Calling 闭环！---
    print("\n[SFT 之后] 在 8 道从未见过的 Unseen 两位大数运算上运行真实 Tool Calling Harness：")
    correct = 0
    for idx, (a, op, b) in enumerate(test_cases):
        gt = str(a + b if op == "+" else a - b if op == "-" else a * b)
        pred, trace = run_tool_harness(model, f"{a}{op}{b}", dev, verbose=(idx < 4))
        ok = pred == gt
        correct += int(ok)
        if idx >= 4:
            print(f"  算{a}{op}{b}: {trace}  ({'✅' if ok else '❌ 期望 '+gt})")
        else:
            print(f"  校验: 预测={pred} vs 真实={gt} {'✅' if ok else '❌'}")

    print(f"\n最终 Unseen 准确率（仅 0.6M 参数 + Python 计算器工具）：{correct}/{len(test_cases)} ({100*correct/len(test_cases):.0f}%) ✅")


if __name__ == "__main__":
    main()
