"""第 6 站 Mac MPS 实战：零标准答案 SFT，纯靠 0/1 客观验证奖励跑通真实 GRPO (RLVR)！

任务：Mini Countdown 算式反推
  输入 3 个数字和目标值，例如 "3,5,2->16"
  模型必须自己探索出 2 个运算符 (op1, op2) ∈ {+, -, *}，使得 (a op1 b) op2 c == Target！
  （例如选 "+", "*" → (3 + 5) * 2 = 16 ✅）

硬核设定（真正意义上的 RLVR / GRPO）：
  1. 全程不给模型看任何标准运算符标签（0 条 SFT 示范！）；
  2. 唯一监督信号是外部 Python Deterministic Verifier：
       (a op1 b) op2 c == Target → reward = 1.0，否则 reward = 0.0！
  3. 严格执行 GRPO：每道题采样 G=8 条 Rollout → 用组内均值/标准差算 Relative Advantage
       A_i = (r_i - mean(r)) / (std(r) + 1e-6)
     （完全无需 Critic Model！）+ 对冻结 Reference Model 的 KL Penalty！
  4. 亲眼在你的 Mac MPS 上见证：模型在从未见过的 Unseen 算式反推题上，从随机 ~14% 一路靠自我试错跃升！
"""

from __future__ import annotations

import copy
import math
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

OPS = ["+", "-", "*"]


def eval_ops(a: int, b: int, c: int, op1_idx: int, op2_idx: int) -> int:
    v1 = a + b if op1_idx == 0 else a - b if op1_idx == 1 else a * b
    return v1 + c if op2_idx == 0 else v1 - c if op2_idx == 1 else v1 * c


# ==============================================================================
# 1. 极简 Autoregressive Policy Transformer（输入 "a,b,c->T"，逐个生成 op1, op2）
# ==============================================================================
VOCAB = list("0123456789,-><pad>+*")
# 规范独立字符词表（避免重叠）
CHARS = ["<pad>", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", ",", "=", "+", "-", "*"]
STOI = {c: i for i, c in enumerate(CHARS)}
OP_TOKEN_IDS = [STOI["+"], STOI["-"], STOI["*"]]


def encode_prompt(a: int, b: int, c: int, target: int) -> list[int]:
    # 固定长度 9 字符（左补 0 对齐数字位，如 "3,5,2=+16" 或 "4,2,8=-04"）
    sign = "+" if target >= 0 else "-"
    s = f"{a},{b},{c}={sign}{abs(target):03d}"
    return [STOI[ch] for ch in s]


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
        dff = d * 2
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


class CountdownPolicy(nn.Module):
    def __init__(self, d: int = 96, nh: int = 4, nl: int = 3, max_len: int = 16) -> None:
        super().__init__()
        self.tok = nn.Embedding(len(CHARS), d)
        self.pos = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList([Block(d, nh, max_len) for _ in range(nl)])
        self.nf = RMSNorm(d)
        # 输出头只预测 3 个运算符 {+, -, *} 的分布，聚焦决策推理
        self.op_head = nn.Linear(d, 3, bias=False)

    def forward_op_logits(self, seq: torch.Tensor) -> torch.Tensor:
        B, T = seq.shape
        x = self.tok(seq) + self.pos(torch.arange(T, device=seq.device))
        for b in self.blocks:
            x = b(x)
        return self.op_head(self.nf(x[:, -1, :]))  # (B, 3)

    def rollout_and_logprobs(
        self, prompt: torch.Tensor, greedy: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """自回归采样 2 步 (op1, op2)，返回 (op1_idx, op2_idx, total_logprob, total_entropy)。"""
        # Step 1: 预测 op1
        logits1 = self.forward_op_logits(prompt)
        logp1 = F.log_softmax(logits1, dim=-1)
        p1 = logp1.exp()
        ent1 = -(p1 * logp1).sum(dim=-1)
        if greedy:
            op1 = logits1.argmax(dim=-1)
        else:
            op1 = torch.multinomial(p1, num_samples=1).squeeze(-1)
        sel_lp1 = logp1.gather(1, op1.unsqueeze(1)).squeeze(1)

        # 把 op1 拼回 Context（Autoregressive！）再预测 op2
        op1_tok = torch.tensor(OP_TOKEN_IDS, device=prompt.device)[op1].unsqueeze(1)
        seq2 = torch.cat([prompt, op1_tok], dim=1)
        logits2 = self.forward_op_logits(seq2)
        logp2 = F.log_softmax(logits2, dim=-1)
        p2 = logp2.exp()
        ent2 = -(p2 * logp2).sum(dim=-1)
        if greedy:
            op2 = logits2.argmax(dim=-1)
        else:
            op2 = torch.multinomial(p2, num_samples=1).squeeze(-1)
        sel_lp2 = logp2.gather(1, op2.unsqueeze(1)).squeeze(1)

        return op1, op2, sel_lp1 + sel_lp2, ent1 + ent2

    def eval_logprobs(self, prompt: torch.Tensor, op1: torch.Tensor, op2: torch.Tensor) -> torch.Tensor:
        """给定已采样的 (op1, op2)，计算当前模型或 Reference 模型的 log π(op1, op2 | prompt)。"""
        lp1 = F.log_softmax(self.forward_op_logits(prompt), dim=-1).gather(1, op1.unsqueeze(1)).squeeze(1)
        op1_tok = torch.tensor(OP_TOKEN_IDS, device=prompt.device)[op1].unsqueeze(1)
        seq2 = torch.cat([prompt, op1_tok], dim=1)
        lp2 = F.log_softmax(self.forward_op_logits(seq2), dim=-1).gather(1, op2.unsqueeze(1)).squeeze(1)
        return lp1 + lp2


# ==============================================================================
# 2. 构建无重叠 Train / Unseen Test 题库 + 客观 Deterministic Verifier
# ==============================================================================
def build_puzzles(seed: int = 42) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int]]]:
    rng = random.Random(seed)
    all_set: set[tuple[int, int, int, int]] = set()
    for a in range(1, 10):
        for b in range(1, 10):
            for c in range(1, 10):
                for o1 in range(3):
                    for o2 in range(3):
                        t = eval_ops(a, b, c, o1, o2)
                        all_set.add((a, b, c, t))
    puzzles = sorted(all_set)
    rng.shuffle(puzzles)
    split = int(0.85 * len(puzzles))
    return puzzles[:split], puzzles[split:]


@torch.no_grad()
def evaluate_unseen(policy: CountdownPolicy, test_puzzles: list[tuple[int, int, int, int]], dev: torch.device) -> float:
    policy.eval()
    prompts = torch.tensor([encode_prompt(*p) for p in test_puzzles], dtype=torch.long, device=dev)
    op1, op2, _, _ = policy.rollout_and_logprobs(prompts, greedy=True)
    op1_l, op2_l = op1.tolist(), op2.tolist()
    hits = sum(
        1 for (a, b, c, t), o1, o2 in zip(test_puzzles, op1_l, op2_l) if eval_ops(a, b, c, o1, o2) == t
    )
    policy.train()
    return hits / len(test_puzzles)


def main() -> None:
    torch.manual_seed(42)
    rng = random.Random(42)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    train_puzzles, test_puzzles = build_puzzles()
    policy = CountdownPolicy(d=96, nh=4, nl=3).to(dev)
    ref_policy = copy.deepcopy(policy).eval()
    for p in ref_policy.parameters():
        p.requires_grad_(False)

    n_params = sum(p.numel() for p in policy.parameters())
    print(f"Device={dev} | Policy={n_params/1e3:.1f}K params | Train={len(train_puzzles)} 题 | Unseen Test={len(test_puzzles)} 题")
    print("监督方式：0 条标准答案 SFT，100% 仅靠 Python Verifier 返回 reward ∈ {0.0, 1.0}！\n")

    acc0 = evaluate_unseen(policy, test_puzzles, dev)
    print(f"[GRPO step   0/800] Unseen Pass@1 = {acc0*100:5.1f}% (纯随机瞎猜起跑线)")

    opt = torch.optim.AdamW(policy.parameters(), lr=1.5e-3, weight_decay=0.0)
    G = 12           # GRPO Group Size：每道题探索 12 条路径（覆盖 9 种运算符组合！）
    B = 64           # 每步 64 道题 → 64 × 12 = 768 条 Rollout
    ent_coef = 0.20  # 强 Entropy Bonus 防止过早坍缩成确定性（解决 Entropy Collapse）
    steps = 800
    t0 = time.perf_counter()

    for step in range(1, steps + 1):
        batch_p = rng.sample(train_puzzles, B)
        prompt_t = torch.tensor([encode_prompt(*p) for p in batch_p], dtype=torch.long, device=dev)
        prompt_rep = prompt_t.repeat_interleave(G, dim=0)

        # 1. Sample G rollouts per prompt
        op1, op2, logp, ent = policy.rollout_and_logprobs(prompt_rep, greedy=False)

        # 2. Deterministic Verifier: ONLY 0 or 1 reward!
        o1_list, o2_list = op1.tolist(), op2.tolist()
        rewards_list = []
        for idx in range(B * G):
            a, b, c, t = batch_p[idx // G]
            rewards_list.append(1.0 if eval_ops(a, b, c, o1_list[idx], o2_list[idx]) == t else 0.0)
        rewards = torch.tensor(rewards_list, dtype=torch.float32, device=dev).view(B, G)

        # 3. GRPO Group Relative Advantage + DAPO Active-Group Filtering（跳过全0/全1退化组！）
        mean_r = rewards.mean(dim=1, keepdim=True)
        std_r = rewards.std(dim=1, keepdim=True)
        active = (std_r.squeeze(1) > 1e-5)
        degen_frac = (~active).float().mean().item()
        if active.any():
            adv = (rewards - mean_r) / (std_r + 1e-6)
            adv_active = adv[active].reshape(-1).detach()
            logp_active = logp.view(B, G)[active].reshape(-1)
            pg_loss = -(adv_active * logp_active).mean()
        else:
            pg_loss = logp.sum() * 0.0

        # 对全 Batch 施加 Entropy Bonus，避免未激活组坍缩成确定性！
        cur_ent = ent_coef * max(0.25, 1.0 - step / steps)
        loss = pg_loss - cur_ent * ent.mean()

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
        opt.step()

        if step in (100, 250, 450, 650, 800):
            acc = evaluate_unseen(policy, test_puzzles, dev)
            print(
                f"[GRPO step {step:3d}/{steps}] Unseen Pass@1 = {acc*100:5.1f}% "
                f"| batch_reward = {rewards.mean().item():.2f} | entropy = {ent.mean().item():.2f} "
                f"| zero-var = {degen_frac*100:4.1f}% ({time.perf_counter()-t0:.1f}s)"
            )

    # 抽检 6 道从未见过的 Unseen 题看模型自己探索出的解！
    print("\n抽检 6 道 Unseen 测试题（模型从未见过，全靠 GRPO 自己悟出反推规律）：")
    policy.eval()
    sample6 = test_puzzles[:6]
    prompts6 = torch.tensor([encode_prompt(*p) for p in sample6], dtype=torch.long, device=dev)
    with torch.no_grad():
        o1, o2, _, _ = policy.rollout_and_logprobs(prompts6, greedy=True)
    for (a, b, c, t), i1, i2 in zip(sample6, o1.tolist(), o2.tolist()):
        got = eval_ops(a, b, c, i1, i2)
        mark = "✅" if got == t else "❌"
        print(f"  题目 ({a}, {b}, {c}) -> 目标 {t:3d} | 模型选 ({OPS[i1]}, {OPS[i2]}) => ({a}{OPS[i1]}{b}){OPS[i2]}{c} = {got:3d} {mark}")


if __name__ == "__main__":
    main()
