"""第 7 站 Mac MPS 实测脚本：用纯 PyTorch 亲手验证 RoPE、MoE 与 VLM 多模态三件套！

3 个极简透明验证（~3 秒跑完）：
  1. RoPE 相对位置不变性实证：平移 (m, n) → (m+50, n+50)，对比 RoPE 点积误差（~0）vs 绝对 pos_emb；
  2. MoE (8 Experts, Top-2) 真实路由与稀疏激活实证：统计每个 Expert 的 Token 负载，并对比 Active vs Total Params；
  3. 迷你 VLM (Image → Patchify → ViT → MLP Projector → Concat Text → LLM) 全链路 Tensor Shape 追踪！
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 1. RoPE (Rotary Position Embedding) — 10 行核心实现 + 平移不变性校验
# ==============================================================================
def apply_rope(x: torch.Tensor, pos: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    """x: (..., d), pos: (...) -> 两两配对旋转 pos * theta_i。"""
    d = x.size(-1)
    inv_freq = 1.0 / (base ** (torch.arange(0, d, 2, device=x.device).float() / d))
    angles = pos.unsqueeze(-1).float() * inv_freq  # (..., d/2)
    cos, sin = angles.cos(), angles.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.flatten(-2)


def verify_rope(dev: torch.device) -> None:
    print("=" * 78)
    print("验证 1：RoPE 相对位置不变性（平移 +50 位，q·k 纹丝不动！）")
    print("=" * 78)
    torch.manual_seed(0)
    d = 64
    q = torch.randn(d, device=dev)
    k = torch.randn(d, device=dev)

    # 相对距离固定 Δ = 5: (m=3, n=8) vs (m=53, n=58) vs (m=1003, n=1008)
    dots = []
    for m, n in [(3, 8), (53, 58), (1003, 1008)]:
        qm = apply_rope(q, torch.tensor(m, device=dev))
        kn = apply_rope(k, torch.tensor(n, device=dev))
        dots.append(torch.dot(qm, kn).item())
    diff_rope = max(abs(dots[0] - d_) for d_ in dots[1:])

    # 对比绝对 pos_emb 查表
    pos_emb = nn.Embedding(2048, d).to(dev)
    abs_dots = [
        torch.dot(q + pos_emb(torch.tensor(m, device=dev)), k + pos_emb(torch.tensor(n, device=dev))).item()
        for m, n in [(3, 8), (53, 58), (1003, 1008)]
    ]
    diff_abs = max(abs(abs_dots[0] - d_) for d_ in abs_dots[1:])

    print(f"  RoPE dot(q_m, k_n) @ (3,8) / (53,58) / (1003,1008) : {[round(v, 5) for v in dots]}")
    print(f"  RoPE 平移最大误差     = {diff_rope:.2e}  ✅ (精确满足相对位置不变性!)")
    print(f"  绝对 pos_emb 同位置点积 : {[round(v, 3) for v in abs_dots]}")
    print(f"  绝对 pos_emb 平移误差 = {diff_abs:.3f}     ❌ (换个位置完全认不出来)\n")


# ==============================================================================
# 2. MoE (Mixture of Experts: 8 Routed Experts, Top-2 + 1 Shared Expert)
# ==============================================================================
class SwiGLUExpert(nn.Module):
    def __init__(self, d: int, d_ff: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(d, d_ff, bias=False)
        self.w2 = nn.Linear(d_ff, d, bias=False)
        self.w3 = nn.Linear(d, d_ff, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class DeepSeekStyleMoE(nn.Module):
    def __init__(self, d: int = 256, d_ff: int = 512, n_experts: int = 8, top_k: int = 2) -> None:
        super().__init__()
        self.n_experts, self.top_k = n_experts, top_k
        self.router = nn.Linear(d, n_experts, bias=False)
        self.experts = nn.ModuleList([SwiGLUExpert(d, d_ff) for _ in range(n_experts)])
        self.shared_expert = SwiGLUExpert(d, d_ff)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[int]]:
        B, T, C = x.shape
        flat = x.view(-1, C)
        # 1. Router 打分并挑 Top-K
        probs = F.softmax(self.router(flat), dim=-1)
        top_w, top_idx = torch.topk(probs, self.top_k, dim=-1)  # (N, K)
        top_w = top_w / top_w.sum(dim=-1, keepdim=True)         # 重新归一化权重

        # 2. 仅唤醒被选中的专家计算 + 统计每个专家分到的 Token 数
        out = self.shared_expert(flat)
        loads = []
        for e_id, expert in enumerate(self.experts):
            mask = (top_idx == e_id)  # (N, K)
            tok_pos, slot = mask.nonzero(as_tuple=True)
            loads.append(int(tok_pos.numel()))
            if tok_pos.numel() > 0:
                y_e = expert(flat[tok_pos])
                out.index_add_(0, tok_pos, y_e * top_w[tok_pos, slot].unsqueeze(-1))
        return out.view(B, T, C), loads


def verify_moe(dev: torch.device) -> None:
    print("=" * 78)
    print("验证 2：DeepSeek 风格 MoE（8 Routed Experts Top-2 + 1 Shared Expert）")
    print("=" * 78)
    torch.manual_seed(42)
    moe = DeepSeekStyleMoE(d=256, d_ff=512, n_experts=8, top_k=2).to(dev)
    total_p = sum(p.numel() for p in moe.parameters())
    one_exp_p = sum(p.numel() for p in moe.experts[0].parameters())
    router_p = sum(p.numel() for p in moe.router.parameters())
    active_p = router_p + (2 + 1) * one_exp_p  # Top-2 routed + 1 shared

    x = torch.randn(4, 64, 256, device=dev)  # 256 tokens
    y, loads = moe(x)
    print(f"  Input/Output Shape : {tuple(x.shape)} → {tuple(y.shape)}")
    print(f"  Total Params (全驻显存)   : {total_p/1e6:.2f} M")
    print(f"  Active Params / Token     : {active_p/1e6:.2f} M (仅激活 {100*active_p/total_p:.1f}% 算力!)")
    print(f"  256 Tokens×Top-2=512 路由分配到 8 位专家的负载: {loads} (合计={sum(loads)}) ✅\n")


# ==============================================================================
# 3. 迷你 VLM (Vision-Language Model): RGB Image → Patches → ViT → Projector → LLM
# ==============================================================================
class MiniVLM(nn.Module):
    def __init__(self, img_size: int = 224, patch: int = 16, d_vis: int = 192, d_llm: int = 256, vocab: int = 1000) -> None:
        super().__init__()
        # 1. Patchification: 1 层 Conv2d (kernel=stride=patch) 瞬间切出 (224/16)^2 = 196 个视觉块！
        self.patch_embed = nn.Conv2d(3, d_vis, kernel_size=patch, stride=patch)
        # 2. 迷你 Vision Encoder (ViT 1 层演示)
        self.vit = nn.TransformerEncoderLayer(d_model=d_vis, nhead=4, dim_feedforward=d_vis * 2, batch_first=True)
        # 3. MLP Projector（跨模态翻译官：把 192 维视觉对齐到 256 维语言大脑！）
        self.projector = nn.Sequential(nn.Linear(d_vis, d_llm), nn.GELU(), nn.Linear(d_llm, d_llm))
        # 4. 文本大脑 (Token Embedding + LLM Block + lm_head)
        self.tok_emb = nn.Embedding(vocab, d_llm)
        self.llm_block = nn.TransformerEncoderLayer(d_model=d_llm, nhead=4, dim_feedforward=d_llm * 2, batch_first=True)
        self.lm_head = nn.Linear(d_llm, vocab, bias=False)

    def forward_trace(self, image: torch.Tensor, text_ids: torch.Tensor) -> None:
        print(f"  1. 原始 RGB 图片 Tensor       : {tuple(image.shape)}  (B, C=3, H=224, W=224)")
        patches = self.patch_embed(image)                      # (B, d_vis, 14, 14)
        patches = patches.flatten(2).transpose(1, 2)           # (B, 196, d_vis)
        print(f"  2. Patchify (16×16 切块)      : {tuple(patches.shape)}  (196 个图像块, 每块 192 维)")
        vis_feat = self.vit(patches)                           # (B, 196, d_vis)
        print(f"  3. Vision Encoder (ViT) 输出  : {tuple(vis_feat.shape)}")
        vis_tokens = self.projector(vis_feat)                  # (B, 196, d_llm=256)
        print(f"  4. MLP Projector 对齐后       : {tuple(vis_tokens.shape)}  ← 已与文字同维 (256)!")
        txt_tokens = self.tok_emb(text_ids)                    # (B, 12, d_llm=256)
        print(f"  5. 用户文本 Text Embeddings   : {tuple(txt_tokens.shape)}  (12 个文字 Token)")
        unified = torch.cat([vis_tokens, txt_tokens], dim=1)   # (B, 208, 256)
        print(f"  6. torch.cat 拼成统一序列     : {tuple(unified.shape)}  (196 视觉 + 12 文字 = 208 Tokens)")
        T = unified.size(1)
        causal_mask = torch.triu(torch.ones(T, T, device=image.device, dtype=torch.bool), diagonal=1)
        hidden = self.llm_block(unified, src_mask=causal_mask)
        logits = self.lm_head(hidden[:, -1, :])                # 预测图片+问题后的第 1 个回答字！
        print(f"  7. LLM 输出 Next-Token Logits : {tuple(logits.shape)}  → 采样出回答的第 1 个字! ✅")


def main() -> None:
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Device = {dev}\n")
    verify_rope(dev)
    verify_moe(dev)
    print("=" * 78)
    print("验证 3：VLM 多模态全链路（把 224×224 RGB 图片直接塞进文本 LLM！）")
    print("=" * 78)
    vlm = MiniVLM().to(dev).eval()
    with torch.no_grad():
        fake_img = torch.randn(1, 3, 224, 224, device=dev)
        fake_txt = torch.randint(0, 1000, (1, 12), device=dev)
        vlm.forward_trace(fake_img, fake_txt)


if __name__ == "__main__":
    main()
