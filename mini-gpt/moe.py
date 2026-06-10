"""
moe.py
━━━━━━━━━━━━━━━━━━━━━━━━
MoE (Mixture of Experts) — 用多个专家 + 路由器替代单个 FFN

原理:
  传统 FFN:     x → FFN(x) → out
  MoE:          x → Router(x) → top-k experts → weighted sum → out

  路由器输出每个 expert 的概率分布，取 top-k 个 expert，
  每个 token 只被少数 expert 处理，大大降低计算量。

  Load Balancing: 辅助 loss 鼓励 token 均匀分布到各 expert，
  避免"赢家通吃"（所有 token 都路由到同一 expert）。

用法:
  from moe import MoELayer
  config = GPTConfig(n_experts=8, n_activated_experts=2, ...)
  moe = MoELayer(config)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import GPTConfig
from feedforward import FeedForward, SwiGLU


class MoELayer(nn.Module):
    """
    Mixture of Experts FFN

    结构:
      1. Router: Linear(n_embd → n_experts) → softmax → top-k gate
      2. Experts: n_experts 个独立的 SwiGLU/FFN
      3. 输出 = Σ gate_i × Expert_i(x)  (i in top-k)

    Args:
        config: GPTConfig (n_experts > 0)
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_experts > 0, "MoE requires n_experts > 0"

        self.n_experts = config.n_experts
        self.n_activated = config.n_activated_experts
        self.n_embd = config.n_embd
        self.aux_loss_coef = config.moe_aux_loss_coef

        # ── Router ──
        self.router = nn.Linear(config.n_embd, config.n_experts, bias=False)

        # ── Experts ──
        # 每个 expert 用 SwiGLU（如果启用）或标准 FFN
        ExpertClass = SwiGLU if config.use_swiglu else FeedForward
        self.experts = nn.ModuleList([
            ExpertClass(config) for _ in range(config.n_experts)
        ])

        self.dropout = nn.Dropout(config.dropout)

        # 记录 load balancing loss (会在 forward 中计算)
        self.load_balance_loss = torch.tensor(0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, n_embd)
        Returns:
            (B, T, n_embd) + self.load_balance_loss (需在外部加到总 loss)
        """
        B, T, C = x.shape
        x_flat = x.view(-1, C)  # (B*T, C)

        # ── 1) Router: 计算每个 token 到每个 expert 的权重 ──
        router_logits = self.router(x_flat)  # (B*T, n_experts)
        router_probs = F.softmax(router_logits, dim=-1)

        # ── 2) Top-K 选择 ──
        # 只激活 k 个 expert，其余权重为 0
        top_k_weights, top_k_indices = torch.topk(
            router_probs, self.n_activated, dim=-1
        )  # (B*T, k), (B*T, k)

        # 重新归一化 top-k 权重
        top_k_weights = top_k_weights / top_k_weights.sum(dim=-1, keepdim=True)

        # ── 3) Load Balancing Loss ──
        # 鼓励每个 expert 被平等使用
        if self.training:
            # 每个 expert 被选中的频率
            # 对每个 expert 统计 top-k 中被选中的比例
            mask = torch.zeros_like(router_probs).scatter_(
                -1, top_k_indices, 1.0
            )  # (B*T, n_experts)
            fraction_per_expert = mask.mean(dim=0)  # (n_experts,)

            # 每个 expert 的平均路由权重
            avg_weight_per_expert = router_probs.mean(dim=0)  # (n_experts,)

            # 负载均衡 loss = n_experts × Σ(fraction * avg_weight)
            self.load_balance_loss = self.n_experts * (
                fraction_per_expert * avg_weight_per_expert
            ).sum() * self.aux_loss_coef
        else:
            self.load_balance_loss = torch.tensor(0.0)

        # ── 4) 计算每个 expert 的输出 ──
        y = torch.zeros_like(x_flat)
        for i in range(self.n_experts):
            # 找出路由到 expert i 的 token
            expert_mask = (top_k_indices == i).any(dim=-1)  # (B*T,)
            if not expert_mask.any():
                continue

            # 这些 token 在 top-k 中的权重
            # 找到 top_k_indices 中值 = i 的位置，取对应 weight
            selected = (top_k_indices == i)  # (B*T, k), bool
            # 对每个 token，其权重 = sum(weights where index==i)
            weights = (top_k_weights * selected.float()).sum(dim=-1)  # (B*T,)
            weights = weights[expert_mask]

            # 只对这些 token 计算 expert forward
            # Expert expects (B, T, C), input is (n_tokens, C)
            expert_input = x_flat[expert_mask]
            expert_output = self.experts[i](expert_input.unsqueeze(0))  # (1, n_tokens, C)
            # expert_output: (1, n_tokens, C) → (n_tokens, C)
            y[expert_mask] += expert_output.squeeze(0) * weights.unsqueeze(-1)

        y = y.view(B, T, C)
        return self.dropout(y)


# ═════════════════════════════════════════════════════════════
# 快速测试
# ═════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("  MoE Layer Test")
    print("=" * 60)

    config = GPTConfig(
        n_embd=384,
        n_experts=8,
        n_activated_experts=2,
        use_swiglu=True,
        dropout=0.1,
    )
    moe = MoELayer(config)
    n_params = sum(p.numel() for p in moe.parameters())
    print(f"  Experts: {config.n_experts}, Top-K: {config.n_activated_experts}")
    print(f"  Params:  {n_params:,}")

    # 对比单 SwiGLU
    single = SwiGLU(config)
    single_params = sum(p.numel() for p in single.parameters())
    print(f"  vs single SwiGLU: {single_params:,}")
    print(f"  Ratio:  {n_params / single_params:.1f}x")

    # Forward
    x = torch.randn(2, 16, 384)
    y = moe(x)
    print(f"\n  Forward: {x.shape} → {y.shape}")
    print(f"  Load balance loss: {moe.load_balance_loss.item():.4f}")

    # Inference mode
    moe.eval()
    with torch.no_grad():
        y_eval = moe(x)
    print(f"  Eval: {x.shape} → {y_eval.shape}")

    print(f"\n[OK] MoE tests passed!")
