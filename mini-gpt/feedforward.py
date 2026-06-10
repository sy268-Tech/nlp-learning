"""
feedforward.py
━━━━━━━━━━━━━━━━━━━━━━━━
前馈网络层 — 标准 GELU FFN + SwiGLU FFN

标准 FFN (GPT-2):
  FFN(x) = GELU(x @ W1) @ W2
  参数量: 2 * n_embd * (4 * n_embd) = 8 * n_embd²

SwiGLU (LLaMA):
  SwiGLU(x) = ( SiLU(x @ W_gate) * (x @ W_up) ) @ W_down
  参数量: 3 * n_embd * hidden_dim
  为了参数匹配: hidden_dim = 8/3 * n_embd

参考:
  - GLU Variants Improve Transformer (Shazeer, 2020)
  - LLaMA (Touvron et al., 2023)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# 导入 config 用于类型标注（避免循环导入）
from config import GPTConfig


# ═════════════════════════════════════════════════════════════
# 标准 FFN (GPT-2 风格)
# ═════════════════════════════════════════════════════════════

class FeedForward(nn.Module):
    """标准 Transformer FFN: Linear → GELU → Linear → Dropout"""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.c_fc   = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu   = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.c_proj(self.gelu(self.c_fc(x))))


# ═════════════════════════════════════════════════════════════
# SwiGLU FFN (LLaMA 风格)
# ═════════════════════════════════════════════════════════════

class SwiGLU(nn.Module):
    """
    SwiGLU(x) = ( SiLU(x @ gate) * (x @ up) ) @ down

    参数量守恒:
      hidden_dim = 8/3 * n_embd
      3 * n_embd * hidden_dim ≈ 8 * n_embd² (与标准 FFN 一致)

    SiLU (Sigmoid Linear Unit) = x * sigmoid(x)，也叫 Swish。
    """

    def __init__(self, config: GPTConfig):
        super().__init__()

        # 计算 hidden_dim 使得参数量与标准 FFN 匹配
        # 标准 FFN: 2 * d * 4d = 8d²
        # SwiGLU:   3 * d * hidden = 8d² → hidden = 8d/3
        hidden = int(8 * config.n_embd / 3)

        # 对齐到 128 的倍数（GPU 友好，CPU 也受益于对齐）
        hidden = ((hidden + 127) // 128) * 128

        self.gate = nn.Linear(config.n_embd, hidden, bias=config.bias)
        self.up   = nn.Linear(config.n_embd, hidden, bias=config.bias)
        self.down = nn.Linear(hidden, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, n_embd)
        Returns:
            (B, T, n_embd)
        """
        # SwiGLU: down( silu(gate(x)) * up(x) )
        gated = F.silu(self.gate(x))   # gate 分支 + SiLU 激活
        up    = self.up(x)              # up 分支 (无激活)
        return self.dropout(self.down(gated * up))


# ═════════════════════════════════════════════════════════════
# 快速测试
# ═════════════════════════════════════════════════════════════

if __name__ == "__main__":
    config = GPTConfig(n_embd=384)

    ffn = FeedForward(config)
    swiglu = SwiGLU(config)

    x = torch.randn(2, 64, 384)

    y_ffn = ffn(x)
    y_swi = swiglu(x)

    print(f"Input:          {x.shape}")
    print(f"FeedForward 输出: {y_ffn.shape}  params: {sum(p.numel() for p in ffn.parameters()):,}")
    print(f"SwiGLU      输出: {y_swi.shape}  params: {sum(p.numel() for p in swiglu.parameters()):,}")
    print(f"参数比: {sum(p.numel() for p in swiglu.parameters()) / sum(p.numel() for p in ffn.parameters()):.2%}")
    print("[OK] FeedForward / SwiGLU test passed!")
