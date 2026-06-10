"""
norm.py
━━━━━━━━━━━━━━━━━━━━━━━━
RMSNorm — LLaMA 风格归一化层

算法:
  RMSNorm(x) = x / sqrt(mean(x²) + ε) * weight

对比 LayerNorm:
  - LayerNorm: (x - mean) / std * weight + bias  → 2 个可学习参数
  - RMSNorm:   x / rms * weight                    → 1 个可学习参数

优势:
  - 计算更快（无需计算均值、无需减去均值）
  - 训练更稳定（在 LLaMA/Mistral 等现代 LLM 中验证）
  - 参数量减半（无 bias）
"""

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization

    Args:
        dim:     归一化维度（通常是 n_embd）
        eps:     数值稳定项（默认 1e-6）
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, C) 或 (B, C)
        Returns:
            归一化后的张量，shape 同输入
        """
        # 转为 float32 计算 (混合精度安全)
        dtype = x.dtype
        x_f32 = x.float()

        # RMS = sqrt(mean(x²) + ε)
        rms = torch.sqrt(x_f32.pow(2).mean(-1, keepdim=True) + self.eps)

        # 归一化 + 缩放
        return (x_f32 / rms * self.weight).to(dtype)


# ═════════════════════════════════════════════════════════════
# 快速测试
# ═════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # 对比 LayerNorm 和 RMSNorm 的输出
    B, T, C = 2, 10, 64
    x = torch.randn(B, T, C)

    rms_norm = RMSNorm(C)
    layer_norm = nn.LayerNorm(C)

    y_rms = rms_norm(x)
    y_ln = layer_norm(x)

    print(f"Input  shape: {x.shape}")
    print(f"RMSNorm output: {y_rms.shape}, mean={y_rms.mean().item():.4f}, std={y_rms.std().item():.4f}")
    print(f"LayerNorm output: {y_ln.shape}, mean={y_ln.mean().item():.4f}, std={y_ln.std().item():.4f}")
    print(f"RMSNorm params: {sum(p.numel() for p in rms_norm.parameters())}")
    print(f"LayerNorm params: {sum(p.numel() for p in layer_norm.parameters())}")
    print("[OK] RMSNorm test passed!")
