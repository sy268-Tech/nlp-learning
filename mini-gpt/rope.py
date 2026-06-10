"""
rope.py
━━━━━━━━━━━━━━━━━━━━━━━━
Rotary Position Embedding (RoPE) — Su et al., 2021

RoPE 在注意力计算中直接对 Q 和 K 施加位置相关的旋转，而不是在输入端加位置嵌入。

核心思想:
  将 Q/K 的每一对相邻维度视为复数的实部和虚部，
  乘以一个位置相关的旋转因子 e^(i·m·θ)，
  使得点积 Q_m^T K_n 包含相对位置信息 (m-n)。

实现方式 (PyTorch 复数):
  1. 预计算所有位置的旋转频率 freqs_cis (polar form)
  2. 将 Q/K 的每 2 维 view_as_complex
  3. 复数乘法完成旋转
  4. view_as_real 还原

参考:
  - RoFormer: Enhanced Transformer with Rotary Position Embedding (Su et al.)
  - LLaMA: Open and Efficient Foundation Language Models (Touvron et al.)
"""

import torch


def precompute_freqs_cis(dim: int, max_seq_len: int, theta: float = 10000.0) -> torch.Tensor:
    """
    预计算旋转频率表（complex form）

    Args:
        dim:          每个头的维度 (d_k = n_embd // n_head)
        max_seq_len:  最大序列长度
        theta:        基频（LLaMA 默认 10000）

    Returns:
        (max_seq_len, dim//2) 的复数张量，每个元素是 e^(i·m·θ_i)
        其中 θ_i = theta^(-2i/dim), m 是位置索引

    例子:
        dim=4, max_seq_len=3, theta=10000.0
        → freqs_cis shape = (3, 2)
        → 位置 0 的频率: [1.0, 1.0] (旋转角=0)
        → 位置 1 的频率: [e^(i·0.01), e^(i·0.0001)] (旋转角随维度递减)
    """
    # θ_i = theta^(-2i/dim), i = 0, 2, 4, ..., dim-2
    freq_i = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))

    # 位置索引 m = 0, 1, 2, ..., max_seq_len-1
    m = torch.arange(max_seq_len).float()

    # 外积: (max_seq_len, dim//2) — 每个位置 × 每个频率维度的旋转角
    freqs = torch.outer(m, freq_i)

    # 转为复数: e^(i·freqs) = cos(freqs) + i·sin(freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)

    return freqs_cis


def apply_rotary_emb(xq: torch.Tensor, xk: torch.Tensor,
                     freqs_cis: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    对 Q 和 K 应用 RoPE 旋转

    支持 GQA: Q 和 K 可以有不同数量的头。
    例如 Q=(B, 6, T, 64), K=(B, 2, T, 64).

    Args:
        xq:        查询张量 (B, n_head_q, T, head_dim) — 实数值
        xk:        键张量   (B, n_head_k, T, head_dim) — 实数值
        freqs_cis: 预计算的旋转频率 (T, head_dim//2) — 复数

    Returns:
        (xq_out, xk_out) — 旋转后的 Q/K，shape 不变
    """
    B_q, n_head_q, T_q, head_dim = xq.shape
    B_k, n_head_k, T_k, _ = xk.shape
    half_dim = head_dim // 2

    # ── Q: (B, n_head, T, head_dim) → (B, n_head, T, half_dim) complex ──
    xq_f32 = xq.float()
    xq_complex = torch.view_as_complex(
        xq_f32.reshape(B_q, n_head_q, T_q, half_dim, 2)
    )

    # ── K: (B, n_kv_heads, T, head_dim) → ... complex ──
    xk_f32 = xk.float()
    xk_complex = torch.view_as_complex(
        xk_f32.reshape(B_k, n_head_k, T_k, half_dim, 2)
    )

    # ── 广播旋转频率 ──
    # Q 使用 freqs[:T_q], K 使用 freqs[:T_k]
    freqs_q = freqs_cis[:T_q].unsqueeze(0).unsqueeze(0).to(xq_complex.device)
    freqs_k = freqs_cis[:T_k].unsqueeze(0).unsqueeze(0).to(xk_complex.device)

    # ── 复数乘法 = 旋转 ──
    xq_rotated = xq_complex * freqs_q
    xk_rotated = xk_complex * freqs_k

    # ── 还原为实数 ──
    xq_out = torch.view_as_real(xq_rotated).reshape(B_q, n_head_q, T_q, head_dim)
    xk_out = torch.view_as_real(xk_rotated).reshape(B_k, n_head_k, T_k, head_dim)

    return xq_out.type_as(xq), xk_out.type_as(xk)


# ═════════════════════════════════════════════════════════════
# 快速测试
# ═════════════════════════════════════════════════════════════

if __name__ == "__main__":
    B, n_head, T, head_dim = 2, 6, 16, 64

    # 预计算频率
    freqs_cis = precompute_freqs_cis(head_dim, T)
    print(f"freqs_cis shape: {freqs_cis.shape}  (T={T}, head_dim//2={head_dim//2})")

    # 模拟 Q/K
    q = torch.randn(B, n_head, T, head_dim)
    k = torch.randn(B, n_head, T, head_dim)

    q_out, k_out = apply_rotary_emb(q, k, freqs_cis)

    print(f"Q  in: {q.shape}  →  out: {q_out.shape}")
    print(f"K  in: {k.shape}  →  out: {k_out.shape}")

    # 验证: RoPE 只改变方向，不改变范数
    q_norm_before = q.norm(dim=-1).mean()
    q_norm_after  = q_out.norm(dim=-1).mean()
    print(f"Q norm (before): {q_norm_before:.4f}")
    print(f"Q norm (after):  {q_norm_after:.4f}")
    print(f"Norm preserved: {torch.allclose(q_norm_before, q_norm_after, atol=1e-4)}")

    # 验证: 不同位置的相同 Q 会得到不同的旋转结果 → 位置可区分
    q_same = torch.ones(1, 1, 4, head_dim)
    q_rot, _ = apply_rotary_emb(q_same, q_same, freqs_cis[:4])
    print(f"\nSame Q at different positions produces different rotations: "
          f"{not torch.allclose(q_rot[0, 0, 0], q_rot[0, 0, 1])}")

    print("[OK] RoPE test passed!")
