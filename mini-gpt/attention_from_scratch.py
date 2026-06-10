"""
attention_from_scratch.py
━━━━━━━━━━━━━━━━━━━━━━━━
纯 NumPy 手写 Self-Attention / Multi-Head Attention / Causal Mask

目的：看清 Q/K/V 的形状流动、softmax 的维度选择、mask 的作用、
      multi-head 的 split/merge。后续 PyTorch 版就是同一逻辑的工程化封装。

运行:  python attention_from_scratch.py
"""

import numpy as np


def softmax(x, axis=-1):
    """数值稳定的 softmax"""
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / np.sum(e, axis=axis, keepdims=True)


def print_matrix(name, mat):
    """格式化打印矩阵"""
    print(f"\n{'='*50}")
    print(f"  {name}  shape={mat.shape}")
    print(f"{'='*50}")
    np.set_printoptions(precision=3, suppress=True, linewidth=120)
    print(mat)


# ═══════════════════════════════════════════════════════════
# Step 1: 构造模拟输入
# ═══════════════════════════════════════════════════════════

seq_len, d_model = 4, 8      # 4 个 token，每个 8 维向量
n_heads, d_k = 2, 4           # 2 个头，每个头的维度 = d_model // n_heads = 4

np.random.seed(42)
X = np.random.randn(seq_len, d_model)        # 模拟 Embedding 输出
print_matrix("输入 X (4 tokens × 8 dims)", X)


# ═══════════════════════════════════════════════════════════
# Step 2: 单头 Self-Attention（核心）
# ═══════════════════════════════════════════════════════════

# 2.1 随机初始化投影矩阵（训练中这些会被学习）
W_q = np.random.randn(d_model, d_model) * 0.02
W_k = np.random.randn(d_model, d_model) * 0.02
W_v = np.random.randn(d_model, d_model) * 0.02

# 2.2 Q, K, V 投影
Q = X @ W_q    # (4, 8) @ (8, 8) = (4, 8)
K = X @ W_k    # (4, 8)
V = X @ W_v    # (4, 8)

print_matrix("Q = X @ W_q", Q)
print_matrix("K = X @ W_k", K)
print_matrix("V = X @ W_v", V)

# 2.3 计算注意力分数: scores = Q @ K^T / sqrt(d_k)
scores = Q @ K.T / np.sqrt(d_model)   # (4, 4) 矩阵
print_matrix("scores = Q @ K^T / sqrt(d_model)", scores)

# 2.4 因果掩码（Causal Mask）— 下三角为 0，上三角为 -inf
causal_mask = np.tril(np.ones((seq_len, seq_len)))   # 下三角 = 1
causal_mask = np.where(causal_mask == 0, -np.inf, 0) # 上三角 → -inf
print_matrix("Causal Mask (下三角=0, 上三角=-inf)", causal_mask)

scores_masked = scores + causal_mask
print_matrix("scores + causal_mask", scores_masked)

# 2.5 Softmax → Attention Weights
attn_weights = softmax(scores_masked, axis=-1)
print_matrix("Attention Weights (每行之和=1)", attn_weights)

# 2.6 加权聚合: output = attn_weights @ V
attn_output = attn_weights @ V     # (4, 4) @ (4, 8) = (4, 8)
print_matrix("attn_output = weights @ V", attn_output)

print("\n>>> 单头 Self-Attention 完成！每个位置只能看到自己及之前的位置。\n")


# ═══════════════════════════════════════════════════════════
# Step 3: 多头注意力（Multi-Head Attention）
# ═══════════════════════════════════════════════════════════

# 3.1 将 Q/K/V 拆分为 n_heads 份
#     (4, 8) → (4, 2, 4) → (2, 4, 4)
Q_heads = Q.reshape(seq_len, n_heads, d_k).transpose(1, 0, 2)
K_heads = K.reshape(seq_len, n_heads, d_k).transpose(1, 0, 2)
V_heads = V.reshape(seq_len, n_heads, d_k).transpose(1, 0, 2)

print(f"拆分后: Q_heads={Q_heads.shape}, K_heads={K_heads.shape}, V_heads={V_heads.shape}")
print(f"  含义: {n_heads} 个头, 每头 {seq_len} 个 token, {d_k} 维")

# 3.2 每个头独立执行 Attention（可并行，这里 for 循环演示）
all_head_outputs = []
for h in range(n_heads):
    scores = Q_heads[h] @ K_heads[h].T / np.sqrt(d_k)
    scores = scores + causal_mask
    weights = softmax(scores, axis=-1)
    output = weights @ V_heads[h]
    all_head_outputs.append(output)
    print(f"\n  Head {h}: attention_weights 行之和 = {weights.sum(axis=1)}")

# 3.3 拼接所有头
concat = np.concatenate(all_head_outputs, axis=-1)  # (4, 8) — 每个头 4 维，拼回 8 维
print_matrix("Multi-Head 拼接结果 (4 × 8)", concat)

# 3.4 输出投影
W_o = np.random.randn(d_model, d_model) * 0.02
mha_output = concat @ W_o
print_matrix("Multi-Head Attention 最终输出", mha_output)

print("\n>>> 多头注意力完成！每个头关注不同位置/模式。\n")
print("总结对比:")
print("  单头: scores/weights 只有 1 组，关注维度单一")
print("  多头: 拆分 → 各头独立计算 → 拼接 → 输出投影，不同头学不同模式")
print("  Causal Mask: 确保 token_i 只能看到 token_0..token_i，实现自回归")
