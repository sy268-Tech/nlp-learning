"""
attention.py
━━━━━━━━━━━━━━━━━━━━━━━━
CausalSelfAttention — 多头因果自注意力

支持特性（通过 config flag）:
  - RoPE (Rotary Position Embedding)     — use_rope=True
  - KV Cache (增量推理)                   — use_kv_cache=True

KV Cache 工作原理:
  训练时:  全序列一次前向，标准因果掩码
  推理时:
    1. Prefill:  输入完整 prompt，计算 K/V 并缓存
    2. Decode:   每次只输入 1 个新 token，Q 只算这 1 个，
                 K/V 拼接到缓存后，新 token 可以 attend 到所有历史

  速度提升: 原来每步重算全部历史 K/V (O(T²))，
           现在只算新 token (O(T))。
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import GPTConfig
from rope import precompute_freqs_cis, apply_rotary_emb


class CausalSelfAttention(nn.Module):
    """
    多头因果自注意力

    Args:
        config: GPTConfig 实例

    Forward:
        x:                (B, T, n_embd) — 输入
        use_cache: bool   — 是否使用 KV Cache
        start_pos: int    — 当前序列起始位置（KV Cache 模式下用于 RoPE）

    Returns:
        (B, T, n_embd) — 注意力输出
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0

        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.dropout = config.dropout
        self.block_size = config.block_size

        # Q/K/V 联合投影: (B, T, n_embd) → (B, T, 3*n_embd)
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # 输出投影
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

        # ── 因果掩码（不使用 RoPE 时用） ──
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(config.block_size, config.block_size))
                 .view(1, 1, config.block_size, config.block_size)
        )

        # ── RoPE 频率表 ──
        self.use_rope = config.use_rope
        if config.use_rope:
            freqs_cis = precompute_freqs_cis(
                self.head_dim, config.block_size, config.rope_theta
            )
            # persistent=False: 不保存到 state_dict (可重建)
            self.register_buffer("freqs_cis", freqs_cis, persistent=False)

        # ── KV Cache ──
        self.use_kv_cache = config.use_kv_cache
        self.kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None

    def forward(self, x: torch.Tensor, use_cache: bool = False,
                start_pos: int = 0) -> torch.Tensor:
        """
        Args:
            x:          (B, T, n_embd)
            use_cache:  是否使用 KV Cache（推理加速）
            start_pos:  KV Cache 模式下的起始位置偏移
        Returns:
            (B, T, n_embd) — 注意力输出
        """
        B, T, C = x.shape

        # ── 1) Q/K/V 投影 ──────────────────────────────
        qkv = self.c_attn(x)                       # (B, T, 3*C)
        q, k, v = qkv.split(self.n_embd, dim=2)    # 各 (B, T, C)

        # ── 2) 拆成多头: (B, T, C) → (B, n_head, T, head_dim) ──
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # ── 3) RoPE ────────────────────────────────────
        if self.use_rope:
            freqs = self.freqs_cis[start_pos:start_pos + T]
            q, k = apply_rotary_emb(q, k, freqs)

        # ── 4) KV Cache: 拼接历史 K/V ──────────────────
        if use_cache and self.kv_cache is not None:
            # 将新 K/V 拼接到缓存的 K/V 后面 (dim=2 是 seq 维度)
            k = torch.cat([self.kv_cache[0], k], dim=2)
            v = torch.cat([self.kv_cache[1], v], dim=2)

        # 更新缓存
        if use_cache:
            self.kv_cache = (k, v)

        # ── 5) Scaled Dot-Product Attention ─────────────
        # scores = Q @ K^T / sqrt(d_k)
        attn = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # (B, n_head, T_q, T_kv)

        # ── 6) Mask ─────────────────────────────────────
        kv_len = k.size(2)  # K 的序列长度（可能 > T_q，因为有缓存）

        if use_cache and self.kv_cache is not None and T == 1 and kv_len > 1:
            # Decode 阶段: 1 个新 token attend 到所有缓存 token，无需 mask
            pass
        else:
            # 训练 / Prefill 阶段: 标准因果掩码
            # 创建当前序列长度的因果掩码
            mask = torch.ones(T, kv_len, device=x.device, dtype=torch.bool)
            mask = torch.triu(mask, diagonal=kv_len - T + 1)
            attn = attn.masked_fill(mask.unsqueeze(0).unsqueeze(0), float('-inf'))

        # ── 7) Softmax + Dropout ───────────────────────
        attn = F.softmax(attn, dim=-1)
        attn = F.dropout(attn, p=self.dropout, training=self.training)

        # ── 8) 加权聚合 + 拼回头 ────────────────────────
        y = attn @ v                                     # (B, n_head, T_q, head_dim)
        y = y.transpose(1, 2).contiguous().view(B, T, C) # (B, T, C)

        # ── 9) 输出投影 ────────────────────────────────
        return F.dropout(self.c_proj(y), p=self.dropout, training=self.training)

    def clear_kv_cache(self):
        """清空 KV Cache（新一轮对话/生成前调用）"""
        self.kv_cache = None

    def reset_kv_cache(self):
        """同上，语义更清晰的别名"""
        self.clear_kv_cache()


# ═════════════════════════════════════════════════════════════
# 快速测试
# ═════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)

    # ── 测试 1: 标准 Attention (无 RoPE, 无 KV Cache) ──
    print("[Test 1] Standard CausalSelfAttention (GPT-2 style)")
    config = GPTConfig(use_rope=False, use_kv_cache=False)
    attn = CausalSelfAttention(config)
    x = torch.randn(2, 64, 384)
    y = attn(x)
    print(f"  Input:  {x.shape}  →  Output: {y.shape}")
    assert y.shape == x.shape

    # ── 测试 2: Attention + RoPE ──
    print("\n[Test 2] CausalSelfAttention + RoPE")
    config_rope = GPTConfig(use_rope=True, use_kv_cache=False)
    attn_rope = CausalSelfAttention(config_rope)
    y_rope = attn_rope(x)
    print(f"  Input:  {x.shape}  →  Output: {y_rope.shape}")
    assert y_rope.shape == x.shape

    # ── 测试 3: Attention + KV Cache (模拟生成) ──
    print("\n[Test 3] KV Cache Incremental Generation")
    config_cache = GPTConfig(use_rope=True, use_kv_cache=True)
    attn_cache = CausalSelfAttention(config_cache)

    # Prefill: 输入 10 个 token 的 prompt
    prompt = torch.randn(1, 10, 384)
    out_prefill = attn_cache(prompt, use_cache=True, start_pos=0)
    print(f"  Prefill:  {prompt.shape}  →  {out_prefill.shape}")
    print(f"  KV Cache shape: K={attn_cache.kv_cache[0].shape}, V={attn_cache.kv_cache[1].shape}")

    # Decode: 逐个生成 5 个 token
    for step in range(5):
        new_token = torch.randn(1, 1, 384)
        out = attn_cache(new_token, use_cache=True, start_pos=10 + step)
        print(f"  Step {step}: input={new_token.shape} → output={out.shape}, "
              f"KV len={attn_cache.kv_cache[0].size(2)}")

    attn_cache.clear_kv_cache()
    print(f"  After clear: kv_cache={attn_cache.kv_cache}")

    print("\n[OK] All attention tests passed!")
