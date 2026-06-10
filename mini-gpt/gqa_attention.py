"""
gqa_attention.py
━━━━━━━━━━━━━━━━━━━━━━━━
GQA (Grouped-Query Attention) — 减少 KV 头数来降低推理内存

原理:
  MHA:  Q 有 n_head 个头, K/V 也各有 n_head 个头
  GQA:  Q 有 n_head 个头, K/V 只有 n_kv_heads 个头 (n_kv_heads < n_head)

  K/V 通过 repeat_interleave 扩展到与 Q 相同的头数。
  例如 n_head=6, n_kv_heads=2 → 每 3 个 Q 头共享 1 组 K/V。

优势:
  - KV Cache 内存减少 (n_head / n_kv_heads) 倍
  - 推理速度更快（更少的 KV 数据读取）
  - 质量几乎无损（LLaMA 2 70B 用了 n_kv_heads=8 vs n_head=64）

用法:
  from gqa_attention import GQACausalSelfAttention
  config = GPTConfig(n_head=6, n_kv_heads=2, ...)
  attn = GQACausalSelfAttention(config)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import GPTConfig
from rope import precompute_freqs_cis, apply_rotary_emb


class GQACausalSelfAttention(nn.Module):
    """
    Grouped-Query Causal Self-Attention

    与 CausalSelfAttention 的区别:
      - Q 投影: n_embd → n_embd (n_head × head_dim)
      - K/V 投影: n_embd → n_kv_heads × head_dim (更小!)
      - 注意力计算前将 K/V repeat 到 n_head 个头

    Args:
        config: GPTConfig (n_kv_heads > 0 时才使用此模块)
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_kv_heads > 0, "GQA requires n_kv_heads > 0"
        assert config.n_head % config.n_kv_heads == 0, \
            f"n_head({config.n_head}) must be divisible by n_kv_heads({config.n_kv_heads})"

        self.n_head = config.n_head
        self.n_kv_heads = config.n_kv_heads
        self.n_head_groups = config.n_head // config.n_kv_heads  # 每组多少 Q 头共享 KV
        self.n_embd = config.n_embd
        self.head_dim = config.n_embd // config.n_head
        self.dropout = config.dropout
        self.block_size = config.block_size

        # ── 投影层 ──
        # Q: 仍然使用全头数
        self.q_proj = nn.Linear(config.n_embd, config.n_head * self.head_dim, bias=config.bias)
        # K, V: 使用缩减的头数
        self.k_proj = nn.Linear(config.n_embd, config.n_kv_heads * self.head_dim, bias=config.bias)
        self.v_proj = nn.Linear(config.n_embd, config.n_kv_heads * self.head_dim, bias=config.bias)
        # 输出投影不变
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

        # ── 因果掩码 ──
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(config.block_size, config.block_size))
                 .view(1, 1, config.block_size, config.block_size)
        )

        # ── RoPE ──
        self.use_rope = config.use_rope
        if config.use_rope:
            freqs_cis = precompute_freqs_cis(
                self.head_dim, config.block_size, config.rope_theta
            )
            self.register_buffer("freqs_cis", freqs_cis, persistent=False)

        # ── KV Cache ──
        self.use_kv_cache = config.use_kv_cache
        self.kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None

    def _repeat_kv(self, kv: torch.Tensor) -> torch.Tensor:
        """
        将 K/V 从 (B, n_kv_heads, T, head_dim) 扩展到 (B, n_head, T, head_dim)

        每个 KV 头在 group 内重复 n_head_groups 次。
        """
        B, n_kv, T, d = kv.shape
        if self.n_head_groups == 1:
            return kv
        # (B, n_kv, T, d) → (B, n_kv, 1, T, d) → (B, n_kv, n_head_groups, T, d)
        kv = kv.unsqueeze(2).expand(B, n_kv, self.n_head_groups, T, d)
        # → (B, n_head, T, d)
        kv = kv.reshape(B, self.n_head, T, d)
        return kv

    def forward(self, x: torch.Tensor, use_cache: bool = False,
                start_pos: int = 0) -> torch.Tensor:
        """
        Args:
            x:          (B, T, n_embd)
            use_cache:  是否使用 KV Cache
            start_pos:  KV Cache 下的起始位置
        Returns:
            (B, T, n_embd)
        """
        B, T, C = x.shape

        # ── 1) Q/K/V 投影 ──────────────────────────────
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        # (B, n_head, T, head_dim)

        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        # (B, n_kv_heads, T, head_dim)

        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        # (B, n_kv_heads, T, head_dim)

        # ── 2) RoPE ────────────────────────────────────
        if self.use_rope:
            freqs = self.freqs_cis[start_pos:start_pos + T]
            q, k = apply_rotary_emb(q, k, freqs)

        # ── 3) KV Cache ────────────────────────────────
        if use_cache and self.kv_cache is not None:
            k = torch.cat([self.kv_cache[0], k], dim=2)
            v = torch.cat([self.kv_cache[1], v], dim=2)

        if use_cache:
            self.kv_cache = (k, v)

        # ── 4) 扩展 K/V 到所有 Q 头 ────────────────────
        k_expanded = self._repeat_kv(k)  # (B, n_head, T_kv, head_dim)
        v_expanded = self._repeat_kv(v)

        # ── 5) Scaled Dot-Product Attention ─────────────
        attn = (q @ k_expanded.transpose(-2, -1)) / math.sqrt(self.head_dim)

        kv_len = k.size(2)

        if not (use_cache and self.kv_cache is not None and T == 1 and kv_len > 1):
            mask = torch.ones(T, kv_len, device=x.device, dtype=torch.bool)
            mask = torch.triu(mask, diagonal=kv_len - T + 1)
            attn = attn.masked_fill(mask.unsqueeze(0).unsqueeze(0), float('-inf'))

        # ── 6) Softmax + Dropout ───────────────────────
        attn = F.softmax(attn, dim=-1)
        attn = F.dropout(attn, p=self.dropout, training=self.training)

        # ── 7) 加权聚合 ──────────────────────────────────
        y = attn @ v_expanded  # (B, n_head, T, head_dim)
        y = y.transpose(1, 2).contiguous().view(B, T, C)

        return F.dropout(self.c_proj(y), p=self.dropout, training=self.training)

    def clear_kv_cache(self):
        self.kv_cache = None

    def reset_kv_cache(self):
        self.clear_kv_cache()


# ═════════════════════════════════════════════════════════════
# 快速测试
# ═════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("  GQA Attention Test")
    print("=" * 60)

    # GQA: 6 Q heads, 2 KV heads
    config = GPTConfig(n_head=6, n_kv_heads=2,
                       use_rope=True, use_kv_cache=True,
                       n_embd=384, block_size=256)
    attn = GQACausalSelfAttention(config)

    n_params = sum(p.numel() for p in attn.parameters())
    print(f"  Config: n_head={config.n_head}, n_kv_heads={config.n_kv_heads}")
    print(f"  Params: {n_params:,}")

    # 对比标准 MHA 的参数
    from attention import CausalSelfAttention
    config_mha = GPTConfig(n_head=6, n_embd=384, block_size=256)
    attn_mha = CausalSelfAttention(config_mha)
    mha_params = sum(p.numel() for p in attn_mha.parameters())
    print(f"  vs MHA:  {n_params:,} / {mha_params:,} = {n_params/mha_params:.1%}")
    print(f"  KV 缓存节省: {(1 - config.n_kv_heads/config.n_head):.0%}")

    # Forward test
    x = torch.randn(2, 64, 384)
    y = attn(x)
    print(f"\n  Forward: {x.shape} → {y.shape}")
    assert y.shape == x.shape, "Shape mismatch!"

    # KV Cache test
    print(f"\n  KV Cache test:")
    attn.clear_kv_cache()
    prompt = torch.randn(1, 10, 384)
    out = attn(prompt, use_cache=True, start_pos=0)
    print(f"    Prefill: {prompt.shape} → {out.shape}")

    for step in range(3):
        tok = torch.randn(1, 1, 384)
        out = attn(tok, use_cache=True, start_pos=10 + step)
        print(f"    Decode {step}: KV len={attn.kv_cache[0].size(2)}")

    attn.clear_kv_cache()
    print(f"    After clear: {attn.kv_cache}")

    print(f"\n[OK] GQA tests passed!")
