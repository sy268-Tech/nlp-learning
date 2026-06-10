"""
model.py
━━━━━━━━━━━━━━━━━━━━━━━━
Mini-GPT: Decoder-Only Transformer (PyTorch)

架构: GPT-2 / LLaMA hybrid
  Embedding (+ optional Positional Embedding)
  → TransformerBlock × n_layers
     (Pre-LN or Pre-RMSNorm, MHA or GQA, FFN or SwiGLU or MoE)
  → LayerNorm or RMSNorm → LM Head

特性开关 (通过 GPTConfig):
  - use_rms_norm    → RMSNorm 替代 LayerNorm
  - use_swiglu      → SwiGLU 替代 GELU FFN
  - use_rope        → RoPE 替代 Learned Position Embedding
  - use_kv_cache    → KV Cache 增量推理
  - n_kv_heads      → GQA (0=禁用)
  - n_experts       → MoE (0=禁用)
  - lora_r          → LoRA 低秩适配 (0=禁用)

子模块:
  - config.py          GPTConfig
  - norm.py            RMSNorm
  - rope.py            RoPE (precompute + apply)
  - attention.py       CausalSelfAttention (MHA + KV Cache)
  - gqa_attention.py   GQACausalSelfAttention (Grouped-Query)
  - feedforward.py     FeedForward / SwiGLU
  - moe.py             MoELayer (Mixture of Experts)
  - lora.py            LoRALinear + apply/merge utilities

用法:
  from model import MiniGPT
  from config import GPTConfig

  config = GPTConfig.modern()
  model = MiniGPT(config)
  logits, loss = model(x, targets=y)      # 训练
  logits = model.generate(idx, max_new_tokens=100)  # 生成
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from config import GPTConfig
from attention import CausalSelfAttention
from gqa_attention import GQACausalSelfAttention
from feedforward import FeedForward, SwiGLU
from moe import MoELayer
from norm import RMSNorm


# ═════════════════════════════════════════════════════════════
# Transformer Block
# ═════════════════════════════════════════════════════════════

class TransformerBlock(nn.Module):
    """
    Pre-LN / Pre-RMSNorm Transformer Block:

      x = x + Attention(Norm(x))
      x = x + FFN(Norm(x))

    根据 config flag 自动选择:
      - RMSNorm 或 LayerNorm
      - CausalSelfAttention (MHA) 或 GQACausalSelfAttention (GQA)
      - FeedForward / SwiGLU / MoELayer
    """

    def __init__(self, config: GPTConfig):
        super().__init__()

        # ── 归一化层 ──
        if config.use_rms_norm:
            self.ln_1 = RMSNorm(config.n_embd)
            self.ln_2 = RMSNorm(config.n_embd)
        else:
            self.ln_1 = nn.LayerNorm(config.n_embd)
            self.ln_2 = nn.LayerNorm(config.n_embd)

        # ── 注意力层: MHA 或 GQA ──
        if config.n_kv_heads > 0:
            self.attn = GQACausalSelfAttention(config)
        else:
            self.attn = CausalSelfAttention(config)

        # ── FFN 层: 标准 / SwiGLU / MoE ──
        if config.n_experts > 0:
            self.mlp = MoELayer(config)
            self._is_moe = True
        elif config.use_swiglu:
            self.mlp = SwiGLU(config)
            self._is_moe = False
        else:
            self.mlp = FeedForward(config)
            self._is_moe = False

    def forward(self, x: torch.Tensor, use_cache: bool = False,
                start_pos: int = 0) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Returns:
            x: output tensor
            aux_loss: load_balance_loss (MoE only, else None)
        """
        aux_loss = None

        # Attention + Residual
        x = x + self.attn(self.ln_1(x), use_cache=use_cache, start_pos=start_pos)

        # FFN + Residual
        mlp_out = self.mlp(self.ln_2(x))
        if self._is_moe:
            # MoELayer 返回的是 (output) 但 load_balance_loss 存在属性中
            aux_loss = self.mlp.load_balance_loss
        x = x + mlp_out

        return x, aux_loss


# ═════════════════════════════════════════════════════════════
# MiniGPT 主模型
# ═════════════════════════════════════════════════════════════

class MiniGPT(nn.Module):
    """
    Decoder-Only Transformer

    架构:
      Token Embedding (+ Pos Embedding if not RoPE)
      → TransformerBlock × n_layers
      → Final Norm → LM Head

    参数量:
      - baseline:  ~10.7M  (vocab=65, n_embd=384, n_layer=6)
      - BPE 4096:  ~12.5M  (vocab=4096, n_embd=384, n_layer=6)
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        # ── Embedding ──
        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(config.vocab_size, config.n_embd),     # token embedding
        ))

        # 位置嵌入: 仅在不使用 RoPE 时创建
        if not config.use_rope:
            self.transformer.update(dict(
                wpe = nn.Embedding(config.block_size, config.n_embd), # position embedding
            ))

        self.transformer.update(dict(
            drop = nn.Dropout(config.dropout),
            h    = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)]),
        ))

        # 最终归一化
        if config.use_rms_norm:
            self.transformer.update(dict(ln_f = RMSNorm(config.n_embd)))
        else:
            self.transformer.update(dict(ln_f = nn.LayerNorm(config.n_embd)))

        # ── LM Head ──
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # 权重绑定: wte 和 lm_head 共享权重
        self.transformer.wte.weight = self.lm_head.weight

        # ── 参数初始化 ──
        self.apply(self._init_weights)
        # 特殊处理: residual 路径上的投影用更小的 std（GPT-2 做法）
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / (2 * config.n_layer) ** 0.5)

        # ── LoRA 注入 ──
        if config.lora_r > 0:
            from lora import apply_lora
            apply_lora(self, r=config.lora_r, alpha=config.lora_alpha,
                       dropout=config.lora_dropout,
                       target_modules=list(config.lora_target_modules))

        # ── 统计 ──
        n_params = sum(p.numel() for p in self.parameters())
        features = _build_feature_list(config)

        print(f"[OK] MiniGPT: {n_params/1e6:.1f}M params | "
              f"vocab={config.vocab_size} block={config.block_size} "
              f"layer={config.n_layer} head={config.n_head} embd={config.n_embd}")
        print(f"     Features: {' + '.join(features)}")

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def freeze_base_weights(self):
        """Freeze 基础权重，只训练 LoRA 参数"""
        from lora import freeze_base_weights
        freeze_base_weights(self)

    def merge_lora(self):
        """合并 LoRA 到基础权重（推理优化）"""
        from lora import merge_lora
        merge_lora(self)

    def unmerge_lora(self):
        """取消合并 LoRA"""
        from lora import unmerge_lora
        unmerge_lora(self)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None,
                use_cache: bool = False, start_pos: int = 0):
        """
        Args:
            idx:        (B, T) token 序列
            targets:    (B, T) 可选，用于计算 loss
            use_cache:  是否使用 KV Cache（推理加速）
            start_pos:  KV Cache 模式下的起始位置（RoPE 用）

        Returns:
            logits: (B, T, vocab_size)
            loss:   scalar or None (仅 targets 非 None 时返回)
            aux_loss: scalar or None (MoE load balancing loss)
        """
        B, T = idx.shape
        if T > self.config.block_size:
            idx = idx[:, -self.config.block_size:]
            if targets is not None:
                targets = targets[:, -self.config.block_size:]
            B, T = idx.shape

        # ── Token Embedding ──
        tok_emb = self.transformer.wte(idx)      # (B, T, n_embd)

        # ── Position Embedding (仅非 RoPE 模式) ──
        if not self.config.use_rope:
            pos = torch.arange(start_pos, start_pos + T, dtype=torch.long,
                              device=idx.device)
            pos_emb = self.transformer.wpe(pos)   # (T, n_embd)
            x = self.transformer.drop(tok_emb + pos_emb)
        else:
            x = self.transformer.drop(tok_emb)

        # ── Transformer Blocks ──
        total_aux_loss = torch.tensor(0.0, device=idx.device)
        for block in self.transformer.h:
            x, aux = block(x, use_cache=use_cache, start_pos=start_pos)
            if aux is not None:
                total_aux_loss = total_aux_loss + aux

        # ── Final Norm ──
        x = self.transformer.ln_f(x)

        # ── 输出 logits ──
        logits = self.lm_head(x)   # (B, T, vocab_size)

        # ── Loss ──
        loss = None
        if targets is not None:
            ce_loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1
            )
            # 总 loss = CE loss + MoE load balancing loss
            loss = ce_loss + total_aux_loss

        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int,
                 temperature: float = 0.8, top_k: int = 40,
                 use_cache: bool | None = None,
                 banned_tokens: torch.Tensor | None = None,
                 rep_penalty: float = 1.0) -> torch.Tensor:
        """
        自回归生成

        Args:
            banned_tokens: (vocab_size,) boolean tensor, True = 禁止生成该 token。
                           用于屏蔽 ByteLevel BPE 中的垃圾 token（单独解码为 U+FFFD 的项）。
            rep_penalty: 重复惩罚系数 (>1 惩罚重复, 1=不惩罚, 推荐 1.1~1.2)
        """
        use_cache = use_cache if use_cache is not None else self.config.use_kv_cache
        self.eval()

        if use_cache:
            return self._generate_with_cache(idx, max_new_tokens, temperature, top_k, banned_tokens, rep_penalty)
        else:
            return self._generate_naive(idx, max_new_tokens, temperature, top_k, banned_tokens, rep_penalty)

    def _apply_token_ban(self, logits: torch.Tensor, banned_tokens: torch.Tensor | None):
        """将 banned_tokens 对应的 logits 设为 -inf"""
        if banned_tokens is not None:
            logits[:, banned_tokens] = float('-inf')

    def _generate_naive(self, idx: torch.Tensor, max_new_tokens: int,
                        temperature: float, top_k: int,
                        banned_tokens: torch.Tensor | None = None,
                        rep_penalty: float = 1.0) -> torch.Tensor:
        generated_ids = []
        repeat_window = 30
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= self.config.block_size \
                           else idx[:, -self.config.block_size:]

            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature

            self._apply_token_ban(logits, banned_tokens)

            # 重复惩罚
            if rep_penalty > 1.0 and len(generated_ids) >= 2:
                window = generated_ids[-repeat_window:]
                for tid in set(window):
                    count = window.count(tid)
                    if count >= 2:
                        logits[0, tid] /= rep_penalty * count

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')

            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
            generated_ids.append(idx_next.item())

        return idx

    def _generate_with_cache(self, idx: torch.Tensor, max_new_tokens: int,
                             temperature: float, top_k: int,
                             banned_tokens: torch.Tensor | None = None,
                             rep_penalty: float = 1.0) -> torch.Tensor:
        self.clear_kv_cache()

        prompt = idx[:, -self.config.block_size:] if idx.size(1) > self.config.block_size else idx
        start_pos = max(0, idx.size(1) - prompt.size(1))

        logits, _ = self(prompt, use_cache=True, start_pos=start_pos)
        logits = logits[:, -1, :] / temperature

        self._apply_token_ban(logits, banned_tokens)

        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float('-inf')

        probs = F.softmax(logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1)
        idx = torch.cat((idx, idx_next), dim=1)
        current_pos = prompt.size(1)
        generated_ids = [idx_next.item()]
        repeat_window = 30

        for _ in range(max_new_tokens - 1):
            logits, _ = self(idx_next, use_cache=True, start_pos=current_pos)
            logits = logits[:, -1, :] / temperature

            self._apply_token_ban(logits, banned_tokens)

            # 重复惩罚
            if rep_penalty > 1.0 and len(generated_ids) >= 2:
                window = generated_ids[-repeat_window:]
                for tid in set(window):
                    count = window.count(tid)
                    if count >= 2:
                        logits[0, tid] /= rep_penalty * count

            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')

            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
            current_pos += 1
            generated_ids.append(idx_next.item())

        self.clear_kv_cache()
        return idx

    def clear_kv_cache(self):
        for block in self.transformer.h:
            block.attn.clear_kv_cache()


def _build_feature_list(config: GPTConfig) -> list[str]:
    """构建特性列表（用于打印）"""
    features = []
    if config.use_rms_norm: features.append("RMSNorm")
    else: features.append("LayerNorm")
    if config.n_experts > 0:
        features.append(f"MoE({config.n_experts}e/{config.n_activated_experts}k)")
    elif config.use_swiglu: features.append("SwiGLU")
    else: features.append("GELU")
    if config.n_kv_heads > 0:
        features.append(f"GQA({config.n_head}q/{config.n_kv_heads}kv)")
    else:
        features.append(f"MHA({config.n_head}h)")
    if config.use_rope: features.append("RoPE")
    else: features.append("LearnedPosEmb")
    if config.use_kv_cache: features.append("KV-Cache")
    if config.lora_r > 0: features.append(f"LoRA(r={config.lora_r})")
    return features


# ═════════════════════════════════════════════════════════════
# 快速诊断
# ═════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("  MiniGPT Model Verification")
    print("=" * 60)

    # ── 1) Baseline ──
    print("\n[1/6] Baseline (GPT-2 style)")
    config_base = GPTConfig.baseline()
    model_base = MiniGPT(config_base)
    x = torch.randint(0, 65, (2, 64))
    logits, loss = model_base(x, targets=x)
    print(f"      Forward: {x.shape} → logits {logits.shape}, loss={loss.item():.4f}")

    # ── 2) Modern ──
    print("\n[2/6] Modern (RMSNorm + SwiGLU + RoPE)")
    config_mod = GPTConfig.modern()
    model_mod = MiniGPT(config_mod)
    logits, loss = model_mod(x, targets=x)
    print(f"      Forward: {x.shape} → logits {logits.shape}, loss={loss.item():.4f}")

    # ── 3) Modern + GQA ──
    print("\n[3/6] Modern + GQA")
    config_gqa = GPTConfig.gqa_lite()
    model_gqa = MiniGPT(config_gqa)
    logits, loss = model_gqa(x, targets=x)
    print(f"      Forward: {x.shape} → logits {logits.shape}, loss={loss.item():.4f}")

    # ── 4) Modern + MoE ──
    print("\n[4/6] Modern + MoE (8 experts, top-2)")
    config_moe = GPTConfig.moe_lite()
    model_moe = MiniGPT(config_moe)
    logits, loss = model_moe(x, targets=x)
    print(f"      Forward: {x.shape} → logits {logits.shape}, loss={loss.item():.4f}")

    # ── 5) Modern + LoRA ──
    print("\n[5/6] Modern + LoRA (r=8)")
    config_lora = GPTConfig.modern()
    config_lora.lora_r = 8
    config_lora.lora_alpha = 16
    model_lora = MiniGPT(config_lora)
    logits, loss = model_lora(x, targets=x)
    print(f"      Forward: {x.shape} → logits {logits.shape}, loss={loss.item():.4f}")

    # ── 6) Full combo: GQA + MoE + LoRA ──
    print("\n[6/6] Full combo (GQA + MoE + LoRA)")
    config_full = GPTConfig(
        vocab_size=65,
        use_rms_norm=True,
        use_swiglu=True,
        use_rope=True,
        use_kv_cache=True,
        n_kv_heads=2,
        n_experts=8,
        n_activated_experts=2,
        lora_r=4,
        lora_alpha=8,
    )
    model_full = MiniGPT(config_full)
    logits, loss = model_full(x, targets=x)
    print(f"      Forward: {x.shape} → logits {logits.shape}, loss={loss.item():.4f}")

    # 生成测试
    start = torch.randint(0, 65, (1, 1))
    out = model_full.generate(start, max_new_tokens=20, temperature=1.0, use_cache=True)
    print(f"      Generate: {out.shape}")

    print("\n" + "=" * 60)
    print("  [OK] All 6 configurations pass!")
    print("=" * 60)
