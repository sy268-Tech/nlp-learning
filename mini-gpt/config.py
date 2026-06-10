"""
config.py
━━━━━━━━━━━━━━━━━━━━━━━━
MiniGPT 配置管理 — GPTConfig + 预设配置

支持特性开关：
  - use_rms_norm    → RMSNorm 替代 LayerNorm
  - use_swiglu      → SwiGLU 替代 GELU FFN
  - use_rope        → RoPE 替代 Learned Position Embedding
  - use_kv_cache    → KV Cache 增量推理
  - n_kv_heads      → GQA (Grouped-Query Attention), 0=禁用
  - n_experts       → MoE (Mixture of Experts), 0=禁用
  - lora_r          → LoRA 低秩适配, 0=禁用

预设配置：
  - GPTConfig.baseline()   → 原始 GPT-2 风格
  - GPTConfig.modern()     → 全现代化架构
  - GPTConfig.chatbot()    → 聊天机器人预设
"""

from dataclasses import dataclass, field


@dataclass
class GPTConfig:
    """GPT 模型超参

    特性默认关闭，通过 flag 按需开启。
    """

    # ── 基础参数 ──────────────────────────────────────────
    vocab_size: int = 65          # 词表大小（字符级 65，BPE 通常 4096）
    block_size: int = 256         # 最大上下文长度
    n_layer: int = 6              # Transformer 层数
    n_head: int = 6               # 注意力头数
    n_embd: int = 384             # 嵌入维度（必须被 n_head 整除）
    dropout: float = 0.1          # Dropout 比例
    bias: bool = True             # 是否在 Linear 层中使用 bias

    # ── 架构特性开关 ─────────────────────────────────────
    use_rms_norm: bool = False    # LLaMA 风格 RMSNorm
    use_swiglu: bool = False      # SwiGLU 激活函数
    use_rope: bool = False        # Rotary Position Embedding
    use_kv_cache: bool = False    # KV Cache 增量推理

    # ── RoPE 超参 ────────────────────────────────────────
    rope_theta: float = 10000.0   # RoPE 基频（LLaMA 用 10000）

    # ── GQA (Grouped-Query Attention) ─────────────────────
    # n_kv_heads=0 → 标准 MHA; >0 → GQA (Q有n_head个头, K/V有n_kv_heads个)
    # 典型值: n_kv_heads=2 (6→2, 3x 压缩)
    n_kv_heads: int = 0

    # ── MoE (Mixture of Experts) ─────────────────────────
    # n_experts=0 → 标准 FFN/SwiGLU; >0 → MoE
    # 每个 expert 是一个独立的 SwiGLU/FFN 块
    n_experts: int = 0            # Expert 数量
    n_activated_experts: int = 2  # top-k 激活的 expert 数
    moe_aux_loss_coef: float = 0.01  # 负载均衡 loss 权重

    # ── LoRA (Low-Rank Adaptation) ───────────────────────
    # lora_r=0 → 标准全参数; >0 → 注入 LoRA 适配器
    lora_r: int = 0               # LoRA 秩 (典型值: 4, 8, 16)
    lora_alpha: int = 16          # LoRA 缩放因子
    lora_dropout: float = 0.0     # LoRA dropout
    lora_target_modules: tuple[str, ...] = field(default_factory=lambda: (
        "c_attn", "c_proj", "c_fc", "gate", "up", "down"
    ))  # 目标模块名 (匹配 named_modules 中的 key)

    def __post_init__(self):
        # 向后兼容：旧 checkpoint 可能缺少新字段
        if not hasattr(self, 'n_kv_heads'):
            object.__setattr__(self, 'n_kv_heads', 0)
        if not hasattr(self, 'n_experts'):
            object.__setattr__(self, 'n_experts', 0)
        if not hasattr(self, 'n_activated_experts'):
            object.__setattr__(self, 'n_activated_experts', 2)
        if not hasattr(self, 'moe_aux_loss_coef'):
            object.__setattr__(self, 'moe_aux_loss_coef', 0.01)
        if not hasattr(self, 'lora_r'):
            object.__setattr__(self, 'lora_r', 0)
        if not hasattr(self, 'lora_alpha'):
            object.__setattr__(self, 'lora_alpha', 16)
        if not hasattr(self, 'lora_dropout'):
            object.__setattr__(self, 'lora_dropout', 0.0)
        if not hasattr(self, 'lora_target_modules'):
            object.__setattr__(self, 'lora_target_modules', (
                "c_attn", "c_proj", "c_fc", "gate", "up", "down"
            ))

        assert self.n_embd % self.n_head == 0, \
            f"n_embd({self.n_embd}) must be divisible by n_head({self.n_head})"

        # GQA: Q 头数必须是 K/V 头数的倍数
        if self.n_kv_heads > 0:
            assert self.n_head % self.n_kv_heads == 0, \
                f"n_head({self.n_head}) must be divisible by n_kv_heads({self.n_kv_heads})"

        # MoE: expert 数必须 ≥ top-k
        if self.n_experts > 0:
            assert self.n_experts >= self.n_activated_experts, \
                f"n_experts({self.n_experts}) < n_activated_experts({self.n_activated_experts})"

    @property
    def head_dim(self) -> int:
        """每个注意力头的维度 = d_k"""
        return self.n_embd // self.n_head

    @property
    def kv_head_dim(self) -> int:
        """K/V 头的维度 (GQA 下可能与 head_dim 不同)"""
        if self.n_kv_heads > 0:
            return self.n_embd // self.n_kv_heads
        return self.head_dim

    # ── 预设配置 ─────────────────────────────────────────

    @staticmethod
    def baseline() -> "GPTConfig":
        """原始 GPT-2 风格：LayerNorm + GELU + Learned PosEmb"""
        return GPTConfig()

    @staticmethod
    def modern() -> "GPTConfig":
        """全现代化：RMSNorm + SwiGLU + RoPE + KV Cache"""
        return GPTConfig(
            use_rms_norm=True,
            use_swiglu=True,
            use_rope=True,
            use_kv_cache=True,
        )

    @staticmethod
    def chatbot(vocab_size: int = 4096) -> "GPTConfig":
        """聊天机器人：modern + BPE tokenizer"""
        return GPTConfig(
            vocab_size=vocab_size,
            use_rms_norm=True,
            use_swiglu=True,
            use_rope=True,
            use_kv_cache=True,
        )

    @staticmethod
    def gqa_lite() -> "GPTConfig":
        """Modern + GQA (6 Q heads → 2 KV heads)"""
        return GPTConfig(
            use_rms_norm=True,
            use_swiglu=True,
            use_rope=True,
            use_kv_cache=True,
            n_kv_heads=2,
        )

    @staticmethod
    def moe_lite() -> "GPTConfig":
        """Modern + MoE (8 experts, top-2)"""
        return GPTConfig(
            use_rms_norm=True,
            use_swiglu=True,
            use_rope=True,
            use_kv_cache=True,
            n_experts=8,
            n_activated_experts=2,
        )


# ═════════════════════════════════════════════════════════════
# 快速测试
# ═════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("Baseline config:")
    print(f"  {GPTConfig.baseline()}")

    print("\nModern config:")
    print(f"  {GPTConfig.modern()}")

    print("\nChatbot config (vocab_size=4096):")
    print(f"  {GPTConfig.chatbot()}")

    print("\nGQA Lite config:")
    c = GPTConfig.gqa_lite()
    print(f"  n_head={c.n_head}, n_kv_heads={c.n_kv_heads}, head_dim={c.head_dim}, kv_head_dim={c.kv_head_dim}")

    print("\nMoE Lite config:")
    c = GPTConfig.moe_lite()
    print(f"  n_experts={c.n_experts}, n_activated={c.n_activated_experts}")

    print(f"\n[OK] head_dim = {GPTConfig().head_dim}")
    print(f"[OK] All config presets verified!")
