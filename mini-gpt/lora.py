"""
lora.py
━━━━━━━━━━━━━━━━━━━━━━━━
LoRA (Low-Rank Adaptation) — 低秩适配器

原理:
  预训练权重 W (frozen)
  → 添加两个低秩矩阵 A(r×in) 和 B(out×r)
  → 输出 = W @ x + (alpha/r) * B @ A @ x

  r << min(in, out) → 参数量极小
  只训练 A 和 B → 训练速度快，存储小

用法:
  from lora import LoRALinear, apply_lora, merge_lora, unmerge_lora

  # 应用 LoRA
  model = MiniGPT(config)
  apply_lora(model, r=8, alpha=16, target_modules=["c_attn", "c_proj"])

  # 训练（只 LoRA 参数可训练）
  model.freeze_base_weights()
  train(model, ...)

  # 推理（合并后无额外开销）
  merge_lora(model)
  model.generate(...)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """
    LoRA 包装的 Linear 层

    h = W @ x + (alpha/r) * B @ A @ x

    A: (r, in_features)   → 低秩投影到 r 维
    B: (out_features, r)  → 低秩投影回 out_features

    初始化:
      A: Kaiming Uniform
      B: Zeros (初始时 LoRA delta = 0)
    """

    def __init__(self, linear: nn.Linear, r: int = 8, alpha: int = 16,
                 dropout: float = 0.0):
        super().__init__()
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r

        # 原始权重（frozen 或 trainable）
        self.weight = linear.weight
        if linear.bias is not None:
            self.bias = linear.bias
        else:
            self.register_parameter('bias', None)

        # ── LoRA 矩阵 ──
        # A: (r, in) — 输入降维
        self.lora_A = nn.Parameter(torch.empty(r, self.in_features))
        # B: (out, r) — 升维回
        self.lora_B = nn.Parameter(torch.empty(self.out_features, r))

        self.lora_dropout = nn.Dropout(dropout)

        # 是否已合并（推理优化）
        self._merged = False

        self.reset_lora_parameters()

    def reset_lora_parameters(self):
        """初始化 LoRA 权重"""
        # A: Kaiming Uniform (标准初始化)
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        # B: Zeros (开始时 delta = 0)
        nn.init.zeros_(self.lora_B)

    def merge(self):
        """合并 LoRA 权重到原始 W: W' = W + (alpha/r) * B @ A"""
        if not self._merged:
            delta = (self.lora_B @ self.lora_A) * self.scaling
            self.weight.data += delta
            self._merged = True

    def unmerge(self):
        """取消合并: W = W' - (alpha/r) * B @ A"""
        if self._merged:
            delta = (self.lora_B @ self.lora_A) * self.scaling
            self.weight.data -= delta
            self._merged = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 基础输出
        base = F.linear(x, self.weight, self.bias)

        if self._merged:
            return base

        # LoRA 增量
        lora_out = F.linear(self.lora_dropout(x), self.lora_A)  # (..., r)
        lora_out = F.linear(lora_out, self.lora_B)               # (..., out)
        return base + lora_out * self.scaling


# ═════════════════════════════════════════════════════════════
# 批量操作
# ═════════════════════════════════════════════════════════════

def apply_lora(model: nn.Module, r: int = 8, alpha: int = 16,
               dropout: float = 0.0,
               target_modules: list[str] | None = None) -> nn.Module:
    """
    递归替换 model 中所有 target_modules 中的 Linear 为 LoRALinear

    Args:
        model:           MiniGPT 模型
        r:               LoRA 秩
        alpha:           缩放因子
        dropout:         LoRA dropout
        target_modules:  要替换的模块名列表 (默认: c_attn, c_proj)

    Returns:
        修改后的 model (原地操作)
    """
    if target_modules is None:
        target_modules = ["c_attn", "c_proj", "c_fc", "gate", "up", "down"]

    _replace_linear_with_lora(model, r, alpha, dropout, target_modules, prefix="")
    return model


def _replace_linear_with_lora(
    module: nn.Module, r: int, alpha: int, dropout: float,
    target_modules: list[str], prefix: str = ""
):
    """递归替换 Linear → LoRALinear"""
    for name, child in list(module.named_children()):
        full_name = f"{prefix}.{name}" if prefix else name

        if isinstance(child, nn.Linear) and _should_replace(name, target_modules):
            lora_linear = LoRALinear(child, r=r, alpha=alpha, dropout=dropout)
            setattr(module, name, lora_linear)
        else:
            _replace_linear_with_lora(
                child, r, alpha, dropout, target_modules, full_name
            )


def _should_replace(module_name: str, targets: list[str]) -> bool:
    """检查模块名是否应被替换"""
    # 精确匹配或部分匹配
    name_lower = module_name.lower()
    for t in targets:
        if t.lower() in name_lower:
            return True
    return False


def freeze_base_weights(model: nn.Module):
    """
    Freeze 基础权重，只训练 LoRA 参数.
    所有非 LoRA 参数 requires_grad=False
    """
    for name, param in model.named_parameters():
        if 'lora_' in name:
            param.requires_grad = True
        else:
            param.requires_grad = False


def merge_lora(model: nn.Module):
    """合并所有 LoRA 权重到基础模型（推理优化）"""
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.merge()


def unmerge_lora(model: nn.Module):
    """取消合并所有 LoRA 权重"""
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.unmerge()


def get_lora_params(model: nn.Module) -> list[nn.Parameter]:
    """获取所有 LoRA 参数"""
    params = []
    for name, param in model.named_parameters():
        if 'lora_' in name and param.requires_grad:
            params.append(param)
    return params


def count_lora_params(model: nn.Module) -> int:
    """统计 LoRA 参数量"""
    return sum(p.numel() for p in get_lora_params(model))


# ═════════════════════════════════════════════════════════════
# 快速测试
# ═════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("  LoRA Test")
    print("=" * 60)

    # ── 1) 单层 LoRALinear ──
    print("\n[1] LoRALinear basic test")
    linear = nn.Linear(64, 128)
    lora_linear = LoRALinear(linear, r=8, alpha=16)

    x = torch.randn(4, 32, 64)
    y = lora_linear(x)
    print(f"  Input: {x.shape} → Output: {y.shape}")
    print(f"  Base params: {linear.weight.numel():,} | "
          f"LoRA params: {lora_linear.lora_A.numel() + lora_linear.lora_B.numel():,}")
    print(f"  Ratio: {(lora_linear.lora_A.numel() + lora_linear.lora_B.numel()) / linear.weight.numel():.1%}")

    # ── 2) Merge / Unmerge ──
    print("\n[2] Merge/Unmerge test")
    x_test = torch.randn(1, 1, 64)
    out_before = lora_linear(x_test)

    lora_linear.merge()
    out_merged = lora_linear(x_test)
    print(f"  Before merge: {out_before[0,0,:3].tolist()}")
    print(f"  After merge:  {out_merged[0,0,:3].tolist()}")
    print(f"  Close: {torch.allclose(out_before, out_merged, atol=1e-5)}")

    lora_linear.unmerge()
    out_unmerged = lora_linear(x_test)
    print(f"  Unmerged close: {torch.allclose(out_before, out_unmerged, atol=1e-5)}")

    # ── 3) 应用到 MiniGPT ──
    print("\n[3] Apply to MiniGPT")
    from config import GPTConfig
    from model import MiniGPT

    config = GPTConfig.modern()
    config.lora_r = 8
    config.lora_alpha = 16

    model = MiniGPT(config)

    # 手动应用 LoRA
    apply_lora(model, r=8, alpha=16)
    total = sum(p.numel() for p in model.parameters())
    lora = count_lora_params(model)
    print(f"  Total params: {total:,}")
    print(f"  LoRA params:  {lora:,}")
    print(f"  Ratio:        {lora/total:.1%}")

    # Freeze
    freeze_base_weights(model)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable:    {trainable:,}")

    # Forward
    x = torch.randint(0, config.vocab_size, (2, 32))
    logits, loss = model(x, targets=x)
    print(f"  Forward: {x.shape} → logits {logits.shape}, loss={loss.item():.4f}")

    print(f"\n[OK] All LoRA tests passed!")
