"""
vision_encoder.py
━━━━━━━━━━━━━━━━━━━━━━━━
视觉编码器 — 将图片编码为 token 序列

使用 ResNet-18（torchvision，11M params，CPU 友好）作为 backbone，
提取 7×7 空间特征 → 投影到 n_embd 维度 → 49 个 image tokens。

用法:
  from multimodal.vision_encoder import VisionEncoder

  encoder = VisionEncoder(output_dim=384, freeze=True)
  # images: (B, 3, 224, 224) → (B, 49, 384)
  img_tokens = encoder(images)
"""

import torch
import torch.nn as nn
from torchvision import models


class VisionEncoder(nn.Module):
    """
    ResNet-18 视觉编码器

    Args:
        output_dim: 输出维度（应与 text model 的 n_embd 一致）
        freeze:     是否冻结 backbone 权重（推荐 True，只训练投影层）
    """

    def __init__(self, output_dim: int = 384, freeze: bool = True):
        super().__init__()

        # ── Backbone: ResNet-18 (去掉最后的分类头和 avgpool) ──
        resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        # 保留到 adaptive avg pool 之前: 输出 (B, 512, 7, 7)
        modules = list(resnet.children())[:-2]
        self.backbone = nn.Sequential(*modules)

        # 7×7 grid → 49 image tokens
        self.grid_size = 7
        self.num_tokens = self.grid_size ** 2  # 49

        # ── 投影层: (B, 512, 7, 7) → (B, 49, output_dim) ──
        self.projection = nn.Sequential(
            nn.Conv2d(512, output_dim, kernel_size=1),   # 512 → output_dim
            nn.GELU(),
        )

        # ── 冻结 backbone ──
        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad = False

        print(f"[OK] VisionEncoder: ResNet-18 backbone, "
              f"{self.num_tokens} tokens × {output_dim} dim, "
              f"freeze_backbone={freeze}")

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Args:
            images: (B, 3, H, W) — 输入图像，建议 resize 到 224×224
        Returns:
            (B, 49, output_dim) — 图像 token 序列
        """
        # Backbone: (B, 3, 224, 224) → (B, 512, 7, 7)
        features = self.backbone(images)

        # Projection: (B, 512, 7, 7) → (B, output_dim, 7, 7)
        projected = self.projection(features)

        # Reshape: (B, D, 7, 7) → (B, D, 49) → (B, 49, D)
        B, D, H, W = projected.shape
        tokens = projected.flatten(2).transpose(1, 2)  # (B, 49, D)

        return tokens


# ═════════════════════════════════════════════════════════════
# 快速测试
# ═════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # 测试前向传播（随机输入）
    encoder = VisionEncoder(output_dim=384, freeze=True)
    # 模拟 2 张 224×224 图片
    dummy_images = torch.randn(2, 3, 224, 224)
    tokens = encoder(dummy_images)
    print(f"\nInput:  {dummy_images.shape}")
    print(f"Output: {tokens.shape}  (2 images × 49 tokens × 384 dim)")
    print(f"Params (trainable): {sum(p.numel() for p in encoder.parameters() if p.requires_grad):,}")
    print(f"Params (total):     {sum(p.numel() for p in encoder.parameters()):,}")
    print("[OK] VisionEncoder test passed!")
