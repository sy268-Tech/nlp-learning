"""
vision_language.py
━━━━━━━━━━━━━━━━━━━━━━━━
Vision-Language Model (VLM)

架构（仿 LLaVA / Fuyu 模式）:
  图片 → VisionEncoder → N 个 image tokens
  文本 → Token Embedding
  → [image tokens | text tokens] → MiniGPT Decoder → LM Head → 文本输出

Image Captioning 训练:
  输入: [image_tokens | caption_tokens[:-1]]
  目标: caption_tokens[1:]  (shifted right)
  Loss 只在 caption 位置计算

用法:
  from multimodal.vision_language import VisionLanguageModel

  vlm = VisionLanguageModel(text_model, vision_encoder)
  logits, loss = vlm(images, captions)  # 训练
  generated = vlm.generate_caption(image)  # 推理
"""

import sys
import os
# 确保可以导入父目录的模块
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import MiniGPT
from multimodal.vision_encoder import VisionEncoder


class VisionLanguageModel(nn.Module):
    """
    视觉语言模型

    Args:
        text_model:     MiniGPT 实例（预训练的文本解码器）
        vision_encoder: VisionEncoder 实例
        image_token_id: 可选的图像占位符 token ID
    """

    def __init__(self, text_model: MiniGPT, vision_encoder: VisionEncoder,
                 image_token_id: int | None = None):
        super().__init__()
        self.config = text_model.config
        self.text_model = text_model
        self.vision_encoder = vision_encoder
        self.image_token_id = image_token_id

        # 统计参数量
        n_total = sum(p.numel() for p in self.parameters())
        n_trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[OK] VLM: {n_total/1e6:.1f}M total params, "
              f"{n_trainable/1e6:.1f}M trainable")

    def forward(self, images: torch.Tensor, text_ids: torch.Tensor,
                text_targets: torch.Tensor | None = None):
        """
        Args:
            images:       (B, 3, H, W) — 输入图像
            text_ids:     (B, T_text) — 文本 token ID 序列
            text_targets: (B, T_text) — 可选，文本目标（用于 loss）

        Returns:
            logits: (B, T, vocab_size)
            loss:   scalar (if text_targets is not None)
        """
        B = images.size(0)

        # ── 1) 视觉编码 ──────────────────────────────────
        img_tokens = self.vision_encoder(images)  # (B, N_img, n_embd)
        N_img = img_tokens.size(1)

        # ── 2) 文本嵌入 ──────────────────────────────────
        text_embeds = self.text_model.transformer.wte(text_ids)  # (B, T_text, n_embd)

        # ── 3) 拼接: [image_tokens | text_tokens] ─────────
        combined = torch.cat([img_tokens, text_embeds], dim=1)  # (B, N_img+T_text, n_embd)
        combined = self.text_model.transformer.drop(combined)

        T_total = combined.size(1)

        # ── 4) 位置编码（非 RoPE 模式需要） ────────────────
        if not self.config.use_rope:
            pos = torch.arange(0, T_total, dtype=torch.long, device=images.device)
            pos_emb = self.text_model.transformer.wpe(pos)
            combined = combined + pos_emb

        # ── 5) Transformer Blocks ─────────────────────────
        x = combined
        for block in self.text_model.transformer.h:
            x = block(x)

        # ── 6) Final Norm + LM Head ──────────────────────
        x = self.text_model.transformer.ln_f(x)
        logits = self.text_model.lm_head(x)  # (B, T_total, vocab_size)

        # ── 7) Loss (只在 text 位置) ─────────────────────
        loss = None
        if text_targets is not None:
            # 只看文本部分的 logits 和目标
            text_logits = logits[:, N_img:, :]  # (B, T_text, vocab_size)
            text_logits = text_logits.reshape(-1, text_logits.size(-1))
            flat_targets = text_targets.reshape(-1)
            loss = F.cross_entropy(text_logits, flat_targets, ignore_index=-1)

        return logits, loss

    @torch.no_grad()
    def generate_caption(self, images: torch.Tensor, start_ids: torch.Tensor,
                         max_new_tokens: int = 50, temperature: float = 0.8,
                         top_k: int = 40) -> torch.Tensor:
        """
        生成图片描述

        Args:
            images:    (B, 3, H, W)
            start_ids: (B, T_start) — 起始 token（通常是 BOS 或 prompt）
            max_new_tokens: 最大生成 token 数
        Returns:
            (B, T_start + max_new_tokens) — 完整序列
        """
        self.eval()
        B = images.size(0)

        # 编码图片
        img_tokens = self.vision_encoder(images)  # (B, N_img, n_embd)

        # 清理 text model 的 KV cache
        self.text_model.clear_kv_cache()

        # 作为 text model 的 prefix: 拼接 image tokens + text
        # 这里简化处理：直接用 text model 的 generate，在文本前加 image tokens
        # （因为 generate 期望 text token IDs）

        # 方案: 使用 text model 的嵌入层处理 image tokens
        # 直接将 img_tokens 和 text_emb 拼接后输入 Transformer

        # 简化版本: 逐步生成
        ids = start_ids
        for _ in range(max_new_tokens):
            text_emb = self.text_model.transformer.wte(ids)
            combined = torch.cat([img_tokens, text_emb], dim=1)

            if not self.config.use_rope:
                pos = torch.arange(0, combined.size(1), dtype=torch.long,
                                  device=images.device)
                combined = combined + self.text_model.transformer.wpe(pos)

            x = self.text_model.transformer.drop(combined)
            for block in self.text_model.transformer.h:
                x = block(x)
            x = self.text_model.transformer.ln_f(x)
            logits = self.text_model.lm_head(x[:, -1, :]) / temperature

            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')

            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            ids = torch.cat([ids, next_id], dim=1)

        return ids


# ═════════════════════════════════════════════════════════════
# 快速测试
# ═════════════════════════════════════════════════════════════

if __name__ == "__main__":
    from config import GPTConfig

    # 创建微型 text model 测试前向传播
    config = GPTConfig(vocab_size=100, block_size=128, n_layer=2,
                       n_head=4, n_embd=128)
    text_model = MiniGPT(config)

    vision_encoder = VisionEncoder(output_dim=128, freeze=True)
    vlm = VisionLanguageModel(text_model, vision_encoder)

    # 模拟输入
    dummy_images = torch.randn(2, 3, 224, 224)
    dummy_captions = torch.randint(0, 100, (2, 20))  # 2 captions, 20 tokens each

    logits, loss = vlm(dummy_images, dummy_captions,
                       text_targets=dummy_captions)

    print(f"Images:     {dummy_images.shape}")
    print(f"Captions:   {dummy_captions.shape}")
    print(f"Logits:     {logits.shape}  (expected: 2 × (49+20) × 100)")
    print(f"Loss:       {loss.item():.4f}")
    print("[OK] VisionLanguageModel test passed!")
