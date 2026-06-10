"""
train_vlm.py
━━━━━━━━━━━━━━━━━━━━━━━━
训练 Vision-Language Model（图片描述生成）

架构:
  ResNet-18 (frozen) → Projection → MiniGPT Decoder

训练流程:
  1. 加载预训练的 MiniGPT checkpoint
  2. 创建 VisionEncoder
  3. 使用 Flickr8k 或自定义图片-文本数据集
  4. 训练投影层 + 可选微调解码器
  5. 保存 VLM checkpoint

用法:
  python mini-gpt/train_vlm.py --data path/to/images/ --captions captions.txt --max-iters 500
"""

import os
import sys
import argparse
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

from config import GPTConfig
from model import MiniGPT
from multimodal.vision_encoder import VisionEncoder
from multimodal.vision_language import VisionLanguageModel


# ═════════════════════════════════════════════════════════════
# 数据加载
# ═════════════════════════════════════════════════════════════

# 图片预处理
IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


def load_caption_dataset(image_dir: str, captions_file: str):
    """
    加载图片描述数据集

    支持格式（每行）:
      image_name.jpg|caption text
      或
      image_name.jpg<TAB>caption text

    Returns:
        list of (image_path, caption)
    """
    data = []
    with open(captions_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # 尝试 "|" 或 "\t" 分隔
            if '|' in line:
                img_name, caption = line.split('|', 1)
            elif '\t' in line:
                img_name, caption = line.split('\t', 1)
            else:
                continue

            img_path = os.path.join(image_dir, img_name.strip())
            if os.path.exists(img_path):
                data.append((img_path, caption.strip()))

    print(f"[OK] Loaded {len(data)} image-caption pairs")
    return data


def get_vlm_batch(data, batch_size, encode_fn, device='cpu'):
    """
    采样一个 batch:
      images: (B, 3, 224, 224)
      caption_ids: (B, T)
    """
    import random

    batch = random.sample(data, min(batch_size, len(data)))

    images = []
    caption_ids_list = []
    max_len = 0

    for img_path, caption in batch:
        # 加载图片
        img = Image.open(img_path).convert('RGB')
        img = IMAGE_TRANSFORM(img)
        images.append(img)

        # 编码文本
        ids = encode_fn(caption)
        caption_ids_list.append(ids)
        max_len = max(max_len, len(ids))

    # Padding to same length
    images = torch.stack(images).to(device)
    padded_ids = []
    for ids in caption_ids_list:
        padded = ids + [0] * (max_len - len(ids))  # pad token = 0
        padded_ids.append(padded)

    caption_ids = torch.tensor(padded_ids, dtype=torch.long, device=device)

    return images, caption_ids


# ═════════════════════════════════════════════════════════════
# 训练
# ═════════════════════════════════════════════════════════════

def train_vlm(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[DEVICE] {device.upper()}")

    # ── 加载 text model checkpoint ──
    print(f"\n加载基础模型: {args.ckpt}")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=False)
    config = ckpt.get('config', GPTConfig())

    # Update config for VLM
    config.use_kv_cache = False

    text_model = MiniGPT(config).to(device)
    text_model.load_state_dict(ckpt['model_state_dict'])
    print(f"  Text model: {sum(p.numel() for p in text_model.parameters())/1e6:.1f}M params")

    # Tokenizer
    tokenizer_type = ckpt.get('tokenizer_type', 'char')
    if tokenizer_type == 'bpe':
        from tokenizer import BPETokenizer
        tokenizer_path = ckpt.get('tokenizer_path')
        if tokenizer_path is None:
            tokenizer_path = os.path.join(os.path.dirname(__file__),
                                         '..', 'data', 'tokenizer', 'tokenizer.json')
        tok = BPETokenizer(tokenizer_path)
        encode = lambda s: tok.encode(s)
        decode = lambda ids: tok.decode(ids)
    else:
        stoi = ckpt['stoi']
        itos = ckpt['itos']
        encode = lambda s: [stoi.get(c, 0) for c in s]
        decode = lambda ids: ''.join([itos.get(i, '?') for i in ids])

    # ── 创建 Vision Encoder ──
    vision_encoder = VisionEncoder(
        output_dim=config.n_embd,
        freeze=not args.unfreeze_vision,
    ).to(device)

    # ── 创建 VLM ──
    vlm = VisionLanguageModel(text_model, vision_encoder).to(device)

    # ── 加载数据 ──
    if args.data and args.captions:
        data = load_caption_dataset(args.data, args.captions)
    else:
        print("[INFO] No training data provided. Creating dummy data for demo.")
        # 使用随机数据演示（loss 不会下降但可以验证前向）
        data = []
        for i in range(100):
            data.append((None, f"A caption for image {i}"))

    # ── 优化器 ──
    trainable = [p for p in vlm.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.max_iters, eta_min=1e-5
    )

    print(f"\n{'='*60}")
    print(f"  VLM Training: {args.max_iters} steps")
    print(f"  Trainable params: {sum(p.numel() for p in trainable):,}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Data samples: {len(data)}")
    print(f"{'='*60}\n")

    # ── 训练循环 ──
    best_loss = float('inf')
    start_time = time.time()

    for step in range(args.max_iters):
        # 获取 batch
        if data[0][0] is not None:
            images, captions = get_vlm_batch(
                data, args.batch_size, encode, device
            )
            # 输入: captions[:-1], 目标: captions[1:]
            text_ids = captions[:, :-1]
            text_targets = captions[:, 1:]
        else:
            # Dummy data
            images = torch.randn(args.batch_size, 3, 224, 224, device=device)
            text_ids = torch.randint(0, config.vocab_size,
                                     (args.batch_size, 20), device=device)
            text_targets = text_ids

        # Forward
        logits, loss = vlm(images, text_ids, text_targets=text_targets)

        # Backward
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        scheduler.step()

        # Logging
        if step % args.log_interval == 0 or step == args.max_iters - 1:
            elapsed = time.time() - start_time
            lr = scheduler.get_last_lr()[0]
            print(f"  step {step:5d}/{args.max_iters}  "
                  f"loss: {loss.item():.4f}  lr: {lr:.2e}  "
                  f"elapsed: {elapsed:.0f}s")

            if loss.item() < best_loss:
                best_loss = loss.item()
                save_path = os.path.join(os.path.dirname(__file__),
                                        '..', 'vlm-best.pt')
                torch.save({
                    'step': step,
                    'model_state_dict': vlm.state_dict(),
                    'config': config,
                    'tokenizer_type': tokenizer_type,
                    'val_loss': loss.item(),
                }, save_path)
                print(f"  [OK] Saved -> {save_path}")

    total_time = time.time() - start_time
    print(f"\n{'='*60}")
    print(f"  [DONE] VLM training complete!")
    print(f"  Time: {total_time:.0f}s  |  Best loss: {best_loss:.4f}")
    print(f"{'='*60}")


# ═════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Vision-Language Model")
    parser.add_argument("--ckpt", type=str, required=True,
                        help="预训练的 MiniGPT checkpoint 路径")
    parser.add_argument("--data", type=str, default=None,
                        help="图片目录路径")
    parser.add_argument("--captions", type=str, default=None,
                        help="描述文件路径 (格式: image.jpg|caption)")
    parser.add_argument("--max-iters", type=int, default=500,
                        help="最大训练步数")
    parser.add_argument("--batch-size", type=int, default=4,
                        help="批次大小")
    parser.add_argument("--lr", type=float, default=1e-4,
                        help="学习率")
    parser.add_argument("--log-interval", type=int, default=50,
                        help="日志间隔")
    parser.add_argument("--unfreeze-vision", action="store_true",
                        help="解冻视觉编码器 backbone")

    args = parser.parse_args()

    if not os.path.exists(args.ckpt):
        print(f"[ERROR] Checkpoint not found: {args.ckpt}")
        sys.exit(1)

    train_vlm(args)
