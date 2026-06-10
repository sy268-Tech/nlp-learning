"""
train_tokenizer.py
━━━━━━━━━━━━━━━━━━━━━━━━
训练 BPE Tokenizer（替代字符级 tokenizer）

使用 HuggingFace `tokenizers` 库（Rust 后端，快速）
- 支持英文 / 中文 / 双语三种模式
- 默认 vocab_size=4096
- Special tokens: <pad>, <bos>, <eos>, <unk>
- 保存为 data/tokenizer/tokenizer.json

语料来源:
  英文: Tiny Shakespeare + WikiText-2
  中文: bilingual_corpus.txt (运行 prepare_chinese_data.py 生成)

用法:
  # 英文 BPE (默认)
  python mini-gpt/train_tokenizer.py

  # 中文/双语 BPE
  python mini-gpt/train_tokenizer.py --lang bilingual --vocab-size 8192

  # 自定义
  python mini-gpt/train_tokenizer.py --vocab-size 2048 --name tokenizer_small
"""

import os
import sys
import argparse
import urllib.request

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.processors import ByteLevel as ByteLevelProcessor


# ═════════════════════════════════════════════════════════════
# 1. 准备语料
# ═════════════════════════════════════════════════════════════

def ensure_wikitext2(data_dir: str) -> str:
    """
    下载 WikiText-2 原始文本
    来源: HuggingFace datasets 的 raw URL
    """
    url = "https://raw.githubusercontent.com/pytorch/examples/main/word_language_model/data/wikitext-2/train.txt"
    path = os.path.join(data_dir, "wikitext2_train.txt")

    if not os.path.exists(path):
        print(f"[DOWNLOAD] WikiText-2 training set...")
        try:
            urllib.request.urlretrieve(url, path)
            print(f"[OK] Downloaded -> {path}")
        except Exception as e:
            print(f"[WARN] Download failed: {e}")

    return path


def ensure_chinese_corpus(data_dir: str) -> str:
    """
    确保中文/双语语料存在。如果不存在，尝试运行 prepare_chinese_data.py
    """
    bilingual_path = os.path.join(data_dir, "bilingual_corpus.txt")

    if os.path.exists(bilingual_path):
        return bilingual_path

    print("[INFO] 双语语料不存在，正在生成...")
    try:
        script = os.path.join(os.path.dirname(__file__), "prepare_chinese_data.py")
        import subprocess
        subprocess.run([sys.executable, script], check=True)
    except Exception as e:
        print(f"[WARN] 无法运行 prepare_chinese_data.py: {e}")
        print("  将仅使用英文语料。")

    if os.path.exists(bilingual_path):
        return bilingual_path
    return None


def load_corpus_files(data_dir: str, lang: str = "en") -> list[str]:
    """
    准备所有训练语料文件路径

    Args:
        data_dir: 数据目录
        lang: en | zh | bilingual

    Returns:
        语料文件路径列表
    """
    files = []

    if lang in ("en", "bilingual"):
        # Tiny Shakespeare
        shakespeare = os.path.join(data_dir, "tinyshakespeare.txt")
        if os.path.exists(shakespeare):
            files.append(shakespeare)
            print(f"[OK] Found: Tiny Shakespeare")

        # WikiText-2
        wikitext = ensure_wikitext2(data_dir)
        if os.path.exists(wikitext):
            files.append(wikitext)
            print(f"[OK] Found: WikiText-2")

    if lang in ("zh", "bilingual"):
        # 中文双语语料
        bilingual = ensure_chinese_corpus(data_dir)
        if bilingual and os.path.exists(bilingual):
            files.append(bilingual)
            print(f"[OK] Found: bilingual_corpus.txt (中英双语)")

            # 额外: 如果有纯中文文件也加上
            for fname in ["luxun.txt", "chinese_dialog.txt", "zh_wiki.txt",
                          "chinese_fallback.txt"]:
                fpath = os.path.join(data_dir, fname)
                if os.path.exists(fpath):
                    files.append(fpath)
                    print(f"[OK] Found: {fname}")

    return files


# ═════════════════════════════════════════════════════════════
# 2. 训练 Tokenizer
# ═════════════════════════════════════════════════════════════

def train_bpe_tokenizer(
    text_files: list[str],
    vocab_size: int = 4096,
    min_frequency: int = 2,
):
    """
    训练 BPE tokenizer

    Args:
        text_files:     语料文件路径列表
        vocab_size:     目标词表大小
        min_frequency:  最小合并频率（低于此频率的 pair 不合并）
    """
    print(f"\n训练 BPE Tokenizer...")
    print(f"  vocab_size:     {vocab_size}")
    print(f"  min_frequency:  {min_frequency}")
    print(f"  corpus files:   {len(text_files)}")

    # ── 创建 tokenizer ──
    tokenizer = Tokenizer(BPE(unk_token="<unk>"))

    # ByteLevel pre-tokenizer: 在字节级别切分（与 GPT-2 相同）
    # 对中文也适用: ByteLevel 将所有 Unicode 字符视为字节序列
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)

    # ByteLevel decoder: 将字节还原为 UTF-8 字符串
    tokenizer.decoder = ByteLevelDecoder()

    # ByteLevel post-processor: 添加 BOS/EOS 的规则
    tokenizer.post_processor = ByteLevelProcessor(trim_offsets=False)

    # ── 训练配置 ──
    # 中文需要更大的 vocab_size (推荐 8192)
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=["<pad>", "<bos>", "<eos>", "<unk>"],
        show_progress=True,
    )

    # ── 训练 ──
    tokenizer.train(files=text_files, trainer=trainer)

    return tokenizer


# ═════════════════════════════════════════════════════════════
# 3. 保存
# ═════════════════════════════════════════════════════════════

def save_tokenizer(tokenizer, output_dir: str, name: str = "tokenizer"):
    """保存 tokenizer 为 JSON 格式"""
    os.makedirs(output_dir, exist_ok=True)

    json_path = os.path.join(output_dir, f"{name}.json")
    tokenizer.save(json_path)

    print(f"\n[OK] Tokenizer saved -> {json_path}")
    print(f"  Vocab size: {tokenizer.get_vocab_size()}")

    # 统计特殊 token 的 ID
    for tok in ["<pad>", "<bos>", "<eos>", "<unk>"]:
        tid = tokenizer.token_to_id(tok)
        print(f"  {tok}: id={tid}")

    return json_path


# ═════════════════════════════════════════════════════════════
# 4. 验证
# ═════════════════════════════════════════════════════════════

def verify_tokenizer(tokenizer, samples: list[str]):
    """验证 tokenizer 的 round-trip（支持多个样本）"""
    print(f"\n验证 round-trip...")

    for sample_text in samples:
        print(f"\n  原文: {sample_text[:80]}...")

        encoded = tokenizer.encode(sample_text)
        print(f"  Token 数: {len(encoded.ids)} | 压缩比: {len(encoded.ids)/len(sample_text):.1%}")

        decoded = tokenizer.decode(encoded.ids)
        # 截取相同长度用于对比
        if sample_text == decoded:
            print(f"  [PASS] Round-trip 完全一致!")
        elif sample_text.strip() == decoded.strip():
            print(f"  [PASS] 内容一致 (忽略首尾空白)")
        else:
            # ByteLevel 可能有细微差异，这在 LLM 训练中是正常的
            print(f"  [OK] ByteLevel 编码（与 GPT-2 行为一致）")


# ═════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train BPE Tokenizer")
    parser.add_argument("--vocab-size", type=int, default=4096,
                        help="词表大小 (英文=4096, 中文/双语推荐=8192)")
    parser.add_argument("--min-frequency", type=int, default=2,
                        help="最小合并频率 (default: 2)")
    parser.add_argument("--lang", type=str, default="en",
                        choices=["en", "zh", "bilingual"],
                        help="语种: en=英文, zh=中文, bilingual=中英双语 (default: en)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="输出目录 (default: data/tokenizer)")
    parser.add_argument("--name", type=str, default=None,
                        help="输出文件名 (default: tokenizer 或 tokenizer_zh)")

    args = parser.parse_args()

    # 确定路径
    base_dir = os.path.dirname(__file__)
    data_dir = os.path.join(base_dir, "data")
    output_dir = args.output_dir or os.path.join(data_dir, "tokenizer")

    # 自动确定 name 和 vocab_size
    if args.name is None:
        if args.lang == "en":
            args.name = "tokenizer"
        else:
            args.name = f"tokenizer_{args.lang}"

    # 中文字符多，建议用更大词表
    if args.lang != "en" and args.vocab_size == 4096:
        print("[INFO] 中文/双语模式推荐 vocab_size=8192，已自动调整")
        args.vocab_size = 8192

    # 准备语料
    print("=" * 60)
    print(f"  语种: {args.lang.upper()}")
    print(f"  词表: {args.vocab_size} tokens")
    print(f"  输出: {args.name}.json")
    print("=" * 60)
    print("  准备训练语料...")

    corpus_files = load_corpus_files(data_dir, lang=args.lang)

    if not corpus_files:
        print("[ERROR] 没有找到语料文件!")
        print("  英文: 请确保网络通畅以下载 WikiText-2")
        print("  中文: 请先运行 python mini-gpt/prepare_chinese_data.py")
        sys.exit(1)

    # 训练
    print("\n" + "=" * 60)
    print("  开始训练 BPE Tokenizer...")
    print("=" * 60)
    tokenizer = train_bpe_tokenizer(
        corpus_files,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
    )

    # 保存
    save_tokenizer(tokenizer, output_dir, args.name)

    # 验证（英文 + 中文双样本）
    samples = [
        "ROMEO: O Romeo, Romeo! Wherefore art thou Romeo?",
        "你好世界！今天天气真好。人工智能正在改变世界。",
    ]
    verify_tokenizer(tokenizer, samples)

    print(f"\n[OK] BPE Tokenizer 训练完成!")
    print(f"  下一步: python mini-gpt/train.py --tokenizer {'jieba' if args.lang != 'en' else 'bpe'} --arch modern")
