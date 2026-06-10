"""
train.py
━━━━━━━━━━━━━━━━━━━━━━━━
MiniGPT 训练脚本

1. 下载数据集（Tiny Shakespeare / WikiText-2）
2. 构建 Tokenizer（字符级 或 BPE）
3. 训练 MiniGPT 模型（支持 baseline / modern / chatbot 架构）
4. 定期输出 loss 并展示生成样例

用法:
  cd F:/cluade/nlp-learning
  source venv/Scripts/activate

  # 字符级 + Baseline
  python mini-gpt/train.py

  # 字符级 + Modern 架构
  python mini-gpt/train.py --arch modern --max-iters 300

  # BPE + Chatbot 预设
  python mini-gpt/train.py --tokenizer bpe --arch modern --max-iters 300

GPU 自动检测，CPU 也可跑。
"""

import os
import sys
import time
import math
import argparse
import urllib.request
import torch
import torch.nn.functional as F
from model import MiniGPT
from config import GPTConfig
from tokenizer import BPETokenizer

# ═════════════════════════════════════════════════════════════
# 0. 设备检测 & 加速配置
# ═════════════════════════════════════════════════════════════

def detect_device(verbose=True):
    """
    检测硬件并返回最佳设备配置

    Returns:
        device:        'cuda' | 'cpu'
        dtype:         'float16' | 'bfloat16' | 'float32'
        n_gpus:        GPU 数量
        use_amp:       是否使用自动混合精度
        device_info:   人类可读的描述
    """
    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0

    if n_gpus > 0:
        device = 'cuda'
        # 优先 bfloat16（A100/H100），其次 float16
        if torch.cuda.is_bf16_supported():
            dtype = 'bfloat16'
        else:
            dtype = 'float16'
        use_amp = True

        # 构建 GPU 信息
        gpu_names = [torch.cuda.get_device_name(i) for i in range(n_gpus)]
        total_vram = sum(torch.cuda.get_device_properties(i).total_memory
                        for i in range(n_gpus)) / 1024**3

        if verbose:
            print(f"{'='*60}")
            print(f"  [GPU DETECTED]")
            print(f"  GPU 数量:  {n_gpus}")
            for i, name in enumerate(gpu_names):
                vram = torch.cuda.get_device_properties(i).total_memory / 1024**3
                print(f"    GPU {i}: {name}  ({vram:.1f} GB)")
            print(f"  总显存:    {total_vram:.1f} GB")
            print(f"  训练精度:  {dtype.upper()} (AMP)")
            if n_gpus > 1:
                print(f"  并行模式:  DataParallel ({n_gpus} GPUs)")
            print(f"{'='*60}")
    else:
        device = 'cpu'
        dtype = 'float32'
        use_amp = False

        if verbose:
            cpu_count = os.cpu_count()
            print(f"{'='*60}")
            print(f"  [CPU ONLY]")
            print(f"  CPU 核心:  {cpu_count}")
            print(f"  训练精度:  float32")
            print(f"  提示: 若有 NVIDIA GPU，安装 CUDA 版 PyTorch 可大幅加速")
            print(f"{'='*60}")

    return device, dtype, n_gpus, use_amp


device, dtype, n_gpus, use_amp = detect_device()

# ── 混合精度工具 ──
if use_amp:
    scaler = torch.amp.GradScaler('cuda', enabled=(dtype == 'float16'))
    # float16 需要 GradScaler 防下溢；bfloat16 不需要
    amp_dtype = torch.bfloat16 if dtype == 'bfloat16' else torch.float16
else:
    scaler = None
    amp_dtype = torch.float32

# ═════════════════════════════════════════════════════════════
# 1. 下载 & 加载数据
# ═════════════════════════════════════════════════════════════

DATA_DIR = os.path.join(os.path.dirname(__file__), 'data')
os.makedirs(DATA_DIR, exist_ok=True)

# 早期解析 --data 参数
data_pre_parser = argparse.ArgumentParser(add_help=False)
data_pre_parser.add_argument("--data", type=str, default=None,
    help="训练数据文件 (默认: tinyshakespeare.txt, 中文: bilingual_corpus.txt)")
data_pre_args, _ = data_pre_parser.parse_known_args()

if data_pre_args.data:
    DATA_FILE = data_pre_args.data
    if not os.path.isabs(DATA_FILE):
        DATA_FILE = os.path.join(DATA_DIR, DATA_FILE)
else:
    # 优先使用双语语料，其次 Shakespeare
    bilingual = os.path.join(DATA_DIR, 'bilingual_corpus.txt')
    if os.path.exists(bilingual):
        DATA_FILE = bilingual
        print("[INFO] 使用双语语料: bilingual_corpus.txt")
    else:
        DATA_FILE = os.path.join(DATA_DIR, 'tinyshakespeare.txt')
        if not os.path.exists(DATA_FILE):
            print(f"[DOWNLOAD] Fetching Tiny Shakespeare...")
            URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
            urllib.request.urlretrieve(URL, DATA_FILE)
            print(f"[OK] Downloaded -> {DATA_FILE}")

if os.path.exists(DATA_FILE):
    with open(DATA_FILE, 'r', encoding='utf-8', errors='replace') as f:
        text = f.read()
    print(f"[OK] 数据文件: {os.path.basename(DATA_FILE)}")
    print(f"  文本总长度: {len(text):,} 字符")
else:
    print(f"[ERROR] 数据文件不存在: {DATA_FILE}")
    print(f"  运行 python mini-gpt/prepare_chinese_data.py 准备中文数据")
    print(f"  或指定 --data tinyshakespeare.txt")
    sys.exit(1)

# ═════════════════════════════════════════════════════════════
# 2. 构建 Tokenizer（字符级 或 BPE）
# ═════════════════════════════════════════════════════════════

# ── 早期解析 tokenizer 类型（在 model config 之前需要 vocab_size） ──
pre_parser = argparse.ArgumentParser(add_help=False)
pre_parser.add_argument("--tokenizer", type=str, default="char",
                         choices=["char", "bpe", "jieba"],
                         help="分词器: char=字符级, bpe=BPE, jieba=BPE+中文分词")
pre_args, _ = pre_parser.parse_known_args()

if pre_args.tokenizer in ("bpe", "jieba"):
    # ── BPE Tokenizer ────────────────────────────────────
    tokenizer_path = os.path.join(DATA_DIR, "tokenizer", "tokenizer.json")
    if not os.path.exists(tokenizer_path):
        print(f"[ERROR] BPE tokenizer not found: {tokenizer_path}")
        print(f"  Run 'python mini-gpt/train_tokenizer.py' first.")
        sys.exit(1)

    if pre_args.tokenizer == "jieba":
        from chinese_tokenizer import JiebaBPETokenizer
        tok = JiebaBPETokenizer(tokenizer_path)
        print(f"  词表大小: {tok.vocab_size} (BPE + jieba中文分词)")
    else:
        from tokenizer import BPETokenizer
        tok = BPETokenizer(tokenizer_path)
        print(f"  词表大小: {tok.vocab_size} (BPE)")

    vocab_size = tok.vocab_size
    encode = lambda s: tok.encode(s)
    decode = lambda ids: tok.decode(ids)
    stoi = None
    itos = None
else:
    # ── 字符级 Tokenizer ────────────────────────────────
    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    encode = lambda s: [stoi[c] for c in s]
    decode = lambda ids: ''.join([itos[i] for i in ids])
    print(f"  词表大小: {vocab_size} 个唯一字符 (字符级)")

# 编码全部文本
data = torch.tensor(encode(text), dtype=torch.long)
print(f"  编码后 tensor 长度: {len(data):,}")

if pre_args.tokenizer == "char":
    print(f"  样例原文: {text[:100]!r}")
    print(f"  样例编码: {data[:20].tolist()}")
else:
    print(f"  样例 BPE tokens: {data[:20].tolist()}")

# ═════════════════════════════════════════════════════════════
# 3. 划分训练/验证集
# ═════════════════════════════════════════════════════════════

n = int(0.9 * len(data))   # 90% 训练，10% 验证
train_data = data[:n]
val_data   = data[n:]

# ═════════════════════════════════════════════════════════════
# 4. 批次采样
# ═════════════════════════════════════════════════════════════

def get_batch(split, batch_size, block_size):
    """
    从 train/val 数据随机采样一个 batch。
    输入 x  = tokens[0 : T-1]，目标 y = tokens[1 : T]（错位预测）
    """
    data = train_data if split == 'train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, eval_iters=30):
    """在 train/val 上评估 loss（自动处理 DataParallel）"""
    out = {}
    m = model.module if hasattr(model, 'module') else model
    m.eval()
    for split in ['train', 'val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split, batch_size, block_size)
            if use_amp:
                with torch.amp.autocast('cuda', dtype=amp_dtype):
                    _, loss = model(X, Y)
            else:
                _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    m.train()
    return out


# ═════════════════════════════════════════════════════════════
# 5. CLI 参数解析
# ═════════════════════════════════════════════════════════════

parser = argparse.ArgumentParser(description="MiniGPT Training")
parser.add_argument("--data", type=str, default=None,
                    help="训练数据文件 (自动检测)")
parser.add_argument("--arch", type=str, default="baseline",
                    choices=["baseline", "modern", "chatbot"],
                    help="架构预设: baseline=GPT-2风格, modern=RoPE+SwiGLU+RMSNorm")
parser.add_argument("--tokenizer", type=str, default="char",
                    choices=["char", "bpe", "jieba"],
                    help="分词器: char, bpe, jieba(中文)")
parser.add_argument("--max-iters", type=int, default=3000,
                    help="最大训练步数")
parser.add_argument("--batch-size", type=int, default=32,
                    help="每个 GPU 的批次大小 (总 batch = batch_size × n_gpus × grad_accum)")
parser.add_argument("--block-size", type=int, default=128,
                    help="上下文长度")
parser.add_argument("--lr", type=float, default=3e-4,
                    help="学习率")
# ── GPU / 加速参数 ──
parser.add_argument("--grad-accum", type=int, default=1,
                    help="梯度累积步数 (模拟更大的 batch)")
parser.add_argument("--no-amp", action="store_true",
                    help="禁用混合精度训练")
parser.add_argument("--compile", action="store_true",
                    help="使用 torch.compile 加速 (PyTorch 2.0+)")
parser.add_argument("--num-workers", type=int, default=0,
                    help="数据加载线程数 (0=主线程)")
args_train = parser.parse_args()

# 用户可以通过 --no-amp 强制关闭 AMP
if args_train.no_amp:
    use_amp = False
    scaler = None
    amp_dtype = torch.float32
    if device == 'cuda':
        print("[INFO] AMP disabled by --no-amp flag")

# ═════════════════════════════════════════════════════════════
# 6. 模型 & 优化器
# ═════════════════════════════════════════════════════════════

# 选择配置
if args_train.arch == "baseline":
    config = GPTConfig.baseline()
elif args_train.arch == "modern":
    config = GPTConfig.modern()
elif args_train.arch == "chatbot":
    config = GPTConfig.chatbot(vocab_size=vocab_size)
else:
    config = GPTConfig(vocab_size=vocab_size)

# 覆盖 vocab_size（字符级 tokenizer 自动设置）
config.vocab_size = vocab_size
model = MiniGPT(config)
model = model.to(device)

# ── torch.compile (PyTorch 2.0+ JIT 编译加速) ──
if args_train.compile and hasattr(torch, 'compile'):
    print("[INFO] Applying torch.compile() ...")
    try:
        model = torch.compile(model, mode="reduce-overhead")
        print("[OK] torch.compile enabled")
    except Exception as e:
        print(f"[WARN] torch.compile failed: {e}")

# ── 多 GPU 并行 ──
if n_gpus > 1:
    print(f"[INFO] Wrapping model with DataParallel ({n_gpus} GPUs)")
    model = torch.nn.DataParallel(model)
    # DataParallel 后访问内部属性需要用 model.module
    _model_ref = model.module
else:
    _model_ref = model

# ── 优化器 ──
# 根据总 batch size 线性缩放学习率
total_batch = args_train.batch_size * max(n_gpus, 1) * args_train.grad_accum
lr = args_train.lr * (total_batch / 32)  # 基准 batch=32, lr=3e-4
optimizer = torch.optim.AdamW(model.parameters(), lr=lr,
                              weight_decay=0.01, betas=(0.9, 0.95))

# ═════════════════════════════════════════════════════════════
# 7. 训练循环
# ═════════════════════════════════════════════════════════════

# 超参
batch_size     = args_train.batch_size
block_size     = args_train.block_size
max_iters      = args_train.max_iters
grad_accum     = args_train.grad_accum
eval_interval  = max(300, max_iters // 10)
log_interval   = max(10, max_iters // 60)

# 学习率调度（Cosine 衰减到 1e-5）
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=max_iters, eta_min=1e-5
)

# 上下文 tokenizer 对象存进模型（生成时用）
_model_ref._stoi = stoi
_model_ref._itos = itos
_model_ref._encode = encode
_model_ref._decode = decode
_model_ref._tokenizer_type = args_train.tokenizer
if args_train.tokenizer == "bpe":
    _model_ref._tokenizer_path = tokenizer_path


def generate_sample(model_or_wrapped, prompt: str, max_tokens: int = 100) -> str:
    """生成文本片段用于训练过程展示"""
    # DataParallel 需要访问 module.generate
    m = model_or_wrapped.module if hasattr(model_or_wrapped, 'module') else model_or_wrapped
    m.eval()
    ids = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
    out_ids = m.generate(ids, max_new_tokens=max_tokens, temperature=0.8, top_k=40)
    m.train()
    result = decode(out_ids[0].tolist())
    return result.encode('utf-8', errors='replace').decode('utf-8', errors='replace')


# ── 开始训练 ──────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"  开始训练: {max_iters} steps")
print(f"  Micro-batch:  {batch_size} × {max(n_gpus, 1)} GPU × {grad_accum} accum"
        f" = 有效 batch {total_batch}")
print(f"  Block size:   {block_size}")
print(f"  Tokenizer:    {args_train.tokenizer.upper()}  |  Arch: {args_train.arch}")
print(f"  AMP:          {'ON' if use_amp else 'OFF'}  ({amp_dtype})")
print(f"  torch.compile:{'ON' if args_train.compile else 'OFF'}")
print(f"{'='*60}\n")

start_time = time.time()
best_val_loss = float('inf')

tokens_processed = 0  # 统计处理的 token 数

for step in range(max_iters):
    # ── 评估 ────────────────────────────────────────────
    if step % eval_interval == 0 or step == max_iters - 1:
        losses = estimate_loss(_model_ref)
        elapsed = time.time() - start_time
        progress = (step + 1) / max_iters * 100

        # 计算吞吐量
        tps = tokens_processed / elapsed if elapsed > 1 else 0

        print(f"\n{'─'*55}")
        print(f"  Step {step:5d}/{max_iters}  ({progress:.0f}%)  |  "
              f"train_loss: {losses['train']:.4f}  |  val_loss: {losses['val']:.4f}")
        print(f"  elapsed: {elapsed:.0f}s  |  tokens/sec: {tps:.0f}  "
              f"|  total tokens: {tokens_processed:,}")
        print(f"{'─'*55}")

        # 生成样例
        prompt = "\n"
        generated = generate_sample(model, prompt, max_tokens=150)
        try:
            print(f"  [GENERATED SAMPLE]:\n{generated}\n")
        except UnicodeEncodeError:
            safe = generated.encode('ascii', errors='replace').decode('ascii')
            print(f"  [GENERATED SAMPLE] (ascii-safe):\n{safe}\n")

        # 保存最佳模型（DataParallel 需要 unwrap）
        if losses['val'] < best_val_loss:
            best_val_loss = losses['val']
            ckpt_path = os.path.join(DATA_DIR, '..', 'mini-gpt-best.pt')
            ckpt_data = {
                'step': step,
                'model_state_dict': _model_ref.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': losses['val'],
                'config': config,
                'tokenizer_type': args_train.tokenizer,
            }
            if args_train.tokenizer == "char":
                ckpt_data['stoi'] = stoi
                ckpt_data['itos'] = itos
            else:
                ckpt_data['tokenizer_path'] = tokenizer_path

            torch.save(ckpt_data, ckpt_path)
            print(f"  [OK] Best model saved -> {ckpt_path}")

    # ── 梯度累积训练 ────────────────────────────────────
    optimizer.zero_grad(set_to_none=True)
    accum_loss = 0.0

    for micro_step in range(grad_accum):
        xb, yb = get_batch('train', batch_size, block_size)

        # AMP 自动混合精度
        if use_amp:
            with torch.amp.autocast('cuda', dtype=amp_dtype):
                logits, loss = model(xb, yb)
                # 梯度累积需要除以累积步数
                loss = loss / grad_accum
            scaler.scale(loss).backward()
        else:
            logits, loss = model(xb, yb)
            loss = loss / grad_accum
            loss.backward()

        accum_loss += loss.item()
        tokens_processed += batch_size * block_size

    # 梯度裁剪 + 参数更新
    if use_amp:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
    else:
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    scheduler.step()

    if step % log_interval == 0 and step > 0:
        lr = scheduler.get_last_lr()[0]
        print(f"  step {step:5d}  loss: {accum_loss:.4f}  lr: {lr:.2e}")

# ═════════════════════════════════════════════════════════════
# 7. 训练完毕
# ═════════════════════════════════════════════════════════════

total_time = time.time() - start_time
tps_final = tokens_processed / total_time if total_time > 0 else 0
print(f"\n{'='*60}")
print(f"  [DONE] Training complete!")
print(f"  Time:   {total_time:.0f}s ({total_time/60:.1f} min)")
print(f"  Tokens: {tokens_processed:,}  |  Throughput: {tps_final:.0f} tok/s")
print(f"  最佳 val_loss: {best_val_loss:.4f}")
print(f"{'='*60}")

# 保存最终模型（DataParallel 需要 unwrap）
final_path = os.path.join(DATA_DIR, '..', 'mini-gpt-final.pt')
final_data = {
    'step': max_iters,
    'model_state_dict': _model_ref.state_dict(),
    'config': config,
    'tokenizer_type': args_train.tokenizer,
}
if args_train.tokenizer == "char":
    final_data['stoi'] = stoi
    final_data['itos'] = itos
else:
    final_data['tokenizer_path'] = tokenizer_path

torch.save(final_data, final_path)
print(f"[OK] Final model saved -> {os.path.abspath(final_path)}")
