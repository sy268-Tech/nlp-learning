"""
run.py — 在 Python 里运行 MiniGPT

最简单的使用方式：

>>> from run import load
>>> model, encode, decode = load()
>>> print(decode(model.generate(...)))   # 或用封装好的 generate_text()

或者在终端直接运行：
  python mini-gpt/run.py
"""

import os
import torch
import torch.nn.functional as F

from model import MiniGPT
from config import GPTConfig

# ═════════════════════════════════════════════════════════════
# 模型加载
# ═════════════════════════════════════════════════════════════

def load(ckpt_path=None, device=None):
    """
    加载训练好的模型

    Args:
        ckpt_path: checkpoint 路径 (None = 自动找最新的)
        device:    'cpu', 'cuda' (None = 自动)

    Returns:
        model, encode, decode
    """
    BASE = os.path.dirname(os.path.abspath(__file__))

    # 自动找 checkpoint
    if ckpt_path is None:
        # 搜索顺序: 中文对话 > 英文对话 > 通用
        for name in ['mini-gpt-chinese-chat.pt', 'mini-gpt-final.pt',
                     'mini-gpt-chat.pt', 'mini-gpt-best.pt']:
            p = os.path.join(BASE, name)
            if os.path.exists(p):
                ckpt_path = p
                break
    if ckpt_path is None or not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"No checkpoint found. Run train.py first.")

    # 设备
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print(f"[load] {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    config = ckpt.get('config', GPTConfig())

    # tokenizer
    tokenizer_type = ckpt.get('tokenizer_type', 'char')
    if tokenizer_type == 'bpe':
        from tokenizer import BPETokenizer
        tp = ckpt.get('tokenizer_path') or os.path.join(BASE, 'data', 'tokenizer', 'tokenizer.json')
        tok = BPETokenizer(tp)
        encode = lambda s: tok.encode(s)
        decode = lambda ids: tok.safe_decode(ids)
    elif tokenizer_type == 'jieba':
        from chinese_tokenizer import JiebaBPETokenizer
        tp = ckpt.get('tokenizer_path') or os.path.join(BASE, 'data', 'tokenizer', 'tokenizer.json')
        tok = JiebaBPETokenizer(tp)
        encode = lambda s: tok.encode(s)
        decode = lambda ids: tok.safe_decode(ids)
    else:
        stoi, itos = ckpt['stoi'], ckpt['itos']
        encode = lambda s: [stoi.get(c, 0) for c in s]
        decode = lambda ids: ''.join([itos.get(i, '?') for i in ids])

    model = MiniGPT(config).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    n = sum(p.numel() for p in model.parameters())
    print(f"       {n/1e6:.1f}M params  |  vocab={config.vocab_size}  |  {device.upper()}")
    return model, encode, decode


# ═════════════════════════════════════════════════════════════
# 便捷生成函数
# ═════════════════════════════════════════════════════════════

def generate_text(model, encode, decode, prompt, max_tokens=100,
                  temperature=0.8, top_k=40, use_cache=True,
                  verbose=True):
    """
    用模型生成文本 —— 一行搞定

    >>> model, encode, decode = load()
    >>> text = generate_text(model, encode, decode, "Hello!")
    >>> print(text)
    """
    device = next(model.parameters()).device
    ids = torch.tensor([encode(prompt)], dtype=torch.long, device=device)

    out = model.generate(ids, max_new_tokens=max_tokens,
                         temperature=temperature, top_k=top_k,
                         use_cache=use_cache, rep_penalty=1.15)
    result = decode(out[0].tolist())

    if verbose:
        print(result)

    return result


# ═════════════════════════════════════════════════════════════
# 快速交互（终端运行）
# ═════════════════════════════════════════════════════════════

def interactive():
    """交互式生成：直接运行 `python run.py` 进入"""
    model, encode, decode = load()

    print("\n" + "=" * 55)
    print("  MiniGPT — 输入 prompt 生成文本")
    print("  命令: /quit  /temp=0.9  /topk=50  /len=200")
    print("=" * 55)

    temperature, top_k, max_tokens = 0.8, 40, 150

    while True:
        try:
            user = input("\n>>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user:
            continue
        if user == '/quit':
            break
        if user.startswith('/temp='):
            temperature = float(user.split('=')[1])
            print(f"  temp = {temperature}")
            continue
        if user.startswith('/topk='):
            top_k = int(user.split('=')[1])
            print(f"  top_k = {top_k}")
            continue
        if user.startswith('/len='):
            max_tokens = int(user.split('=')[1])
            print(f"  max_tokens = {max_tokens}")
            continue

        generate_text(model, encode, decode, user,
                      max_tokens=max_tokens, temperature=temperature,
                      top_k=top_k)


# ═════════════════════════════════════════════════════════════

if __name__ == "__main__":
    interactive()
