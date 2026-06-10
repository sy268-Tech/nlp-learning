"""
code_completion.py
━━━━━━━━━━━━━━━━━━━━━━━━
MiniGPT 代码补全工具 — Fill-in-the-Middle (FIM)

FIM 格式（仿 CodeLlama / StarCoder）:
  <fim_prefix>prefix code<fim_suffix>suffix code<fim_middle>middle code

用法:
  # 训练代码补全模型
  python mini-gpt/code_completion.py --mode train --data path/to/python/files/

  # 使用已有模型补全
  python mini-gpt/code_completion.py --mode complete --prefix "def foo():" --suffix "    return x"

  # 交互模式
  python mini-gpt/code_completion.py --mode interactive
"""

import os
import sys
import argparse
import torch
import torch.nn.functional as F

from model import MiniGPT
from config import GPTConfig

# ═════════════════════════════════════════════════════════════
# FIM Special Tokens
# ═════════════════════════════════════════════════════════════

# 这些 token 需要在训练时加入 tokenizer 的 special tokens
FIM_PREFIX = "<fim_prefix>"
FIM_SUFFIX = "<fim_suffix>"
FIM_MIDDLE = "<fim_middle>"


def create_fim_example(code: str, prefix_len: int | None = None,
                       suffix_len: int | None = None) -> tuple[str, str]:
    """
    将代码片段转换为 FIM 格式

    随机切分为 prefix-middle-suffix，训练时 model 学习从
    prefix + suffix 预测 middle。

    Args:
        code:        完整代码
        prefix_len:  prefix 长度（None = 随机）
        suffix_len:  suffix 长度（None = 随机）
    Returns:
        (input_prompt, target) — FIM 格式的训练对
    """
    import random
    total = len(code)

    # 随机切分点
    if prefix_len is None:
        split1 = random.randint(total // 4, total // 2)
    else:
        split1 = min(prefix_len, total - 2)

    if suffix_len is None:
        split2 = random.randint(split1 + total // 8, total - total // 8)
    else:
        split2 = max(split1 + 2, total - suffix_len)

    prefix = code[:split1]
    middle = code[split1:split2]
    suffix = code[split2:]

    # FIM 格式: <prefix>...<suffix>...<middle>...
    prompt = f"{FIM_PREFIX}{prefix}{FIM_SUFFIX}{suffix}{FIM_MIDDLE}"
    target = f"{prefix}{middle}{suffix}"

    return prompt, target


def extract_fim_parts(text: str) -> tuple[str, str]:
    """
    从用户输入中提取 prefix 和 suffix（用特殊分隔符）
    支持格式: <prefix>...<hole>...<suffix>
    """
    HOLE = "<hole>"
    if HOLE in text:
        parts = text.split(HOLE, 1)
        return parts[0], parts[1] if len(parts) > 1 else ""
    return text, ""


# ═════════════════════════════════════════════════════════════
# 模型加载
# ═════════════════════════════════════════════════════════════

def load_model_and_tokenizer(ckpt_path: str, device: str = 'cpu'):
    """加载模型 + tokenizer"""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    config = ckpt.get('config', GPTConfig())

    tokenizer_type = ckpt.get('tokenizer_type', 'char')
    if tokenizer_type == 'bpe':
        from tokenizer import BPETokenizer
        tokenizer_path = ckpt.get('tokenizer_path',
            os.path.join(os.path.dirname(__file__), 'data', 'tokenizer', 'tokenizer.json'))
        tok = BPETokenizer(tokenizer_path)
        encode = lambda s: tok.encode(s)
        decode = lambda ids: tok.safe_decode(ids)
    else:
        stoi = ckpt['stoi']
        itos = ckpt['itos']
        encode = lambda s: [stoi.get(c, 0) for c in s]
        decode = lambda ids: ''.join([itos.get(i, '?') for i in ids])

    model = MiniGPT(config).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    return model, encode, decode, config


# ═════════════════════════════════════════════════════════════
# 补全
# ═════════════════════════════════════════════════════════════

@torch.no_grad()
def complete_code(model, encode, decode, prefix: str, suffix: str,
                  max_tokens: int = 50, temperature: float = 0.6,
                  top_k: int = 30, device: str = 'cpu') -> str:
    """
    Fill-in-the-Middle 代码补全
    """
    # 构造 FIM prompt
    prompt = f"{FIM_PREFIX}{prefix}{FIM_SUFFIX}{suffix}{FIM_MIDDLE}"
    ids = torch.tensor([encode(prompt)], dtype=torch.long, device=device)

    # 生成 middle
    model.clear_kv_cache()
    out_ids = model.generate(ids, max_new_tokens=max_tokens,
                             temperature=temperature, top_k=top_k,
                             use_cache=True)

    # 解码生成的部分（只返回 middle，不重复 prompt）
    full = decode(out_ids[0].tolist())
    middle = full[len(prompt):] if full.startswith(prompt) else full

    return middle


# ═════════════════════════════════════════════════════════════
# 交互模式
# ═════════════════════════════════════════════════════════════

def interactive_complete(model, encode, decode, config, args):
    """交互式代码补全"""
    device = 'cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'

    print("\n" + "=" * 60)
    print("  MiniGPT Code Completion (FIM)")
    print("  输入 prefix<suffix> 或 prefix<hole>suffix")
    print("  示例: def foo(<hole>):    return x")
    print("  /quit 退出")
    print("=" * 60 + "\n")

    while True:
        try:
            user_input = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_input:
            continue
        if user_input == '/quit':
            print("Bye!")
            break

        prefix, suffix = extract_fim_parts(user_input)
        suffix = args.suffix if suffix == "" and args.suffix else suffix

        print(f"  Prefix: {prefix!r}")
        print(f"  Suffix: {suffix!r}")
        print(f"  {'─' * 40}")

        completion = complete_code(
            model, encode, decode, prefix, suffix,
            max_tokens=args.max_tokens, temperature=args.temperature,
            top_k=args.top_k, device=device,
        )

        print(f"  {completion}")
        print(f"  {'─' * 40}")


# ═════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MiniGPT Code Completion")
    parser.add_argument("--mode", type=str, default="complete",
                        choices=["complete", "interactive"],
                        help="模式: complete=单次补全, interactive=交互式")
    parser.add_argument("--ckpt", type=str, default=None,
                        help="模型路径")
    parser.add_argument("--prefix", type=str, default="",
                        help="前缀代码")
    parser.add_argument("--suffix", type=str, default="",
                        help="后缀代码")
    parser.add_argument("--max-tokens", type=int, default=50,
                        help="最大补全 tokens")
    parser.add_argument("--temperature", type=float, default=0.6,
                        help="温度")
    parser.add_argument("--top-k", type=int, default=30,
                        help="Top-K")
    parser.add_argument("--cpu", action="store_true",
                        help="使用 CPU")

    args = parser.parse_args()

    # 模型路径
    if args.ckpt is None:
        for name in ['mini-gpt-code.pt', 'mini-gpt-best.pt', 'mini-gpt-final.pt']:
            path = os.path.join(os.path.dirname(__file__), name)
            if os.path.exists(path):
                args.ckpt = path
                break

    if not args.ckpt or not os.path.exists(args.ckpt):
        print("[ERROR] No model found. Train a model first with train.py")
        print("  Note: For best results, fine-tune on code data with FIM format.")
        sys.exit(1)

    device = 'cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
    print(f"[DEVICE] {device.upper()}")

    model, encode, decode, config = load_model_and_tokenizer(args.ckpt, device)

    if args.mode == "interactive":
        interactive_complete(model, encode, decode, config, args)
    else:
        completion = complete_code(
            model, encode, decode, args.prefix, args.suffix,
            max_tokens=args.max_tokens, temperature=args.temperature,
            top_k=args.top_k, device=device,
        )
        print(completion)
