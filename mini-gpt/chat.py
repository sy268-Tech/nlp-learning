"""
chat.py
━━━━━━━━━━━━━━━━━━━━━━━━
MiniGPT 交互式聊天机器人

特性:
  - 对话模板 + 滑动窗口历史管理
  - 流式输出（逐 token 打印）
  - 可配置 system prompt
  - KV Cache 加速
  - 命令: /quit, /clear, temp=X, topk=X, len=X

对话格式（简化版，BPE tokenizer 直接可用）:
  System: {system_prompt}
  User: {user_message}
  Assistant: {response}

用法:
  python mini-gpt/chat.py
  python mini-gpt/chat.py --system "You are a Shakespearean playwright."
  python mini-gpt/chat.py --temperature 0.9 --top-k 60
  python mini-gpt/chat.py --no-cache
"""

import os
import sys
import time
import argparse
import torch
import torch.nn.functional as F

from model import MiniGPT
from config import GPTConfig


# ═════════════════════════════════════════════════════════════
# 对话模板
# ═════════════════════════════════════════════════════════════

DEFAULT_SYSTEM_PROMPT = "You are a helpful, harmless, and honest assistant."

CONVERSATION_FORMAT = """System: {system}
User: {user}
Assistant:"""


def build_prompt(system_prompt: str, history: list[tuple[str, str]],
                 user_input: str, max_turns: int = 5) -> str:
    """
    构建对话 prompt

    Args:
        system_prompt: 系统提示词
        history:       [(user_msg, bot_msg), ...]
        user_input:    当前用户输入
        max_turns:     最大保留历史轮次

    Returns:
        格式化的 prompt 字符串
    """
    # 保留最近 N 轮
    recent = history[-max_turns:] if len(history) > max_turns else history

    # 拼接历史
    history_text = ""
    for user_msg, bot_msg in recent:
        history_text += f"User: {user_msg}\nAssistant: {bot_msg}\n"

    # 完整 prompt
    return CONVERSATION_FORMAT.format(
        system=system_prompt,
        user=history_text + f"User: {user_input}",
    )


# ═════════════════════════════════════════════════════════════
# 模型加载
# ═════════════════════════════════════════════════════════════

def load_model(ckpt_path: str, device: str = 'cpu'):
    """加载模型 + tokenizer"""
    print(f"Loading model: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    config = ckpt.get('config', GPTConfig())

    # Tokenizer
    tokenizer_type = ckpt.get('tokenizer_type', 'char')
    if tokenizer_type == 'bpe':
        from tokenizer import BPETokenizer
        tokenizer_path = ckpt.get('tokenizer_path')
        if tokenizer_path is None:
            tokenizer_path = os.path.join(os.path.dirname(__file__),
                                         'data', 'tokenizer', 'tokenizer.json')
        tok = BPETokenizer(tokenizer_path)
        encode = lambda s: tok.encode(s)
        decode = lambda ids: tok.safe_decode(ids)
        print(f"  Tokenizer: BPE ({tok.vocab_size})")
    elif tokenizer_type == 'jieba':
        from chinese_tokenizer import JiebaBPETokenizer
        tokenizer_path = ckpt.get('tokenizer_path')
        if tokenizer_path is None:
            tokenizer_path = os.path.join(os.path.dirname(__file__),
                                         'data', 'tokenizer', 'tokenizer.json')
        tok = JiebaBPETokenizer(tokenizer_path)
        encode = lambda s: tok.encode(s)
        decode = lambda ids: tok.safe_decode(ids)
        print(f"  Tokenizer: jieba+BPE ({tok.vocab_size})")
    else:
        stoi = ckpt['stoi']
        itos = ckpt['itos']
        encode = lambda s: [stoi.get(c, 0) for c in s]
        decode = lambda ids: ''.join([itos.get(i, '?') for i in ids])
        print(f"  Tokenizer: char-level ({len(stoi)})")

    model = MiniGPT(config).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    # 构建垃圾 token 掩码
    banned_tokens = None
    if tokenizer_type in ('bpe', 'jieba'):
        is_junk = tok.build_junk_token_mask()
        banned_tokens = torch.tensor(is_junk, device=device)
        n_junk = sum(is_junk)
        if n_junk > 0:
            print(f"  Token 过滤: 屏蔽 {n_junk} 个垃圾 token (�)")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model: {n_params/1e6:.1f}M params, vocab={config.vocab_size}")

    return model, encode, decode, config, banned_tokens


# ═════════════════════════════════════════════════════════════
# 流式生成
# ═════════════════════════════════════════════════════════════

@torch.no_grad()
def chat_generate(model, encode, decode, prompt: str,
                  max_tokens: int = 200, temperature: float = 0.8,
                  top_k: int = 40, use_cache: bool = True,
                  device: str = 'cpu', banned_tokens=None):
    """
    流式生成（逐 token 打印）

    生成 prompt 之后的内容，不重复打印 prompt。
    """
    ids = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
    prompt_len = ids.size(1)

    if use_cache:
        model.clear_kv_cache()

    generated_tokens = []
    prev_decoded = ""

    for step in range(max_tokens):
        if use_cache:
            if step == 0:
                # Prefill: process full prompt
                logits, _ = model(ids, use_cache=True, start_pos=0)
            else:
                # Decode: last token only
                logits, _ = model(ids[:, -1:], use_cache=True,
                                 start_pos=prompt_len + step - 1)
        else:
            # Naive: full forward each step
            idx_cond = ids if ids.size(1) <= model.config.block_size \
                           else ids[:, -model.config.block_size:]
            logits, _ = model(idx_cond)

        # 只看最后一个位置
        logits = logits[:, -1, :] / temperature

        # 屏蔽垃圾 token（ByteLevel BPE 中单独解码为 � 的项）
        if banned_tokens is not None:
            logits[:, banned_tokens] = float('-inf')

        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float('-inf')

        probs = F.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)

        ids = torch.cat([ids, next_id], dim=1)
        generated_tokens.append(next_id.item())

        # 批量解码后增量输出，避免 ByteLevel BPE 逐 token 乱码
        current_decoded = decode(generated_tokens)
        new_text = current_decoded[len(prev_decoded):]
        if new_text:
            sys.stdout.write(new_text)
            sys.stdout.flush()
        prev_decoded = current_decoded

    if use_cache:
        model.clear_kv_cache()

    # 返回生成的文本
    return decode(generated_tokens)


# ═════════════════════════════════════════════════════════════
# 交互主循环
# ═════════════════════════════════════════════════════════════

def run_chat(model, encode, decode, config, args, banned_tokens=None):
    """交互式聊天主循环"""
    system_prompt = args.system
    temperature = args.temperature
    top_k = args.top_k
    max_tokens = args.max_tokens
    use_cache = not args.no_cache
    max_history = args.max_history
    device = 'cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'

    history: list[tuple[str, str]] = []

    print("\n" + "=" * 60)
    print("  MiniGPT Chatbot")
    print(f"  System: {system_prompt[:50]}...")
    print(f"  Temp: {temperature}  Top-K: {top_k}  Max: {max_tokens}")
    print(f"  History: {max_history} turns  |  Cache: {'ON' if use_cache else 'OFF'}")
    print("=" * 60)
    print("  Commands:")
    print("    /quit   - 退出")
    print("    /clear  - 清除对话历史")
    print("    /system <text> - 修改 system prompt")
    print("    temp=X  - 设置温度")
    print("    topk=X  - 设置 Top-K")
    print("    len=X   - 设置最大生成长度")
    print("    cache   - 启用 KV Cache")
    print("    nocache - 禁用 KV Cache")
    print("=" * 60 + "\n")

    while True:
        try:
            user_input = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_input:
            continue

        # ── 命令处理 ──
        if user_input.lower() == '/quit':
            print("Bye!")
            break
        if user_input.lower() == '/clear':
            history = []
            model.clear_kv_cache()
            print("[OK] History cleared.")
            continue
        if user_input.startswith('/system '):
            system_prompt = user_input[8:].strip()
            print(f"[OK] System prompt updated.")
            continue
        if user_input.startswith('temp='):
            temperature = float(user_input.split('=')[1])
            print(f"[OK] Temperature = {temperature}")
            continue
        if user_input.startswith('topk='):
            top_k = int(user_input.split('=')[1])
            print(f"[OK] Top-K = {top_k}")
            continue
        if user_input.startswith('len='):
            max_tokens = int(user_input.split('=')[1])
            print(f"[OK] Max tokens = {max_tokens}")
            continue
        if user_input == 'cache':
            use_cache = True
            print("[OK] KV Cache ON")
            continue
        if user_input == 'nocache':
            use_cache = False
            print("[OK] KV Cache OFF")
            continue

        # ── 生成回复 ──
        prompt = build_prompt(system_prompt, history, user_input, max_history)

        # 打印 Assistant 标签
        sys.stdout.write("Bot> ")
        sys.stdout.flush()

        start_time = time.time()
        response = chat_generate(
            model, encode, decode, prompt,
            max_tokens=max_tokens, temperature=temperature,
            top_k=top_k, use_cache=use_cache, device=device,
            banned_tokens=banned_tokens,
        )
        elapsed = time.time() - start_time

        tps = len(encode(response)) / elapsed if elapsed > 0 else 0
        print(f"\n  ({tps:.0f} tok/s)")

        history.append((user_input, response))


# ═════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MiniGPT Chatbot")
    parser.add_argument("--ckpt", type=str, default=None,
                        help="模型路径 (默认: mini-gpt-best.pt)")
    parser.add_argument("--system", type=str, default=DEFAULT_SYSTEM_PROMPT,
                        help="System prompt")
    parser.add_argument("--temperature", type=float, default=0.8,
                        help="温度")
    parser.add_argument("--top-k", type=int, default=40,
                        help="Top-K 采样")
    parser.add_argument("--max-tokens", type=int, default=150,
                        help="每次回复最大 tokens")
    parser.add_argument("--max-history", type=int, default=5,
                        help="最大保留历史轮次")
    parser.add_argument("--no-cache", action="store_true",
                        help="禁用 KV Cache")
    parser.add_argument("--cpu", action="store_true",
                        help="强制使用 CPU")

    args = parser.parse_args()

    # 模型路径
    if args.ckpt is None:
        default_ckpt = os.path.join(os.path.dirname(__file__), 'mini-gpt-chinese-chat.pt')
        if not os.path.exists(default_ckpt):
            default_ckpt = os.path.join(os.path.dirname(__file__), 'mini-gpt-final.pt')
        if not os.path.exists(default_ckpt):
            default_ckpt = os.path.join(os.path.dirname(__file__), 'mini-gpt-chat.pt')
        if not os.path.exists(default_ckpt):
            default_ckpt = os.path.join(os.path.dirname(__file__), 'mini-gpt-best.pt')
        args.ckpt = default_ckpt

    if not os.path.exists(args.ckpt):
        print(f"[ERROR] No model found at {args.ckpt}")
        print(f"  Run train.py first to train a model.")
        sys.exit(1)

    device = 'cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
    print(f"[DEVICE] {device.upper()}")

    model, encode, decode, config, banned_tokens = load_model(args.ckpt, device)
    run_chat(model, encode, decode, config, args, banned_tokens)
