"""
generate.py
━━━━━━━━━━━━━━━━━━━━━━━━
加载训练好的 MiniGPT 模型，交互式或批量生成文本

用法:
  cd F:/cluade/nlp-learning
  source venv/Scripts/activate

  # 原始模型生成
  python mini-gpt/generate.py --prompt "ROMEO:" --max_tokens 200

  # 交互模式
  python mini-gpt/generate.py --interactive

  # 启用 KV Cache 加速（对长文本效果明显）
  python mini-gpt/generate.py --prompt "JULIET:" --cache --max_tokens 500

  # 调高温度看随机性
  python mini-gpt/generate.py --prompt "JULIET:" --temperature 1.2 --top_k 100

  # 使用现代化架构预设
  python mini-gpt/generate.py --arch modern --prompt "ROMEO:"

  # 对比缓存 vs 非缓存速度
  python mini-gpt/generate.py --prompt "TO BE OR NOT TO BE:" --benchmark
"""

import argparse
import sys
import time
import os
import torch
import torch.nn.functional as F
from model import MiniGPT
from config import GPTConfig


def load_model(ckpt_path: str, device: str = 'cpu'):
    """加载保存的模型"""
    print(f"加载模型: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    # 兼容旧 checkpoint（config 在 model.py 中）
    if 'config' in ckpt:
        config = ckpt['config']
    else:
        config = GPTConfig(
            vocab_size=ckpt.get('vocab_size', 65),
            block_size=ckpt.get('block_size', 256),
        )

    # 判断 tokenizer 类型
    tokenizer_type = ckpt.get('tokenizer_type', 'char')

    if tokenizer_type == 'bpe':
        # ── BPE Tokenizer ──
        import sys as _sys
        tokenizer_path = ckpt.get('tokenizer_path')
        if tokenizer_path is None:
            tokenizer_path = os.path.join(os.path.dirname(__file__),
                                         'data', 'tokenizer', 'tokenizer.json')
        if not os.path.exists(tokenizer_path):
            print(f"[ERROR] BPE tokenizer not found: {tokenizer_path}")
            _sys.exit(1)
        from tokenizer import BPETokenizer
        tok = BPETokenizer(tokenizer_path)
        encode = lambda s: tok.encode(s)
        decode = lambda ids: tok.safe_decode(ids)
        print(f"  Tokenizer: BPE (vocab={tok.vocab_size})")
    elif tokenizer_type == 'jieba':
        # ── jieba + BPE Tokenizer ──
        import sys as _sys
        tokenizer_path = ckpt.get('tokenizer_path')
        if tokenizer_path is None:
            tokenizer_path = os.path.join(os.path.dirname(__file__),
                                         'data', 'tokenizer', 'tokenizer.json')
        if not os.path.exists(tokenizer_path):
            print(f"[ERROR] tokenizer not found: {tokenizer_path}")
            _sys.exit(1)
        from chinese_tokenizer import JiebaBPETokenizer
        tok = JiebaBPETokenizer(tokenizer_path)
        encode = lambda s: tok.encode(s)
        decode = lambda ids: tok.safe_decode(ids)
        print(f"  Tokenizer: jieba+BPE (vocab={tok.vocab_size})")
    else:
        # ── 字符级 Tokenizer ──
        stoi = ckpt['stoi']
        itos = ckpt['itos']
        encode = lambda s: [stoi[c] for c in s]
        decode = lambda ids: ''.join([itos[i] for i in ids])
        print(f"  Tokenizer: char-level (vocab={len(stoi)})")

    model = MiniGPT(config).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    # 构建垃圾 token 掩码（ByteLevel BPE 中单独解码为 � 的 token）
    banned_tokens = None
    if tokenizer_type in ('bpe', 'jieba'):
        is_junk = tok.build_junk_token_mask()
        banned_tokens = torch.tensor(is_junk, device=device)
        n_junk = sum(is_junk)
        if n_junk > 0:
            print(f"  Token 过滤: 屏蔽 {n_junk} 个垃圾 token (�)")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  参数量:   {n_params/1e6:.1f}M")
    print(f"  词表大小: {config.vocab_size}")
    print(f"  最大长度: {config.block_size}")
    if config.use_rope:
        print(f"  架构:     RoPE + {'RMSNorm' if config.use_rms_norm else 'LayerNorm'} "
              f"+ {'SwiGLU' if config.use_swiglu else 'GELU'}")

    return model, encode, decode, banned_tokens


def generate(model, encode, decode, prompt: str, max_tokens: int,
             temperature: float = 0.8, top_k: int = 40,
             device: str = 'cpu', use_cache: bool = False,
             banned_tokens=None) -> tuple[str, float]:
    """
    生成文本

    Returns:
        (generated_text, tokens_per_second)
    """
    ids = torch.tensor([encode(prompt)], dtype=torch.long, device=device)

    start_time = time.time()
    out_ids = model.generate(ids, max_new_tokens=max_tokens,
                             temperature=temperature, top_k=top_k,
                             use_cache=use_cache, banned_tokens=banned_tokens)
    elapsed = time.time() - start_time

    text = decode(out_ids[0].tolist())
    tps = max_tokens / elapsed if elapsed > 0 else float('inf')
    return text, tps


def interactive_generate(model, encode, decode, device: str = 'cpu', banned_tokens=None):
    """交互式生成"""
    print("\n" + "=" * 60)
    print("  [MODE] MiniGPT Interactive Generation")
    print("  输入 prompt 回车生成，输入 'quit' 退出")
    print("  命令: temp=X  topk=X  len=X  cache  nocache  benchmark")
    print("=" * 60 + "\n")

    temperature = 0.8
    top_k = 40
    max_tokens = 150
    use_cache = model.config.use_kv_cache

    while True:
        try:
            user_input = input("\nPrompt> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input.lower() == 'quit':
            print("Goodbye!")
            break
        if user_input.startswith('temp='):
            temperature = float(user_input.split('=')[1])
            print(f"  [OK] temperature = {temperature}")
            continue
        if user_input.startswith('topk='):
            top_k = int(user_input.split('=')[1])
            print(f"  [OK] top_k = {top_k}")
            continue
        if user_input.startswith('len='):
            max_tokens = int(user_input.split('=')[1])
            print(f"  [OK] max_tokens = {max_tokens}")
            continue
        if user_input == 'cache':
            use_cache = True
            print(f"  [OK] KV Cache ENABLED")
            continue
        if user_input == 'nocache':
            use_cache = False
            print(f"  [OK] KV Cache DISABLED")
            continue
        if user_input == 'benchmark':
            print(f"\n  Running benchmark...")
            # 对比 cached vs naive
            prompt = "\n"
            _, tps_cache = generate(model, encode, decode, prompt, max_tokens=100,
                                    temperature=temperature, top_k=top_k,
                                    device=device, use_cache=True,
                                    banned_tokens=banned_tokens)
            _, tps_naive = generate(model, encode, decode, prompt, max_tokens=100,
                                    temperature=temperature, top_k=top_k,
                                    device=device, use_cache=False,
                                    banned_tokens=banned_tokens)
            print(f"  With KV Cache:    {tps_cache:.1f} tokens/sec")
            print(f"  Without KV Cache: {tps_naive:.1f} tokens/sec")
            speedup = tps_cache / tps_naive if tps_naive > 0 else float('inf')
            print(f"  Speedup:          {speedup:.1f}x")
            continue

        cache_label = "[cache]" if use_cache else "[naive]"
        print(f"  {cache_label} (temp={temperature}, top_k={top_k}, len={max_tokens})")
        print(f"  {'─' * 50}")
        result, tps = generate(model, encode, decode, user_input,
                               max_tokens=max_tokens, temperature=temperature,
                               top_k=top_k, device=device, use_cache=use_cache,
                               banned_tokens=banned_tokens)
        print(f"  {result}")
        print(f"  {'─' * 50}")
        print(f"  Speed: {tps:.1f} tokens/sec")


# ═════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MiniGPT Text Generation")
    parser.add_argument("--ckpt", type=str, default=None,
                        help="模型路径 (默认: mini-gpt-final.pt, 无则 mini-gpt-best.pt)")
    parser.add_argument("--prompt", type=str, default="\n",
                        help="起始 prompt")
    parser.add_argument("--max_tokens", type=int, default=200,
                        help="最大生成长度")
    parser.add_argument("--temperature", type=float, default=0.8,
                        help="温度 (低=保守, 高=随机)")
    parser.add_argument("--top_k", type=int, default=40,
                        help="Top-K 采样范围")
    parser.add_argument("--interactive", "-i", action="store_true",
                        help="交互模式")
    parser.add_argument("--cpu", action="store_true",
                        help="强制使用 CPU")
    parser.add_argument("--cache", action="store_true",
                        help="启用 KV Cache（加速长文本生成）")
    parser.add_argument("--no-cache", action="store_true",
                        help="禁用 KV Cache（即使模型支持）")
    parser.add_argument("--arch", type=str, default=None,
                        choices=["baseline", "modern", "chatbot"],
                        help="架构预设 (覆盖 checkpoint config)")
    parser.add_argument("--benchmark", action="store_true",
                        help="对比缓存 vs 非缓存生成速度")

    args = parser.parse_args()

    # 选择设备
    device = 'cpu' if args.cpu or not torch.cuda.is_available() else 'cuda'
    print(f"[DEVICE] {device.upper()}")

    # 加载模型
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
        print(f"[ERROR] Model file not found: {args.ckpt}")
        print(f"   请先运行 train.py 训练模型")
        sys.exit(1)

    model, encode, decode, banned_tokens = load_model(args.ckpt, device)

    # 决定是否使用 KV Cache
    use_cache = model.config.use_kv_cache
    if args.cache:
        use_cache = True
    if args.no_cache:
        use_cache = False

    if args.benchmark:
        print(f"\n[Benchmark] Comparing KV Cache vs Naive generation")
        print(f"{'─' * 55}")

        _, tps_cache = generate(model, encode, decode, args.prompt,
                                max_tokens=args.max_tokens,
                                temperature=args.temperature,
                                top_k=args.top_k,
                                device=device, use_cache=True,
                                banned_tokens=banned_tokens)
        _, tps_naive = generate(model, encode, decode, args.prompt,
                                max_tokens=args.max_tokens,
                                temperature=args.temperature,
                                top_k=args.top_k,
                                device=device, use_cache=False,
                                banned_tokens=banned_tokens)

        print(f"  Max tokens: {args.max_tokens}")
        print(f"  With KV Cache:    {tps_cache:.1f} tokens/sec")
        print(f"  Without KV Cache: {tps_naive:.1f} tokens/sec")
        if tps_naive > 0:
            print(f"  Speedup:          {tps_cache / tps_naive:.1f}x")
        print(f"{'─' * 55}")
        sys.exit(0)

    if args.interactive:
        interactive_generate(model, encode, decode, device, banned_tokens)
    else:
        print(f"\n{'─' * 55}")
        cache_label = "[KV Cache]" if use_cache else "[Naive]"
        print(f"  {cache_label} Prompt: {args.prompt!r}")
        print(f"  Temperature: {args.temperature}  Top-K: {args.top_k}  Max tokens: {args.max_tokens}")
        print(f"{'─' * 55}\n")

        result, tps = generate(model, encode, decode, args.prompt,
                               max_tokens=args.max_tokens,
                               temperature=args.temperature,
                               top_k=args.top_k,
                               device=device, use_cache=use_cache,
                               banned_tokens=banned_tokens)
        print(result)
        print(f"\n{'─' * 55}")
        print(f"  速度: {tps:.1f} tokens/sec  |  共 {len(result)} 字符")
