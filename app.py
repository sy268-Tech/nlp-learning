"""
MiniGPT — 智能对话大模型工具

用法:
  python app.py train          # 训练模型
  python app.py chat           # 交互式聊天
  python app.py generate       # 文本生成
  python app.py benchmark      # 性能测试
  python app.py info           # 查看硬件信息

示例:
  python app.py train --arch modern --tokenizer bpe --max-iters 5000
  python app.py chat --system "你是一个有用的助手"
  python app.py generate "今天天气真好，" --max-tokens 200 --temperature 0.9
"""

import os
import sys

# 确保 mini-gpt 可导入
BASE = os.path.dirname(os.path.abspath(__file__))
MINI_GPT = os.path.join(BASE, 'mini-gpt')
sys.path.insert(0, MINI_GPT)

# ═════════════════════════════════════════════════════════════
# 硬件检测（所有子命令共用）
# ═════════════════════════════════════════════════════════════

import torch


def show_hardware_info():
    """显示硬件信息"""
    print("=" * 60)
    print("  硬件信息")
    print("=" * 60)

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0

    if n_gpus > 0:
        print(f"  GPU 数量: {n_gpus}")
        for i in range(n_gpus):
            name = torch.cuda.get_device_name(i)
            vram = torch.cuda.get_device_properties(i).total_mem / 1024**3
            print(f"    GPU {i}: {name}  ({vram:.1f} GB)")
        total_vram = sum(torch.cuda.get_device_properties(i).total_mem
                        for i in range(n_gpus)) / 1024**3
        print(f"  总显存:   {total_vram:.1f} GB")
        bf16 = "支持" if torch.cuda.is_bf16_supported() else "不支持"
        print(f"  bfloat16:  {bf16}")
        print(f"  训练加速:  AMP 混合精度 + {'DataParallel' if n_gpus > 1 else '单卡'}")
    else:
        cpu_count = os.cpu_count()
        print(f"  CPU 核心: {cpu_count}")
        print(f"  GPU:      未检测到")
        print(f"  训练加速:  仅 CPU")
        print(f"  提示:     若你有 NVIDIA 显卡，请安装 CUDA 版 PyTorch")
        print(f"            pip install torch --index-url https://download.pytorch.org/whl/cu121")

    print(f"  PyTorch:  {torch.__version__}")
    print(f"  Python:   {sys.version.split()[0]}")
    print("=" * 60)


# ═════════════════════════════════════════════════════════════
# 模型加载（共用）
# ═════════════════════════════════════════════════════════════


def load_model_from_checkpoint(ckpt_path=None, device=None):
    """
    加载训练好的模型

    Args:
        ckpt_path: checkpoint 路径，None 则自动搜索
        device:    设备，None 则自动选择

    Returns:
        (model, encode, decode, config)
    """
    from model import MiniGPT
    from config import GPTConfig

    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 自动搜索 checkpoint
    if ckpt_path is None:
        search_dirs = [MINI_GPT, BASE]
        search_names = ['mini-gpt-chinese-chat.pt', 'mini-gpt-final.pt',
                       'mini-gpt-chat.pt', 'mini-gpt-best.pt']
        for d in search_dirs:
            for name in search_names:
                p = os.path.join(d, name)
                if os.path.exists(p):
                    ckpt_path = p
                    break
            if ckpt_path:
                break

    if ckpt_path is None or not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            "找不到模型文件。请先运行: python app.py train"
        )

    print(f"加载模型: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    config = ckpt.get('config', GPTConfig())

    # Tokenizer
    tokenizer_type = ckpt.get('tokenizer_type', 'char')
    if tokenizer_type == 'bpe':
        from tokenizer import BPETokenizer
        tp = ckpt.get('tokenizer_path') or os.path.join(
            MINI_GPT, 'data', 'tokenizer', 'tokenizer.json')
        tok = BPETokenizer(tp)
        encode = lambda s: tok.encode(s)
        decode = lambda ids: tok.safe_decode(ids)
        print(f"  分词器: BPE (词表 {tok.vocab_size})")
    elif tokenizer_type == 'jieba':
        from chinese_tokenizer import JiebaBPETokenizer
        tp = ckpt.get('tokenizer_path') or os.path.join(
            MINI_GPT, 'data', 'tokenizer', 'tokenizer.json')
        tok = JiebaBPETokenizer(tp)
        encode = lambda s: tok.encode(s)
        decode = lambda ids: tok.safe_decode(ids)
        print(f"  分词器: jieba+BPE (词表 {tok.vocab_size})")
    else:
        stoi, itos = ckpt['stoi'], ckpt['itos']
        encode = lambda s: [stoi.get(c, 0) for c in s]
        decode = lambda ids: ''.join([itos.get(i, '?') for i in ids])
        print(f"  分词器: 字符级 (词表 {len(stoi)})")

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

    n = sum(p.numel() for p in model.parameters())
    feat = []
    if config.use_rope: feat.append("RoPE")
    if config.use_swiglu: feat.append("SwiGLU")
    if config.use_rms_norm: feat.append("RMSNorm")
    if config.use_kv_cache: feat.append("KV缓存")

    print(f"  参数量:   {n/1e6:.1f}M")
    print(f"  架构:     {' + '.join(feat) if feat else 'GPT-2 基础'}")
    print(f"  设备:     {device.upper()}")
    print()

    return model, encode, decode, config, banned_tokens


# ═════════════════════════════════════════════════════════════
# 命令: train — 训练模型
# ═════════════════════════════════════════════════════════════

def cmd_train(args):
    """训练模型"""
    show_hardware_info()

    # 将参数转发给 train.py 的主逻辑
    import subprocess
    script = os.path.join(MINI_GPT, 'train.py')

    cmd = [sys.executable, script]
    # 透传所有参数
    arg_map = {
        'arch': '--arch',
        'tokenizer': '--tokenizer',
        'max_iters': '--max-iters',
        'batch_size': '--batch-size',
        'block_size': '--block-size',
        'lr': '--lr',
        'grad_accum': '--grad-accum',
        'compile': '--compile',
        'no_amp': '--no-amp',
    }
    for attr, flag in arg_map.items():
        val = getattr(args, attr, None)
        if val is True:
            cmd.append(flag)
        elif val is not None and val is not False:
            cmd.extend([flag, str(val)])

    print(f"执行: {' '.join(cmd)}\n")
    result = subprocess.run(cmd)
    return result.returncode


# ═════════════════════════════════════════════════════════════
# 命令: generate — 文本生成
# ═════════════════════════════════════════════════════════════

def cmd_generate(args):
    """文本生成"""
    import torch.nn.functional as F

    model, encode, decode, config, banned_tokens = load_model_from_checkpoint(
        ckpt_path=args.ckpt,
        device=args.device,
    )

    device = next(model.parameters()).device
    prompt = args.prompt
    use_cache = not args.no_cache

    print(f"生成配置: temp={args.temperature}  top_k={args.top_k}  "
          f"max_tokens={args.max_tokens}  缓存={'开' if use_cache else '关'}")
    print(f"Prompt: {prompt!r}")
    print("-" * 55)

    # 编码
    ids = torch.tensor([encode(prompt)], dtype=torch.long, device=device)

    import time
    start = time.time()
    out_ids = model.generate(ids, max_new_tokens=args.max_tokens,
                             temperature=args.temperature, top_k=args.top_k,
                             use_cache=use_cache, banned_tokens=banned_tokens)
    elapsed = time.time() - start

    result = decode(out_ids[0].tolist())
    print(result)
    print("-" * 55)
    tps = args.max_tokens / elapsed if elapsed > 0 else 0
    print(f"速度: {tps:.1f} tokens/秒  |  耗时: {elapsed:.1f}秒  "
          f"|  总输出: {len(result)} 字符")


# ═════════════════════════════════════════════════════════════
# 命令: chat — 聊天机器人
# ═════════════════════════════════════════════════════════════

def cmd_chat(args):
    """交互式智能对话"""
    import torch.nn.functional as F

    model, encode, decode, config, banned_tokens = load_model_from_checkpoint(
        ckpt_path=args.ckpt,
    )

    device = next(model.parameters()).device
    use_cache = not args.no_cache

    system_prompt = args.system
    temperature = args.temperature
    top_k = args.top_k
    max_tokens = args.max_tokens
    max_history = args.max_history

    # 对话格式（中英文自适应）
    # 检测系统提示词语言
    has_chinese = any('一' <= c <= '鿿' for c in system_prompt)
    if has_chinese:
        CONV = """系统: {system}
用户: {user}
助手:"""
    else:
        CONV = """System: {system}
User: {user}
Assistant:"""

    def build_prompt(system, history, user_input, max_turns=5):
        recent = history[-max_turns:] if len(history) > max_turns else history
        hist_text = ""
        if has_chinese:
            for u, b in recent:
                hist_text += f"用户: {u}\n助手: {b}\n"
        else:
            for u, b in recent:
                hist_text += f"User: {u}\nAssistant: {b}\n"
        return CONV.format(
            system=system,
            user=hist_text + (f"用户: {user_input}" if has_chinese else f"User: {user_input}"),
        )

    history = []

    print("=" * 60)
    print("  🤖 MiniGPT 智能对话")
    print(f"  系统提示: {system_prompt[:40]}...")
    print(f"  参数: temp={temperature}  top_k={top_k}  "
          f"max_tokens={max_tokens}  历史={max_history}轮")
    print("=" * 60)
    print("  命令: /quit 退出  /clear 清历史  "
          "/system xxx 改提示词")
    print("        temp=0.9  topk=60  len=200")
    print("=" * 60 + "\n")

    while True:
        try:
            user_input = input("你> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见!")
            break

        if not user_input:
            continue
        if user_input == '/quit':
            print("再见!")
            break
        if user_input == '/clear':
            history = []
            model.clear_kv_cache()
            print("对话历史已清除。")
            continue
        if user_input.startswith('/system '):
            system_prompt = user_input[8:].strip()
            print(f"系统提示已更新。")
            continue
        if user_input.startswith('temp='):
            temperature = float(user_input.split('=')[1])
            print(f"温度 = {temperature}")
            continue
        if user_input.startswith('topk='):
            top_k = int(user_input.split('=')[1])
            print(f"Top-K = {top_k}")
            continue
        if user_input.startswith('len='):
            max_tokens = int(user_input.split('=')[1])
            print(f"最大长度 = {max_tokens}")
            continue

        # 构建 prompt
        prompt = build_prompt(system_prompt, history, user_input, max_history)

        # 编码
        ids = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
        prompt_len = ids.size(1)

        # 生成回复
        import time
        sys.stdout.write("🤖 助手> ")
        sys.stdout.flush()

        model.clear_kv_cache()
        start_time = time.time()
        generated_ids = []
        prev_decoded = ""  # 上次已打印的解码文本

        for step in range(max_tokens):
            if use_cache:
                if step == 0:
                    logits, _ = model(ids, use_cache=True, start_pos=0)
                else:
                    logits, _ = model(ids[:, -1:], use_cache=True,
                                     start_pos=prompt_len + step - 1)
            else:
                idx_cond = ids if ids.size(1) <= config.block_size \
                               else ids[:, -config.block_size:]
                logits, _ = model(idx_cond)

            logits = logits[:, -1, :] / temperature

            # 屏蔽垃圾 token
            if banned_tokens is not None:
                logits[:, banned_tokens] = float('-inf')

            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')

            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            ids = torch.cat([ids, next_id], dim=1)
            generated_ids.append(next_id.item())

            # 批量解码后增量输出，避免 ByteLevel BPE 逐 token 乱码
            current_decoded = decode(generated_ids)
            new_text = current_decoded[len(prev_decoded):]
            if new_text:
                sys.stdout.write(new_text)
                sys.stdout.flush()
            prev_decoded = current_decoded

        model.clear_kv_cache()
        elapsed = time.time() - start_time

        response = decode(generated_ids)
        tps = len(generated_ids) / elapsed if elapsed > 0 else 0
        print(f"\n  ({tps:.0f} tok/s)")

        history.append((user_input, response))


# ═════════════════════════════════════════════════════════════
# 命令: benchmark — 性能基准测试
# ═════════════════════════════════════════════════════════════

def cmd_benchmark(args):
    """性能测试：对比不同配置下的生成速度"""
    model, encode, decode, config, banned_tokens = load_model_from_checkpoint(
        ckpt_path=args.ckpt,
    )

    device = next(model.parameters()).device
    prompt = args.prompt or "\n"
    tokens = args.max_tokens

    print("=" * 60)
    print("  性能基准测试")
    print(f"  设备: {device.upper()}")
    print(f"  Prompt: {prompt!r}")
    print(f"  生成 token 数: {tokens}")
    print("=" * 60)

    results = []

    # 测试 1: 不使用缓存
    print("\n[1] 不使用 KV 缓存...")
    import time
    ids = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
    start = time.time()
    model.generate(ids, max_new_tokens=tokens, temperature=1.0,
                   top_k=40, use_cache=False, banned_tokens=banned_tokens)
    t1 = time.time() - start
    tps1 = tokens / t1 if t1 > 0 else 0
    print(f"    耗时: {t1:.1f}秒  |  速度: {tps1:.1f} tok/s")
    results.append(("无缓存", t1, tps1))

    # 测试 2: 使用缓存
    print("[2] 使用 KV 缓存...")
    ids = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
    start = time.time()
    model.generate(ids, max_new_tokens=tokens, temperature=1.0,
                   top_k=40, use_cache=True, banned_tokens=banned_tokens)
    t2 = time.time() - start
    tps2 = tokens / t2 if t2 > 0 else 0
    print(f"    耗时: {t2:.1f}秒  |  速度: {tps2:.1f} tok/s")
    results.append(("KV缓存", t2, tps2))

    # 测试 3: 不同温度（固定缓存）
    temps = [0.6, 0.8, 1.0, 1.2]
    for temp in temps:
        print(f"[3] 温度={temp} (有缓存)...")
        ids = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
        start = time.time()
        model.generate(ids, max_new_tokens=tokens, temperature=temp,
                       top_k=40, use_cache=True, banned_tokens=banned_tokens)
        t = time.time() - start
        tps = tokens / t if t > 0 else 0
        print(f"    耗时: {t:.1f}秒  |  速度: {tps:.1f} tok/s")
        results.append((f"温度={temp}", t, tps))

    # 汇总
    print("\n" + "=" * 60)
    print("  测试结果汇总")
    print("=" * 60)
    print(f"  {'配置':<20} {'耗时(秒)':<12} {'速度(tok/s)':<15}")
    print("  " + "-" * 45)
    for name, t, tps in results:
        print(f"  {name:<20} {t:<12.1f} {tps:<15.1f}")
    print("=" * 60)

    if tps2 > tps1 and tps1 > 0:
        speedup = tps2 / tps1
        print(f"  KV 缓存加速比: {speedup:.1f}x")
    print()


# ═════════════════════════════════════════════════════════════
# 入口
# ═════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="MiniGPT — 智能对话大模型工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python app.py train --arch modern --tokenizer bpe --max-iters 5000
  python app.py chat --system "你是一个有用的助手"
  python app.py generate "今天天气真好，"
  python app.py benchmark
  python app.py info
        """,
    )

    sub = parser.add_subparsers(dest='command', help='子命令')

    # ── train ──────────────────────────────────────────
    p_train = sub.add_parser('train', help='训练模型')
    p_train.add_argument('--arch', default='modern',
                         choices=['baseline', 'modern', 'chatbot'],
                         help='架构 (默认: modern)')
    p_train.add_argument('--tokenizer', default='bpe',
                         choices=['char', 'bpe'],
                         help='分词器 (默认: bpe)')
    p_train.add_argument('--max-iters', type=int, default=3000,
                         help='训练步数 (默认: 3000)')
    p_train.add_argument('--batch-size', type=int, default=32,
                         help='批次大小 (默认: 32)')
    p_train.add_argument('--block-size', type=int, default=128,
                         help='上下文长度 (默认: 128)')
    p_train.add_argument('--lr', type=float, default=3e-4,
                         help='学习率 (默认: 3e-4)')
    p_train.add_argument('--grad-accum', type=int, default=1,
                         help='梯度累积步数')
    p_train.add_argument('--compile', action='store_true',
                         help='开启 torch.compile')
    p_train.add_argument('--no-amp', action='store_true',
                         help='关闭混合精度')

    # ── generate ───────────────────────────────────────
    p_gen = sub.add_parser('generate', help='文本生成')
    p_gen.add_argument('prompt', nargs='?', default='\n',
                       help='起始文本')
    p_gen.add_argument('--ckpt', default=None, help='模型路径')
    p_gen.add_argument('--device', default=None, help='设备')
    p_gen.add_argument('--max-tokens', type=int, default=200,
                       help='最大生成长度')
    p_gen.add_argument('--temperature', type=float, default=0.8,
                       help='温度')
    p_gen.add_argument('--top-k', type=int, default=40,
                       help='Top-K 采样')
    p_gen.add_argument('--no-cache', action='store_true',
                       help='禁用 KV 缓存')
    p_gen.add_argument('--interactive', '-i', action='store_true',
                       help='交互模式')

    # ── chat ───────────────────────────────────────────
    p_chat = sub.add_parser('chat', help='智能对话机器人')
    p_chat.add_argument('--ckpt', default=None, help='模型路径')
    p_chat.add_argument('--system', default='你是一个有用的、无害的、诚实的助手。',
                        help='系统提示词')
    p_chat.add_argument('--temperature', type=float, default=0.8,
                        help='温度')
    p_chat.add_argument('--top-k', type=int, default=40,
                        help='Top-K')
    p_chat.add_argument('--max-tokens', type=int, default=150,
                        help='回复最大长度')
    p_chat.add_argument('--max-history', type=int, default=5,
                        help='保留对话轮数')
    p_chat.add_argument('--no-cache', action='store_true',
                        help='禁用 KV 缓存')

    # ── benchmark ──────────────────────────────────────
    p_bench = sub.add_parser('benchmark', help='性能测试')
    p_bench.add_argument('--ckpt', default=None, help='模型路径')
    p_bench.add_argument('--prompt', default='\n', help='测试文本')
    p_bench.add_argument('--max-tokens', type=int, default=200,
                         help='生成长度')

    # ── info ───────────────────────────────────────────
    p_info = sub.add_parser('info', help='查看硬件信息')

    args = parser.parse_args()

    # ── 执行子命令 ─────────────────────────────────────
    if args.command == 'train':
        sys.exit(cmd_train(args))
    elif args.command == 'generate':
        cmd_generate(args)
    elif args.command == 'chat':
        cmd_chat(args)
    elif args.command == 'benchmark':
        cmd_benchmark(args)
    elif args.command == 'info':
        show_hardware_info()
    else:
        parser.print_help()
        print("\n提示: 输入子命令，例如 python app.py train")
