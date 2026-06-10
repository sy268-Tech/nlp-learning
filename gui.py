"""
MiniGPT 可视化界面 v3 — 智能对话版

用法: python gui.py  →  浏览器打开 http://127.0.0.1:7860

支持中英文对话模型自动检测与加载。
"""

import os, sys, time, threading, io

# Windows UTF-8 编码（仅在交互模式下启用，避免 pipe/bg 模式卡死）
if sys.platform == 'win32' and sys.stdout.isatty():
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

BASE = os.path.dirname(os.path.abspath(__file__))
MINI_GPT = os.path.join(BASE, 'mini-gpt')
sys.path.insert(0, MINI_GPT)

import torch
import torch.nn.functional as F
import gradio as gr

# ═════════════════════════════════════════════════════════════
# 全局状态
# ═════════════════════════════════════════════════════════════

_model = None; _encode = None; _decode = None; _config = None; _device = None; _banned_tokens = None
_training = False; _train_logs = []

# ═════════════════════════════════════════════════════════════
# 模型加载
# ═════════════════════════════════════════════════════════════

def load_model(ckpt_path=None):
    global _model, _encode, _decode, _config, _device
    from model import MiniGPT
    from config import GPTConfig

    _device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # 优先搜索对话模型，再搜索通用模型
    if ckpt_path is None or not os.path.exists(str(ckpt_path)):
        search_order = [
            'mini-gpt-chinese-chat.pt',   # 中文对话模型（优先，最新训练）
            'mini-gpt-chat.pt',           # 英文对话模型
            'mini-gpt-best.pt',           # 通用最佳模型
            'mini-gpt-final.pt',          # 通用最终模型
        ]
        for name in search_order:
            p = os.path.join(MINI_GPT, name)
            if os.path.exists(p):
                ckpt_path = p
                break

    if ckpt_path is None or not os.path.exists(str(ckpt_path)):
        return """### ❌ 未找到模型

请先在「模型训练」Tab 中训练，或运行 `python app.py train`"""

    ckpt = torch.load(ckpt_path, map_location=_device, weights_only=False)
    _config = ckpt.get('config', GPTConfig())

    tt = ckpt.get('tokenizer_type', None)

    # 兼容旧 checkpoint: 根据存储的 keys 自动检测 tokenizer 类型
    if tt is None:
        if 'stoi' in ckpt and 'itos' in ckpt:
            tt = 'char'
        elif 'tokenizer_path' in ckpt or os.path.exists(
            os.path.join(MINI_GPT, 'data', 'tokenizer', 'tokenizer.json')):
            tt = 'bpe'
        else:
            tt = 'char'  # 默认

    if tt == 'jieba':
        from chinese_tokenizer import JiebaBPETokenizer
        tp = ckpt.get('tokenizer_path') or os.path.join(MINI_GPT, 'data', 'tokenizer', 'tokenizer.json')
        if not os.path.exists(tp):
            return "### ❌ BPE 分词器未找到\n\n请先运行 `python mini-gpt/train_tokenizer.py`"
        tok = JiebaBPETokenizer(tp)
        _encode = lambda s: tok.encode(s)
        _decode = lambda ids: tok.safe_decode(ids)
        tok_info = f"Jieba+BPE ({tok.vocab_size:,} 词表)"
        is_chat_model = True
    elif tt == 'bpe':
        from tokenizer import BPETokenizer
        tp = ckpt.get('tokenizer_path') or os.path.join(MINI_GPT, 'data', 'tokenizer', 'tokenizer.json')
        if not os.path.exists(tp):
            return "### ❌ BPE 分词器未找到\n\n请先运行 `python mini-gpt/train_tokenizer.py`"
        tok = BPETokenizer(tp)
        _encode = lambda s: tok.encode(s)
        _decode = lambda ids: tok.safe_decode(ids)
        tok_info = f"BPE ({tok.vocab_size:,} 词表)"
        is_chat_model = True
    else:
        if 'stoi' not in ckpt:
            return "### ❌ 无法识别 tokenizer\n\n请重新训练模型: `python app.py train`"
        stoi, itos = ckpt['stoi'], ckpt['itos']
        _encode = lambda s: [stoi.get(c, 0) for c in s]
        _decode = lambda ids: ''.join([itos.get(i, '?') for i in ids])
        tok_info = f"字符级 ({len(stoi)} 字符，仅英文)"
        is_chat_model = False

    _model = MiniGPT(_config).to(_device)
    _model.load_state_dict(ckpt['model_state_dict'])

    # ── 修复词表不匹配: 模型 vocab > tokenizer vocab ──
    actual_vocab = tok.vocab_size if tt in ('bpe', 'jieba') else _config.vocab_size
    if _config.vocab_size != actual_vocab:
        import torch.nn as nn
        print(f"[FIX] 词表不匹配: 模型={_config.vocab_size} → tokenizer={actual_vocab}, 裁剪模型中...")
        old_weight = _model.lm_head.weight.data  # (old_vocab, n_embd)
        new_weight = old_weight[:actual_vocab, :].clone()
        _model.lm_head = nn.Linear(_config.n_embd, actual_vocab, bias=False).to(_device)
        _model.lm_head.weight.data = new_weight
        _model.transformer.wte = nn.Embedding(actual_vocab, _config.n_embd).to(_device)
        _model.transformer.wte.weight = _model.lm_head.weight  # weight tying
        _config.vocab_size = actual_vocab
        print(f"[FIX] 模型词表已裁剪为 {actual_vocab}")

    _model.eval()

    # 构建垃圾 token 掩码
    global _banned_tokens
    _banned_tokens = None
    if tt in ('bpe', 'jieba'):
        is_junk = tok.build_junk_token_mask()
        _banned_tokens = torch.tensor(is_junk, device=_device)
        n_junk = sum(is_junk)
        if n_junk > 0:
            print(f"  [FILTER] filtered {n_junk} junk tokens")

    n = sum(p.numel() for p in _model.parameters())
    feats = []
    if _config.use_rope: feats.append("RoPE")
    if _config.use_swiglu: feats.append("SwiGLU")
    if _config.use_rms_norm: feats.append("RMSNorm")

    # 检测对话模型（多维度判断）
    ckpt_name = os.path.basename(ckpt_path)
    has_chat_in_name = 'chat' in ckpt_name.lower()
    is_jieba = (tt == 'jieba')

    # 检测训练数据类型
    data_hint = ""
    chat_data_path = os.path.join(MINI_GPT, 'data', 'chat_data.txt')
    chinese_chat_path = os.path.join(MINI_GPT, 'data', 'chinese_chat_data.txt')
    shakespeare_path = os.path.join(MINI_GPT, 'data', 'tinyshakespeare.txt')

    if is_jieba or (has_chat_in_name and tt in ('bpe', 'jieba')):
        # 确认是对话模型
        is_chat_model = True
        if is_jieba or 'chinese' in ckpt_name.lower():
            data_hint = "**中文对话模型** — 支持中英双语问答"
        else:
            data_hint = "**英文对话模型** — 支持英文问答与对话"
    elif is_chat_model and os.path.exists(chat_data_path):
        with open(chat_data_path, 'r', encoding='utf-8') as f:
            first_line = f.readline().strip()
        if first_line.startswith('System:'):
            data_hint = "训练数据为 **英文对话** (Q&A 格式)"
    elif os.path.exists(chinese_chat_path):
        data_hint = "训练数据包含中英双语对话语料"
    elif os.path.exists(shakespeare_path):
        data_hint = "训练数据为 **英文 Shakespeare 剧本**"

    if is_chat_model:
        step_info = f" | 训练步数: {ckpt.get('step', 'N/A')}" if 'step' in ckpt else ""
        hint_text = f"""### ✅ 对话模型就绪

| 项目 | 值 |
|------|-----|
| **参数量** | {n/1e6:.1f}M |
| **分词器** | {tok_info} |
| **架构** | {', '.join(feats) if feats else 'GPT-2 基础'} |
| **上下文** | {_config.block_size} tokens |
| **设备** | {_device.upper()} |
| **模型文件** | `{ckpt_name}`{step_info} |

> 🤖 **{data_hint}**
>
> 前往「💬 智能对话」Tab 开始与 AI 对话！
> 模型已学习对话格式，可以进行多轮问答交互。
"""
    else:
        hint_text = f"""### ⚠️ 文本续写模型

| 项目 | 值 |
|------|-----|
| **参数量** | {n/1e6:.1f}M |
| **分词器** | {tok_info} |
| **架构** | {', '.join(feats) if feats else 'GPT-2 基础'} |
| **上下文** | {_config.block_size} tokens |
| **设备** | {_device.upper()} |
| **文件** | `{os.path.basename(ckpt_path)}` |

> ⚠️ **续写模型：** {data_hint}。
> 模型只会**续写文本**，不是对话 AI。
> 如需对话功能，在「模型训练」Tab 中选择对话数据重新训练。
"""

    return hint_text

# ═════════════════════════════════════════════════════════════
# 硬件信息
# ═════════════════════════════════════════════════════════════

def get_hw():
    lines = []
    ng = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if ng > 0:
        lines.append(f"### 🎮 GPU 加速可用\n")
        for i in range(ng):
            nm = torch.cuda.get_device_name(i)
            vr = torch.cuda.get_device_properties(i).total_memory / 1024**3
            lines.append(f"- GPU {i}: **{nm}** ({vr:.1f} GB)")
        tv = sum(torch.cuda.get_device_properties(i).total_memory for i in range(ng)) / 1024**3
        lines.append(f"- 总显存: **{tv:.1f} GB**")
        lines.append(f"- bfloat16: {'✅ 支持' if torch.cuda.is_bf16_supported() else '❌ 不支持'}")
    else:
        cpu = os.cpu_count()
        lines.append(f"### 💻 CPU 模式\n")
        lines.append(f"- CPU 核心: **{cpu}**")
        lines.append(f"- 若有 NVIDIA 显卡，请安装 CUDA 版 PyTorch 以获得 30x+ 加速")
    lines.append(f"\n- PyTorch: `{torch.__version__}`")
    lines.append(f"- Python: `{sys.version.split()[0]}`")
    if _model is not None:
        n = sum(p.numel() for p in _model.parameters())
        lines.append(f"\n📦 模型: **{n/1e6:.1f}M** 参数 | 设备: **{_device.upper()}**")
    return '\n'.join(lines)

# ═════════════════════════════════════════════════════════════
# 文本生成
# ═════════════════════════════════════════════════════════════

def detect_input_language(text):
    """
    检测输入语言并给出恰当提示。
    返回 (is_supported, warning_message)
    """
    if _config is None: return True, ""
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    total = len(text)
    if total == 0: return True, ""
    non_ascii_ratio = non_ascii / total

    # 字符级 tokenizer: 完全不支持非 ASCII
    if _config.vocab_size <= 100 and non_ascii > 0:
        return False, (
            f"当前使用**字符级英文**分词器，不支持中文。\n\n"
            "**解决方法**：\n"
            "1. `python mini-gpt/train_tokenizer.py --lang bilingual`\n"
            "2. 在「模型训练」Tab 中选择 **分词器=jieba** 重新训练"
        )

    # BPE tokenizer 但模型未在中文数据上训练
    if non_ascii_ratio > 0.3:
        return True, (
            "⚠️ 输入包含中文，但当前模型**可能未在中文数据上训练**。\n\n"
            "如果是英文 Shakespeare 训练的模型，中文回复将是乱码。\n"
            "请用英文输入（如 `ROMEO:` `Hello`），或训练中文模型。"
        )

    return True, ""

def generate_text(prompt, max_tokens, temperature, top_k, use_cache):
    global _model, _encode, _decode, _banned_tokens
    if _model is None:
        load_model()
    if _model is None:
        return "### ❌ 请先加载模型", ""
    if not prompt or not prompt.strip():
        return "### ⚠️ 请输入文本", ""

    # 语言检测
    supported, warning = detect_input_language(prompt)
    if not supported:
        return f"### ⚠️ 输入语言不支持\n\n{warning}", ""

    try:
        ids = torch.tensor([_encode(prompt)], dtype=torch.long, device=_device)
        start = time.time()
        out = _model.generate(ids, max_new_tokens=int(max_tokens),
                             temperature=temperature, top_k=int(top_k),
                             use_cache=use_cache, banned_tokens=_banned_tokens,
                             rep_penalty=1.15)
        elapsed = time.time() - start
        result = _decode(out[0].tolist())
        tps = max_tokens / elapsed if elapsed > 0 else 0
        info = f"⏱ {elapsed:.1f}s | 🚀 {tps:.0f} tok/s | 📝 {len(result)} 字符"
        return result, info
    except Exception as e:
        return f"### ❌ 生成失败\n\n```\n{e}\n```", ""

# ═════════════════════════════════════════════════════════════
# 聊天
# ═════════════════════════════════════════════════════════════

def chat_stream(message, history, system_prompt, temp, topk, max_tok, max_hist):
    global _model, _encode, _decode, _config, _device, _banned_tokens
    if _model is None: load_model()
    if _model is None: yield "请先加载模型（点击上方按钮）"; return

    if not message or not message.strip():
        yield "请输入消息"; return

    supported, warning = detect_input_language(message)
    if not supported:
        yield warning; return

    # 安全转换参数
    try:
        temp = float(temp); topk = int(topk)
        max_tok = int(max_tok); max_hist = int(max_hist)
    except (ValueError, TypeError):
        temp = 0.8; topk = 40; max_tok = 150; max_hist = 5

    # 自动检测对话格式语言
    has_chinese_sys = any('一' <= c <= '鿿' for c in system_prompt)

    # 解析历史消息
    turns = []
    if history and isinstance(history, list):
        for i in range(0, len(history) - 1, 2):
            if i + 1 < len(history):
                u_msg = history[i]
                a_msg = history[i + 1]
                if isinstance(u_msg, dict) and isinstance(a_msg, dict):
                    if u_msg.get("role") == "user" and a_msg.get("role") == "assistant":
                        turns.append((u_msg.get("content", ""), a_msg.get("content", "")))
    recent = turns[-max_hist:] if len(turns) > max_hist else turns

    # 构建 prompt
    if has_chinese_sys:
        hist_text = "".join(f"用户: {u}\n助手: {b}\n" for u, b in recent)
        prompt = f"系统: {system_prompt}\n{hist_text}用户: {message}\n助手:"
        stop_markers = ["\n用户:", "\n系统:", "\nUser:", "\nSystem:"]
    else:
        hist_text = "".join(f"User: {u}\nAssistant: {b}\n" for u, b in recent)
        prompt = f"System: {system_prompt}\n{hist_text}User: {message}\nAssistant:"
        stop_markers = ["\nUser:", "\nSystem:", "\n用户:", "\n系统:"]

    # 编码
    try:
        ids = torch.tensor([_encode(prompt)], dtype=torch.long, device=_device)
    except Exception as e:
        yield f"编码失败: {e}"; return

    # 截断
    if ids.size(1) > _config.block_size:
        ids = ids[:, -_config.block_size:]
    plen = ids.size(1)

    _model.clear_kv_cache()
    generated_ids = []
    generated = ""
    stopped = False
    repeat_window_size = 30  # 最近 30 个 token 内检测重复
    rep_penalty = 1.15       # 重复惩罚系数 (>1 则惩罚)

    try:
        for step in range(max_tok):
            if step == 0:
                logits, _ = _model(ids, use_cache=True, start_pos=0)
            else:
                logits, _ = _model(ids[:, -1:], use_cache=True,
                                   start_pos=plen + step - 1)
            logits = logits[:, -1, :] / temp

            # 屏蔽垃圾 token（ByteLevel BPE 中单独解码为 � 的项）
            if _banned_tokens is not None:
                logits[:, _banned_tokens] = float('-inf')

            # 重复惩罚: 最近窗口中已出现的 token 降低概率
            if len(generated_ids) >= 2:
                window = generated_ids[-repeat_window_size:]
                for tid in set(window):
                    count = window.count(tid)
                    if count >= 2:
                        logits[0, tid] /= rep_penalty * count

            if topk and topk > 0:
                v, _ = torch.topk(logits, min(topk, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')
            probs = F.softmax(logits, dim=-1)
            nid = torch.multinomial(probs, num_samples=1)
            ids = torch.cat([ids, nid], dim=1)
            # 批量解码避免 ByteLevel BPE 的逐 token 乱码
            generated_ids.append(nid.item())
            generated = _decode(generated_ids)

            # 检查停止条件：生成了下一轮对话标记
            for marker in stop_markers:
                pos = generated.find(marker)
                if pos >= 0:
                    generated = generated[:pos].rstrip()
                    stopped = True
                    break
            if stopped:
                break

            # 增强停止: 同一 token 连续出现 >= 8 次
            if len(generated_ids) >= 8:
                last8 = generated_ids[-8:]
                if len(set(last8)) == 1:
                    generated = generated[:max(0, len(generated) - 8)].rstrip()
                    stopped = True
                    break

            # 增强停止: 最后 3 个 token 的 n-gram 重复 >= 4 次
            if len(generated_ids) >= 12:
                recent_tri = tuple(generated_ids[-3:])
                tri_count = sum(
                    1 for i in range(len(generated_ids) - 5)
                    if tuple(generated_ids[i:i+3]) == recent_tri
                )
                if tri_count >= 4:
                    break

            yield generated
    except Exception as e:
        import traceback
        err_msg = f"(错误: {str(e)[:200]})"
        yield (generated + err_msg) if generated else err_msg
    finally:
        _model.clear_kv_cache()
        # 确保 GPU 缓存被释放
        if _device == 'cuda':
            torch.cuda.empty_cache()

def chat_submit(message, history, sys_prompt, temp, topk, max_tok, max_hist):
    if history is None: history = []
    if not message or not message.strip(): return "", history

    history.append({"role": "user", "content": message})
    full = ""
    try:
        for partial in chat_stream(message, history, sys_prompt,
                                   temp, topk, max_tok, max_hist):
            full = partial
    except Exception as e:
        full = f"(错误: {e})"
    # 过滤掉 "(无回复)" 占位符
    history.append({"role": "assistant", "content": full if full else "(暂无回复)"})
    return "", history

# ═════════════════════════════════════════════════════════════
# 训练
# ═════════════════════════════════════════════════════════════

def train_model(arch, tok_type, iters, batch, block, lr, grad):
    global _training, _train_logs
    _training = True; _train_logs = []
    import subprocess
    script = os.path.join(MINI_GPT, 'train.py')
    cmd = [sys.executable, script, '--arch', arch, '--tokenizer', tok_type,
           '--max-iters', str(iters), '--batch-size', str(batch),
           '--block-size', str(block), '--lr', str(lr), '--grad-accum', str(grad)]
    _train_logs.append(f">>> {' '.join(cmd)}\n")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, encoding='utf-8', errors='replace')
    for line in proc.stdout:
        if not _training: proc.terminate(); _train_logs.append("\n⏹ 已停止"); break
        _train_logs.append(line.rstrip())
    proc.wait()
    _training = False
    if proc.returncode == 0:
        _train_logs.append("\n✅ 训练完成！点击上方 📦 按钮加载新模型")
        load_model()
    else:
        _train_logs.append(f"\n❌ 退出码 {proc.returncode}")
    return "\n".join(_train_logs)

def start_training(arch, tok, iters, batch, block, lr, grad):
    global _training
    if _training: return "⚠️ 训练已在运行", gr.update()
    _train_logs.clear()
    threading.Thread(target=train_model, args=(arch, tok, iters, batch, block, lr, grad), daemon=True).start()
    return "🚀 训练已启动，请查看日志...", gr.update(value="", visible=True)

def stop_training():
    global _training; _training = False
    return "⏹ 停止中..."

def refresh_logs():
    return "\n".join(_train_logs[-60:]) if _train_logs else "等待输出..."

# ═════════════════════════════════════════════════════════════
# UI 样式
# ═════════════════════════════════════════════════════════════

CUSTOM_CSS = """
/* ===== 全局 — 清爽白底 ===== */
body, .gradio-container {
    font-family: 'Segoe UI', 'Microsoft YaHei', system-ui, sans-serif;
    background: #f5f7fa;
    color: #1a1a2e;
}
.gradio-container { max-width: 1200px !important; margin: 0 auto !important; }

/* ===== 标题 ===== */
.main-header {
    text-align: center; padding: 24px 0 8px;
}
.main-header h1 { font-size: 1.8em; font-weight: 700; color: #4f46e5; margin: 0; }
.main-header p { color: #64748b; font-size: 0.95em; margin: 4px 0 0; }

/* ===== 卡片 ===== */
.status-card {
    background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px;
    padding: 16px; box-shadow: 0 1px 3px rgba(0,0,0,0.06);
}
.status-card h3 { color: #4f46e5; font-size: 1em; margin: 0 0 8px; }

/* ===== 按钮 ===== */
button[variant="primary"] {
    background: #4f46e5 !important; border: none !important;
    border-radius: 8px !important; font-weight: 600 !important; color: #fff !important;
}
button[variant="primary"]:hover { background: #4338ca !important; }
button[variant="stop"] { background: #dc2626 !important; }
button[variant="stop"]:hover { background: #b91c1c !important; }

/* ===== Tab ===== */
.tab-nav button { color: #64748b !important; font-weight: 500 !important; }
.tab-nav button.selected {
    color: #4f46e5 !important; border-bottom: 2px solid #4f46e5 !important;
}

/* ===== 聊天 ===== */
.chatbot {
    border: 1px solid #e2e8f0 !important; border-radius: 10px !important;
    background: #fff !important;
}
.chatbot .message { border-radius: 10px !important; padding: 10px 14px !important; }
.chatbot .message.user {
    background: #eef2ff !important; border: 1px solid #c7d2fe !important;
}
.chatbot .message.bot {
    background: #ffffff !important; border: 1px solid #e2e8f0 !important;
}

/* ===== 输入框 ===== */
textarea, input[type="text"] {
    background: #fff !important; border: 1px solid #cbd5e1 !important;
    border-radius: 8px !important; color: #1e293b !important; padding: 10px !important;
}
textarea:focus, input:focus {
    border-color: #4f46e5 !important; box-shadow: 0 0 0 3px rgba(79,70,229,0.12) !important;
}

/* ===== 日志 ===== */
.log-box textarea {
    background: #f8fafc !important; font-family: 'Consolas', monospace !important;
    font-size: 0.85em !important; color: #334155 !important; border: 1px solid #e2e8f0 !important;
}

/* ===== 杂项 ===== */
footer { display: none !important; }
.gradient-divider { height: 1px; background: #e2e8f0; margin: 16px 0; }
"""

# ═════════════════════════════════════════════════════════════
# 构建界面
# ═════════════════════════════════════════════════════════════

def create_ui():
    with gr.Blocks(title="MiniGPT — AI 大模型工具") as demo:

        gr.HTML("""
        <div class="main-header">
            <h1>🤖 MiniGPT 智能对话</h1>
            <p>中英文对话 · 文本生成 · 模型训练 — 一站式 AI 大模型工具</p>
        </div>
        """)

        with gr.Row(equal_height=True):
            with gr.Column(scale=3):
                with gr.Group(elem_classes="status-card"):
                    gr.Markdown("### 系统状态")
                    hw_display = gr.Markdown(value=get_hw())
            with gr.Column(scale=2):
                with gr.Group(elem_classes="status-card"):
                    gr.Markdown("### 模型管理")
                    load_btn = gr.Button("加载 / 刷新模型", variant="primary")
                    load_info = gr.Markdown(value=load_model())

        load_btn.click(fn=load_model, outputs=[load_info]).then(
            fn=get_hw, outputs=[hw_display])

        gr.HTML('<div class="gradient-divider"></div>')

        with gr.Tabs(elem_classes="tabs"):
            # ===== 聊天 =====
            with gr.TabItem("💬 智能对话"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### ⚙️ 对话设置\n\n"
                                   "调整参数控制 AI 回复风格。"
                                   "温度越低越保守，越高越有创意。")
                        chat_sys = gr.Textbox(
                            value="你是AI助手。回答要简洁、准确、切题，用1-3句话说清楚。不重复、不啰嗦、不编造。不知道就直接说不知道。",
                            label="系统提示词", lines=3,
                            placeholder="设置 AI 的角色和行为...")
                        chat_temp = gr.Slider(0.2, 1.5, 0.7, step=0.05,
                                              label="🌡 温度 (低=保守, 高=创意)")
                        chat_topk = gr.Slider(10, 100, 30, step=5,
                                              label="🎯 Top-K 采样范围")
                        chat_len = gr.Slider(20, 500, 100, step=10,
                                             label="📏 最大回复长度 (tokens)")
                        chat_hist = gr.Slider(1, 20, 5, step=1,
                                              label="💾 保留对话轮数")
                    with gr.Column(scale=2):
                        chatbot = gr.Chatbot(label="对话", height=520,
                                            elem_classes="chatbot",
                                            placeholder="AI 对话将在这里显示...")
                        with gr.Row():
                            chat_input = gr.Textbox(
                                placeholder="输入你的消息，按回车发送...",
                                label="你的消息", scale=5)
                            chat_send = gr.Button("发送", variant="primary", scale=1)
                        chat_clear = gr.Button("清除对话", size="sm")

                chat_send.click(fn=chat_submit, inputs=[chat_input, chatbot,
                    chat_sys, chat_temp, chat_topk, chat_len, chat_hist],
                    outputs=[chat_input, chatbot])
                chat_input.submit(fn=chat_submit, inputs=[chat_input, chatbot,
                    chat_sys, chat_temp, chat_topk, chat_len, chat_hist],
                    outputs=[chat_input, chatbot])
                chat_clear.click(fn=lambda: ("", []), outputs=[chat_input, chatbot])

            # ===== 文本生成 =====
            with gr.TabItem("📝 文本生成"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### 生成参数\n\n"
                                   "给一个开头，让 AI 自由续写。"
                                   "适合创作故事、诗歌、代码等。")
                        gen_prompt = gr.Textbox(
                            value="\n", label="输入文本", lines=4,
                            placeholder="输入开头文本，模型将续写...\n例如: 从前有一座山 | Once upon a time | def fibonacci")
                        gen_tokens = gr.Slider(20, 500, 200, step=10,
                                               label="最大生成长度")
                        gen_temp = gr.Slider(0.2, 1.5, 0.8, step=0.05,
                                             label="温度")
                        gen_topk = gr.Slider(10, 100, 40, step=5, label="Top-K")
                        gen_cache = gr.Checkbox(value=True, label="KV 缓存加速")
                        gen_btn = gr.Button("生成文本", variant="primary", size="lg")
                    with gr.Column(scale=2):
                        gen_output = gr.Markdown(
                            value="*点击「生成文本」查看结果...*")
                        gen_info = gr.Textbox(label="性能", interactive=False)

                gen_btn.click(fn=generate_text, inputs=[gen_prompt, gen_tokens,
                    gen_temp, gen_topk, gen_cache], outputs=[gen_output, gen_info])

            # ===== 训练 =====
            with gr.TabItem("🔧 模型训练"):
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### 训练参数")
                        train_arch = gr.Dropdown(
                            choices=[('Modern (RoPE+SwiGLU+RMSNorm)', 'modern'),
                                     ('Baseline (GPT-2 风格)', 'baseline')],
                            value='modern', label="架构选择")
                        train_tok = gr.Dropdown(
                            choices=[('BPE (推荐)', 'bpe'),
                                     ('字符级 (仅英文)', 'char')],
                            value='bpe', label="分词器")
                        with gr.Row():
                            train_iters = gr.Number(value=3000, label="训练步数", precision=0)
                            train_batch = gr.Number(value=32, label="批次大小", precision=0)
                        with gr.Row():
                            train_block = gr.Number(value=128, label="上下文长度", precision=0)
                            train_lr = gr.Number(value=3e-4, label="学习率")
                        train_grad = gr.Number(value=1, label="梯度累积", precision=0)
                        with gr.Row():
                            train_start = gr.Button("开始训练", variant="primary")
                            train_stop = gr.Button("停止", variant="stop")
                        train_status = gr.Textbox(label="状态", interactive=False)
                    with gr.Column(scale=2):
                        gr.Markdown("### 训练日志")
                        train_logs = gr.Textbox(label="输出", lines=22, max_lines=30,
                                                interactive=False, elem_classes="log-box",
                                                autoscroll=True)
                        log_refresh = gr.Button("刷新日志", size="sm")

                train_start.click(fn=start_training, inputs=[train_arch, train_tok,
                    train_iters, train_batch, train_block, train_lr, train_grad],
                    outputs=[train_status, train_logs])
                train_stop.click(fn=stop_training, outputs=[train_status])
                log_refresh.click(fn=refresh_logs, outputs=[train_logs])

            # ===== 使用指南 =====
            with gr.TabItem("📖 使用指南"):
                gr.Markdown("""
## MiniGPT 智能对话 — 使用指南

---

### 🤖 关于 MiniGPT

MiniGPT 是一个基于 Transformer 架构的**对话式 AI 大模型**，支持：
- **中英文双语对话** — 回答知识问答、日常聊天、写作辅助等
- **文本续写生成** — 给定开头，让 AI 自由创作
- **本地训练微调** — 在自己的数据上训练专属模型

---

### 💬 智能对话

前往 **「💬 智能对话」** Tab，输入消息即可与 AI 对话。

**对话参数说明：**

| 参数 | 说明 | 推荐值 |
|------|------|--------|
| 温度 | 控制回复的随机性。低=保守准确，高=创意多样 | 0.7 ~ 0.9 |
| Top-K | 每步从概率最高的 K 个 token 中采样 | 40 ~ 60 |
| 最大长度 | 每次回复最多生成的 token 数 | 100 ~ 200 |
| 历史轮数 | 记住最近几轮对话作为上下文 | 3 ~ 10 |

**💡 使用技巧：**
- 输入清晰具体的问题，模型更容易给出好回答
- 系统提示词可以设定 AI 的角色，如"你是一个数学老师"
- 温度调低（0.4-0.6）适合知识问答，调高（0.9-1.2）适合创意写作

---

### 📝 文本生成

前往 **「📝 文本生成」** Tab，给模型一个开头，它会自由续写内容。

**适用场景：**
- 故事创作：给开头让 AI 续写故事
- 代码补全：输入函数签名让 AI 生成实现
- 诗歌对联：输入上联让 AI 对下联

---

### 🔧 模型训练

在 **「🔧 模型训练」** Tab 中训练自己的模型：

**训练对话模型的步骤：**

```bash
# 1. 准备中文对话数据
python mini-gpt/prepare_chinese_chat_data.py

# 2. 训练中文对话模型
python mini-gpt/train.py --tokenizer jieba --arch modern \\
       --data chinese_chat_data.txt --max-iters 3000 --block-size 256

# 3. 训练英文对话模型
python mini-gpt/prepare_chat_data.py
python mini-gpt/train.py --tokenizer bpe --arch modern \\
       --data chat_data.txt --max-iters 3000 --block-size 256
```

**推荐配置：**

| 场景 | 分词器 | 架构 | 步数 | 预计时间 |
|------|--------|------|------|----------|
| 英文对话 | bpe | modern | 2000+ | ~30 min |
| 中文对话 | jieba | modern | 3000+ | ~60 min |
| 快速测试 | char | modern | 500 | ~7 min |

---

### 🖥 命令行

```bash
python app.py chat              # 命令行聊天
python app.py generate "Hello"  # 文本生成
python app.py train --arch modern --tokenizer bpe --max-iters 5000
python app.py benchmark         # 性能测试

python server/main.py           # 启动 API 服务器
python gui.py                   # 本可视化界面
```

---

### ❓ 常见问题

**Q: 模型回复质量不高怎么办？**
A: MiniGPT 是 12M 参数的小模型，知识有限。增加训练步数（5000+）、使用更多训练数据、或增大模型参数量可以提升效果。

**Q: 中文回复乱码？**
A: 需要使用 jieba 分词器训练的中文对话模型。当前模型如果只训练了英文数据，中文输入会产生乱码。

**Q: 如何让模型记住更多对话？**
A: 增大「保留对话轮数」参数，但注意不能超过模型的上下文长度（block_size）。
                """)

        demo.load(fn=lambda: (get_hw(), load_model()),
                  outputs=[hw_display, load_info])

    return demo


# ═════════════════════════════════════════════════════════════
# 入口
# ═════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("=" * 60)
    print("  MiniGPT Chat GUI v3")
    print("  http://127.0.0.1:7862")
    print("=" * 60)
    demo = create_ui()
    demo.launch(server_name="127.0.0.1", server_port=7862,
                inbrowser=False, css=CUSTOM_CSS)
