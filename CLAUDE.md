# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 项目概述

从零构造 Decoder-Only Transformer 语言模型的教学项目。从 NumPy 手写 Attention 开始，逐步演进到 RoPE + SwiGLU + RMSNorm + GQA + MoE + LoRA + KV Cache 的现代化架构，附带 BPE Tokenizer、中文分词、RAG、Function Calling Agent 和 OpenAI 兼容 API。

---

## 常用命令

```bash
# 环境 (Python 3.11+)
cd F:/cluade/nlp-learning
python -m venv venv
source venv/Scripts/activate
pip install -r requirements.txt

# GPU 训练需要 PyTorch CUDA: pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124

# 训练 BPE tokenizer
python mini-gpt/train_tokenizer.py                          # 英文, 4096 vocab
python mini-gpt/train_tokenizer.py --lang bilingual --vocab-size 8192  # 中英双语

# 训练模型 (CPU 亦可)
python mini-gpt/train.py                                    # char + baseline, 3000 iters
python mini-gpt/train.py --arch modern --max-iters 3000     # char + RoPE/SwiGLU/RMSNorm
python mini-gpt/train.py --tokenizer bpe --arch modern --max-iters 5000
python mini-gpt/train.py --tokenizer jieba --arch modern --max-iters 5000  # 中文

# 生成
python mini-gpt/generate.py --prompt "ROMEO:" --cache       # KV Cache 加速
python mini-gpt/generate.py --interactive

# 聊天
python mini-gpt/chat.py --system "You are..." --temperature 0.9

# API 服务器
python server/main.py                          # http://localhost:8000
python server/main.py --reload   # 开发热重载
curl http://localhost:8000/health
# Swagger: http://localhost:8000/docs

# Gradio GUI
python gui.py                                  # http://127.0.0.1:7860

# Docker
docker-compose up -d                  # API 服务器
docker-compose --profile gui up -d    # + Gradio GUI

# 验证模型架构 (6 种配置 forward 测试)
python mini-gpt/model.py
```

**本项目无 test suite。** 验证方式：`python mini-gpt/model.py`（6 种配置 forward + generate），`python mini-gpt/config.py`（预设配置打印），以及各模块的 `if __name__ == "__main__"` 块。

---

## 架构

### 顶层入口

| 文件 | 用途 |
|------|------|
| `run.py` | PyCharm Console 入口 (`load()` + `generate_text()`) |
| `gui.py` | Gradio Web UI（对话/生成/训练三 Tab） |
| `app.py` | CLI 一站式工具 |
| `server/main.py` | FastAPI OpenAI 兼容 API |

### 核心模块 (`mini-gpt/`)

**配置 → 子模块 → 主模型** 的依赖链：

```
config.py (GPTConfig + 特性开关 + 预设)
    │
    ├─→ norm.py (RMSNorm)
    ├─→ rope.py (RoPE 复数旋转)
    ├─→ attention.py (MHA + KV Cache)
    ├─→ gqa_attention.py (GQA)
    ├─→ feedforward.py (GELU FFN / SwiGLU)
    ├─→ moe.py (MoE Router + Expert)
    ├─→ lora.py (LoRALinear + apply/merge/freeze)
    │
    └─→ model.py (MiniGPT: 组合以上所有模块)
```

**关键设计：特性开关 (Feature Flags)**

`GPTConfig` 使用 boolean/数值 flag 控制架构，所有模块通过 `config` 对象决策行为：

- `use_rms_norm` → LayerNorm 或 RMSNorm
- `use_rope` → Learned Position Embedding 或 RoPE
- `use_swiglu` → GELU FFN 或 SwiGLU
- `n_kv_heads > 0` → MHA 或 GQA
- `n_experts > 0` → 单 FFN 或 MoE
- `lora_r > 0` → 全参数 或 LoRA 注入

5 种预设：`GPTConfig.baseline()` / `.modern()` / `.chatbot()` / `.gqa_lite()` / `.moe_lite()`

### 核心架构决策

1. **Pre-LN**（非 Post-LN）：梯度路径更短，训练更稳定（GPT-2 起标准做法）
2. **Weight Tying**：`wte.weight` 和 `lm_head.weight` 共享内存，节省 vocab_size × n_embd 参数
3. **RoPE 复数实现**：利用 `torch.view_as_complex` + 复数乘法，比 sin/cos 查表更简洁且数学直观
4. **KV Cache 两阶段**：Prefill（一次算全部 K/V 并缓存）→ Decode（每次只算 1 个新 token 的 Q，拼接历史 K/V）
5. **SwiGLU 参数量守恒**：中间维度调整为 `8d/3` 使参数量与标准 FFN 完全一致（`3 × d × h = 8d²`）
6. **MoE load balancing loss**：防止 Router 将所有 token 路由到单一 expert

### 关键文件

| 文件 | 职责 |
|------|------|
| `mini-gpt/config.py` | `GPTConfig` dataclass + 6 种预设 + 参数校验 |
| `mini-gpt/model.py` | `MiniGPT` 主模型 + `TransformerBlock`（通过 flag 选择子模块） |
| `mini-gpt/train.py` | 训练脚本（数据下载 → tokenizer → 训练循环 → checkpoint） |
| `mini-gpt/generate.py` | 文本生成（KV Cache 加速 + benchmark 对比） |
| `mini-gpt/tokenizer.py` | HuggingFace `tokenizers` 的 BPE 封装 |
| `mini-gpt/attention.py` | MHA + 手动 Causal Mask + KV Cache |
| `mini-gpt/gqa_attention.py` | GQA（Q 保持 n_head 头，K/V 缩减到 n_kv_heads 头） |
| `mini-gpt/moe.py` | MoE: Router + top-k gate + 8 个独立 FFN expert + aux loss |
| `mini-gpt/lora.py` | LoRA: 低秩矩阵注入 Linear 层 + merge/unmerge/freeze 工具函数 |
| `mini-gpt/chat.py` | 交互式聊天（对话模板 + 滑动窗口历史 + 流式输出） |
| `mini-gpt/agent.py` | ReAct Agent（Thought→Action→Observation 循环） |
| `mini-gpt/tools.py` | Tool Registry + Calculator/DateTime/PythonREPL |
| `mini-gpt/rag/` | RAG pipeline（文档加载→分块→embedding→ChromaDB→检索→注入） |
| `mini-gpt/chinese_tokenizer.py` | jieba 中文混合分词器（jieba 分词 → BPE 编码） |
| `mini-gpt/attention_from_scratch.py` | NumPy 手写 Attention（教学参考） |
| `server/main.py` | FastAPI 入口 + 模型加载 + `create_app()` |
| `server/routes/chat.py` | `POST /v1/chat/completions`（支持流式 SSE） |
| `server/routes/completions.py` | `POST /v1/completions` |
| `server/state.py` | 全局模型状态（单例，被所有 route 共享） |

### Tokenizer 体系

| 类型 | Tokenizer | Vocab | 适用 |
|------|-----------|-------|------|
| `char` | 字符级字典 `stoi/itos` | 65 | 教学/快速验证 |
| `bpe` | `BPETokenizer` (HuggingFace) | 4096 | 英文 |
| `jieba` | `JiebaBPETokenizer` | 4096~8192 | 中英混合 |

### Checkpoint 格式

`.pt` 文件包含：`model_state_dict`, `config` (GPTConfig), `stoi/itos` (char-level) 或 `tokenizer_type` + `tokenizer_path` (BPE), `train_meta` (step/loss/val_loss)。

### 模型参数规模

| 配置 | Params |
|------|--------|
| Baseline (GPT-2 原版) | 10.8M |
| Modern (RoPE+SwiGLU+RMSNorm) | 10.7M |
| Modern + GQA (2kv) | 9.5M |
| Modern + MoE (8e) | 60.3M |
| Modern + LoRA (r=8) | 11.0M (可训练 ~0.6M) |
