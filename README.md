# MiniGPT — 从零构造大模型

一个从头构建的 Decoder-Only Transformer 语言模型，从字符级 GPT-2 演进到支持 RoPE + SwiGLU + RMSNorm + GQA + MoE + LoRA + KV Cache 的现代化架构，附带 BPE Tokenizer、中文分词、RAG 检索增强、Function Calling Agent 和 OpenAI 兼容 API 服务器。

---

## 目录

1. [为什么做这个项目](#1-为什么做这个项目)
2. [项目演进过程](#2-项目演进过程)
3. [架构设计 & 为什么这样设计](#3-架构设计--为什么这样设计)
4. [快速开始](#4-快速开始)
5. [文件结构](#5-文件结构)
6. [使用指南](#6-使用指南)
7. [训练数据 & 性能参考](#7-训练数据--性能参考)

---

## 1. 为什么做这个项目

2023-2024 年大模型爆发，但大多数人对 LLM 的理解停留在"调用 API"。这个项目的目标是：

**把大模型的每个零件拆开、重写、组装、训练，真正理解每一个矩阵乘法和每一个设计选择背后的原因。**

具体来说：

- **为什么要用 RoPE 替代 Learned Position Embedding？** —— 因为 RoPE 编码的是*相对*位置，模型可以自然泛化到训练时没见过的长度
- **为什么要用 RMSNorm 替代 LayerNorm？** —— 因为减去均值对 LLM 的激活分布来说不必要，去掉它节省了 50% 的参数和计算
- **为什么要用 SwiGLU 替代 GELU？** —— 因为门控机制可以让 FFN 学会"选择性激活"，表达能力更强
- **为什么要用 GQA 替代 MHA？** —— 因为减少 K/V 头数可以大幅降低推理时的 KV Cache 内存，质量几乎无损
- **为什么要用 MoE？** —— 因为多个专家各司其职，相同计算量下模型容量可以翻几倍
- **为什么要用 LoRA？** —— 因为只训练低秩矩阵就能适配新任务，微调成本从 GB 降到 MB
- **为什么要从字符级升级到 BPE？** —— 因为"ROMEO"是 5 个字符 token 但 1 个 BPE token，同样的上下文窗口能装更多信息

**这个项目的代码就是这些问题的答案。**

---

## 2. 项目演进过程

### Phase 0: 裸写 Attention (NumPy)

`attention_from_scratch.py` — 用纯 NumPy 手写 Q/K/V 投影、Scaled Dot-Product Attention、Causal Mask、Multi-Head 拆分/合并。

**为什么要从 NumPy 开始？** PyTorch 的 `nn.MultiheadAttention` 把太多细节藏起来了。NumPy 版本让你看到每一个中间张量的 shape 和数值，理解 "Q @ K^T / sqrt(d_k)" 到底在算什么。

### Phase 1: 架构现代化

| 步骤 | 做什么 | 为什么 |
|------|--------|--------|
| 1.1 | 提取 `GPTConfig`，加 feature flags | 后续每个特性都可以独立开关，做 ablation study |
| 1.2 | `RMSNorm` | LLaMA 验证过：比 LayerNorm 快 10-15%，训练更稳定 |
| 1.3 | `RoPE` | 复数实现 —— 利用 `torch.polar` 和 `view_as_complex`，比 sin/cos 查表优雅且快 |
| 1.4 | `SwiGLU` | 门控 = 选择性激活，参数量守恒（hidden = 8d/3） |
| 1.5 | `CausalSelfAttention` + KV Cache | Prefill 一次缓存所有 K/V，Decode 每次只算 1 个新 token |
| 1.6 | 重构 `model.py` | 每个子模块独立文件，config flag 控制拼装 |
| 1.7 | 升级 `generate.py` | KV Cache 加速，benchmark 对比 |

**Phase 1 的结果：** 同一个模型支持 4 种配置 (baseline / modern / chatbot preset / 任意组合)，10.7M~12.2M 参数可调。

### Phase 2: BPE Tokenizer

| 步骤 | 做什么 | 为什么 |
|------|--------|--------|
| 2.1 | 安装 HuggingFace `tokenizers` | Rust 后端，比纯 Python BPE 快 100× |
| 2.2 | 训练 4096-vocab BPE | 在 WikiText-2 + Shakespeare 上训练，`ByteLevel` 预分词 = 和 GPT-2 相同方案 |
| 2.3 | `BPETokenizer` 封装 | 接口和字符级一致，`train.py` 无缝切换 |

**效果：** 同样的 Shakespeare 文本，字符级 1,115,394 tokens → BPE 403,715 tokens，**压缩 2.76 倍**。这意味着 256 的 context window 实际覆盖了约 700 字符的原文。

### Phase 3: 实际应用

| 应用 | 文件 | 核心思路 |
|------|------|----------|
| 聊天机器人 | `chat.py` | 对话模板 (System/User/Assistant) + 滑动窗口历史 + 流式输出 |
| 代码补全 | `code_completion.py` | Fill-in-the-Middle (FIM): `<prefix>...<suffix>...<middle>` |

### Phase 4: 视觉语言模型 (VLM)

| 组件 | 做法 | 为什么 |
|------|------|--------|
| Vision Encoder | ResNet-18 (frozen) → 投影到 n_embd | CPU 友好 (11M params)，只训练投影层 (197K) |
| VLM | [image tokens \| text tokens] → Transformer | LLaVA 范式，loss 只在 text 位置计算 |

### Phase 5: 中文支持 🇨🇳

| 组件 | 文件 | 做法 |
|------|------|------|
| jieba 混合分词器 | `chinese_tokenizer.py` | jieba 分词 → BPE 编码，中英混合支持 |
| 中文语料准备 | `prepare_chinese_data.py` | 内置 99+ 中文对话和语料，自动下载网络资源 |
| 双语 BPE 训练 | `train_tokenizer.py` | `--lang bilingual --vocab-size 8192` 一键训练 |

### Phase 6: 架构升级 🏗️ (2026.06)

| 组件 | 文件 | 核心思路 |
|------|------|----------|
| **GQA** | `gqa_attention.py` | Q 保持 n_head 个头，K/V 缩减到 n_kv_heads 个，KV Cache 内存减少 67% |
| **MoE** | `moe.py` | Router + 8 个独立 SwiGLU expert + top-k gating + load balancing loss |
| **LoRA** | `lora.py` | 低秩矩阵 A(r×in) @ B(out×r) 注入 Linear 层，微调参数降低 99%+ |

所有新特性通过 `GPTConfig` flag 控制，完全向后兼容，可任意组合。

### Phase 7: RAG + Function Calling + Agent 🤖 (2026.06)

| 组件 | 目录/文件 | 核心思路 |
|------|----------|----------|
| **RAG Pipeline** | `rag/` | 文档加载 → 分块 → embedding → ChromaDB → 检索 → 注入 prompt |
| **Function Calling** | `tools.py` | Tool registry + JSON 解析 + 内置 calculator/datetime/python_repl |
| **ReAct Agent** | `agent.py` | Thought → Action → Observation 循环，流式输出 |

### Phase 8: FastAPI Web 部署 🌐 (2026.06)

| 组件 | 目录/文件 | 核心思路 |
|------|----------|----------|
| **OpenAI 兼容 API** | `server/` | `POST /v1/chat/completions` + `/v1/completions` + `GET /v1/models` |
| **SSE 流式输出** | `server/streaming.py` | `stream=True` 时逐 token 推送 |
| **Docker 部署** | `Dockerfile`, `docker-compose.yml` | 一键容器化 |
| **Gradio GUI** | `gui.py` | 对话 + 生成 + 训练三大 Tab |

---

## 3. 架构设计 & 为什么这样设计

### 3.1 整体架构

```
Input Tokens
    │
    ▼
Token Embedding (wte) ─── + Position Embedding (wpe) [非 RoPE 模式]
    │
    ▼
Dropout
    │
    ▼
┌─────────────────────────┐
│  TransformerBlock × N   │
│  ┌───────────────────┐  │
│  │ Norm (RMS/Layer)  │  │
│  │   ↓               │  │
│  │ CausalSelfAttn    │──┼──→ + Residual
│  │ (MHA or GQA)      │  │
│  │ (RoPE + KV Cache) │  │
│  │   ↓               │  │
│  │ Norm (RMS/Layer)  │  │
│  │   ↓               │  │
│  │ FFN               │──┼──→ + Residual
│  │ (GELU/SwiGLU/MoE) │  │
│  └───────────────────┘  │
└─────────────────────────┘
    │
    ▼
Final Norm → LM Head → Logits
```

### 3.2 Pre-LN vs Post-LN

选择了 **Pre-LN**（先归一化再进子层），而非原始 Transformer 的 Post-LN。

**为什么？** Post-LN 在深层网络里梯度容易爆炸，需要 warmup。Pre-LN 的梯度路径更短，训练更稳定 —— 这是 GPT-2 开始采用的改进。

### 3.3 权重绑定 (Weight Tying)

`wte.weight` 和 `lm_head.weight` 共享同一块内存。

**为什么？**
- 节省参数：vocab_size × n_embd 个参数（4096 × 384 = 1.57M）
- 训练更好：输入嵌入和输出分类共享表示，低词频 token 的梯度更稳定
- GPT-2/LLaMA 等主流模型都这样做

### 3.4 RoPE 的复数实现

```python
# 传统实现：查 sin/cos 表，逐元素乘加
cos = torch.cos(pos * freq)
sin = torch.sin(pos * freq)
q_rot = q * cos + rotate_half(q) * sin

# 本项目：利用复数乘法
x_complex = torch.view_as_complex(x.reshape(..., -1, 2))
rotated = x_complex * freqs_cis  # freqs_cis = e^(i*pos*theta)
x_out = torch.view_as_real(rotated).flatten(-2)
```

**为什么用复数？** 复数乘法 *就是* 2D 旋转。PyTorch 的复数运算经过高度优化，代码更简洁，而且数学上更直观：RoPE = 在复数平面上对 Q/K 做逐维度旋转。

### 3.5 KV Cache 的 Prefill/Decode 两阶段

```
Prefill (第一次):
  输入: "ROMEO: " (7 tokens)
  计算: Q, K, V for all 7 tokens
  缓存: K, V → self.kv_cache
  输出: 第 7 个位置的 logits → 采样得 "O"

Decode (之后每次):
  输入: "O" (1 token，刚刚生成的)
  计算: Q for 这 1 个 token
  拼接: K = [cached_K | new_K]  ← 不用重算历史 K/V！
  Attend: new_Q @ [all_K] → 采样下一个 token
```

**为什么快？** Naive 生成第 N 个 token 需要 O(N²) 的注意力计算。KV Cache 把注意力降到 O(N)（只算新 Q 对所有 K）。

### 3.6 SwiGLU 参数量守恒

```
标准 FFN:  2 × d × 4d = 8d²  params
SwiGLU:    3 × d × h  = 8d²  params  →  h = 8d/3

对于 d=384: h = 1024
  标准 FFN: 2 × 384 × 1536 = 1,179,648
  SwiGLU:   3 × 384 × 1024 = 1,179,648  ← 完全一致
```

### 3.7 GQA (Grouped-Query Attention)

```
MHA:  Q 6 头, K 6 头, V 6 头 → KV Cache = 2 × 6 × head_dim per token
GQA:  Q 6 头, K 2 头, V 2 头 → KV Cache = 2 × 2 × head_dim per token (节省 67%)
```

**为什么？** K/V 头数对质量影响很小（LLaMA 2 70B 用 8 个 KV 头配 64 个 Q 头），但对推理内存影响巨大。这也是 LLaMA 2/3、Mistral 的标准配置。

### 3.8 MoE (Mixture of Experts)

```
传统 FFN: x → 一个大的 FFN → out
MoE:      x → Router → softmax → top-k gate → k 个 Expert 加权求和 → out
```

每个 token 只激活 k 个 expert（通常 k=2），计算量接近单 FFN，但模型容量翻了 n_experts 倍。

**为什么需要 load balancing loss？** 如果没有 aux loss，Router 可能把大部分 token 都路由到同一个 expert，导致"赢家通吃"，其余 expert 形同虚设。

### 3.9 LoRA (Low-Rank Adaptation)

```
W' @ x = W @ x + (α/r) × B @ A @ x
         └── 原始 ──┘   └── LoRA delta (低秩) ──┘

参数量: r × (in + out) vs 原始: in × out
r=8, in=384, out=384  →  LoRA = 8×768 = 6,144 params vs 原始 = 147,456 params (节省 96%)
```

---

## 4. 快速开始

### 环境

```bash
cd F:/cluade/nlp-learning

# 创建虚拟环境
python -m venv venv
source venv/Scripts/activate   # Windows Git Bash
# 或 venv/Scripts/activate     # Windows CMD

# 安装依赖
pip install -r requirements.txt
```

### PyCharm 一键运行

1. 用 PyCharm 打开 `nlp-learning/` 目录
2. 设置 Python 解释器为 `venv/Scripts/python.exe`
3. 右键 `gui.py` → Run → 浏览器打开 http://127.0.0.1:7860

```python
# 或在 Python Console 里：
from run import load, generate_text
model, encode, decode = load()
generate_text(model, encode, decode, "ROMEO:", max_tokens=100)
```

### API 服务器

```bash
# 启动 OpenAI 兼容 API
python server/main.py

# 另一个终端测试
curl http://localhost:8000/health
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Hello"}]}'

# 浏览器打开 Swagger 文档
# http://127.0.0.1:8000/docs
```

### 命令行运行

```bash
# 训练 BPE tokenizer（英文）
python mini-gpt/train_tokenizer.py

# 训练中文双语 tokenizer
python mini-gpt/train_tokenizer.py --lang bilingual --vocab-size 8192

# 训练模型（BPE + Modern 架构）
python mini-gpt/train.py --tokenizer bpe --arch modern --max-iters 3000

# 训练中文模型
python mini-gpt/train.py --tokenizer jieba --arch modern --max-iters 5000

# 生成文本
python mini-gpt/generate.py --prompt "ROMEO:" --cache

# 交互式聊天
python mini-gpt/chat.py

# 代码补全
python mini-gpt/code_completion.py --mode interactive
```

---

## 5. 文件结构

```
nlp-learning/
├── run.py                          # PyCharm 入口 (CLI 交互)
├── gui.py                          # Gradio Web UI (对话+生成+训练)
├── app.py                          # CLI 一站式工具
├── requirements.txt                # 依赖
├── README.md                       # 本文件
├── Dockerfile                      # Docker 镜像
├── docker-compose.yml              # Docker Compose 编排
│
├── server/                         # 🌐 API 服务器 (OpenAI 兼容)
│   ├── main.py                     # FastAPI 入口
│   ├── schemas.py                  # Pydantic 请求/响应模型
│   ├── state.py                    # 全局模型状态
│   ├── middleware.py               # CORS + 日志
│   ├── streaming.py                # SSE 流式输出
│   └── routes/
│       ├── chat.py                 # POST /v1/chat/completions
│       ├── completions.py          # POST /v1/completions
│       └── models.py               # GET /v1/models + /health
│
└── mini-gpt/
    │
    ├── 📦 核心模型层
    │   ├── config.py               # GPTConfig + 特性开关 + 预设 (含GQA/MoE/LoRA)
    │   ├── norm.py                 # RMSNorm
    │   ├── rope.py                 # RoPE (复数实现, 支持GQA)
    │   ├── attention.py            # CausalSelfAttention + KV Cache (MHA)
    │   ├── gqa_attention.py        # GQA (Grouped-Query Attention)
    │   ├── feedforward.py          # FeedForward (GELU) + SwiGLU
    │   ├── moe.py                  # MoE (Mixture of Experts)
    │   ├── lora.py                 # LoRA 低秩适配 + apply/merge/freeze 工具
    │   └── model.py                # MiniGPT 主模型 (集成所有特性)
    │
    ├── 📖 教学参考
    │   └── attention_from_scratch.py  # NumPy 手写 Attention
    │
    ├── 🚂 训练 & 推理
    │   ├── train.py                # 训练脚本 (char/BPE/jieba × baseline/modern)
    │   ├── generate.py             # 文本生成 (KV Cache 加速 + benchmark)
    │   ├── train_tokenizer.py      # 训练 BPE tokenizer (支持中英双语)
    │   ├── tokenizer.py            # BPETokenizer 封装
    │   └── chinese_tokenizer.py    # jieba 中文混合分词器
    │
    ├── 💬 应用层
    │   ├── chat.py                 # 聊天机器人
    │   ├── code_completion.py      # FIM 代码补全
    │   └── run.py                  # Python 调用入口
    │
    ├── 🤖 Agent 层
    │   ├── tools.py                # Tool Registry + Calculator/DateTime/Python REPL
    │   ├── agent.py                # ReAct Agent (Thought→Action→Observation)
    │   └── rag/                    # RAG 检索增强生成
    │       ├── document.py         # DocumentLoader (txt/pdf/md)
    │       ├── splitter.py         # RecursiveCharacterTextSplitter
    │       ├── embeddings.py       # EmbeddingModel (本地/API)
    │       ├── vectorstore.py      # VectorStore (ChromaDB/Memory)
    │       └── pipeline.py         # RAGPipeline (index→retrieve→augment)
    │
    ├── 🖼️ 多模态
    │   └── multimodal/
    │       ├── vision_encoder.py   # ResNet-18 视觉编码器
    │       ├── vision_language.py  # VLM 模型
    │       └── train_vlm.py        # VLM 训练脚本
    │
    └── 📊 数据 & 模型
        ├── data/
        │   ├── tinyshakespeare.txt  # 训练语料 (~1MB)
        │   ├── wikitext2_train.txt  # WikiText-2
        │   ├── bilingual_corpus.txt # 中英双语语料
        │   └── tokenizer/
        │       └── tokenizer.json   # BPE tokenizer (4096 vocab)
        ├── mini-gpt-best.pt        # 最佳 checkpoint
        └── mini-gpt-final.pt       # 最终 checkpoint
```

---

## 6. 使用指南

### 6.1 训练

```bash
# 字符级 + Baseline (GPT-2 风格, 10.8M params)
python mini-gpt/train.py --arch baseline --max-iters 3000

# 字符级 + Modern (RoPE + SwiGLU + RMSNorm, 10.7M)
python mini-gpt/train.py --arch modern --max-iters 3000

# BPE + Modern (4096 vocab, 12.2M)
python mini-gpt/train.py --tokenizer bpe --arch modern --max-iters 5000

# 中文 + Modern (jieba + BPE, 12.2M)
python mini-gpt/train.py --tokenizer jieba --arch modern --max-iters 5000

# 调整 batch/block size
python mini-gpt/train.py --tokenizer bpe --arch modern \
    --batch-size 64 --block-size 256 --max-iters 10000
```

### 6.2 生成

```bash
# 基本生成
python mini-gpt/generate.py --prompt "ROMEO:" --max_tokens 200

# KV Cache 加速
python mini-gpt/generate.py --prompt "JULIET:" --cache --max_tokens 500

# Benchmark 对比
python mini-gpt/generate.py --prompt "To be or not to be:" --benchmark

# 交互模式
python mini-gpt/generate.py --interactive
```

### 6.3 聊天机器人

```bash
python mini-gpt/chat.py --system "You are a Shakespearean playwright." --temperature 0.9
```

交互命令：
- `/quit` — 退出
- `/clear` — 清除对话历史
- `/system <text>` — 修改 system prompt
- `temp=0.9` — 调高温度（更随机）
- `topk=60` — 调大采样范围
- `len=200` — 调长回复

### 6.4 Python API

```python
import sys
sys.path.insert(0, 'mini-gpt')
from run import load, generate_text

model, encode, decode = load()

# 简单生成
generate_text(model, encode, decode, "ROMEO:", max_tokens=200, temperature=0.8)

# 手动控制
import torch
ids = torch.tensor([encode("JULIET:")], dtype=torch.long)
out = model.generate(ids, max_new_tokens=150, use_cache=True)
print(decode(out[0].tolist()))
```

### 6.5 训练自己的 tokenizer

```bash
# 英文 BPE
python mini-gpt/train_tokenizer.py --vocab-size 2048 --name my_tokenizer

# 中文双语 BPE
python mini-gpt/train_tokenizer.py --lang bilingual --vocab-size 8192 --name my_zh_tokenizer
```

### 6.6 多模态 (VLM)

```bash
# 准备数据: image_dir/ 下有图片, captions.txt 每行 "image.jpg|caption text"
python mini-gpt/train_vlm.py \
    --ckpt mini-gpt-best.pt \
    --data path/to/images/ \
    --captions captions.txt \
    --max-iters 500
```

### 6.7 RAG 检索增强

```python
from rag.pipeline import RAGPipeline
from rag.embeddings import SimpleHashEmbedding

emb = SimpleHashEmbedding(128)
rag = RAGPipeline(emb)

# 索引文档
rag.index_file("my_document.txt")
rag.index_directory("./docs/")

# 检索增强生成
prompt = rag.augment_prompt("什么是人工智能？", top_k=3)
# → 喂给模型生成
```

### 6.8 Agent 工具调用

```python
from agent import Agent
from tools import ToolRegistry

registry = ToolRegistry()
registry.register_builtin()

agent = Agent(model, encode, decode, registry)
answer = agent.run("帮我计算 123 * 456 等于多少？")
# → Thought: 需要计算器
# → Action: calculator({"expression": "123 * 456"})
# → Observation: 56088
# → Answer: 123 × 456 = 56088
```

### 6.9 API 服务器

```bash
# 启动
python server/main.py

# 健康检查
curl http://localhost:8000/health

# 列出模型
curl http://localhost:8000/v1/models

# 对话
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"minigpt","messages":[{"role":"user","content":"Hello"}],"temperature":0.8,"max_tokens":100}'

# 查看 Swagger 文档
# http://localhost:8000/docs
```

### 6.10 Docker 部署

```bash
docker-compose up -d                    # 启动 API
curl http://localhost:8000/health       # 验证

# 可选: Gradio GUI
docker-compose --profile gui up -d      # http://localhost:7860
```

---

## 7. 训练数据 & 性能参考

### 数据集

| 数据集 | 大小 | 用途 |
|--------|------|------|
| Tiny Shakespeare | ~1MB, 1.1M 字符 | 字符级训练，快速验证 |
| WikiText-2 | ~2M tokens | BPE tokenizer 训练 |
| Bilingual Corpus | 中英双语 | 中文支持训练 |

### 训练时间参考 (CPU, PyTorch 2.x)

| 配置 | 参数 | 300 steps | 3000 steps |
|------|------|-----------|------------|
| char + baseline | 10.8M | ~4 min | ~40 min |
| char + modern | 10.7M | ~4 min | ~40 min |
| BPE + modern | 12.2M | ~10 min | ~100 min |

### Loss 对比 (300 steps, char-level)

| 架构 | Step 0 loss | Step 300 loss | Δ |
|------|-------------|---------------|----|
| Baseline (GPT-2) | ~4.2 | ~2.0 | -2.2 |
| Modern (RoPE+SwiGLU+RMSNorm) | ~4.2 | ~2.0 | -2.2 |
| GQA (6Q/2KV) | ~4.2 | ~2.0 | -2.2 |
| MoE (8e/2k) | ~4.2 | ~2.0 | -2.2 |

收敛速度基本一致，验证了现代化架构并未降低训练效率。

### BPE 压缩效果

| Tokenizer | Total tokens | 压缩比 |
|-----------|-------------|--------|
| char-level (65 vocab) | 1,115,394 | 1× |
| BPE (4096 vocab) | 403,715 | 2.76× |

### 架构变体参数对比

| 配置 | 参数量 | KV Cache/Token | 备注 |
|------|--------|----------------|------|
| Baseline | 10.8M | — | GPT-2 原版 |
| Modern | 10.7M | — | RoPE+SwiGLU+RMSNorm |
| Modern + GQA (2kv) | 9.5M | 减少 67% | 推理更快 |
| Modern + MoE (8e) | 60.3M | — | 计算量接近 Modern |
| Modern + LoRA (r=8) | 11.0M | — | 可训练参数 ~0.6M |
| Full Combo | 60.0M | 减少 67% | GQA+MoE+LoRA 全开 |

---

## 参考

- **Attention Is All You Need** — Vaswani et al., 2017
- **GPT-2** — Radford et al., 2019
- **nanoGPT** — Andrej Karpathy
- **RoFormer (RoPE)** — Su et al., 2021
- **GLU Variants Improve Transformer** — Shazeer, 2020
- **GQA: Training Generalized Multi-Query Transformer** — Ainslie et al., 2023
- **Outrageously Large Neural Networks: The Sparsely-Gated MoE Layer** — Shazeer et al., 2017
- **LoRA: Low-Rank Adaptation of Large Language Models** — Hu et al., 2021
- **LLaMA** — Touvron et al., 2023
- **LLaMA 2** — Touvron et al., 2023
- **LLaVA** — Liu et al., 2023
- **ReAct: Synergizing Reasoning and Acting in Language Models** — Yao et al., 2023
