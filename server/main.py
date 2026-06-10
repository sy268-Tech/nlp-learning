"""
server/main.py — MiniGPT API 服务器入口

启动:
  python server/main.py
  python server/main.py --port 8080 --ckpt mini-gpt/mini-gpt-best.pt

API 端点:
  GET  /health                       健康检查
  GET  /v1/models                    列出模型
  POST /v1/chat/completions          OpenAI 兼容 Chat API
  POST /v1/completions               OpenAI 兼容 Completions API

测试:
  curl http://localhost:8000/health
  curl -X POST http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{"model":"minigpt","messages":[{"role":"user","content":"Hello"}]}'
"""

import os
import sys
import argparse
import logging

# 确保项目根目录在 path
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MINI_GPT = os.path.join(BASE, 'mini-gpt')
sys.path.insert(0, BASE)
sys.path.insert(0, MINI_GPT)

import torch
from fastapi import FastAPI

from server.state import set_state, is_loaded
from server.routes.chat import router as chat_router
from server.routes.completions import router as completions_router
from server.routes.models import router as models_router
from server.middleware import setup_cors, RequestLoggingMiddleware

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("minigpt-server")


# ═════════════════════════════════════════════════════════════
# 模型加载
# ═════════════════════════════════════════════════════════════

def load_model(ckpt_path: str | None = None):
    """加载训练好的模型到全局状态"""
    from config import GPTConfig
    from model import MiniGPT

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    logger.info(f"Device: {device.upper()}")

    # 自动搜索 checkpoint
    if ckpt_path is None:
        search = [
            os.path.join(MINI_GPT, 'mini-gpt-best.pt'),
            os.path.join(MINI_GPT, 'mini-gpt-final.pt'),
        ]
        for p in search:
            if os.path.exists(p):
                ckpt_path = p
                break

    if ckpt_path is None or not os.path.exists(str(ckpt_path)):
        logger.warning("No model checkpoint found. API will return 503.")
        return

    logger.info(f"Loading: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    config = ckpt.get('config', GPTConfig())

    # Tokenizer
    tt = ckpt.get('tokenizer_type', 'char')
    if tt in ('bpe', 'jieba'):
        tok_path = ckpt.get('tokenizer_path') or os.path.join(
            MINI_GPT, 'data', 'tokenizer', 'tokenizer.json')
        if tt == 'jieba':
            from chinese_tokenizer import JiebaBPETokenizer
            tok = JiebaBPETokenizer(tok_path)
        else:
            from tokenizer import BPETokenizer
            tok = BPETokenizer(tok_path)
        encode = lambda s: tok.encode(s)
        decode = lambda ids: tok.safe_decode(ids)
        logger.info(f"Tokenizer: BPE ({tok.vocab_size} vocab)")
    else:
        stoi, itos = ckpt['stoi'], ckpt['itos']
        encode = lambda s: [stoi.get(c, 0) for c in s]
        decode = lambda ids: ''.join([itos.get(i, '?') for i in ids])
        logger.info(f"Tokenizer: char-level ({len(stoi)} vocab)")

    model = MiniGPT(config).to(device)
    model.load_state_dict(ckpt['model_state_dict'])
    model.eval()

    # 合并 LoRA (如果用了)
    if config.lora_r > 0:
        model.merge_lora()
        logger.info("LoRA weights merged for inference")

    # 构建垃圾 token 掩码
    banned_tokens = None
    if tt in ('bpe', 'jieba'):
        is_junk = tok.build_junk_token_mask()
        banned_tokens = torch.tensor(is_junk, device=device)
        n_junk = sum(is_junk)
        if n_junk > 0:
            logger.info(f"Token filter: blocking {n_junk} junk tokens (U+FFFD)")

    n = sum(p.numel() for p in model.parameters())
    arch = _describe_arch(config)
    logger.info(f"Model: {n/1e6:.1f}M params | Vocab: {config.vocab_size}")
    logger.info(f"Architecture: {arch}")
    logger.info("Model ready!")

    # 保存到全局状态
    set_state(model, encode, decode, config, device, banned_tokens)


def _describe_arch(config) -> str:
    parts = []
    if config.use_rms_norm: parts.append("RMSNorm")
    if config.n_experts > 0: parts.append(f"MoE({config.n_experts}e)")
    elif config.use_swiglu: parts.append("SwiGLU")
    if config.n_kv_heads > 0: parts.append(f"GQA({config.n_kv_heads}kv)")
    if config.use_rope: parts.append("RoPE")
    if config.lora_r > 0: parts.append(f"LoRA(r={config.lora_r})")
    return " + ".join(parts) if parts else "GPT-2 baseline"


# ═════════════════════════════════════════════════════════════
# 构建 App
# ═════════════════════════════════════════════════════════════

def create_app() -> FastAPI:
    app = FastAPI(
        title="MiniGPT API",
        description="OpenAI-compatible REST API for MiniGPT language model",
        version="1.0.0",
    )

    # 中间件
    setup_cors(app)
    app.add_middleware(RequestLoggingMiddleware)

    # 路由
    app.include_router(chat_router)
    app.include_router(completions_router)
    app.include_router(models_router)

    @app.on_event("startup")
    async def startup():
        logger.info("=" * 50)
        logger.info("MiniGPT API Server starting...")
        if is_loaded():
            logger.info("Model: loaded")
        else:
            logger.info("Model: NOT loaded (endpoints will return 503)")
        logger.info("=" * 50)

    @app.get("/")
    async def root():
        return {
            "message": "MiniGPT API Server",
            "docs": "/docs",
            "health": "/health",
            "models": "/v1/models",
        }

    return app


# ═════════════════════════════════════════════════════════════
# 入口
# ═════════════════════════════════════════════════════════════

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MiniGPT API Server")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址")
    parser.add_argument("--port", type=int, default=8000, help="端口")
    parser.add_argument("--ckpt", default=None, help="模型 checkpoint 路径")
    parser.add_argument("--reload", action="store_true", help="热重载 (开发模式)")

    args = parser.parse_args()

    # 加载模型
    load_model(args.ckpt)

    # 启动
    import uvicorn
    app = create_app()
    logger.info(f"Server: http://{args.host}:{args.port}")
    logger.info(f"Docs:  http://{args.host}:{args.port}/docs")

    uvicorn.run(
        app if not args.reload else "server.main:create_app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        factory=args.reload,
    )
