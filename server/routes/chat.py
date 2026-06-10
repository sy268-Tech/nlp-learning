"""
routes/chat.py — POST /v1/chat/completions (OpenAI 兼容)
"""

import time
import torch
import torch.nn.functional as F
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from server.schemas import (
    ChatCompletionRequest, ChatCompletionResponse,
    ChatCompletionChoice, Message, UsageInfo,
)
from server.streaming import generate_stream_response

router = APIRouter()


def get_model_state():
    """获取全局模型状态"""
    from server.state import get_state
    return get_state()


@router.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(request: ChatCompletionRequest):
    """
    OpenAI 兼容的 Chat Completions API

    支持流式 (stream=True) 和非流式两种模式。
    """
    model, encode, decode, config, device, banned_tokens = get_model_state()

    if model is None:
        raise HTTPException(status_code=503, detail="模型未加载")

    # ── 构建 prompt ──
    prompt = _build_prompt(request.messages)

    # ── 流式输出 ──
    if request.stream:
        return StreamingResponse(
            generate_stream_response(
                model, encode, decode, config,
                request.messages, request.temperature,
                request.max_tokens, request.top_k,
                device, request.model, banned_tokens,
            ),
            media_type="text/event-stream",
        )

    # ── 非流式输出 ──
    ids = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
    if ids.size(1) > config.block_size:
        ids = ids[:, -config.block_size:]

    prompt_len = ids.size(1)

    out_ids = model.generate(
        ids, max_new_tokens=request.max_tokens,
        temperature=request.temperature, top_k=request.top_k,
        use_cache=True, banned_tokens=banned_tokens,
    )

    # 只取新生成的部分
    new_ids = out_ids[0, prompt_len:].tolist()
    response_text = decode(new_ids)

    return ChatCompletionResponse(
        id="chatcmpl-minigpt",
        created=int(time.time()),
        model=request.model,
        choices=[
            ChatCompletionChoice(
                index=0,
                message=Message(role="assistant", content=response_text),
                finish_reason="stop",
            )
        ],
        usage=UsageInfo(
            prompt_tokens=prompt_len,
            completion_tokens=len(new_ids),
            total_tokens=prompt_len + len(new_ids),
        ),
    )


def _build_prompt(messages: list[Message]) -> str:
    """构建对话 prompt"""
    parts = []
    for msg in messages:
        role = msg.role if hasattr(msg, "role") else msg.get("role", "user")
        content = msg.content if hasattr(msg, "content") else msg.get("content", "")
        if role == "system":
            parts.append(f"系统: {content}")
        elif role == "user":
            parts.append(f"用户: {content}")
        elif role == "assistant":
            parts.append(f"助手: {content}")
    parts.append("助手:")
    return "\n".join(parts)
