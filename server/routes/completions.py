"""
routes/completions.py — POST /v1/completions (OpenAI 兼容)
"""

import time
import torch
from fastapi import APIRouter, HTTPException

from server.schemas import (
    CompletionRequest, CompletionResponse,
    CompletionChoice, UsageInfo,
)

router = APIRouter()


def get_model_state():
    from server.state import get_state
    return get_state()


@router.post("/v1/completions", response_model=CompletionResponse)
async def completions(request: CompletionRequest):
    """
    OpenAI 兼容的 Completions API (文本补全)
    """
    model, encode, decode, config, device, banned_tokens = get_model_state()

    if model is None:
        raise HTTPException(status_code=503, detail="模型未加载")

    # 编码
    ids = torch.tensor([encode(request.prompt)], dtype=torch.long, device=device)
    if ids.size(1) > config.block_size:
        ids = ids[:, -config.block_size:]

    prompt_len = ids.size(1)

    # 生成
    out_ids = model.generate(
        ids, max_new_tokens=request.max_tokens,
        temperature=request.temperature, top_k=request.top_k,
        use_cache=True, banned_tokens=banned_tokens,
    )

    # 只返回新生成的部分
    new_ids = out_ids[0, prompt_len:].tolist()
    response_text = decode(new_ids)

    return CompletionResponse(
        id="cmpl-minigpt",
        created=int(time.time()),
        model=request.model,
        choices=[
            CompletionChoice(
                index=0,
                text=response_text,
                finish_reason="stop",
            )
        ],
        usage=UsageInfo(
            prompt_tokens=prompt_len,
            completion_tokens=len(new_ids),
            total_tokens=prompt_len + len(new_ids),
        ),
    )
