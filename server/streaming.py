"""
streaming.py — SSE 流式输出
"""

import json
import time
import torch
import torch.nn.functional as F
from typing import AsyncGenerator


async def generate_stream_response(
    model, encode, decode, config,
    messages: list, temperature: float, max_tokens: int,
    top_k: int, device: str, model_name: str = "minigpt",
    banned_tokens=None,
) -> AsyncGenerator[str, None]:
    """
    流式生成 SSE 事件

    格式: data: {"choices": [{"delta": {"content": "token"}}]}\n\n
    """
    # ── 构建 prompt ──
    prompt = _build_chat_prompt(messages)

    ids = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
    if ids.size(1) > config.block_size:
        ids = ids[:, -config.block_size:]

    prompt_len = ids.size(1)
    model.clear_kv_cache()

    created = int(time.time())
    generated_ids = []   # 累积所有生成的 token ID
    prev_decoded = ""    # 上次已输出的解码文本（用于增量提取）

    for step in range(max_tokens):
        if step == 0:
            logits, _ = model(ids, use_cache=True, start_pos=0)
        else:
            logits, _ = model(ids[:, -1:], use_cache=True,
                            start_pos=prompt_len + step - 1)

        logits = logits[:, -1, :] / temperature

        # 屏蔽垃圾 token（ByteLevel BPE 中单独解码为 � 的项）
        if banned_tokens is not None:
            logits[:, banned_tokens] = float('-inf')

        if top_k:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = float('-inf')

        probs = F.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        ids = torch.cat([ids, next_id], dim=1)
        generated_ids.append(next_id.item())

        # 批量解码所有已生成的 token（而非逐 token 解码），避免
        # ByteLevel BPE 因部分字节序列产生乱码（如 � / 替换字符）
        current_decoded = decode(generated_ids)
        new_text = current_decoded[len(prev_decoded):]
        prev_decoded = current_decoded

        if new_text:
            # SSE 格式
            chunk = {
                "id": "chatcmpl-minigpt",
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{
                    "index": 0,
                    "delta": {"content": new_text},
                    "finish_reason": None,
                }],
            }
            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

    generated_count = len(generated_ids)

    # 结束信号
    final_chunk = {
        "id": "chatcmpl-minigpt",
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_name,
        "choices": [{
            "index": 0,
            "delta": {},
            "finish_reason": "stop",
        }],
        "usage": {
            "prompt_tokens": prompt_len,
            "completion_tokens": generated_count,
            "total_tokens": prompt_len + generated_count,
        },
    }
    yield f"data: {json.dumps(final_chunk, ensure_ascii=False)}\n\n"
    yield "data: [DONE]\n\n"

    model.clear_kv_cache()


def _build_chat_prompt(messages: list) -> str:
    """构建对话 prompt"""
    parts = []
    for msg in messages:
        role = msg.get("role", msg.role if hasattr(msg, "role") else "user")
        content = msg.get("content", msg.content if hasattr(msg, "content") else "")
        if role == "system":
            parts.append(f"系统: {content}")
        elif role == "user":
            parts.append(f"用户: {content}")
        elif role == "assistant":
            parts.append(f"助手: {content}")
    parts.append("助手:")
    return "\n".join(parts)
