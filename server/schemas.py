"""
schemas.py — Pydantic 请求/响应模型 (OpenAI 兼容)
"""

from pydantic import BaseModel, Field
from typing import Literal, Optional
import time


# ═════════════════════════════════════════════════════════════
# Chat Completions
# ═════════════════════════════════════════════════════════════

class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatCompletionRequest(BaseModel):
    model: str = "minigpt"
    messages: list[Message]
    temperature: float = Field(default=0.8, ge=0.0, le=2.0)
    max_tokens: int = Field(default=200, ge=1, le=2048)
    top_k: int = Field(default=40, ge=1, le=200)
    stream: bool = False


class ChatCompletionChoice(BaseModel):
    index: int = 0
    message: Optional[Message] = None
    delta: Optional[Message] = None
    finish_reason: str = "stop"


class UsageInfo(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatCompletionResponse(BaseModel):
    id: str = "chatcmpl-minigpt"
    object: str = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str = "minigpt"
    choices: list[ChatCompletionChoice]
    usage: UsageInfo = Field(default_factory=UsageInfo)


# ═════════════════════════════════════════════════════════════
# Completions
# ═════════════════════════════════════════════════════════════

class CompletionRequest(BaseModel):
    model: str = "minigpt"
    prompt: str
    temperature: float = Field(default=0.8, ge=0.0, le=2.0)
    max_tokens: int = Field(default=200, ge=1, le=2048)
    top_k: int = Field(default=40, ge=1, le=200)
    stream: bool = False


class CompletionChoice(BaseModel):
    index: int = 0
    text: str
    finish_reason: str = "stop"


class CompletionResponse(BaseModel):
    id: str = "cmpl-minigpt"
    object: str = "text_completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str = "minigpt"
    choices: list[CompletionChoice]
    usage: UsageInfo = Field(default_factory=UsageInfo)


# ═════════════════════════════════════════════════════════════
# Models
# ═════════════════════════════════════════════════════════════

class ModelInfo(BaseModel):
    id: str
    object: str = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "minigpt"


class ModelListResponse(BaseModel):
    object: str = "list"
    data: list[ModelInfo]


# ═════════════════════════════════════════════════════════════
# Health
# ═════════════════════════════════════════════════════════════

class HealthResponse(BaseModel):
    status: str = "ok"
    model_loaded: bool
    device: str
    model_params: str = ""
    architecture: str = ""
