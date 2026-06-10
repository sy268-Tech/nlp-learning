"""
routes/models.py — GET /v1/models + GET /health
"""

import time
from fastapi import APIRouter

from server.schemas import ModelInfo, ModelListResponse, HealthResponse

router = APIRouter()


def get_model_state():
    from server.state import get_state
    model, _enc, _dec, config, device, _ban = get_state()
    return model, config, device


@router.get("/v1/models", response_model=ModelListResponse)
async def list_models():
    """列出可用模型"""
    model, config, device = get_model_state()
    model_id = f"minigpt-{_get_arch_name(config)}"

    models = [
        ModelInfo(id=model_id, created=int(time.time()), owned_by="minigpt"),
    ]

    # 如果有 LoRA，也列出 adapter 版本
    if config.lora_r > 0:
        models.append(ModelInfo(
            id=f"{model_id}-lora-r{config.lora_r}",
            created=int(time.time()),
            owned_by="minigpt",
        ))

    return ModelListResponse(data=models)


@router.get("/health", response_model=HealthResponse)
async def health():
    """健康检查"""
    model, config, device = get_model_state()

    if model is not None:
        n_params = sum(p.numel() for p in model.parameters())
        return HealthResponse(
            status="ok",
            model_loaded=True,
            device=device,
            model_params=f"{n_params/1e6:.1f}M",
            architecture=_get_arch_name(config),
        )
    else:
        return HealthResponse(
            status="ok",
            model_loaded=False,
            device=device,
            model_params="N/A",
            architecture="N/A",
        )


def _get_arch_name(config) -> str:
    """生成架构描述"""
    parts = []
    if config.use_rms_norm: parts.append("RMSNorm")
    if config.use_swiglu: parts.append("SwiGLU")
    if config.use_rope: parts.append("RoPE")
    if config.n_kv_heads > 0: parts.append(f"GQA")
    if config.n_experts > 0: parts.append(f"MoE")
    return "+".join(parts) if parts else "baseline"
