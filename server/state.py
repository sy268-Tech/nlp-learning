"""
state.py — 全局模型状态（避免循环导入）
"""

import torch

_model = None
_encode = None
_decode = None
_config = None
_device = None
_banned_tokens = None


def set_state(model, encode, decode, config, device, banned_tokens=None):
    global _model, _encode, _decode, _config, _device, _banned_tokens
    _model = model
    _encode = encode
    _decode = decode
    _config = config
    _device = device
    _banned_tokens = banned_tokens


def get_state():
    return _model, _encode, _decode, _config, _device, _banned_tokens


def is_loaded() -> bool:
    return _model is not None
