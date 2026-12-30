# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Woojea (JEAWOO223)
# Made with Theseus. https://github.com/JEAWOO223/blackwell-fp8-lora
"""우리 커널 — transformers Qwen3.5 의 causal_conv1d_fn 을 FLA Triton causal_conv1d 로 바꿔 끼운다 (RTX 5070 Ti · WSL2).

근거 = conv_kernel_test.py(2026-10-16 WSL): 출력·dx·dweight·dbias 최대 상대오차 7.5e-3 · 7.4e-3 · 3.6e-3 · 4.6e-3(bf16 수준 = 같은 결과)
       · 1회 3.98 -> 3.30ms(1.2배) · 학습 1스텝(24층) 약 25ms 절약(약 1%).
대상 = 학습·프리필 경로의 causal_conv1d_fn 만(캐시가 있는 디코드 경로 causal_conv1d_update 는 그대로 — lev 는 프리필 전용).
FLA(triton) 가 없으면(Windows venv) 아무것도 안 하고 이유를 돌려준다. 끄기 = env LEV_FLA_CONV=0.
"""
from __future__ import annotations

import os


def apply() -> str:
    if os.environ.get("LEV_FLA_CONV", "1") == "0":
        return "conv patch off (LEV_FLA_CONV=0)"
    try:
        from fla.modules.conv.causal_conv1d import causal_conv1d as fla_conv
    except Exception as exc:  # noqa: BLE001 — Windows venv 엔 fla/triton 이 없다
        return f"conv patch not applied: could not import FLA ({type(exc).__name__}), transformers keeps its own code"
    import transformers.models.qwen3_5.modeling_qwen3_5 as m

    original = m.causal_conv1d_fn

    def causal_conv1d_fn(hidden_states, weight, bias=None, activation=None, **kwargs):
        # transformers [B, D, T] -> FLA [B, T, D] -> [B, D, T] · FLA 는 swish/silu 와 None 만 받는다
        if activation not in (None, "silu", "swish"):
            return original(hidden_states, weight, bias=bias, activation=activation, **kwargs)
        out, _ = fla_conv(hidden_states.transpose(1, 2).contiguous(), weight=weight, bias=bias,
                          activation=activation, backend="triton")
        return out.transpose(1, 2)

    causal_conv1d_fn.__wrapped_original__ = original
    m.causal_conv1d_fn = causal_conv1d_fn
    return "conv patch on: Qwen3.5 causal_conv1d_fn now runs the FLA Triton kernel"
