# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Woojea (JEAWOO223)
# Made with Theseus. https://github.com/JEAWOO223/blackwell-fp8-lora
"""SwiGLU 융합 — Qwen3_5MLP.forward 의 `act(gate_proj(x)) * up_proj(x)` 를 FLA Triton `swiglu(gate, up)` 한 커널(fwd + fwdbwd)로
(RTX 5070 Ti · WSL2 · 2026-10-17 · 영역 프로파일: MLP 비-GEMM fwd 17 + 재계산 17 + silu bwd 10 + mul bwd 몫).

왜: torch 는 silu([M,I]) 와 mul([M,I]) 두 커널 · 역전파도 silu_backward + mul backward 두세 커널. FLA swiglu 는 fwd 1 · bwd 1(swiglu_fwdbwd_kernel · 재계산 포함).
무엇: 모듈 인스턴스의 forward 를 바꾼다(가중치·GEMM 경로는 그대로 · gate/up/down 은 FP8FrozenLinear + LoRA 래퍼라 영향 없음). hidden_act 가 silu 일 때만.
켜기: env LEV_SWIGLU=1 (vram_probe.py · profile_regions.py · distill.py). 수치 대조 = test_patches2.py.
"""
from __future__ import annotations

import os

import torch

ENABLED = os.environ.get("LEV_SWIGLU", "0") == "1"


def apply(model: torch.nn.Module) -> str:
    if not ENABLED:
        return "SwiGLU patch OFF, nothing changed. Set LEV_SWIGLU=1 before importing this file"
    from fla.modules.activations import swiglu

    n = skipped = 0
    for m in model.modules():
        if type(m).__name__ != "Qwen3_5MLP":
            continue
        if getattr(getattr(m, "config", None), "hidden_act", "silu") != "silu":
            skipped += 1
            continue

        def fwd(x, _m=m):
            return _m.down_proj(swiglu(_m.gate_proj(x), _m.up_proj(x)))

        m.forward = fwd
        n += 1
    return f"SwiGLU patch on: {n} Qwen3_5MLP modules use the FLA kernel, {skipped} skipped"
