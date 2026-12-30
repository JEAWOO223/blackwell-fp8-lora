# SPDX-License-Identifier: MIT AND Apache-2.0
# Copyright (c) 2026 Woojea (JEAWOO223)
# The forward() in apply() follows peft 0.21.2, changed. Copyright 2023-present the HuggingFace Inc. team. See THIRD_PARTY_NOTICES.md
# Made with Theseus. https://github.com/JEAWOO223/blackwell-fp8-lora
"""LoRA 에필로그 한 패스 — PEFT lora.Linear.forward 의 `result + lora_B(lora_A(dropout(x))) * scaling` 를 `torch.add(result, lora, alpha=scaling)` 로
(RTX 5070 Ti · WSL2 · 2026-10-17 · 영역 프로파일에서 LoRA 에필로그 fwd 68 ms + 재계산 66 ms 중 [M,N] 곱 패스가 그 일부).

왜: 원식은 [M,N] 텐서에 mul(scaling) 과 add 두 커널 = 메모리 두 번 왕복. add(alpha) 는 같은 식을 한 커널로 한다(fp32 내부 누산 뒤 한 번 반올림 — 원식은 mul 뒤 한 번 더 반올림 · 차이 ≤ 1 ulp).
  역전파의 alpha 곱은 그대로 한 커널이라 바뀌는 것은 순전파·재계산의 mul 패스 하나씩.
무엇: 클래스 메서드를 전역으로 바꾼다(모델 생성 전·후 어느 때나). vanilla LoRA 경로만 — disable_adapters · merged · adapter_names · lora_variant 는 원본으로 넘긴다.
켜기: env LEV_LORA_ADD=1 (vram_probe.py · profile_regions.py · distill.py).
"""
from __future__ import annotations

import os

import torch

ENABLED = os.environ.get("LEV_LORA_ADD", "0") == "1"


def apply() -> str:
    if not ENABLED:
        return "LoRA add patch OFF, nothing changed. Set LEV_LORA_ADD=1 before importing this file"
    from peft.tuners.lora import layer as L

    if getattr(L.Linear.forward, "_lev_add_alpha", False):
        return "LoRA add patch: already on"
    orig = L.Linear.forward

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if (self.disable_adapters or self.merged or kwargs.get("adapter_names") is not None
                or any(a in self.lora_variant for a in self.active_adapters)):
            return orig(self, x, *args, **kwargs)
        self._check_forward_args(x, *args, **kwargs)
        for k in L.VARIANT_KWARG_KEYS:
            kwargs.pop(k, None)
        result = self.base_layer(x, *args, **kwargs)
        torch_result_dtype = result.dtype
        for a in self.active_adapters:
            if a not in self.lora_A:
                continue
            lora_A, lora_B, dropout, scaling = self.lora_A[a], self.lora_B[a], self.lora_dropout[a], self.scaling[a]
            xa = self._cast_input_dtype(x, lora_A.weight.dtype)
            result = torch.add(result, lora_B(lora_A(dropout(xa))), alpha=scaling)  # 한 패스
        return result.to(torch_result_dtype)

    forward._lev_add_alpha = True  # type: ignore[attr-defined]
    L.Linear.forward = forward
    return "LoRA add patch on: result + lora * scaling is now one torch.add(alpha=scaling)"
