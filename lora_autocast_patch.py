# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Woojea (JEAWOO223)
# Made with Theseus. https://github.com/JEAWOO223/blackwell-fp8-lora
"""LoRA 분기를 bf16 으로 — fp32 마스터 가중치는 그대로, 활성화만 bf16 (RTX 5070 Ti · WSL2 · 2026-10-17).

왜: PEFT get_peft_model 기본(autocast_adapter_dtype=True)이 bf16 기반 모델의 LoRA A/B 를 fp32 로 올린다. lev 학습 루프엔 autocast 가 없어
lora.Linear.forward 가 x(bf16) 를 fp32 로 복사 → dropout(fp32) → lora_A·lora_B 를 fp32 로 계산 → [M,N] fp32 산출에 scaling 곱 → result(bf16)+fp32 로
[M,N] fp32 승격 → 다시 bf16 으로 복사한다. 200층 × (순전파 + 재계산 + 역전파) 의 fp32 복사·elementwise 가 프로파일 'elementwise 784ms' 의 큰 몫이다.
무엇: ① LoRA 층의 입력 캐스트를 끈다(PEFT 공식 스위치 cast_input_dtype_enabled=False) ② 모델 순전파를 torch.autocast(bf16) 로 감싼다 —
  autocast 가 lora_A/B 의 fp32 가중치만 호출마다 bf16 으로 내려(2560×32 · 작다) 행렬곱·dropout·덧셈이 전부 bf16 [M,N] 에서 돈다.
  기반 모델은 이미 bf16 이라 autocast 가 바꾸는 것은 LoRA 분기와(fp32 입력을 받는) 머리 행렬곱뿐 · RMSNorm 의 명시적 .float() 는 그대로.
  옵티마이저는 fp32 마스터 가중치를 그대로 갱신한다(bf16 가중치로 내리면 lr 2e-5 갱신이 bf16 간격(≈6e-5 @0.02) 아래로 사라진다 — 그래서 F1 '가중치 bf16' 은 안 쓴다).
켜기: env LEV_LORA_AUTOCAST=1 (distill.py · profile_*.py · vram_probe.py 가 읽는다).
"""
from __future__ import annotations

import contextlib
import functools
import os

import torch

ENABLED = os.environ.get("LEV_LORA_AUTOCAST", "0") == "1"


def disable_input_cast(model: torch.nn.Module) -> int:
    """LoRA 층(PEFT LoraLayer)의 입력 dtype 캐스트를 끈다 — autocast 안에서만 안전(끄고 autocast 없으면 dtype 불일치 오류)."""
    n = 0
    for m in model.modules():
        if hasattr(m, "lora_A") and hasattr(m, "_cast_input_dtype"):
            m.cast_input_dtype_enabled = False
            n += 1
    return n


def autocast_wrap(fn):
    """candidate_logits 같은 순전파 함수를 bf16 autocast 로 감싼다(역전파는 autograd 가 같은 dtype 규칙을 따른다)."""

    @functools.wraps(fn)
    def inner(*a, **k):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return fn(*a, **k)

    return inner


def apply(model: torch.nn.Module, loop_module) -> str:
    """distill.py 가 부른다: 모델의 LoRA 입력 캐스트 끄기 + loop.candidate_logits 를 autocast 로 교체."""
    if not ENABLED:
        return "LoRA autocast patch OFF, nothing changed. Set LEV_LORA_AUTOCAST=1 before importing this file"
    n = disable_input_cast(model)
    if not getattr(loop_module.candidate_logits, "_lev_autocast", False):
        w = autocast_wrap(loop_module.candidate_logits)
        w._lev_autocast = True
        loop_module.candidate_logits = w
    return f"LoRA autocast patch on: input cast off in {n} LoRA layers, candidate_logits runs under bf16 autocast"


@contextlib.contextmanager
def maybe_autocast():
    """프로파일·탐침 스크립트용 — 켜져 있으면 autocast, 아니면 그대로."""
    if ENABLED:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            yield
    else:
        yield
