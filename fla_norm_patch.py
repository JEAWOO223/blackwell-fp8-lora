# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Woojea (JEAWOO223)
# Made with Theseus. https://github.com/JEAWOO223/blackwell-fp8-lora
"""Qwen3.5 의 두 RMSNorm 을 FLA Triton 융합 커널로 — 커널 3호 후보 B (RTX 5070 Ti · WSL2 · 2026-10-17).

왜: transformers `Qwen3_5RMSNorm`(층마다 2 + q/k norm + 최종) 과 `Qwen3_5RMSNormGated`(GDN 출력 · 24층) 는 순수 torch 라
  fp32 승격 → pow → mean → rsqrt → mul → (1+w) 곱 → bf16 재캐스트가 **연산 6~7개 · 메모리 왕복 6~7회**로 돌고, gradient checkpointing
  재계산과 역전파까지 세 번 돈다. FLA 0.5.2 의 `fla.modules.RMSNorm` · `FusedRMSNormGated` 는 같은 식을 Triton 한 커널(fwd+bwd)로 한다.
무엇: 모듈을 교체한다(가중치는 전부 동결이라 값만 옮긴다).
  - Qwen3_5RMSNorm(x) = norm(x.float()) * (1 + w.float()) → .type_as(x)  ⇒ FLA RMSNorm(weight = 1 + w · fp32 저장 — bf16 로 더하면 반올림)
  - Qwen3_5RMSNormGated(x, g) = (w * norm(x.float()).to(bf16)) * silu(g.float()) → .to(bf16)  ⇒ FLA FusedRMSNormGated(activation='swish' · weight = w)
    (Qwen 은 w 곱을 bf16 에서, FLA 는 fp32 에서 한다 — 그 자리 반올림 차이만 있다 · test_fla_norm.py 로 y·dx 대조)
켜기: env LEV_FLA_NORM=1 (vram_probe.py · profile_regions.py · distill.py). 끄기 = 기본.
"""
from __future__ import annotations

import os
import sys

import torch

ENABLED = os.environ.get("LEV_FLA_NORM", "0") == "1"


def _swap(parent: torch.nn.Module, name: str, new: torch.nn.Module) -> None:
    setattr(parent, name, new)


def pin_autotune_keys() -> str:
    """FLA norm 4커널의 Triton autotune 키에서 'NB'(행 블록 수 = 토큰 수 ÷ 블록) 를 뗀다.

    왜: go3c(2026-10-17 14:56) 실측 — 배치마다 시퀀스 길이가 달라 NB 가 바뀌면 autotune 이 configs 6~9개를 다시 벤치(+특화 재컴파일)해
    스텝이 9 s · 1.6~1.7 s 로 튀었다(깨끗한 스텝은 1.02 s 로 기준 1.36 s 보다 25% 빠른데 평균은 더 느렸다). 키에서 빼면 D(열 수)마다
    한 번 고른 config 를 NB 가 달라도 그대로 쓴다 — 블록 수에 따른 최적 num_warps 차이는 작다(이득 대부분이 메모리 왕복 축소).
    """
    import fla.modules  # noqa: F401 — norm 모듈을 불러온다(0.5 는 fla.modules.layernorm · fused_norm_gate, 0.6 은 fla.modules.norm.* 로 자리가 다르다)

    n = 0
    for mod in [m for k, m in sorted(sys.modules.items()) if k.startswith("fla.modules.") and k.split(".")[-1] in ("layernorm", "fused_norm_gate")]:
        for name in dir(mod):
            if not name.endswith("_kernel"):
                continue
            o = getattr(mod, name)
            while o is not None and not hasattr(o, "keys"):
                o = getattr(o, "fn", None)
            if o is not None and "NB" in getattr(o, "keys", []):
                o.keys = [k for k in o.keys if k != "NB"]
                n += 1
    return f"'NB' taken out of the autotune keys of {n} kernels"


def apply(model: torch.nn.Module) -> str:
    if not ENABLED:
        return "norm patch OFF, nothing changed. Set LEV_FLA_NORM=1 before importing this file"
    from fla.modules import FusedRMSNormGated, RMSNorm

    pinned = pin_autotune_keys() if os.environ.get("LEV_FLA_NORM_PIN", "1") == "1" else "autotune keys left alone (LEV_FLA_NORM_PIN=0)"

    n_plain = n_gated = 0
    for name, m in list(model.named_modules()):
        cls = type(m).__name__
        if cls not in ("Qwen3_5RMSNorm", "Qwen3_5RMSNormGated"):
            continue
        parent_name, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        w = m.weight.detach()
        dev = w.device
        if cls == "Qwen3_5RMSNorm":
            new = RMSNorm(w.numel(), eps=m.eps, device=dev, dtype=torch.float32)
            with torch.no_grad():
                new.weight.copy_(1.0 + w.float())
            n_plain += 1
        else:
            new = FusedRMSNormGated(w.numel(), eps=m.variance_epsilon, activation="swish", device=dev, dtype=torch.float32)
            with torch.no_grad():
                new.weight.copy_(w.float())
            n_gated += 1
        new.weight.requires_grad_(m.weight.requires_grad)
        _swap(parent, attr, new)
    return f"norm patch on: {n_plain} RMSNorm and {n_gated} RMSNormGated replaced, {pinned}"
