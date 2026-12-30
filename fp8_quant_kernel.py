# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Woojea (JEAWOO223)
# Made with Theseus. https://github.com/JEAWOO223/blackwell-fp8-lora
"""우리 커널 1호 — FP8 텐서 단위 동적 양자화(최댓값 → 스케일 → 변환)를 Triton 커널 2개로 (RTX 5070 Ti · WSL2).

PyTorch 기본 연산(abs · amax · float 사본 · 곱 · clamp · 캐스트)은 fp32 중간 사본을 만들어 텐서 하나에 0.35~1.5ms 가 들었다
(fp8_lora_bench 2026-10-17 · 1스텝 450ms). 여기서는
  1) _amax_kernel : 블록별 |x| 최댓값 → int32 비트로 atomic_max(음이 아닌 float 은 비트 순서 = 값 순서)
  2) _cast_kernel : 스케일 = FMAX / amax · clamp · FP8 저장 · 0번 프로그램이 scale_inv 저장
로 x 를 두 번 읽고 1바이트씩 쓴다. quant_tensorwise(x, dtype) -> (x_fp8, scale_inv) 는 eager 와 비트 단위로 같은 것이 목표.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

F8MAX = {torch.float8_e4m3fn: torch.finfo(torch.float8_e4m3fn).max, torch.float8_e5m2: torch.finfo(torch.float8_e5m2).max}


@triton.jit
def _amax_kernel(x_ptr, amax_bits_ptr, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    x = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32)
    a = tl.max(tl.abs(x).to(tl.int32, bitcast=True), axis=0)  # on the integers: a float maximum skips NaN and would hide it
    tl.atomic_max(amax_bits_ptr, a)


@triton.jit
def _cast_kernel(x_ptr, y_ptr, amax_ptr, sinv_ptr, n, FMAX: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    amax = tl.load(amax_ptr)
    amax = tl.where(amax == amax, tl.maximum(amax, 1e-12), amax)  # NaN stays NaN, as in PyTorch
    scale = tl.math.div_rn(tl.full((), FMAX, tl.float32), amax)  # IEEE 정확 나눗셈 — 기본 '/' 는 근사(div.full)라 eager 와 비트가 갈렸다
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < n
    v = tl.load(x_ptr + offs, mask=m, other=0.0).to(tl.float32) * scale
    y = tl.where(v == v, tl.clamp(v, -FMAX, FMAX), v)  # clamp 는 NaN 을 -FMAX 로 바꾼다 — PyTorch 처럼 NaN 으로 남긴다
    tl.store(y_ptr + offs, y.to(y_ptr.dtype.element_ty), mask=m)
    if pid == 0:
        tl.store(sinv_ptr, tl.math.div_rn(tl.full((), 1.0, tl.float32), scale))


def quant_tensorwise(x: torch.Tensor, dtype=torch.float8_e4m3fn, block: int = 8192):
    assert x.is_cuda and x.is_contiguous()
    n = x.numel()
    amax_bits = torch.zeros(1, device=x.device, dtype=torch.int32)
    y = torch.empty_like(x, dtype=dtype)
    sinv = torch.empty((), device=x.device, dtype=torch.float32)
    grid = (triton.cdiv(n, block),)
    _amax_kernel[grid](x, amax_bits, n, BLOCK=block, num_warps=8)
    _cast_kernel[grid](x, y, amax_bits.view(torch.float32), sinv, n, FMAX=F8MAX[dtype], BLOCK=block, num_warps=8)
    return y, sinv


def quant_eager(x: torch.Tensor, dtype=torch.float8_e4m3fn):  # fp8_lora_bench.py 와 같은 기준 경로
    fmax = F8MAX[dtype]
    amax = x.abs().amax().float().clamp(min=1e-12)
    scale = fmax / amax
    return (x.float() * scale).clamp(-fmax, fmax).to(dtype), (1.0 / scale)
