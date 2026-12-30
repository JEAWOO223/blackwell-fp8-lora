# SPDX-License-Identifier: MIT AND BSD-3-Clause
# Copyright (c) 2026 Woojea (JEAWOO223)
# Rounding steps follow PyTorch c10. Copyright (c) 2016- Facebook, Inc and others. See THIRD_PARTY_NOTICES.md
# Made with Theseus. https://github.com/JEAWOO223/blackwell-fp8-lora
"""Tensor-wise FP8 quantization in Triton that rounds exactly once.

quant_tensorwise(x, dtype) -> (x_fp8, scale_inv)
    amax over |x|  ->  scale = FMAX / amax  ->  clamp(x * scale)  ->  e4m3 or e5m2

The obvious way to write the last step is `y.to(fp8)`. On sm_89 (RTX 40) Triton 3.8.0 and older cut fp32 down to fp16 first and
then round to FP8, so some values land one FP8 step away. Triton 3.9.0 fixed that (triton-lang/triton#11924), but torch 2.14 needs 3.8.
This kernel builds the FP8 byte from the fp32 bits instead: one rounding, nearest-even, the same rule PyTorch uses for float -> float8.
The output is bit-identical to the eager PyTorch path on RTX 40 and RTX 50.

To use it instead of fp8_quant_kernel.py:
    import fp8_linear, fp8_exact_quant
    fp8_linear.quant_tensorwise = fp8_exact_quant.quant_tensorwise
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

E4M3, E5M2 = torch.float8_e4m3fn, torch.float8_e5m2
FMAX = {E4M3: torch.finfo(E4M3).max, E5M2: torch.finfo(E5M2).max}

# MB   mantissa bits
# BIAS exponent bias of the FP8 format
# EMIN fp32 exponent field of the smallest normal FP8 number
# DEN  fp32 exponent field of the constant that snaps subnormals to the FP8 grid
_FORMAT = {
    E4M3: dict(MB=3, BIAS=7, EMIN=121, DEN=141),   # normals from 2^-6,  adding 2^14 leaves a grid of 2^-9
    E5M2: dict(MB=2, BIAS=15, EMIN=113, DEN=134),  # normals from 2^-14, adding 2^7  leaves a grid of 2^-16
}


@triton.jit
def _amax_kernel(x_ptr, amax_bits_ptr, n, BLOCK: tl.constexpr):
    # Non-negative floats order the same way as their bit patterns, so an integer atomic max is enough.
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    # The maximum is taken on the integers, not on the floats, because a float maximum skips NaN and would hide it.
    x = tl.load(x_ptr + offs, mask=offs < n, other=0.0).to(tl.float32)
    tl.atomic_max(amax_bits_ptr, tl.max(tl.abs(x).to(tl.int32, bitcast=True), axis=0))


@triton.jit
def _cast_exact_kernel(x_ptr, y_ptr, amax_ptr, scale_inv_ptr, n, FMAX: tl.constexpr,
                       MB: tl.constexpr, BIAS: tl.constexpr, EMIN: tl.constexpr, DEN: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    one = tl.full((), 1.0, tl.float32)
    # PyTorch evaluates `python_scalar / tensor` as reciprocal-then-multiply. Following that order keeps the scale bit-identical too.
    amax = tl.load(amax_ptr)
    amax = tl.where(amax == amax, tl.maximum(amax, 1e-12), amax)  # NaN stays NaN, so the scale is NaN as in PyTorch
    scale = tl.math.div_rn(one, amax) * FMAX
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    v = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32) * scale
    p = tl.clamp(v, -FMAX, FMAX)

    bits = p.to(tl.int32, bitcast=True)
    mag = bits & 0x7FFFFFFF
    SHIFT: tl.constexpr = 23 - MB
    # Normal range: rebias the exponent, then add (half - 1) plus the lowest kept bit. That is round-half-to-even.
    normal = (mag - ((127 - BIAS) << 23) + ((1 << (SHIFT - 1)) - 1) + ((mag >> SHIFT) & 1)) >> SHIFT
    # Subnormal range: adding a large power of two makes the fp32 adder round to the FP8 grid (also half-to-even).
    den = tl.full((BLOCK,), DEN << 23, tl.int32)
    subnormal = (mag.to(tl.float32, bitcast=True) + den.to(tl.float32, bitcast=True)).to(tl.int32, bitcast=True) - den
    code = tl.where(mag < (EMIN << 23), subnormal, normal) | ((bits >> 24) & 0x80)
    code = tl.where(v == v, code, 0x7F)  # The clamp turns NaN into -FMAX. PyTorch writes NaN, and 0x7F is NaN in both formats.

    tl.store(y_ptr + offs, code.to(tl.uint8), mask=mask)
    if pid == 0:
        tl.store(scale_inv_ptr, tl.math.div_rn(one, scale))


def quant_tensorwise(x: torch.Tensor, dtype: torch.dtype = E4M3, block: int = 8192):
    """Quantize a contiguous CUDA tensor to FP8 with one scale for the whole tensor. x ~= x_fp8 * scale_inv."""
    assert x.is_cuda and x.is_contiguous()
    n = x.numel()
    amax_bits = torch.zeros(1, device=x.device, dtype=torch.int32)
    y = torch.empty_like(x, dtype=dtype)
    scale_inv = torch.empty((), device=x.device, dtype=torch.float32)
    grid = (triton.cdiv(n, block),)
    _amax_kernel[grid](x, amax_bits, n, BLOCK=block, num_warps=8)
    _cast_exact_kernel[grid](x, y.view(torch.uint8), amax_bits.view(torch.float32), scale_inv, n,
                             FMAX=FMAX[dtype], BLOCK=block, num_warps=8, **_FORMAT[dtype])
    return y, scale_inv


def quant_eager(x: torch.Tensor, dtype: torch.dtype = E4M3):
    """The same computation in plain PyTorch. Reference for the tests."""
    fmax = FMAX[dtype]
    amax = x.abs().amax().float().clamp(min=1e-12)
    scale = fmax / amax
    return (x.float() * scale).clamp(-fmax, fmax).to(dtype), 1.0 / scale
