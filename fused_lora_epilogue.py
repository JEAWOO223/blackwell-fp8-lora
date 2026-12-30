# SPDX-License-Identifier: MIT AND Apache-2.0
# Copyright (c) 2026 Woojea (JEAWOO223)
# The forward() in apply() follows peft 0.21.2, changed. Copyright 2023-present the HuggingFace Inc. team. See THIRD_PARTY_NOTICES.md
# Made with Theseus. https://github.com/JEAWOO223/blackwell-fp8-lora
"""LoRA 에필로그 융합 커널(1단) — base[M,N](FP8 GEMM 산출 · bf16) + s · (xA[M,R] @ Bᵀ[R,N]) 를 Triton 한 커널로
(RTX 5070 Ti · WSL2 · 2026-10-17 · '뇌 주름' = 융합으로 [M,N] 왕복을 줄인다).

현재(PEFT): lora_B(xA) 가 [M,N] 을 쓰고 · *scaling 이 [M,N] 을 읽고 쓰고 · result+… 가 둘을 읽어 쓴다 = [M,N] 5회 왕복.
융합: GEMM 결과 타일을 한 번 읽으며 rank-R 보정을 레지스터(fp32)에서 더해 한 번 쓴다 = 2회. 반올림도 한 번(현행은 lora_B 산출 bf16 → 곱 bf16 → 합 bf16 세 번).
설계 결정(2026-10-17):
  - dropout · lora_A 는 커널 밖(torch autograd · 마스크·재계산 RNG 는 checkpoint 가 복원) → 커널엔 dropout 없음.
  - fp32 레지스터 누산 뒤 bf16 한 번 → 비트 동일이 아니라 'fp32 기준값 대비 오차 ≤ 현행 경로 오차' 로 검사(test_fused_lora.py · 꼬리 M/N · 비연속 stride 포함).
  - 결정적(원자 연산 없음) · autotune 키 = N · R 만(M 은 배치마다 바뀜 → FLA NB 키 재벤치 폭탄 재발 금지).
  - 역전파 1단: d_base = dout(복사 없음) · d_xA = s·dout·B · dB = s·doutᵀ·xA (작은 GEMM · bf16 dout · e5m2 양자화본 아님) · dx 의 LoRA 항은 lora_A autograd 경유([M,K] 재질화 — 대칭 융합은 2단).
  - 폴백: r 이 16·32·64 가 아니거나 base/xA 가 bf16 이 아니면(autocast 꺼짐) 원식.
켜기: env LEV_LORA_FUSED=1 (vram_probe.py · profile_regions.py · distill.py). lora_epilogue_patch(LEV_LORA_ADD)와 동시 사용 금지(같은 forward 를 바꾼다).
"""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

ENABLED = os.environ.get("LEV_LORA_FUSED", "0") == "1"
_RANKS = (16, 32, 64)


@triton.autotune(
    configs=[triton.Config({"BM": bm, "BN": bn}, num_warps=w, num_stages=st)
             for bm, bn, w, st in ((64, 64, 4, 2), (64, 128, 4, 2), (128, 64, 4, 2), (128, 128, 8, 2), (32, 128, 4, 2), (64, 256, 8, 2))],
    key=["N", "R"],  # ⚠ M 을 넣지 않는다 — 배치마다 바뀌어 재벤치 폭탄(FLA NB 키 사고)
)
@triton.jit
def _rank_update_kernel(base_ptr, g_ptr, w_ptr, out_ptr, M, N, scale,
                        s_bm, s_bn, s_gm, s_gr, s_wr, s_wn, s_om, s_on,
                        R: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rl = rm.to(tl.int64)  # row * stride passes 2**31 on very large outputs
    rn = pid_n * BN + tl.arange(0, BN)
    rc = rn.to(tl.int64)  # and so does column * stride when the base is a transposed view
    rr = tl.arange(0, R)
    mm = rm < M
    nn = rn < N
    g = tl.load(g_ptr + rl[:, None] * s_gm + rr[None, :] * s_gr, mask=mm[:, None], other=0.0).to(tl.bfloat16)   # [BM, R]
    w = tl.load(w_ptr + rr[:, None] * s_wr + rn[None, :] * s_wn, mask=nn[None, :], other=0.0).to(tl.bfloat16)   # [R, BN]
    acc = tl.dot(g, w, out_dtype=tl.float32)                                                                     # bf16×bf16 → fp32 (현행 autocast matmul 과 같은 입력 정밀도)
    tile = mm[:, None] & nn[None, :]
    b = tl.load(base_ptr + rl[:, None] * s_bm + rc[None, :] * s_bn, mask=tile, other=0.0).to(tl.float32)
    o = b + scale * acc
    tl.store(out_ptr + rl[:, None] * s_om + rn[None, :] * s_on, o.to(tl.bfloat16), mask=tile)


def rank_update(base: torch.Tensor, g: torch.Tensor, w_t: torch.Tensor, scale: float) -> torch.Tensor:
    """out[M,N] = base + scale·(g @ w_t) · base bf16 [M,N](임의 stride) · g [M,R] · w_t [R,N](전치 뷰 가능) → 새 bf16 연속 텐서."""
    M, N = base.shape
    R = g.shape[1]
    assert w_t.shape == (R, N), (w_t.shape, R, N)
    out = torch.empty((M, N), dtype=torch.bfloat16, device=base.device)
    grid = lambda meta: (triton.cdiv(M, meta["BM"]), triton.cdiv(N, meta["BN"]))  # noqa: E731
    _rank_update_kernel[grid](base, g, w_t, out, M, N, float(scale),
                              base.stride(0), base.stride(1), g.stride(0), g.stride(1), w_t.stride(0), w_t.stride(1), out.stride(0), out.stride(1), R=R)
    return out


class FusedRankUpdate(torch.autograd.Function):
    """out = base + s·(g @ weightᵀ) — weight 는 PEFT lora_B.weight [N,R](fp32 마스터)."""

    @staticmethod
    def forward(ctx, base, g, weight, scale):
        out = rank_update(base, g, weight.t(), scale)
        ctx.save_for_backward(g, weight)
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, dout):
        g, weight = ctx.saved_tensors
        s = ctx.scale
        dg = dw = None
        if ctx.needs_input_grad[1]:
            dg = torch.matmul(dout, weight.to(dout.dtype)) * s            # [M,N]@[N,R] · bf16 dout(e5m2 아님)
        if ctx.needs_input_grad[2]:
            dw = (torch.matmul(dout.t(), g.to(dout.dtype)) * s).to(weight.dtype)  # [N,M]@[M,R] → [N,R] · fp32 마스터로
        return dout, dg, dw, None


def fused_ok(result: torch.Tensor, xa: torch.Tensor, r: int) -> bool:
    return (r in _RANKS and result.dtype == torch.bfloat16 and xa.dtype == torch.bfloat16 and result.dim() >= 2
            and result.shape[:-1] == xa.shape[:-1] and result.is_cuda)


def apply() -> str:
    """PEFT lora.Linear.forward 를 바꾼다(vanilla LoRA 경로만 · 나머지는 원본으로)."""
    if not ENABLED:
        return "fused LoRA add OFF, nothing changed. Set LEV_LORA_FUSED=1 before importing this file"
    if os.environ.get("LEV_LORA_ADD", "0") == "1":
        raise RuntimeError("LEV_LORA_FUSED and LEV_LORA_ADD replace the same forward. Turn on only one")
    from peft.tuners.lora import layer as L

    if getattr(L.Linear.forward, "_lev_fused", False):
        return "fused LoRA add: already on"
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
            xa = lora_A(dropout(self._cast_input_dtype(x, lora_A.weight.dtype)))   # [..., R] · autocast 면 bf16
            r = lora_B.weight.shape[1]
            if fused_ok(result, xa, r):
                shape = result.shape
                result = FusedRankUpdate.apply(result.reshape(-1, shape[-1]), xa.reshape(-1, r), lora_B.weight, scaling).view(shape)
            else:
                result = result + lora_B(xa) * scaling
        return result.to(torch_result_dtype)

    forward._lev_fused = True  # type: ignore[attr-defined]
    L.Linear.forward = forward
    return "fused LoRA add on: base + s * (xA) @ B.T runs in one Triton kernel"
