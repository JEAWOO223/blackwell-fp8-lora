# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Woojea (JEAWOO223)
# Made with Theseus. https://github.com/JEAWOO223/blackwell-fp8-lora
"""FP8 고정 기반 Linear — LoRA 학습용(기반 가중치는 고정 · wgrad 없음) (RTX 5070 Ti · WSL2).

순전파 y = x @ W^T : x 는 우리 커널(fp8_quant_kernel.quant_tensorwise)로 e4m3 변환 → torch._scaled_mm(cuBLASLt nvjet_sm120 · 텐서 스케일)
dgrad dx = dy @ W  : dy 는 e5m2(기본) 또는 e4m3 → _scaled_mm
W 는 변환 때 한 번 e4m3 두 벌(W [N,K] · Wt [K,N] — _scaled_mm 의 두 번째 행렬은 열 우선이어야 한다) · bf16 원본은 버린다(메모리 = bf16 와 같음).
  keep_wt8=False 면 Wt 를 안 두고 역전파마다 w8 을 전치 복사한다(정적 메모리 절반 · 스텝마다 e4m3 1벌 복사 비용).
  free_original=True(기본) 면 변환 즉시 원본 bf16 weight 를 놓는다 — 2026-10-17 실측: 이게 없으면 convert_to_fp8 안의
  named_modules() 목록이 원본 Linear 들을 붙들어 bf16 전체(8GB) + FP8 두 벌이 공존하는 변환 순간이 최대 VRAM(15.0GB) 으로 찍혔다.
FP8 로 바꾸는 층 = Qwen 공식 FP8 판과 같은 큰 투영만: GDN in_proj_qkv · in_proj_z · out_proj / 어텐션 q·k·v·o / MLP gate·up·down.
bf16 유지 = in_proj_a · in_proj_b · conv1d · 임베딩 · 출력층 · norm · LoRA 어댑터 · Mode B 머리.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from fp8_quant_kernel import F8MAX, quant_tensorwise

E4, E5 = torch.float8_e4m3fn, torch.float8_e5m2
FP8_TARGETS = ("in_proj_qkv", "in_proj_z", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def _rows16(t2: torch.Tensor):
    pad = (-t2.shape[0]) % 16
    return (F.pad(t2, (0, 0, 0, pad)) if pad else t2), t2.shape[0]


class _FP8BaseMatmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w8, wt8, w_sinv, grad_e5: bool):
        shp = x.shape
        x2, m = _rows16(x.reshape(-1, shp[-1]).contiguous())
        x8, xs = quant_tensorwise(x2, E4)
        y = torch._scaled_mm(x8, w8.t(), scale_a=xs, scale_b=w_sinv, out_dtype=torch.bfloat16)[:m]
        # wt8 가 없으면(keep_wt8=False) w8 을 저장해 두고 역전파에서 전치 복사한다
        ctx.save_for_backward(w8 if wt8 is None else wt8, w_sinv)
        ctx.shp, ctx.grad_e5, ctx.need_t = shp, grad_e5, wt8 is None
        return y.reshape(*shp[:-1], w8.shape[0])

    @staticmethod
    def backward(ctx, dy):
        wsaved, w_sinv = ctx.saved_tensors
        # 두 번째 행렬은 [N,K] 열 우선 = W^T [K,N] 행 우선의 .t() 뷰. 저장분이 w8 [N,K] 면 전치 복사(e4m3 1벌 · 임시) 뒤 .t()
        wt8 = wsaved.t().contiguous() if ctx.need_t else wsaved
        d2, m = _rows16(dy.reshape(-1, dy.shape[-1]).to(torch.bfloat16).contiguous())
        d8, ds = quant_tensorwise(d2, E5 if ctx.grad_e5 else E4)
        dx = torch._scaled_mm(d8, wt8.t(), scale_a=ds, scale_b=w_sinv, out_dtype=torch.bfloat16)[:m]
        return dx.reshape(ctx.shp), None, None, None, None


class FP8FrozenLinear(nn.Module):
    """nn.Linear(bias 없음 · 고정) 자리를 대신한다. weight 는 내놓지 않는다(bf16 원본을 버리므로)."""

    def __init__(self, linear: nn.Linear, grad_e5: bool = True, inference_only: bool = False,
                 free_original: bool = True, keep_wt8: bool = True):
        super().__init__()
        if linear.bias is not None:
            raise ValueError("Linear layers with a bias are not supported")
        w = linear.weight.detach()
        sinv = (w.float().abs().amax().clamp(min=1e-12) / F8MAX[E4]).reshape(())
        self.register_buffer("w8", (w.float() / sinv).to(E4), persistent=False)
        # 추론 전용이거나 keep_wt8=False 면 dgrad 용 전치 사본을 만들지 않는다(정적 메모리 절반)
        self.register_buffer("wt8", (w.t().contiguous().float() / sinv).to(E4) if (keep_wt8 and not inference_only) else None, persistent=False)
        self.register_buffer("w_sinv", sinv.to(w.device), persistent=False)
        self.in_features, self.out_features, self.grad_e5 = w.shape[1], w.shape[0], grad_e5
        self.inference_only = inference_only
        del w
        if free_original:
            # 원본 bf16 을 즉시 놓는다 — convert_to_fp8 의 named_modules() 목록이 이 Linear 를 함수 끝까지 붙들기 때문
            linear.weight = None

    def forward(self, x):
        if self.inference_only:
            shp = x.shape
            x2, m = _rows16(x.reshape(-1, shp[-1]).to(torch.bfloat16).contiguous())
            x8, xs = quant_tensorwise(x2, E4)
            y = torch._scaled_mm(x8, self.w8.t(), scale_a=xs, scale_b=self.w_sinv, out_dtype=torch.bfloat16)[:m]
            return y.reshape(*shp[:-1], self.out_features)
        return _FP8BaseMatmul.apply(x.to(torch.bfloat16), self.w8, self.wt8, self.w_sinv, self.grad_e5)

    def extra_repr(self):
        return f"in={self.in_features}, out={self.out_features}, fp8=e4m3/{'e5m2' if self.grad_e5 else 'e4m3'} grad, wt8={'kept' if self.wt8 is not None else 'on-the-fly'}"


def convert_to_fp8(model: nn.Module, grad_e5: bool = True, skip=("visual",), inference_only: bool = False,
                   free_original: bool = True, keep_wt8: bool = True) -> list[str]:
    """대상 Linear 를 FP8FrozenLinear 로 바꾼다. PEFT LoRA 로 감싼 층은 그 base_layer 만 바꾼다(LoRA 는 bf16 그대로)."""
    done = []
    for name, mod in list(model.named_modules()):
        if any(s in name for s in skip):
            continue
        for cname, child in list(mod.named_children()):
            full = f"{name}.{cname}" if name else cname
            target = cname in FP8_TARGETS or (cname == "base_layer" and name.split(".")[-1] in FP8_TARGETS)
            if target and type(child) is nn.Linear and (inference_only or not child.weight.requires_grad):
                setattr(mod, cname, FP8FrozenLinear(child, grad_e5=grad_e5, inference_only=inference_only,
                                                    free_original=free_original, keep_wt8=keep_wt8))
                done.append(full)
    torch.cuda.empty_cache()
    return done
