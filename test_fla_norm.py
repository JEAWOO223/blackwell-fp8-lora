"""fla_norm_patch 수치 대조 — Qwen3_5RMSNorm / Qwen3_5RMSNormGated 대 FLA 융합판: y 와 dx(입력 기울기)의 최대 차 (WSL · 작은 텐서 · 수 초)."""
from __future__ import annotations

import os

import torch

os.environ["LEV_FLA_NORM"] = "1"
import fla_norm_patch as FNP  # noqa: E402
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm, Qwen3_5RMSNormGated  # noqa: E402

torch.manual_seed(0)
dev = "cuda"
rows = []
for dim, shape in [(2560, (8, 512, 2560)), (256, (8, 512, 16, 256))]:  # hidden · q/k head norm
    ref = Qwen3_5RMSNorm(dim, eps=1e-6).to(dev, torch.bfloat16)
    with torch.no_grad():
        ref.weight.copy_((torch.randn(dim) * 0.3).to(torch.bfloat16))
    ref.weight.requires_grad_(False)
    holder = torch.nn.Module(); holder.n = ref
    print(FNP.apply(holder))
    new = holder.n
    x = (torch.randn(*shape, device=dev) * 3).to(torch.bfloat16)
    x1 = x.clone().requires_grad_(True); x2 = x.clone().requires_grad_(True)
    y1 = ref(x1); y2 = new(x2)
    g = torch.randn_like(y1)
    y1.backward(g); y2.backward(g)
    rows.append((f"RMSNorm dim={dim} {shape}", (y1 - y2).abs().max().item(), (x1.grad - x2.grad).abs().max().item(), y1.abs().max().item(), x1.grad.abs().max().item(), type(new).__name__))
ref = Qwen3_5RMSNormGated(128, eps=1e-6).to(dev, torch.bfloat16)
with torch.no_grad():
    ref.weight.copy_((1 + torch.randn(128) * 0.3).to(torch.bfloat16))
ref.weight.requires_grad_(False)
holder = torch.nn.Module(); holder.n = ref
print(FNP.apply(holder))
new = holder.n
x = (torch.randn(8, 512, 32, 128, device=dev) * 3).to(torch.bfloat16)
z = (torch.randn(8, 512, 32, 128, device=dev) * 2).to(torch.bfloat16)
x1, z1 = x.clone().requires_grad_(True), z.clone().requires_grad_(True)
x2, z2 = x.clone().requires_grad_(True), z.clone().requires_grad_(True)
y1 = ref(x1, z1); y2 = new(x2, z2)
g = torch.randn_like(y1)
y1.backward(g); y2.backward(g)
rows.append(("RMSNormGated dv=128 (8,512,32,128)", (y1 - y2).abs().max().item(), max((x1.grad - x2.grad).abs().max().item(), (z1.grad - z2.grad).abs().max().item()), y1.abs().max().item(), max(x1.grad.abs().max().item(), z1.grad.abs().max().item()), type(new).__name__))
print("\n| 모듈 | max|Δy| | max|Δdx| | max|y| | max|dx| | FLA 클래스 |")
print("|---|---|---|---|---|---|")
for r in rows:
    print(f"| {r[0]} | {r[1]:.4g} | {r[2]:.4g} | {r[3]:.3g} | {r[4]:.3g} | {r[5]} |")
print("bf16 간격(|y|≈3 에서) ≈ 0.0156 · Δ 가 그 1~2배 안이면 반올림 차이로 본다")
