"""lora_epilogue_patch · swiglu_patch 수치 대조 (WSL · 작은 텐서 · 수 초) — y 와 dx 의 최대 차를 bf16 ulp 와 견준다."""
from __future__ import annotations

import os

import torch

os.environ["LEV_LORA_ADD"] = "1"
os.environ["LEV_SWIGLU"] = "1"
import lora_epilogue_patch as LEP  # noqa: E402
import swiglu_patch as SWP  # noqa: E402

torch.manual_seed(0)
dev = "cuda"
rows = []

# ① SwiGLU: FLA swiglu(gate, up) 대 silu(gate) * up — fwd · dgate · dup
from fla.modules.activations import swiglu  # noqa: E402

g = (torch.randn(8, 512, 9728, device=dev) * 2).to(torch.bfloat16)
u = (torch.randn(8, 512, 9728, device=dev) * 2).to(torch.bfloat16)
g1, u1 = g.clone().requires_grad_(True), u.clone().requires_grad_(True)
g2, u2 = g.clone().requires_grad_(True), u.clone().requires_grad_(True)
y1 = torch.nn.functional.silu(g1) * u1
y2 = swiglu(g2, u2)
go = torch.randn_like(y1)
y1.backward(go); y2.backward(go)
rows.append(("SwiGLU fwd", (y1 - y2).abs().max().item(), y1.abs().max().item()))
rows.append(("SwiGLU dgate", (g1.grad - g2.grad).abs().max().item(), g1.grad.abs().max().item()))
rows.append(("SwiGLU dup", (u1.grad - u2.grad).abs().max().item(), u1.grad.abs().max().item()))

# ② LoRA 에필로그: 실제 PEFT lora.Linear 로 원본 forward 대 패치 forward (dropout 0 · bf16 · autocast 안/밖)
from peft.tuners.lora import layer as L  # noqa: E402

from peft import LoraConfig, get_peft_model  # noqa: E402


class _M(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = torch.nn.Linear(2560, 2560, bias=False)

    def forward(self, x):
        return self.lin(x)


pm = get_peft_model(_M().to(dev, torch.bfloat16), LoraConfig(r=32, lora_alpha=64, lora_dropout=0.0, target_modules=["lin"]))  # lev 와 같이 autocast_adapter_dtype → LoRA fp32
lin = pm.base_model.model.lin
assert isinstance(lin, L.Linear), type(lin)
with torch.no_grad():
    lin.lora_B["default"].weight.normal_(0, 0.02)  # B 가 0 이면 비교가 무의미
print("LoRA dtype", lin.lora_A["default"].weight.dtype, "base", lin.base_layer.weight.dtype)
x = torch.randn(4096, 2560, device=dev, dtype=torch.bfloat16)
orig = L.Linear.forward
for ac in (False, True):
    L.Linear.forward = orig
    lin.cast_input_dtype_enabled = not ac
    x1 = x.clone().requires_grad_(True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ac):
        y1 = lin(x1)
    y1.float().sum().backward()
    print(LEP.apply())
    x2 = x.clone().requires_grad_(True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ac):
        y2 = lin(x2)
    y2.float().sum().backward()
    rows.append((f"LoRA add(alpha) fwd autocast={ac}", (y1 - y2).abs().max().item(), y1.abs().max().item()))
    rows.append((f"LoRA add(alpha) dx autocast={ac}", (x1.grad - x2.grad).abs().max().item(), x1.grad.abs().max().item()))
    delattr(L.Linear.forward, "_lev_add_alpha") if hasattr(L.Linear.forward, "_lev_add_alpha") else None
    L.Linear.forward = orig
print("\n| 항목 | max|Δ| | max|값| |")
print("|---|---|---|")
for a, b, c in rows:
    print(f"| {a} | {b:.4g} | {c:.3g} |")
print("bf16 간격: |값|≈2~4 에서 0.0156 · 8~16 에서 0.0625 · 32~64 에서 0.25 — Δ 가 그 1~2배 안이면 반올림 차이")
