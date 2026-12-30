# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Woojea (JEAWOO223)
# Made with Theseus. https://github.com/JEAWOO223/blackwell-fp8-lora
"""Try the kernels on your own card. Takes about ten seconds and 1 GB. Needs only torch and triton.

    python demo.py

One MLP-sized layer (4096 tokens, 2560 -> 9216), frozen weight, random data:
  1. forward and backward matmul in bf16 against FP8, with the plain PyTorch cast and with our cast kernel
  2. the LoRA add `base + s * (xA) @ B.T`: three separate ops, torch.addmm, and our fused kernel
"""
import os
import statistics
import sys
import time

os.environ["LEV_LORA_FUSED"] = "1"
import torch

if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
    sys.exit("This needs an NVIDIA GPU with FP8 matmul: RTX 40, RTX 50, or H100 and newer.")

import triton

from fp8_exact_quant import E4M3, E5M2, FMAX, quant_eager, quant_tensorwise
from fused_lora_epilogue import rank_update

BF16 = torch.bfloat16
M, K, N, R, S = 4096, 2560, 9216, 32, 2.0


def compare(fns, n=20, rounds=7):
    """Median ms per call. The order flips every round so heat and clock drift hit everyone equally."""
    runs, names = {k: [] for k in fns}, list(fns)
    for f in fns.values():
        for _ in range(5):
            f()
    for r in range(rounds):
        for k in names if r % 2 == 0 else names[::-1]:
            torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(n):
                fns[k]()
            torch.cuda.synchronize()
            runs[k].append((time.perf_counter() - t) / n * 1000)
    return {k: statistics.median(v) for k, v in runs.items()}


def show(title, ms):
    first = next(iter(ms.values()))
    print(f"\n{title}")
    for k, v in ms.items():
        print(f"  {k:<34} {v:7.3f} ms   {first / v:5.2f}x")


p = torch.cuda.get_device_properties(0)
print(f"{p.name}, sm_{p.major}{p.minor}, torch {torch.__version__}, triton {triton.__version__}")
torch.manual_seed(0)
x = torch.randn(M, K, device="cuda", dtype=BF16)
dy = torch.randn(M, N, device="cuda", dtype=BF16) * 0.01
w = (torch.randn(N, K, device="cuda") * K**-0.5).to(BF16)
ws = (w.abs().amax().float() / FMAX[E4M3]).reshape(())
w8, wt8 = (w.float() / ws).to(E4M3), (w.t().contiguous().float() / ws).to(E4M3)


def fp8(a, weight, dtype, cast):
    q, s = cast(a, dtype)
    return torch._scaled_mm(q, weight.t(), scale_a=s.reshape(()), scale_b=ws, out_dtype=BF16)


show("Forward, y = x @ W.T", compare({
    "bf16": lambda: x @ w.t(), "FP8, plain PyTorch cast": lambda: fp8(x, w8, E4M3, quant_eager), "FP8, our cast kernel": lambda: fp8(x, w8, E4M3, quant_tensorwise)}))
show("Backward, dx = dy @ W", compare({
    "bf16": lambda: dy @ w, "FP8, plain PyTorch cast": lambda: fp8(dy, wt8, E5M2, quant_eager), "FP8, our cast kernel": lambda: fp8(dy, wt8, E5M2, quant_tensorwise)}))
y, y8 = x.float() @ w.float().t(), fp8(x, w8, E4M3, quant_tensorwise).float()
print(f"  relative error of the FP8 forward result: {((y8 - y).norm() / y.norm()).item():.3f} (random data)")

base, xa, b = y.to(BF16), torch.randn(M, R, device="cuda", dtype=BF16) * 0.5, torch.randn(N, R, device="cuda") * 0.02
b16 = b.to(BF16)
rank_update(base, xa, b.t(), S)  # autotunes on the first call
show("LoRA add, base + s * (xA) @ B.T", compare({
    "mul, matmul, add (what PEFT does)": lambda: base + (xa @ b16.t()) * S,
    "torch.addmm": lambda: torch.addmm(base, xa, b16.t(), alpha=S),
    "torch.addmm_ (in place)": lambda: base.addmm_(xa, b16.t(), alpha=S * 1e-3),
    "our fused kernel": lambda: rank_update(base, xa, b.t(), S)}))
print(f"\npeak memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
