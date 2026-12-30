# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Woojea (JEAWOO223)
# Made with Theseus. https://github.com/JEAWOO223/blackwell-fp8-lora
"""fused_lora_epilogue 검사 + 미세벤치 (WSL).
검사: fp32 기준값 대비 오차 — 융합 ≤ 현행(bf16 lora_B → *s → +) · 꼬리(M·N 블록 배수 아님) · 비연속 stride base · 역전파 d_xA·dB 대 autograd 기준.
벤치(--bench): 실제 층 모양(M=3840 · N 별)에서 현행 3연산 대 융합 1커널 ms · 투영 개수로 1스텝(fwd+재계산) 외삽.
"""
from __future__ import annotations

import math
import os
import sys
import time

import torch

os.environ["LEV_LORA_FUSED"] = "1"
import fused_lora_epilogue as F  # noqa: E402


def steps(diff, top):
    """How many bf16 steps `diff` is, counted at the largest value."""
    return diff / 2.0 ** (math.floor(math.log2(top)) - 7)


dev = "cuda"
torch.manual_seed(0)


def ref_paths(base, xa, w, s):
    """fp32 기준 · 현행 경로(autocast 꼴: lora_B bf16 matmul → bf16 · *s bf16 · + bf16) · 융합"""
    ref = base.float() + s * (xa.float() @ w.float().t())
    cur = (base + (xa @ w.to(torch.bfloat16).t()) * s).to(torch.bfloat16)
    fus = F.rank_update(base, xa, w.t(), s)
    return ref, cur, fus


rows = []
for (M, N, R, noncontig) in [(3840, 2560, 32, False), (3841, 2561, 32, False), (3840, 9728, 32, False), (3840, 2560, 32, True), (1000, 4096, 16, False)]:
    big = (torch.randn(M, N + 64, device=dev) * 2).to(torch.bfloat16)
    base = big[:, :N] if noncontig else big[:, :N].contiguous()
    xa = (torch.randn(M, R, device=dev) * 0.5).to(torch.bfloat16)
    w = torch.randn(N, R, device=dev) * 0.02   # lora_B.weight [N,R] fp32
    s = 2.0
    ref, cur, fus = ref_paths(base, xa, w, s)
    e_cur = (cur.float() - ref).abs().max().item()
    e_fus = (fus.float() - ref).abs().max().item()
    rows.append((f"M={M} N={N} R={R}{' noncontig' if noncontig else ''}", e_cur, e_fus, e_fus <= e_cur + 1e-6, ref.abs().max().item()))

# 역전파: FusedRankUpdate 대 autograd 기준(같은 bf16 입력 · fp32 가중치)
M, N, R, s = 3840, 2560, 32, 2.0
base = (torch.randn(M, N, device=dev) * 2).to(torch.bfloat16)
xa0 = (torch.randn(M, R, device=dev) * 0.5).to(torch.bfloat16)
w0 = torch.randn(N, R, device=dev) * 0.02
xa1, w1 = xa0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
xa2, w2 = xa0.clone().requires_grad_(True), w0.clone().requires_grad_(True)
with torch.autocast("cuda", dtype=torch.bfloat16):
    y1 = base + torch.nn.functional.linear(xa1, w1) * s          # 현행(autocast · PEFT 와 같은 꼴)
y2 = F.FusedRankUpdate.apply(base, xa2, w2, s)
go = torch.randn_like(y1, dtype=torch.bfloat16)
y1.backward(go)
y2.backward(go)
for name, a, b in (("bwd d_xA", xa1.grad, xa2.grad), ("bwd dB", w1.grad, w2.grad)):
    diff, top = (a - b).abs().max().item(), a.abs().max().item()
    rows.append((name, diff, 0.0, steps(diff, top) <= 2, top))
# Past 2**31 elements, the last rows. The base is one row repeated (stride 0), so only the output takes real memory (4.3 GB).
if torch.cuda.mem_get_info()[0] > 5 * 2**30:
    M, N, R = 2**31 // 4096 + 130, 4096, 16
    base = (torch.randn(1, N, device=dev) * 2).to(torch.bfloat16).expand(M, N)
    xa, w = (torch.randn(M, R, device=dev) * 0.5).to(torch.bfloat16), torch.randn(N, R, device=dev) * 0.02
    out = F.rank_update(base, xa, w.t(), 2.0)[-200:]
    ref = base[-200:].float() + 2.0 * (xa[-200:].float() @ w.t())
    e_cur = ((base[-200:] + (xa[-200:] @ w.to(torch.bfloat16).t()) * 2.0).float() - ref).abs().max().item()
    e_fus = (out.float() - ref).abs().max().item()
    rows.append((f"M={M} N={N}, last 200 rows", e_cur, e_fus, e_fus <= e_cur + 1e-6, ref.abs().max().item()))
    del out, base
    # The same size as a transposed base: now the column offset passes 2**31. The first 200 rows are enough.
    big = torch.empty(N, M, device=dev, dtype=torch.bfloat16)
    big[:, :200] = torch.randn(N, 200, device=dev) * 2
    ref, cur, fus = ref_paths(big.t()[:200], xa[:200], w, 2.0)
    e_cur, e_fus = (cur.float() - ref).abs().max().item(), (fus.float() - ref).abs().max().item()
    rows.append((f"M=200 N={N}, transposed base", e_cur, e_fus, e_fus <= e_cur + 1e-6, ref.abs().max().item()))
    del big, xa
else:
    print("(skipped the check past 2**31 elements: it needs 5 GB of free GPU memory)")
print("| check | PEFT-style error vs fp32 | fused error vs fp32 | fused <= PEFT | max|value| |")
print("|---|---|---|---|---|")
for n, a, b, ok, mx in rows:
    print(f"| {n} | {a:.4g} | {b:.4g} | {'OK' if ok else 'FAIL'} | {mx:.3g} |")
print("(bwd rows: the first number is the difference from plain autograd, the 0 next to it is a placeholder)")
assert all(r[3] for r in rows), "FAIL: see the table"
print("OK: all checks passed")

if "--bench" in sys.argv:
    def bench(fn, iters=50):
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / iters * 1000

    print("\n| N (M=3840, R=32) | three ops ms | fused ms | difference ms |")
    print("|---|---|---|---|")
    tot_cur = tot_fus = 0.0
    # lev lora_targets = q,k,v,o,gate,up,down(128개) · Qwen3.5-4B: q 8192×8 · k/v 1024×16 · o/down 2560×40 · gate/up 9216×64
    counts = {int(k): int(v) for k, v in (kv.split(":") for kv in os.environ.get("LEV_N_COUNTS", "1024:16,2560:40,8192:8,9216:64").split(","))}
    for N, cnt in sorted(counts.items()):
        base = (torch.randn(3840, N, device=dev) * 2).to(torch.bfloat16)
        xa = (torch.randn(3840, 32, device=dev) * 0.5).to(torch.bfloat16)
        w = torch.randn(N, 32, device=dev) * 0.02
        wb = w.to(torch.bfloat16)
        c = bench(lambda: (base + (xa @ wb.t()) * 2.0))
        f = bench(lambda: F.rank_update(base, xa, w.t(), 2.0))
        tot_cur += c * cnt
        tot_fus += f * cnt
        print(f"| {N} ×{cnt} | {c:.3f} | {f:.3f} | {f - c:+.3f} |")
    print(f"\nOne pass over {sum(counts.values())} layers: three ops {tot_cur:.1f} ms, fused {tot_fus:.1f} ms ({tot_fus - tot_cur:+.1f}). Forward plus recompute: {2 * (tot_fus - tot_cur):+.1f} ms per step")
