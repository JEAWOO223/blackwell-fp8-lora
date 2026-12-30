# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Woojea (JEAWOO223)
# Made with Theseus. https://github.com/JEAWOO223/blackwell-fp8-lora
"""Checks for fp8_exact_quant.py. Needs one CUDA GPU with FP8 support (sm_89 or newer). Takes about ten seconds.

1. Every finite bf16 value, 16 tensor maxima up to the largest one, both FP8 formats, against a correctly rounded CPU reference.
2. The same inputs through a plain `.to(fp8)` kernel, to show whether your Triton version and GPU are affected.
3. Kernel time against eager PyTorch and against the plain kernel (alternating runs, medians).
4. One NaN or inf in the input must show in the result, and the FP8 bytes must be NaN where PyTorch's are. Both cast kernels of this repo.
"""
import re
import statistics
import time

import torch
import triton
import triton.language as tl

import fp8_quant_kernel
from fp8_exact_quant import E4M3, E5M2, FMAX, _amax_kernel, quant_eager, quant_tensorwise


@triton.jit
def _cast_plain_kernel(x_ptr, y_ptr, amax_ptr, n, FMAX: tl.constexpr, BLOCK: tl.constexpr):
    scale = tl.math.div_rn(tl.full((), 1.0, tl.float32), tl.maximum(tl.load(amax_ptr), 1e-12)) * FMAX
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    p = tl.clamp(tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32) * scale, -FMAX, FMAX)
    tl.store(y_ptr + offs, p.to(y_ptr.dtype.element_ty), mask=mask)


def quant_plain(x, dtype, block=8192):
    n, y = x.numel(), torch.empty_like(x, dtype=dtype)
    amax_bits = torch.zeros(1, device=x.device, dtype=torch.int32)
    grid = (triton.cdiv(n, block),)
    _amax_kernel[grid](x, amax_bits, n, BLOCK=block, num_warps=8)
    handle = _cast_plain_kernel[grid](x, y, amax_bits.view(torch.float32), n, FMAX=FMAX[dtype], BLOCK=block, num_warps=8)
    return y, handle


def differs(a, b):
    return int((a.cpu().view(torch.uint8) != b.cpu().view(torch.uint8)).sum())


def ms(fn, n=30):
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / n * 1000


def main():
    p = torch.cuda.get_device_properties(0)
    print(f"{p.name}, sm_{p.major}{p.minor}, torch {torch.__version__}, triton {triton.__version__}")

    values = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    values = values[torch.isfinite(values)]
    cells = eager_bad = plain_bad = exact_bad = scale_bad = 0
    for dtype in (E4M3, E5M2):
        for amax in (1e-6, 3e-4, 0.01, 0.375, 1.0, 1.171875, 1.9921875, 3.0, 37.5, 447.0, 448.0, 449.0, 1e4, 57344.0, 6.1e7, torch.finfo(torch.bfloat16).max):
            top = torch.tensor([amax], dtype=torch.bfloat16)
            x = torch.cat([values[values.abs() <= top], top]).cuda()
            scale = FMAX[dtype] / x.abs().amax().float()
            reference = (x.float() * scale).cpu().clamp(-FMAX[dtype], FMAX[dtype]).to(dtype)
            eager, eager_scale = quant_eager(x, dtype)
            exact, exact_scale = quant_tensorwise(x, dtype)
            cells += x.numel()
            eager_bad += differs(eager, reference)
            plain_bad += differs(quant_plain(x, dtype)[0], reference)
            exact_bad += differs(exact, reference)
            scale_bad += int(eager_scale.item() != exact_scale.item())
    print(f"\nAll finite bf16 values x 16 maxima x 2 formats = {cells:,} cells. Cells that differ from the correctly rounded value:")
    print(f"  eager PyTorch {eager_bad:,}   plain .to(fp8) kernel {plain_bad:,}   this kernel {exact_bad:,}   scales that differ {scale_bad}")

    print(f"\n{'shape':>12} {'format':>6} {'eager ms':>9} {'plain ms':>9} {'exact ms':>9} {'plain differs from eager':>26} {'exact differs':>14}")
    torch.manual_seed(0)
    for cols in (1024, 2560, 4096, 9216):
        for dtype, name in ((E4M3, "e4m3"), (E5M2, "e5m2")):
            x = torch.randn(4096, cols, device="cuda", dtype=torch.bfloat16)
            x[0, 0] = 37.5
            fns = {"eager": lambda: quant_eager(x, dtype), "plain": lambda: quant_plain(x, dtype), "exact": lambda: quant_tensorwise(x, dtype)}
            runs = {k: [] for k in fns}
            for f in fns.values():
                ms(f, 5)
            for r in range(6):
                for k in (list(fns) if r % 2 == 0 else list(fns)[::-1]):
                    runs[k].append(ms(fns[k]))
            t = {k: statistics.median(v) for k, v in runs.items()}
            eager = quant_eager(x, dtype)[0]
            bad, bad_exact = differs(quant_plain(x, dtype)[0], eager), differs(quant_tensorwise(x, dtype)[0], eager)
            print(f"{f'4096x{cols}':>12} {name:>6} {t['eager']:9.3f} {t['plain']:9.3f} {t['exact']:9.3f} {f'{bad:,} ({bad / x.numel():.2%})':>26} {bad_exact:14,}")

    ptx = quant_plain(x, E4M3)[1].asm["ptx"]
    print("\nConversions in the plain kernel's PTX:", ", ".join(sorted(set(re.findall(r"cvt\.\S*(?:e4m3|e5m2|f16)\S*", ptx)))))

    hidden = []
    for value in (float("nan"), float("inf"), float("-inf")):
        for dtype, name in ((E4M3, "e4m3"), (E5M2, "e5m2")):
            x = torch.randn(64, 256, device="cuda", dtype=torch.bfloat16)
            x[3, 5] = value
            nan_cells = quant_eager(x, dtype)[0].float().isnan()
            for kernel, fn in (("eager", quant_eager), ("fp8_exact_quant", quant_tensorwise), ("fp8_quant_kernel", fp8_quant_kernel.quant_tensorwise)):
                y, scale = fn(x, dtype)
                if torch.isfinite(y.float() * scale).any() or not torch.equal(y.float().isnan(), nan_cells):
                    hidden.append(f"{kernel} {name} {value}")
    print("NaN or inf in the input:", f"hidden by {hidden}" if hidden else "shows in the result, same as PyTorch")
    assert exact_bad == 0 and scale_bad == 0 and not hidden
    print("OK: this kernel is bit-identical to eager PyTorch on this GPU.")


if __name__ == "__main__":
    main()
