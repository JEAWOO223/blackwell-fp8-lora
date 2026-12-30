# SPDX-License-Identifier: MIT AND BSD-3-Clause
# Copyright (c) 2026 Woojea (JEAWOO223)
# Rounding steps in _fp8_code follow PyTorch c10. Copyright (c) 2016- Facebook, Inc and others. See THIRD_PARTY_NOTICES.md
# Made with Theseus. https://github.com/JEAWOO223/blackwell-fp8-lora
"""One fused SwiGLU MLP for LoRA training on frozen FP8 weights.

    out = down(silu(gate(x)) * up(x))      gate, up, down = frozen FP8 weight + LoRA (with dropout)

The usual path reads and writes the same large tensors again and again: LoRA multiply, LoRA add, silu, multiply, dropout, find the maximum,
cast to FP8. Here each kernel does everything it can with a large tensor in one read:

    cast_project   FP8 cast of a tensor and its LoRA projection in the same read (x with A_gate and A_up, h with A_down, dg with B_gate ...)
    swiglu_fwd     base + LoRA for gate and up, silu, multiply, and the maximum that the next FP8 cast needs
    swiglu_bwd     the backward of all of that, plus three LoRA weight gradients
    input_grad     dx from both branches with dropout, plus two LoRA weight gradients

The matmuls with the frozen weights stay on cuBLAS (torch._scaled_mm). Only the MLP input and a few small LoRA tensors are saved for
backward. The backward computes gate and up again. So the gain in speed comes with gradient checkpointing, without it it is mostly memory.

With dropout and gradient checkpointing, leave preserve_rng_state at True (the default). Otherwise the recomputed input is another one than
the input that the saved LoRA parts belong to.
"""
from __future__ import annotations

import contextlib
import functools

import torch
import triton
import triton.language as tl

from fp8_exact_quant import E4M3, E5M2, FMAX, _FORMAT, _amax_kernel

BF16, F32 = torch.bfloat16, torch.float32


# ---------------------------------------------------------------- kernels

@triton.jit
def _fp8_code(p, MB: tl.constexpr, BIAS: tl.constexpr, EMIN: tl.constexpr, DEN: tl.constexpr):
    # fp32 -> FP8 byte with one rounding (half to even). Same steps as fp8_exact_quant.py.
    bits = p.to(tl.int32, bitcast=True)
    mag = bits & 0x7FFFFFFF
    SHIFT: tl.constexpr = 23 - MB
    normal = (mag - ((127 - BIAS) << 23) + ((1 << (SHIFT - 1)) - 1) + ((mag >> SHIFT) & 1)) >> SHIFT
    POW: tl.constexpr = 2.0 ** (DEN - 127)
    subnormal = (tl.abs(p) + POW).to(tl.int32, bitcast=True) - (DEN << 23)
    return (tl.where(mag < (EMIN << 23), subnormal, normal) | ((bits >> 24) & 0x80)).to(tl.uint8)


@triton.jit
def _keep(seed, offs, thr):
    # Two independent dropout masks, all ones (-1) or 0, from the position alone. Forward and backward ask for the same positions and get the
    # same masks, so no mask is ever stored. Plain integers instead of booleans: Triton 3.8 cannot move a boolean tensor into a dot.
    r0, r1, _r2, _r3 = tl.randint4x(seed, offs)
    k0 = ~(((r0 >> 1).to(tl.int32) - thr) >> 31)
    k1 = ~(((r1 >> 1).to(tl.int32) - thr) >> 31)
    return k0, k1


@triton.jit
def _drop16(x, k):
    return (x.to(tl.int16, bitcast=True) & k.to(tl.int16)).to(tl.bfloat16, bitcast=True)


@triton.jit
def _drop32(x, k):
    return (x.to(tl.int32, bitcast=True) & k).to(tl.float32, bitcast=True)


@triton.jit
def _top(x):
    # max |x| of a tile as an integer bit pattern. A float maximum would skip NaN and hide it.
    return tl.max(tl.max(tl.abs(x.to(tl.float32)).to(tl.int32, bitcast=True), axis=1), axis=0)


@triton.jit
def _cast_project_kernel(x_ptr, y_ptr, amax_ptr, sinv_ptr, w_ptr, s_ptr, M, K, thr, seed,
                         P: tl.constexpr, R: tl.constexpr, DROP: tl.constexpr, FMAX: tl.constexpr, MB: tl.constexpr, BIAS: tl.constexpr,
                         EMIN: tl.constexpr, DEN: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr, KT: tl.constexpr):
    # y = FP8(x * scale);  s[:, i] = (x * keep_i) @ w[:, i]  for P projections. One program: BM rows, KT tiles of BK columns.
    pid_m, pid_c = tl.program_id(0), tl.program_id(1)
    amax = tl.load(amax_ptr)
    amax = tl.where(amax == amax, tl.maximum(amax, 1e-12), amax)      # NaN stays NaN
    scale = tl.math.div_rn(tl.full((), 1.0, tl.float32), amax) * FMAX
    if pid_m == 0:
        if pid_c == 0:
            tl.store(sinv_ptr, tl.math.div_rn(tl.full((), 1.0, tl.float32), scale))
    rm = pid_m * BM + tl.arange(0, BM)
    rr = tl.arange(0, R)
    mm = rm < M
    acc0 = tl.zeros((BM, R), dtype=tl.float32)
    acc1 = tl.zeros((BM, R), dtype=tl.float32)
    for i in range(0, KT):
        rk = (pid_c * KT + i) * BK + tl.arange(0, BK)
        kk = rk < K
        offs = rm[:, None] * K + rk[None, :]
        x = tl.load(x_ptr + offs, mask=mm[:, None] & kk[None, :], other=0.0)
        v = x.to(tl.float32) * scale
        code = _fp8_code(tl.clamp(v, -FMAX, FMAX), MB, BIAS, EMIN, DEN)
        code = tl.where(v == v, code, 0x7F).to(tl.uint8)      # the clamp turns NaN into -FMAX. PyTorch writes NaN, 0x7F in both formats
        tl.store(y_ptr + offs, code, mask=mm[:, None] & kk[None, :])
        if P > 0:
            x0, x1 = x, x
            if DROP:
                k0, k1 = _keep(seed, offs, thr)
                x0, x1 = _drop16(x, k0), _drop16(x, k1)
            w0 = tl.load(w_ptr + rk[:, None] * (P * R) + rr[None, :], mask=kk[:, None], other=0.0)
            acc0 = tl.dot(x0, w0, acc=acc0)
            if P == 2:
                w1 = tl.load(w_ptr + rk[:, None] * (P * R) + R + rr[None, :], mask=kk[:, None], other=0.0)
                acc1 = tl.dot(x1, w1, acc=acc1)
    if P > 0:
        so = pid_c * M * (P * R) + rm[:, None] * (P * R) + rr[None, :]
        tl.store(s_ptr + so, acc0, mask=mm[:, None])
        if P == 2:
            tl.store(s_ptr + so + R, acc1, mask=mm[:, None])


@triton.jit
def _swiglu_fwd_kernel(g_ptr, u_ptr, s_ptr, bg_ptr, bu_ptr, h_ptr, amax_ptr, M, N, ag, au,
                       R: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, MT: tl.constexpr):
    # h = silu(g + ag * sg @ Bg.T) * (u + au * su @ Bu.T), rounded once, and max |h|. One program: BN columns, MT tiles of BM rows.
    pid_c, pid_n = tl.program_id(0), tl.program_id(1)
    rn = pid_n * BN + tl.arange(0, BN)
    rr = tl.arange(0, R)
    nn = rn < N
    bg = tl.load(bg_ptr + rr[:, None] + rn[None, :] * R, mask=nn[None, :], other=0.0)
    bu = tl.load(bu_ptr + rr[:, None] + rn[None, :] * R, mask=nn[None, :], other=0.0)
    top = tl.full((), 0, tl.int32)
    for j in range(0, MT):
        rm = (pid_c * MT + j) * BM + tl.arange(0, BM)
        mm = rm < M
        tile = mm[:, None] & nn[None, :]
        offs = rm[:, None] * N + rn[None, :]
        sg = tl.load(s_ptr + rm[:, None] * (2 * R) + rr[None, :], mask=mm[:, None], other=0.0)
        su = tl.load(s_ptr + rm[:, None] * (2 * R) + R + rr[None, :], mask=mm[:, None], other=0.0)
        g = tl.load(g_ptr + offs, mask=tile, other=0.0).to(tl.float32) + ag * tl.dot(sg, bg)
        u = tl.load(u_ptr + offs, mask=tile, other=0.0).to(tl.float32) + au * tl.dot(su, bu)
        h = (g / (1.0 + tl.exp(-g)) * u).to(tl.bfloat16)
        tl.store(h_ptr + offs, h, mask=tile)
        top = tl.maximum(top, _top(tl.where(tile, h, 0.0)))
    tl.atomic_max(amax_ptr, top)


@triton.jit
def _swiglu_bwd_kernel(dh_ptr, ds_ptr, ad_ptr, g_ptr, u_ptr, s_ptr, bg_ptr, bu_ptr, dg_ptr, du_ptr, amax_ptr, grad_ptr,
                       M, N, ag, au, thr, inv_keep, seed,
                       R: tl.constexpr, DROP: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, MT: tl.constexpr):
    # dh_full = dh + (ds @ Ad) * keep;  dg, du = d(silu(g) * u);  and (h * keep).T @ ds,  dg.T @ sg,  du.T @ su.
    pid_c, pid_n = tl.program_id(0), tl.program_id(1)
    rn = pid_n * BN + tl.arange(0, BN)
    rr = tl.arange(0, R)
    nn = rn < N
    bg = tl.load(bg_ptr + rr[:, None] + rn[None, :] * R, mask=nn[None, :], other=0.0)
    bu = tl.load(bu_ptr + rr[:, None] + rn[None, :] * R, mask=nn[None, :], other=0.0)
    ad = tl.load(ad_ptr + rr[:, None] + rn[None, :] * R, mask=nn[None, :], other=0.0)
    gad = tl.zeros((BN, R), dtype=tl.float32)
    gbg = tl.zeros((BN, R), dtype=tl.float32)
    gbu = tl.zeros((BN, R), dtype=tl.float32)
    topg = tl.full((), 0, tl.int32)
    topu = tl.full((), 0, tl.int32)
    for j in range(0, MT):
        rm = (pid_c * MT + j) * BM + tl.arange(0, BM)
        mm = rm < M
        tile = mm[:, None] & nn[None, :]
        offs = rm[:, None] * N + rn[None, :]
        sg = tl.load(s_ptr + rm[:, None] * (2 * R) + rr[None, :], mask=mm[:, None], other=0.0)
        su = tl.load(s_ptr + rm[:, None] * (2 * R) + R + rr[None, :], mask=mm[:, None], other=0.0)
        ds = tl.load(ds_ptr + rm[:, None] * R + rr[None, :], mask=mm[:, None], other=0.0)
        g = tl.load(g_ptr + offs, mask=tile, other=0.0).to(tl.float32) + ag * tl.dot(sg, bg)
        u = tl.load(u_ptr + offs, mask=tile, other=0.0).to(tl.float32) + au * tl.dot(su, bu)
        low = tl.dot(ds, ad)
        sig = 1.0 / (1.0 + tl.exp(-g))
        act = g * sig
        h = act * u
        if DROP:
            k0, _k1 = _keep(seed, offs, thr)
            low = _drop32(low * inv_keep, k0)
            h = _drop32(h, k0)
        d = tl.load(dh_ptr + offs, mask=tile, other=0.0).to(tl.float32) + low
        dg = tl.where(tile, d * u * sig * (1.0 + g * (1.0 - sig)), 0.0).to(tl.bfloat16)
        du = tl.where(tile, d * act, 0.0).to(tl.bfloat16)
        h16 = tl.where(tile, h, 0.0).to(tl.bfloat16)
        tl.store(dg_ptr + offs, dg, mask=tile)
        tl.store(du_ptr + offs, du, mask=tile)
        topg = tl.maximum(topg, _top(dg))
        topu = tl.maximum(topu, _top(du))
        gad = tl.dot(tl.trans(h16), ds, acc=gad)
        gbg = tl.dot(tl.trans(dg), sg, acc=gbg)
        gbu = tl.dot(tl.trans(du), su, acc=gbu)
    tl.atomic_max(amax_ptr, topg)
    tl.atomic_max(amax_ptr + 1, topu)
    go = grad_ptr + pid_c * (3 * N * R) + rn[:, None] * R + rr[None, :]
    tl.store(go, gad, mask=nn[:, None])
    tl.store(go + N * R, gbg, mask=nn[:, None])
    tl.store(go + 2 * N * R, gbu, mask=nn[:, None])


@triton.jit
def _input_grad_kernel(dg_ptr, du_ptr, x_ptr, ds_ptr, w_ptr, dx_ptr, grad_ptr, M, K, thr, inv_keep, seed,
                       R: tl.constexpr, DROP: tl.constexpr, BM: tl.constexpr, BK: tl.constexpr, MT: tl.constexpr):
    # dx = dg + du + (dsg @ Ag) * keep_g + (dsu @ Au) * keep_u;  and (x * keep_g).T @ dsg,  (x * keep_u).T @ dsu.
    pid_c, pid_k = tl.program_id(0), tl.program_id(1)
    rk = pid_k * BK + tl.arange(0, BK)
    rr = tl.arange(0, R)
    kk = rk < K
    wg = tl.load(w_ptr + rr[:, None] + rk[None, :] * (2 * R), mask=kk[None, :], other=0.0)
    wu = tl.load(w_ptr + R + rr[:, None] + rk[None, :] * (2 * R), mask=kk[None, :], other=0.0)
    gag = tl.zeros((BK, R), dtype=tl.float32)
    gau = tl.zeros((BK, R), dtype=tl.float32)
    for j in range(0, MT):
        rm = (pid_c * MT + j) * BM + tl.arange(0, BM)
        mm = rm < M
        tile = mm[:, None] & kk[None, :]
        offs = rm[:, None] * K + rk[None, :]
        dsg = tl.load(ds_ptr + rm[:, None] * (2 * R) + rr[None, :], mask=mm[:, None], other=0.0)
        dsu = tl.load(ds_ptr + rm[:, None] * (2 * R) + R + rr[None, :], mask=mm[:, None], other=0.0)
        x = tl.load(x_ptr + offs, mask=tile, other=0.0)
        lg, lu = tl.dot(dsg, wg), tl.dot(dsu, wu)
        xg, xu = x, x
        if DROP:
            k0, k1 = _keep(seed, offs, thr)
            lg, lu = _drop32(lg * inv_keep, k0), _drop32(lu * inv_keep, k1)
            xg, xu = _drop16(x, k0), _drop16(x, k1)
        b = tl.load(dg_ptr + offs, mask=tile, other=0.0).to(tl.float32) + tl.load(du_ptr + offs, mask=tile, other=0.0).to(tl.float32)
        tl.store(dx_ptr + offs, (b + lg + lu).to(tl.bfloat16), mask=tile)
        gag = tl.dot(tl.trans(xg), dsg, acc=gag)
        gau = tl.dot(tl.trans(xu), dsu, acc=gau)
    go = grad_ptr + pid_c * (2 * K * R) + rk[:, None] * R + rr[None, :]
    tl.store(go, gag, mask=kk[:, None])
    tl.store(go + K * R, gau, mask=kk[:, None])


# ---------------------------------------------------------------- launchers
# Fixed block sizes, no autotune: nothing is re-tuned when the sequence length changes. Tuned on an RTX 5070 Ti Laptop and an RTX 4070 SUPER.
CP = dict(BM=16, BK=128, KT=8, num_warps=4, num_stages=1)      # cast_project
FW = dict(BM=32, BN=128, MT=4, num_warps=4, num_stages=2)      # swiglu_fwd
BW = dict(BM=32, BN=64, MT=16, num_warps=4, num_stages=2)      # swiglu_bwd
IG = dict(BM=64, BK=64, MT=16, num_warps=4, num_stages=1)      # input_grad
if torch.cuda.is_available() and torch.cuda.get_device_capability() < (9, 0):  # RTX 40
    BW.update(BM=64, num_stages=1)


def _threshold(p):
    return min(int(p * 2**31), 2**31 - 1)


def _pad16(m):
    return (m + 15) // 16 * 16


def amax_bits(x):
    out = torch.zeros(1, device=x.device, dtype=torch.int32)
    _amax_kernel[(triton.cdiv(x.numel(), 8192),)](x, out, x.numel(), BLOCK=8192, num_warps=8)
    return out


def cast_project(x, amax, dtype, w=None, proj=1, p=0.0, seed=0):
    """FP8 copy of x [M, K] (rows padded to a multiple of 16), its inverse scale, and x @ w for w [K, proj * R] (None: cast only)."""
    M, K = x.shape
    y = torch.empty((_pad16(M), K), device=x.device, dtype=dtype)
    if y.shape[0] != M:
        y[M:].view(torch.uint8).zero_()
    sinv = torch.empty((), device=x.device, dtype=F32)
    P = 0 if w is None else proj
    R = 16 if w is None else w.shape[1] // proj
    chunks = triton.cdiv(K, CP["BK"] * CP["KT"])
    s = torch.empty((chunks, M, max(P, 1) * R), device=x.device, dtype=F32) if P else torch.empty(0, device=x.device, dtype=F32)
    _cast_project_kernel[(triton.cdiv(M, CP["BM"]), chunks)](
        x, y.view(torch.uint8), amax.view(F32), sinv, x if w is None else w, s, M, K, _threshold(p), seed,
        P=P, R=R, DROP=p > 0, FMAX=FMAX[dtype], **_FORMAT[dtype], **CP)
    if not P:
        return y, sinv
    s = s.sum(0)
    return y, sinv, (s / (1.0 - p) if p > 0 else s).to(BF16)


def swiglu_fwd(g, u, s, bg, bu, M, ag, au):
    N, R = bg.shape
    h = torch.empty((M, N), device=g.device, dtype=BF16)
    top = torch.zeros(1, device=g.device, dtype=torch.int32)
    _swiglu_fwd_kernel[(triton.cdiv(M, FW["BM"] * FW["MT"]), triton.cdiv(N, FW["BN"]))](
        g, u, s, bg, bu, h, top, M, N, float(ag), float(au), R=R, **FW)
    return h, top


def swiglu_bwd(dh, ds, ad, g, u, s, bg, bu, M, ag, au, p, seed):
    N, R = bg.shape
    dg, du = torch.empty((M, N), device=g.device, dtype=BF16), torch.empty((M, N), device=g.device, dtype=BF16)
    top = torch.zeros(2, device=g.device, dtype=torch.int32)
    chunks = triton.cdiv(M, BW["BM"] * BW["MT"])
    grad = torch.empty((chunks, 3, N, R), device=g.device, dtype=F32)
    _swiglu_bwd_kernel[(chunks, triton.cdiv(N, BW["BN"]))](
        dh, ds, ad, g, u, s, bg, bu, dg, du, top, grad, M, N, float(ag), float(au), _threshold(p), 1.0 / (1.0 - p), seed, R=R, DROP=p > 0, **BW)
    gad, gbg, gbu = grad.sum(0)
    return dg, du, top, gad / (1.0 - p), gbg, gbu


def input_grad(dg, du, x, ds, w, p, seed):
    M, K = x.shape
    R = w.shape[1] // 2
    dx = torch.empty((M, K), device=x.device, dtype=BF16)
    chunks = triton.cdiv(M, IG["BM"] * IG["MT"])
    grad = torch.empty((chunks, 2, K, R), device=x.device, dtype=F32)
    _input_grad_kernel[(chunks, triton.cdiv(K, IG["BK"]))](
        dg, du, x, ds, w, dx, grad, M, K, _threshold(p), 1.0 / (1.0 - p), seed, R=R, DROP=p > 0, **IG)
    gag, gau = grad.sum(0) / (1.0 - p)
    return dx, gag, gau


def fp8_mm(a8, a_sinv, w8, w_sinv):
    """a8 @ w8.T on cuBLAS."""
    return torch._scaled_mm(a8, w8.t(), scale_a=a_sinv, scale_b=w_sinv, out_dtype=BF16)


# ---------------------------------------------------------------- autograd

class _KeepInput(torch.autograd.Function):
    """Saves the MLP input. It is the last thing the layer saves, so with gradient checkpointing the recompute stops right here and never
    runs the MLP a second time."""

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, dx):
        return dx


class _FusedMLP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, ag, bg, au, bu, ad, bd, w, keep_node):
        K = x.shape[-1]
        x2 = x.reshape(-1, K).to(BF16).contiguous()
        M = x2.shape[0]
        a_gu = torch.cat((ag, au)).t().to(BF16).contiguous()                                   # [K, 2R]
        ad16 = ad.t().to(BF16).contiguous()                                                      # [N, R]
        bg16, bu16, bd16 = (b.to(BF16).contiguous() for b in (bg, bu, bd))                       # [N, R], [N, R], [K, R]
        top_x = amax_bits(x2)
        x8, x_sinv, s = cast_project(x2, top_x, E4M3, a_gu, 2, w.p, w.seed)
        g, u = fp8_mm(x8, x_sinv, w.g8, w.g_sinv), fp8_mm(x8, x_sinv, w.u8, w.u_sinv)
        del x8
        h, top_h = swiglu_fwd(g, u, s, bg16, bu16, M, w.sg, w.su)
        del g, u
        h8, h_sinv, sd = cast_project(h, top_h, E4M3, ad16, 1, w.p, w.seed + 2)
        del h
        out = fp8_mm(h8, h_sinv, w.d8, w.d_sinv)[:M]
        out.addmm_(sd, bd16.t(), alpha=w.sd)
        # Everything saved here is small (rank R). The one large tensor, x, is saved by _KeepInput.
        ctx.w, ctx.keep_node, ctx.shape = w, keep_node, x.shape
        ctx.params = [(t, None if t.is_inference() else t._version) for t in (ag, bg, au, bu, ad, bd)]
        ctx.save_for_backward(a_gu, bg16, bu16, ad16, bd16, top_x, s, sd, torch.tensor(w.seed), *(() if keep_node is not None else (x,)))
        return out.reshape(x.shape)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dout):
        if any(v is not None and t._version != v for t, v in ctx.params):
            raise RuntimeError("a LoRA weight of the fused MLP was changed in place between forward and backward")
        w, (a_gu, bg16, bu16, ad16, bd16, top_x, s, sd, seed, *rest) = ctx.w, ctx.saved_tensors
        seed = int(seed)      # saved next to s and sd, so that all three come from the same forward
        (x,) = rest if ctx.keep_node is None else ctx.keep_node.saved_tensors   # under checkpointing this runs the recompute, up to _KeepInput
        K = x.shape[-1]
        x2, d2 = x.reshape(-1, K).to(BF16).contiguous(), dout.reshape(-1, K).to(BF16).contiguous()
        M = x2.shape[0]
        d8, d_sinv, ds = cast_project(d2, amax_bits(d2), w.grad, bd16)
        ds = ds * w.sd
        gbd = torch.matmul(d2.t(), sd) * w.sd
        dh = fp8_mm(d8, d_sinv, w.transposed("d"), w.d_sinv)
        x8, x_sinv = cast_project(x2, top_x, E4M3)
        g, u = fp8_mm(x8, x_sinv, w.g8, w.g_sinv), fp8_mm(x8, x_sinv, w.u8, w.u_sinv)
        del d8, x8
        dg, du, top, gad, gbg, gbu = swiglu_bwd(dh, ds, ad16, g, u, s, bg16, bu16, M, w.sg, w.su, w.p, seed + 2)
        del dh, g, u
        dg8, dg_sinv, dsg = cast_project(dg, top[:1], w.grad, bg16)
        du8, du_sinv, dsu = cast_project(du, top[1:], w.grad, bu16)
        del dg, du
        dxg = fp8_mm(dg8, dg_sinv, w.transposed("g"), w.g_sinv)
        dxu = fp8_mm(du8, du_sinv, w.transposed("u"), w.u_sinv)
        del dg8, du8
        dx, gag, gau = input_grad(dxg, dxu, x2, torch.cat((dsg * w.sg, dsu * w.su), 1), a_gu, w.p, seed)
        grads = (gag.t(), gbg * w.sg, gau.t(), gbu * w.su, gad.t(), gbd)
        return (dx.reshape(ctx.shape), *(gr.to(t.dtype) for gr, (t, _) in zip(grads, ctx.params)), None, None)


# ---------------------------------------------------------------- putting it into a model

class _Weights:
    """Everything that is not trained: FP8 weights, scales, LoRA scaling, dropout. Read again on every call, so nothing goes stale."""

    def __init__(self, gate, up, down, name):
        self.t8 = {}
        for key, layer in (("g", gate), ("u", up), ("d", down)):
            base = layer.base_layer
            setattr(self, key + "8", base.w8)
            setattr(self, key + "_sinv", base.w_sinv)
            setattr(self, "s" + key, float(layer.scaling[name]))
            self.t8[key] = base.wt8
        self.grad = E5M2 if gate.base_layer.grad_e5 else E4M3      # FP8 format of the gradients
        self.p, self.seed = 0.0, 0

    def transposed(self, key):
        t = self.t8[key]
        return getattr(self, key + "8").t().contiguous() if t is None else t      # keep_wt8=False: transpose on the fly


def _as_is(t):
    return t


def _untouched(m):
    """True if calling the module does nothing but run the forward() of its class."""
    return not (m._forward_hooks or m._forward_pre_hooks or m._backward_hooks or m._backward_pre_hooks or "forward" in vars(m))


def _adapter(layer):
    """The adapter name if this is a PEFT LoRA layer with one plain adapter on an FP8 base and nothing hooked into it, else None."""
    base = getattr(layer, "base_layer", None)
    if type(layer).__name__ != "Linear" or not hasattr(layer, "lora_A") or type(base).__name__ != "FP8FrozenLinear" or base.inference_only:
        return None
    names = [n for n in layer.active_adapters if n in layer.lora_A]
    if len(names) != 1 or layer.disable_adapters or layer.merged or any(n in layer.lora_variant for n in names):
        return None
    lora_A, lora_B, dropout = layer.lora_A[names[0]], layer.lora_B[names[0]], layer.lora_dropout[names[0]]
    if not all(_untouched(m) for m in (layer, base, lora_A, lora_B, dropout)) or type(dropout) not in (torch.nn.Dropout, torch.nn.Identity):
        return None
    if any(type(m) is not torch.nn.Linear or m.bias is not None for m in (lora_A, lora_B)) or lora_A.out_features not in (16, 32, 64):
        return None
    return names[0]


def _is_silu(act):
    return type(act).__name__ in ("SiLU", "SiLUActivation") and _untouched(act)


def _plain(mlp, *args, **kwargs):
    """The forward() that was there before fuse()."""
    return mlp._own_forward(*args, **kwargs) if mlp._own_forward else type(mlp).forward(mlp, *args, **kwargs)


@torch.compiler.disable
def _fused_forward(self, x, *args, **kwargs):
    layers = (self.gate_proj, self.up_proj, self.down_proj)
    names = {_adapter(layer) for layer in layers}
    silu = self._unchecked or _is_silu(self.act_fn)      # looked at on every call, somebody may have put in another activation
    if args or kwargs or len(names) != 1 or None in names or not silu or torch.nn.modules.module._has_any_global_hook():
        return _plain(self, x, *args, **kwargs)
    name = names.pop()
    a = [t for layer in layers for t in (layer.lora_A[name].weight, layer.lora_B[name].weight)]
    gate, up, down = (layer.base_layer for layer in layers)
    K, N, R, tokens = gate.in_features, gate.out_features, a[0].shape[0], x.numel() // max(x.shape[-1], 1)
    drop = {d.p if d.training and type(d) is torch.nn.Dropout else 0.0 for d in (layer.lora_dropout[name] for layer in layers)}
    p = max(drop)
    if ((x.shape[-1], up.in_features, up.out_features, down.in_features, down.out_features, a[2].shape[0], a[4].shape[0]) != (K, K, N, N, K, R, R)
            or len(drop) != 1 or p >= 1 or not gate.grad_e5 == up.grad_e5 == down.grad_e5 or not 0 < tokens < 2**31 // max(K, N, 2 * R)):
        return _plain(self, x)
    w, node = _Weights(*layers, name), None
    if p > 0:
        w.p, w.seed = p, 2 * int(torch.randint(2**32, 2**61, (1,))) + 1     # odd: Triton recompiles for multiples of 16
    hide = contextlib.nullcontext()
    if torch.is_grad_enabled() and x.requires_grad:
        x = _KeepInput.apply(x)
        node = x.grad_fn
        hide = torch.autograd.graph.saved_tensors_hooks(_as_is, _as_is)      # the small tensors stay out of the checkpoint's sight
    with torch.autocast("cuda", enabled=False), hide:
        return _FusedMLP.apply(x, *a, w, node)


def _one_line(self, x):
    return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


def _two_lines(self, x):
    y = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
    return y


def is_swiglu(mlp):
    """True if forward() compiles to exactly down_proj(act_fn(gate_proj(x)) * up_proj(x)) and act_fn is SiLU. A multiplier, a bias term or an
    extra dropout changes the bytecode, and then the MLP is left alone."""
    code = getattr(type(mlp).forward, "__code__", None)
    same = code is not None and any((code.co_code, code.co_names) == (f.__code__.co_code, f.__code__.co_names) for f in (_one_line, _two_lines))
    return same and _is_silu(mlp.act_fn) and "forward" not in vars(mlp)


def is_fused(mlp):
    return getattr(vars(mlp).get("forward"), "func", None) is _fused_forward


def fuse(mlp, check=True):
    """Use the fused kernels for one MLP. Calls that do not fit (two adapters, merged, hooks, ...) go to the original forward.
    check=False is for an MLP of your own that has gate_proj, up_proj and down_proj and that you know computes down(silu(gate(x)) * up(x))."""
    if is_fused(mlp):
        return
    if check and not is_swiglu(mlp):
        raise ValueError(f"{type(mlp).__name__} is not down(silu(gate(x)) * up(x))")
    mlp._own_forward = vars(mlp).get("forward")      # None: the forward() of the class. No bound methods here, torch.save() could not store them
    mlp._unchecked = not check
    mlp.forward = functools.partial(_fused_forward, mlp)


def unfuse(mlp):
    if is_fused(mlp):
        own = mlp._own_forward
        del mlp.forward, mlp._own_forward, mlp._unchecked
        if own is not None:
            mlp.forward = own


def apply(model):
    """Fuse every SwiGLU MLP of the model that has LoRA on FP8 weights. convert_to_fp8() comes first."""
    n, skipped = 0, {}
    for m in model.modules():
        layers = [getattr(m, k, None) for k in ("gate_proj", "up_proj", "down_proj")]
        if None in layers:
            continue
        if is_fused(m):
            n += 1
        elif not is_swiglu(m):
            skipped[type(m).__name__ + " is not silu(gate) * up"] = True
        elif None in [_adapter(layer) for layer in layers]:
            skipped["no plain LoRA of rank 16, 32 or 64 on an FP8 weight"] = True
        else:
            fuse(m)
            n += 1
    return f"fused LoRA MLP on: {n} MLPs" + (f" (left alone: {', '.join(skipped)})" if skipped else "")
