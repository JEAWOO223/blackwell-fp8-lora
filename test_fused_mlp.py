# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Woojea (JEAWOO223)
# Made with Theseus. https://github.com/JEAWOO223/blackwell-fp8-lora
"""Checks for lora_mlp_fused.py and lora_addmm_patch.py. Needs one GPU with FP8 matmul, 2 GB, and torch, triton and peft. Under a minute.

    python test_fused_mlp.py            the checks
    python test_fused_mlp.py --bench    and the time of one MLP: PEFT, torch.addmm, torch.compile, fused

1. Each kernel alone against fp64, with and without dropout, in sizes that leave a rest at every block.
2. The whole MLP against fp32 math that uses the same FP8 casts. It has to be at least as close as PEFT's own path.
3. Everything it has to leave alone: other activations, two adapters, hooks, wrapped layers, odd ranks and shapes.
4. Things that change: copies, torch.save(), torch.compile(), weights edited before backward, checkpointing, losses that are kept.
5. One NaN or inf in the input has to show in the output, and in the FP8 bytes as well.
"""
import copy
import io
import statistics
import sys
import time

import torch
import triton
import triton.language as tl
from peft import LoraConfig, get_peft_model
from peft.tuners.lora import layer as peft_layer
from torch import nn
from torch.utils.checkpoint import checkpoint

import fp8_exact_quant
import fp8_linear
import lora_addmm_patch
import lora_mlp_fused as F
from fp8_exact_quant import E4M3, E5M2, quant_eager

if torch.cuda.get_device_capability() < (9, 0):  # RTX 40: same bits as PyTorch in the plain path too
    fp8_linear.quant_tensorwise = fp8_exact_quant.quant_tensorwise

BF16, F64 = torch.bfloat16, torch.float64
PEFT_FORWARD = peft_layer.Linear.forward
failed = []


def ok(name, good, note=""):
    if not good:
        failed.append(name)
    print(f"  {'OK  ' if good else 'FAIL'} {name}" + (f"   {note}" if note else ""))


def rnd(*shape, k=1.0):
    return (torch.randn(*shape, device="cuda") * k).to(BF16)


# ---------------------------------------------------------------- 1. the kernels against fp64

@triton.jit
def _mask_kernel(out_ptr, M, K, seed, thr, B: tl.constexpr):
    n = tl.program_id(0) * B + tl.arange(0, B)
    a, b = F._keep(seed, n, thr)
    tl.store(out_ptr + n, a, mask=n < M * K)
    tl.store(out_ptr + M * K + n, b, mask=n < M * K)


def keep_masks(M, K, seed, p):
    """The two dropout masks that the kernels use for this seed, as 0 and 1."""
    if p == 0:
        return torch.ones(2, M, K, device="cuda", dtype=F64)
    out = torch.empty((2, M, K), device="cuda", dtype=torch.int32)
    _mask_kernel[(triton.cdiv(M * K, 1024),)](out, M, K, seed, F._threshold(p), B=1024)
    assert ((out == 0) | (out == -1)).all()
    return (out != 0).to(F64)


def cells(got, want):
    """Largest error in bf16 steps, every cell measured with its own step. 0.5 is perfect rounding. Cells near zero get the step of 1/1000 of
    the maximum, because there the sum of large terms has no more digits in fp32 either."""
    want = want.to(F64)
    size = want.abs().clamp(min=want.abs().max() * 1e-3)
    return ((got.to(F64) - want).abs() / 2.0 ** (torch.floor(torch.log2(size)) - 7)).max().item()


def rel(got, want):
    got, want = got.detach().to(F64), want.detach().to(F64)
    return ((got - want).norm() / (want.norm() + 1e-300)).item()


def top_is(bits, *tensors):
    return bits.view(torch.float32).tolist() == [t.abs().max().float().item() for t in tensors]


def kernels(M, K, N, R, p):
    ag, au, seed, keep = 2.0, 1.5, 7, 1 - p
    rounded, summed, exact = {}, {}, {}
    # cast_project: FP8 bytes, scale, and x @ A for two projections with two masks
    x, a, mask = rnd(M, K), rnd(K, 2 * R, k=.05), keep_masks(M, K, seed, p)
    x8, sinv, s = F.cast_project(x, F.amax_bits(x), E4M3, a, 2, p, seed)
    e8, es = quant_eager(x, E4M3)
    exact["FP8 bytes and scale"] = torch.equal(x8[:M].view(torch.uint8), e8.view(torch.uint8)) and sinv.item() == es.item()
    exact["padding rows are zero"] = not x8[M:].view(torch.uint8).any()
    xs = [x.to(F64) * m / keep for m in mask]
    rounded["x @ A"] = s, torch.cat([xs[0] @ a[:, :R].to(F64), xs[1] @ a[:, R:].to(F64)], 1)
    # swiglu_fwd
    g0, u0, s2, bg, bu = rnd(M, N, k=2), rnd(M, N, k=2), rnd(M, 2 * R, k=.5), rnd(N, R, k=.05), rnd(N, R, k=.05)
    g = g0.to(F64) + ag * s2[:, :R].to(F64) @ bg.to(F64).t()
    u = u0.to(F64) + au * s2[:, R:].to(F64) @ bu.to(F64).t()
    h, top = F.swiglu_fwd(g0, u0, s2, bg, bu, M, ag, au)
    rounded["silu(gate) * up"] = h, nn.functional.silu(g) * u
    exact["its maximum"] = top_is(top, h)
    # swiglu_bwd
    dh0, ds, ad, mh = rnd(M, N, k=.01), rnd(M, R, k=.01), rnd(N, R, k=.05), keep_masks(M, N, seed + 2, p)[0]
    dh = dh0.to(F64) + ds.to(F64) @ ad.to(F64).t() * mh / keep
    sig = torch.sigmoid(g)
    want_dg, want_du = dh * u * sig * (1 + g * (1 - sig)), dh * g * sig
    dg, du, tops, gad, gbg, gbu = F.swiglu_bwd(dh0, ds, ad, g0, u0, s2, bg, bu, M, ag, au, p, seed + 2)
    rounded["d gate"], rounded["d up"] = (dg, want_dg), (du, want_du)
    exact["both maxima"] = top_is(tops, dg, du)
    summed["dA down"] = gad, (g * sig * u * mh / keep).t() @ ds.to(F64)
    summed["dB gate"], summed["dB up"] = (gbg, want_dg.t() @ s2[:, :R].to(F64)), (gbu, want_du.t() @ s2[:, R:].to(F64))
    # input_grad
    b1, b2, d2 = rnd(M, K, k=.01), rnd(M, K, k=.01), rnd(M, 2 * R, k=.01)
    dx, gag, gau = F.input_grad(b1, b2, x, d2, a, p, seed)
    low = [d2[:, i * R:(i + 1) * R].to(F64) @ a[:, i * R:(i + 1) * R].to(F64).t() * mask[i] / keep for i in (0, 1)]
    rounded["dx"] = dx, b1.to(F64) + b2.to(F64) + low[0] + low[1]
    summed["dA gate"], summed["dA up"] = (gag, xs[0].t() @ d2[:, :R].to(F64)), (gau, xs[1].t() @ d2[:, R:].to(F64))

    worst = {k: cells(*v) for k, v in rounded.items()}
    ok(f"M={M} K={K} N={N} R={R} dropout {p}: rounded once", max(worst.values()) < .55, "largest error in bf16 steps: " + ", ".join(f"{k} {v:.3f}" for k, v in worst.items()))
    worst = {k: rel(*v) for k, v in summed.items()}
    ok("    LoRA gradients", max(worst.values()) < 3e-3, "relative error: " + ", ".join(f"{k} {v:.1e}" for k, v in worst.items()))
    ok("    exact parts", all(exact.values()), ", ".join(exact) if all(exact.values()) else str(exact))
    if p:
        m = torch.stack([mask[0].flatten()[:M * K // 2], mask[1].flatten()[:M * K // 2], keep_masks(M, K, seed + 2, p)[0].flatten()[:M * K // 2]])
        corr = (torch.corrcoef(m) - torch.eye(3, device="cuda", dtype=F64)).abs().max().item()
        noise = 5 / m.shape[1] ** .5
        ok("    dropout masks", (m.mean(1) - keep).abs().max().item() < noise and corr < noise, f"kept {m.mean().item():.4f}, largest correlation between two layers {corr:.4f}")


def every_value():
    """The FP8 bytes of cast_project for every finite bf16 value, in both formats, with a few maxima, against PyTorch."""
    values = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(BF16)
    values, wrong = values[torch.isfinite(values)].cuda(), 0
    for top in (3e-4, 1.171875, 37.5, 449.0, 6.1e7, torch.finfo(BF16).max):
        x = torch.where(values.abs() <= top, values, torch.tensor(top, device="cuda", dtype=BF16))
        x = torch.cat([x, x[:256]]).view(256, 256)
        for dtype in (E4M3, E5M2):
            y8, sinv = F.cast_project(x, F.amax_bits(x), dtype)
            e8, es = quant_eager(x, dtype)
            wrong += int((y8.view(torch.uint8) != e8.view(torch.uint8)).sum()) + int(sinv.item() != es.item())
    ok("every finite bf16 value in e4m3 and e5m2, same bits as PyTorch", wrong == 0, f"{wrong} differ" if wrong else "")


# ---------------------------------------------------------------- a small model for the rest

class MLP(nn.Module):
    def __init__(self, K, N, act):
        super().__init__()
        self.gate_proj, self.up_proj, self.down_proj = nn.Linear(K, N, bias=False), nn.Linear(K, N, bias=False), nn.Linear(N, K, bias=False)
        self.act_fn = act

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class TwoLines(MLP):
    def forward(self, hidden):
        out = self.down_proj(self.act_fn(self.gate_proj(hidden)) * self.up_proj(hidden))
        return out


class Scaled(MLP):
    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x) * 0.5) * self.up_proj(x))


class ScaledByAttribute(MLP):
    k = 0.5

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x) * self.k) * self.up_proj(x))


class Added(MLP):
    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) + self.up_proj(x))


class DropoutAfter(MLP):
    def forward(self, x):
        return nn.functional.dropout(self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x)), .1, self.training)


class Narrowing(MLP):
    def __init__(self, K, N, act):
        super().__init__(K, N, act)
        self.down_proj = nn.Linear(N, K, bias=False)
        self.gate_proj, self.up_proj = nn.Linear(K // 2, N, bias=False), nn.Linear(K // 2, N, bias=False)


class NoActFn(MLP):
    def __init__(self, K, N, act):
        super().__init__(K, N, act)
        del self.act_fn

    def forward(self, x):
        return self.down_proj(nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class Net(nn.Module):
    def __init__(self, act, cls, n):
        super().__init__()
        self.layers = nn.ModuleList(cls(1024, 3072, act) for _ in range(n))

    def forward(self, x):
        for m in self.layers:
            x = x + m(x)
        return x


def build(act=None, cls=MLP, n=1, convert=None, adapters=("default",), **lora):
    torch.manual_seed(0)
    config = dict(r=16, lora_alpha=32, target_modules=["gate_proj", "up_proj", "down_proj"], lora_dropout=0.0) | lora
    model = get_peft_model(Net(act or nn.SiLU(), cls, n).to("cuda", BF16), LoraConfig(**config))
    for a in adapters[1:]:
        model.add_adapter(a, LoraConfig(**config))
    for name, p in model.named_parameters():
        if "lora_B" in name:
            p.data.normal_(0, .1)
    fp8_linear.convert_to_fp8(model, **(convert or {}))
    return model.train()


def pair(**k):
    """The same model twice: plain PEFT, and fused."""
    a, b = build(**k), build(**k)
    return a, b, F.apply(b)


def mlp_of(model):
    return model.base_model.model.layers[0]


def grads(model, x, call=None, dy=None):
    """Output, dx and all LoRA gradients."""
    x, dy = x.clone().requires_grad_(), DY if dy is None else dy
    model.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=BF16):
        y = (call or model)(x)
    y.backward(dy.to(y.dtype))
    return [y.detach(), x.grad] + [p.grad for p in model.parameters() if p.grad is not None]


def gap(a, b):
    return max(rel(u, v) for u, v in zip(a, b, strict=True))


def same(a, b):
    return all(torch.equal(u, v) for u, v in zip(a, b, strict=True))


calls, last = 0, None
_apply = F._FusedMLP.apply


def _counted(*a):
    global calls, last
    calls, last = calls + 1, a[7]  # the settings of this call: dropout and its seed among them
    return _apply(*a)


def used(fn):
    """What fn() returns, and how often the fused path ran."""
    global calls
    calls = 0
    return fn(), calls


def raises(fn, text=""):
    try:
        fn()
    except RuntimeError as e:
        return text in str(e)
    return False


# ---------------------------------------------------------------- 2. the whole MLP

class _Reference(torch.autograd.Function):
    """A frozen FP8 layer in fp32: the casts are the same, the matmul is not rounded."""

    @staticmethod
    def forward(ctx, x, layer):
        ctx.layer = layer
        q, s = quant_eager(x.to(BF16), E4M3)
        return (q.float() * s) @ (layer.w8.float() * layer.w_sinv).t()

    @staticmethod
    def backward(ctx, d):
        q, s = quant_eager(d.to(BF16), E5M2)
        return (q.float() * s) @ (ctx.layer.w8.float() * ctx.layer.w_sinv), None


def reference(model, seed=0, p=0.0, residual=True):
    """Output, dx and all LoRA gradients in fp32, with the dropout masks that the kernels make from this seed."""
    def layer(m, v, mask):
        low = (v.reshape(mask.shape) * mask.float() / (1 - p)).view(v.shape)
        return _Reference.apply(v, m.base_layer) + low @ m.lora_A["default"].weight.t() @ m.lora_B["default"].weight.t() * m.scaling["default"]

    m, x, tokens = mlp_of(model), X.float().requires_grad_(), X.shape[0] * X.shape[1]
    (gate, up), down = keep_masks(tokens, 1024, seed, p), keep_masks(tokens, 3072, seed + 2, p)[0]
    model.zero_grad(set_to_none=True)
    y = x * residual + layer(m.down_proj, nn.functional.silu(layer(m.gate_proj, x, gate)) * layer(m.up_proj, x, up), down)
    y.backward(DY)
    return [y.detach(), x.grad] + [q.grad.clone() for q in model.parameters() if q.grad is not None]


def whole_mlp():
    a, b, msg = pair()
    want, plain, (fused, n) = reference(a), grads(a, X), used(lambda: grads(b, X))
    names = ["output", "dx", "gate A", "gate B", "up A", "up B", "down A", "down B"]
    print(f"  {'relative error against fp32':30}" + "".join(f"{k:>9}" for k in names))
    e = {k: [rel(u, v) for u, v in zip(r, want, strict=True)] for k, r in (("PEFT", plain), ("fused", fused))}
    for k, v in e.items():
        print(f"  {k:30}" + "".join(f"{q:9.5f}" for q in v))
    ok("fused is at least as close as PEFT, everywhere", n == 1 and all(f <= q * 1.02 for f, q in zip(e["fused"], e["PEFT"])), msg)
    for drop in (.05, .5):
        a1, b1, _ = pair(lora_dropout=drop)
        r = grads(b1, X)
        d = gap(r, reference(a1, last.seed, drop))
        ok(f"dropout {drop}: the same masks forward and backward", last.p == drop and d < 2 * max(e["PEFT"]), f"largest error against fp32 with these masks {d:.5f}")
    for name, k in (("rslora", dict(use_rslora=True)), ("a different alpha for each layer", dict(alpha_pattern={"up_proj": 8, "down_proj": 64})),
                    ("rank 32", dict(r=32)), ("rank 64", dict(r=64)), ("gradients in e4m3 (grad_e5=False)", dict(convert=dict(grad_e5=False)))):
        a2, b2, _ = pair(**k)
        r, n = used(lambda: grads(b2, X))
        d = gap(r, grads(a2, X))
        ok(name, n == 1 and d < .03, f"largest difference from PEFT {d:.4f}")
    worst = 0
    for tokens in (1, 17, 70):  # not a multiple of 16: _scaled_mm needs padding rows
        x, dy = rnd(1, tokens, 1024), torch.randn(1, tokens, 1024, device="cuda") * 1e-2
        r, n = used(lambda: grads(b, x, dy=dy))
        worst = max(worst, gap(r, grads(a, x, dy=dy)) if n == 1 else 9)
    ok("1, 17 and 70 tokens", worst < .04, f"largest difference from PEFT {worst:.4f}")
    _, b3, _ = pair(convert=dict(keep_wt8=False))
    ok("keep_wt8=False gives the same bits", same(grads(b3, X), grads(b, X)))
    a.eval(), b.eval()
    with torch.no_grad():
        r, n = used(lambda: b(X))
        ok("also in eval() and no_grad()", n == 1 and rel(r, a(X)) < .03)
    a.train(), b.train()
    for q in (a, b):
        for name, p in q.named_parameters():
            if "up_proj" in name or "gate_proj.lora_A" in name:
                p.requires_grad_(False)
    r, n = used(lambda: grads(b, X))
    ok("some LoRA weights frozen", n == 1 and len(r) == 5 and gap(r, grads(a, X)) < .03)
    y, n = used(lambda: b(X))
    y.backward(DY.to(y.dtype))
    ok("an input that needs no gradient", n == 1 and mlp_of(b).down_proj.lora_A["default"].weight.grad is not None)


# ---------------------------------------------------------------- 3. what it leaves alone

def left_alone():
    a, b, _ = pair()
    with b.disable_adapter(), a.disable_adapter():
        r, n = used(lambda: b(X))
        ok("disable_adapter()", n == 0 and torch.equal(r, a(X)))
    a2, b2, _ = pair(adapters=("default", "other"))
    for m in (a2, b2):
        m.base_model.set_adapter(["default", "other"])
    r, n = used(lambda: grads(b2, X))
    ok("two adapters at once", n == 0 and same(r, grads(a2, X)))
    a.eval(), b.eval()
    with torch.no_grad():
        names = ["default", "__base__"] * (X.shape[0] // 2)
        r, n = used(lambda: b(X, adapter_names=names))
        ok("a different adapter for each row (adapter_names)", n == 0 and torch.equal(r, a(X, adapter_names=names)))
    a.train(), b.train()
    m, everywhere, missed, count = mlp_of(b), torch.nn.modules.module, [], 0
    places = [m.gate_proj, m.up_proj.base_layer, m.up_proj.lora_A["default"], m.down_proj.lora_B["default"], m.down_proj.lora_dropout["default"], m.act_fn]
    kinds = ("register_forward_hook", "register_forward_pre_hook", "register_full_backward_hook", "register_full_backward_pre_hook")
    for register in [getattr(q, k) for q in places for k in kinds] + [getattr(everywhere, k.replace("register_", "register_module_")) for k in kinds]:
        fired = []
        hook = register(lambda *_: fired.append(1))
        n = used(lambda: grads(b, X))[1]
        hook.remove()
        count += 1
        if n or not fired:
            missed.append(register)
    ok("hooks, forward and backward, on every part and on all modules", not missed, f"{count} kinds" if not missed else str(missed))
    seen, layer = [], mlp_of(b).up_proj
    layer.forward = lambda x, f=layer.forward: (seen.append(1), f(x))[1]
    ok("a layer whose forward() was wrapped", used(lambda: b(X))[1] == 0 and seen == [1])
    del layer.forward
    ok("and fused again without them", used(lambda: b(X))[1] == 1)
    mlp_of(a).act_fn = mlp_of(b).act_fn = nn.ReLU()
    r, n = used(lambda: grads(b, X))
    ok("another activation, put in after fuse()", n == 0 and same(r, grads(a, X)))
    for name, k in (("rank 8", dict(r=8)), ("a different rank for one layer", dict(rank_pattern={"up_proj": 32})), ("dropout 1.0", dict(lora_dropout=1.0))):
        a3, b3, msg = pair(**k)
        r, n = used(lambda: grads(b3, X))
        ok(name, n == 0 and same(r, grads(a3, X)), msg if "left" in msg else "")
    _, b3, _ = pair(lora_dropout=.3)
    mlp_of(b3).up_proj.lora_dropout["default"] = nn.AlphaDropout(.3)
    ok("another kind of dropout", used(lambda: b3(X))[1] == 0)
    a3, b3, _ = pair(cls=Narrowing)
    r, n = used(lambda: mlp_of(b3)(X[..., :512]))
    ok("an MLP with different sizes in and out", n == 0 and torch.equal(r, mlp_of(a3)(X[..., :512])))
    ok("an input of the wrong size is an ordinary error", raises(lambda: b(torch.cat((X, X), -1)), "cannot be multiplied"))
    a4, b4, _ = pair(convert=dict(grad_e5=False))
    for m in (a4, b4):
        mlp_of(m).up_proj.base_layer.grad_e5 = True
    r, n = used(lambda: grads(b4, X))
    ok("FP8 formats that differ between the layers", n == 0 and same(r, grads(a4, X)))
    _, gelu, msg = pair(act=nn.GELU())
    ok("GELU", "0 MLPs" in msg, msg)
    for cls in (Scaled, ScaledByAttribute, Added, DropoutAfter):
        ok(f"another formula ({cls.__name__})", "0 MLPs" in pair(cls=cls)[2])
    ok("the same formula in two lines is still fused", "1 MLPs" in pair(cls=TwoLines)[2])
    a5, b5, msg = pair(cls=NoActFn)
    F.fuse(mlp_of(b5), check=False)
    r, n = used(lambda: grads(b5, X))
    ok("the same math in other code: left alone, until fuse(check=False)", "0 MLPs" in msg and n == 1 and gap(r, grads(a5, X)) < .03)
    try:
        F.fuse(mlp_of(gelu))
        ok("fuse() refuses too", False)
    except ValueError as e:
        ok("fuse() refuses too", True, str(e))


# ---------------------------------------------------------------- 4. things that change

def held_memory(model, steps=6):
    """Bytes that pile up when every loss is kept."""
    x, held, start = X.clone().requires_grad_(), [], 0
    for i in range(steps):
        loss = checkpoint(model, x, use_reentrant=False).float().pow(2).mean()
        loss.backward()
        held.append(loss)
        del loss
        model.zero_grad(set_to_none=True)
        x.grad = None
        if i == 1:
            start = torch.cuda.memory_allocated()
    return torch.cuda.memory_allocated() - start


def waiting_memory(model):
    """Bytes that wait between forward and backward under checkpointing. As in a real layer, the MLP input is made inside the checkpoint."""
    x = rnd(4, 1024, 1024).requires_grad_()
    start = torch.cuda.memory_allocated()
    y = checkpoint(lambda v: model(v * 2), x, use_reentrant=False)
    return torch.cuda.memory_allocated() - start - y.nbytes, x.nbytes


def changes():
    _, b, _ = pair()
    twin = copy.deepcopy(b)
    before = twin(X).detach()
    with torch.no_grad():
        for name, p in b.named_parameters():
            if "lora_B" in name:
                p.mul_(3)
    ok("deepcopy() is independent of the original", torch.equal(before, twin(X)) and not torch.equal(before, b(X)))
    file = io.BytesIO()
    torch.save(b, file)
    file.seek(0)
    r, n = used(lambda: torch.load(file, weights_only=False)(X))
    ok("torch.save() and torch.load() of the whole model", n == 1 and torch.equal(r, b(X)))
    base = build()
    base.disable_adapter_layers()
    ok("no LoRA left after unload()", torch.equal(twin.unload()(X), base(X)))
    _, b, _ = pair()
    y = b(X.clone().requires_grad_())
    with torch.no_grad():
        next(p for name, p in b.named_parameters() if "up_proj.lora_B" in name).add_(1)
    ok("a weight edited before backward is an error", raises(lambda: y.sum().backward(), "changed in place"))
    _, b, _ = pair()
    x = X.clone().requires_grad_()
    g, = torch.autograd.grad(b(x).float().pow(2).sum(), x, create_graph=True)
    ok("second derivatives are an error", raises(lambda: g.sum().backward()))
    _, b, _ = pair(lora_dropout=.5)
    ok("dropout changes from call to call", not torch.equal(b(X), b(X)))
    for m in b.modules():
        if isinstance(m, nn.Dropout):
            m.eval()
    ok("no dropout when the dropout modules are in eval()", torch.equal(b(X), b(X)))
    a, b, _ = pair(n=2)
    kept_peft, kept_fused = held_memory(a), held_memory(b)
    ok("kept losses hold no more memory than with PEFT", kept_fused <= kept_peft, f"{kept_fused:,} bytes, PEFT {kept_peft:,}")
    (wait_peft, size), (wait_fused, _) = waiting_memory(a), waiting_memory(b)
    ok("checkpointing: only small tensors wait for backward", wait_fused - wait_peft < size / 2, f"{wait_fused:,} bytes, PEFT {wait_peft:,}, one MLP input {size:,}")
    _, b, _ = pair(lora_dropout=.05)
    torch.manual_seed(9)
    r1, n1 = used(lambda: grads(b, X))
    torch.manual_seed(9)
    r2, n2 = used(lambda: grads(b, X, lambda x: checkpoint(b, x, use_reentrant=False)))
    ok("checkpointing: same bits, and the MLP runs once", same(r1, r2) and n1 == n2 == 1)
    torch.manual_seed(9)
    r3, n3 = used(lambda: grads(b, X, lambda x: checkpoint(b, x, use_reentrant=True)))
    ok("the old kind of checkpointing: same bits", same(r1, r3), f"the MLP runs {n3} times")
    torch.manual_seed(9)
    mlp_of(b)(X)  # what the first seed is
    first_seed = last.seed
    torch.manual_seed(9)
    y = checkpoint(mlp_of(b), X, use_reentrant=False, preserve_rng_state=False)
    b.zero_grad(set_to_none=True)
    y.backward(DY.to(y.dtype))
    second_seed, r = last.seed, [p.grad.clone() for p in b.parameters() if p.grad is not None]
    want = reference(b, second_seed, .05, residual=False)[2:]
    ok("checkpointing that does not restore the RNG: one seed per backward", first_seed != second_seed and gap(r, want) < .02, f"largest error {gap(r, want):.4f}")
    b.zero_grad(set_to_none=True)
    y = b(X.clone().requires_grad_()).float().pow(2).sum()
    y.backward(retain_graph=True)
    first = [p.grad.clone() for p in b.parameters() if p.grad is not None]
    b.zero_grad(set_to_none=True)
    y.backward()
    ok("retain_graph=True, twice the same", same(first, [p.grad for p in b.parameters() if p.grad is not None]))
    ok("backward after the graph is freed is an error", raises(lambda: y.backward()))
    a, b, _ = pair()
    ok("torch.compile() goes around it", same(grads(torch.compile(b), X), grads(b, X)))
    with torch.inference_mode():
        twin = copy.deepcopy(b)
        for m in twin.modules():
            if isinstance(m, nn.Linear):
                m.weight = nn.Parameter(m.weight.clone(), requires_grad=False)
        r, n = used(lambda: twin(X))
        ok("LoRA weights made in inference_mode()", n == 1 and torch.equal(r, b(X)))
    F.unfuse(mlp_of(b))
    r, n = used(lambda: grads(b, X))
    ok("unfuse() brings PEFT back", n == 0 and same(r, grads(a, X)))
    ok("apply() turns it on again", "1 MLPs" in F.apply(b) and used(lambda: b(X))[1] == 1)


# ---------------------------------------------------------------- 5. NaN and inf, and the addmm patch

def nan_and_inf():
    _, b, _ = pair()
    for value in (float("nan"), float("inf"), float("-inf")):
        x = X.clone()
        x[0, 3, 5] = value
        x2 = x.reshape(-1, x.shape[-1])
        hidden = []
        for dtype in (E4M3, E5M2):
            y8, sinv = F.cast_project(x2, F.amax_bits(x2), dtype)
            e8, _ = quant_eager(x2, dtype)
            if not torch.equal(y8.float().isnan(), e8.float().isnan()) or torch.isfinite(y8.float() * sinv).any():
                hidden.append(dtype)
        ok(f"{value} in one input value", not hidden and not torch.isfinite(b(x)).all(), "shows in the FP8 bytes and in the output")
        dy = DY.clone()
        dy[0, 3, 5] = value
        _, drop, _ = pair(lora_dropout=.5)
        ok(f"{value} in one value of the gradient, dropout on", not any(torch.isfinite(g).all() for g in grads(drop, X, dy=dy)[1:]), "shows in dx and in all six LoRA gradients")


def addmm_patch():
    a = build()
    plain = grads(a, X)
    print("  " + lora_addmm_patch.apply())
    d = gap(grads(a, X), plain)
    ok("close to PEFT", d < .03, f"largest difference {d:.5f}")
    layer = mlp_of(a).up_proj
    ok("adapter_names=None may be passed", torch.equal(layer(X, adapter_names=None), layer(X)))
    two = build(adapters=("default", "other"))
    two.base_model.set_adapter(["default", "other"])
    layer, want = mlp_of(two).up_proj, []
    hook = layer.lora_B["default"].register_forward_hook(lambda *_: want.append(1))
    mine = layer(X)
    peft_layer.Linear.forward = PEFT_FORWARD
    ok("two adapters, a hook on the first, no autocast", len(want) == 1 and rel(mine, layer(X)) < .02)
    hook.remove()
    peft_layer.Linear.forward = PEFT_FORWARD


def bench():
    """One MLP in the size of Qwen3.5-4B, 4,096 tokens, rank 32, dropout 0.05, with gradient checkpointing and without."""
    torch.manual_seed(0)
    net = nn.Module()
    net.layers = nn.ModuleList([MLP(2560, 9216, nn.SiLU())])
    config = LoraConfig(r=32, lora_alpha=64, target_modules=["gate_proj", "up_proj", "down_proj"], lora_dropout=.05)
    model = get_peft_model(net.to("cuda", BF16), config).train()
    fp8_linear.convert_to_fp8(model)
    m, x, dy = mlp_of(model), rnd(8, 512, 2560).requires_grad_(), rnd(8, 512, 2560, k=1e-3)
    for q in m.modules():
        if hasattr(q, "_cast_input_dtype"):
            q.cast_input_dtype_enabled = False
    lora_addmm_patch.apply()
    addmm_forward = peft_layer.Linear.forward
    m1, m2, fused = (copy.deepcopy(m) for _ in range(3))
    F.fuse(fused)

    def again(f):
        return lambda x: checkpoint(f, x, use_reentrant=False)

    ways = {  # with checkpointing, without. torch.compile goes around the checkpoint, that is the faster order
        "PEFT": (again(m), m),
        "torch.addmm": (again(m), m),
        "torch.addmm, torch.compile": (torch.compile(again(m1)), torch.compile(m2)),
        "fused MLP": (again(fused), fused),
    }

    def run(name, i, x):
        peft_layer.Linear.forward = PEFT_FORWARD if name == "PEFT" else addmm_forward
        with torch.autocast("cuda", dtype=BF16):
            return ways[name][i](x)

    times = {(name, i): [] for name in ways for i in (0, 1)}
    for r in range(-2, 7):  # the first two rounds compile and warm up
        for key in list(times)[::1 if r % 2 else -1]:
            run(*key, x).backward(dy)
            torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(6):
                run(*key, x).backward(dy)
            torch.cuda.synchronize()
            if r >= 0:
                times[key].append((time.perf_counter() - t) / 6 * 1000)

    def kept(name):
        before = torch.cuda.memory_allocated()
        z = x.clone()  # goes away after the forward, unless the backward needs it
        y = run(name, 1, z)
        del z
        return (torch.cuda.memory_allocated() - before - y.nbytes) / 2**20

    print("\nOne MLP in FP8, 4096 tokens, 2560 -> 9216 -> 2560, rank 32, dropout 0.05, forward and backward")
    print(f"  {'':<27} with checkpointing   without checkpointing, and what it keeps")
    first = [statistics.median(times["PEFT", i]) for i in (0, 1)]
    for name in ways:
        a, b = (statistics.median(times[name, i]) for i in (0, 1))
        print(f"  {name:<27} {a:6.2f} ms {first[0] / a:5.2f}x   {b:6.2f} ms {first[1] / b:5.2f}x  {kept(name):4.0f} MB")
    peft_layer.Linear.forward = PEFT_FORWARD


if __name__ == "__main__":
    p = torch.cuda.get_device_properties(0)
    print(f"{p.name}, sm_{p.major}{p.minor}, torch {torch.__version__}, triton {triton.__version__}")
    torch.manual_seed(1)
    X, DY = rnd(4, 64, 1024), torch.randn(4, 64, 1024, device="cuda") * 1e-2
    print("\n1. Each kernel against fp64")
    for size in ((2049, 1030, 4100, 32), (1000, 1024, 4096, 16), (70, 2560, 9216, 64)):
        for drop in (0.0, 0.05, 0.3):
            kernels(*size, drop)
    every_value()
    F._FusedMLP.apply = _counted
    print("\n2. The whole MLP")
    whole_mlp()
    print("\n3. What it leaves to PEFT")
    left_alone()
    print("\n4. Things that change")
    changes()
    print("\n5. NaN and inf")
    nan_and_inf()
    print("\nlora_addmm_patch.py")
    addmm_patch()
    F._FusedMLP.apply = _apply
    if "--bench" in sys.argv:
        bench()
    print(f"\npeak memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
    print("OK: all checks passed" if not failed else f"FAILED: {failed}")
    sys.exit(bool(failed))
