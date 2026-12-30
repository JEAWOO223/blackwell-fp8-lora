# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Woojea (JEAWOO223)
# Made with Theseus. https://github.com/JEAWOO223/blackwell-fp8-lora
"""남은 elementwise 의 출처 — 모듈 '영역'별 GPU 시간 (WSL · torch 2.14 는 key_averages().stack 이 비어 호출 자리 귀속이 안 된다 → 대체).

방법: 모듈 클래스명이 정규식에 맞는 모듈(+ PEFT LoRA 층)의 forward 를 `with torch.profiler.record_function("R:<클래스>")` 로 감싼다.
  gradient checkpointing 의 재계산도 같은 forward 를 타므로 역전파 중 다시 열린 영역 = 'recompute'.  순수 역전파 커널은 autograd 노드
  (autograd::engine::evaluate_function: XBackward0) 로 묶는다.  chrome trace 를 파싱해 커널(cat kernel)의 시간을 External id 로
  CPU 연산(cat cpu_op)에 붙이고, 그 연산을 같은 스레드에서 감싸는 가장 안쪽 영역(user_annotation)에 귀속한다.
설정: profile_attrib.py 와 같다(FP8 기본 · env LEV_FP8 · LEV_LORA_AUTOCAST · LEV_BATCH) · 워밍업 3 · 측정 1스텝(trace 크기).
산출: stdout 표 + profile_regions_{tag}.json
"""
from __future__ import annotations

import bisect
import json
import os
import re
import sys
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(os.environ.get("LEV_ROOT", "."))
REGION_RE = re.compile(r"RMSNorm|Norm|MLP|Attention|DeltaNet|GatedDelta|LinearAttn|lora|Lora|FP8FrozenLinear|Embedding|Rotary|Conv|Head|head", re.I)


def install_regions(model):
    """클래스명이 REGION_RE 에 맞는 모듈(+ PEFT LoRA 층)의 forward 를 `with record_function` 으로 감싼다 — 가장 안쪽 모듈이 이긴다.

    ⚠ pre/post hook 으로 열고 닫으면 안 된다(1차 실측 14:22): torch 비재진입 checkpoint 는 필요한 저장 텐서가 다 나오면
    _StopRecomputationError 로 재계산을 **조기 중단**하고, 그 예외가 모듈 forward 를 뚫고 올라가 post hook 이 안 불린다 → 마지막 모듈
    (MLP) 영역이 닫히지 않은 채 뒤따르는 역전파 전체(_scaled_mm dgrad · attention bwd …)를 품어 'recompute:MLP 497ms' 로 뭉쳤다.
    with 문은 예외에도 닫힌다."""
    import functools

    import torch

    def wrap(orig, label):
        @functools.wraps(orig)
        def fwd(*a, **k):
            with torch.profiler.record_function(label):
                return orig(*a, **k)

        return fwd

    n = 0
    for name, m in model.named_modules():
        cls = type(m).__name__
        if hasattr(m, "lora_A") and hasattr(m, "base_layer"):
            label = "LoRA(" + type(m.base_layer).__name__ + ")"
        elif REGION_RE.search(cls) and cls not in ("ModuleList", "ModuleDict", "LoraModel", "PeftModel", "PeftModelForCausalLM"):
            label = cls
        else:
            continue
        m.forward = wrap(m.forward, f"R:{label}")
        n += 1
    return n


def parse_trace(path: str, nstep: int):
    ev = json.load(open(path))["traceEvents"]
    kern_by_ext = defaultdict(float)  # External id -> 커널 시간 µs
    for e in ev:
        if e.get("cat") == "kernel" and "External id" in e.get("args", {}):
            kern_by_ext[e["args"]["External id"]] += e.get("dur", 0.0)
    # 영역(user_annotation 'R:…') 과 autograd 노드(cpu_op 'autograd::engine::evaluate_function: …') — tid 별 정렬
    regions = defaultdict(list)
    for e in ev:
        nm = e.get("name", "")
        if e.get("cat") == "user_annotation" and nm.startswith("R:"):
            regions[e["tid"]].append((e["ts"], e["ts"] + e["dur"], nm[2:], "R"))
        elif e.get("cat") == "cpu_op" and nm.startswith("autograd::engine::evaluate_function: "):
            regions[e["tid"]].append((e["ts"], e["ts"] + e["dur"], nm.split(": ", 1)[1], "B"))
    for t in regions:
        regions[t].sort()
    starts = {t: [r[0] for r in rs] for t, rs in regions.items()}

    def enclosing(tid, ts):
        rs = regions.get(tid)
        if not rs:
            return None, None
        i = bisect.bisect_right(starts[tid], ts) - 1
        inner_R, inner_B = None, None
        best_R = best_B = None
        while i >= 0 and (inner_R is None or inner_B is None):
            s, en, nm, kind = rs[i]
            if s <= ts <= en:
                w = en - s
                if kind == "R" and (inner_R is None or w < best_R):
                    inner_R, best_R = nm, w
                if kind == "B" and (inner_B is None or w < best_B):
                    inner_B, best_B = nm, w
            if ts - s > 2e6:  # 2초 밖 영역은 더 안 본다
                break
            i -= 1
        return inner_R, inner_B

    by_region, by_op_region, by_bwd = defaultdict(float), defaultdict(float), defaultdict(float)
    total = 0.0
    counted_ext = set()

    def bucket(tid, ts):
        r, b = enclosing(tid, ts)
        if r and b:
            return f"recompute:{r}", None
        if r:
            return f"fwd:{r}", None
        if b:
            return f"bwd:{b}", b
        return "기타(옵티마이저·손실·collate)", None

    for e in ev:
        if e.get("cat") != "cpu_op" or not e.get("name", "").startswith("aten::"):
            continue
        ext = e.get("args", {}).get("External id")
        ms = kern_by_ext.get(ext, 0.0) / 1000.0 / nstep
        if ms <= 0:
            continue
        counted_ext.add(ext)
        total += ms
        key, b = bucket(e["tid"], e["ts"])
        if b:
            by_bwd[b] += ms
        by_region[key] += ms
        by_op_region[(e["name"], key)] += ms
    # ⚠ aten 연산이 아닌 커널 — Triton(FLA chunk·norm · 우리 FP8 양자화 커널 · causal conv) 은 cuLaunchKernel 런타임 이벤트(CPU 시각)로만 잡힌다.
    #   1차(14:22·14:48) 집계는 이것이 빠져 '커널 합' 이 Triton 시간만큼 작았다. 커널 이벤트의 correlation 으로 런타임 이벤트를 찾아 영역에 귀속한다.
    kern_by_corr = {}
    for e in ev:
        if e.get("cat") == "kernel":
            a = e.get("args", {})
            if a.get("External id") in counted_ext:
                continue
            c = a.get("correlation")
            if c is not None:
                kern_by_corr[c] = (e.get("dur", 0.0), e.get("name", "?"))
    other = 0.0
    for e in ev:
        if e.get("cat") not in ("cuda_runtime", "cuda_driver") or "LaunchKernel" not in e.get("name", ""):
            continue
        c = e.get("args", {}).get("correlation")
        if c not in kern_by_corr:
            continue
        dur, kname = kern_by_corr.pop(c)
        ms = dur / 1000.0 / nstep
        total += ms
        other += ms
        key, b = bucket(e["tid"], e["ts"])
        if b:
            by_bwd[b] += ms
        by_region[key] += ms
        short = re.sub(r"[_0-9]+$", "", kname.split("(")[0])[:34]
        by_op_region[("triton/other:" + short, key)] += ms
    by_region["__meta__ 비-aten(Triton 등) 합"] = other
    return total, by_region, by_op_region, by_bwd


def main() -> int:
    import torch
    from torch.profiler import ProfilerActivity, profile

    from huggingface_hub import snapshot_download
    from lev.data.build import load_split
    from lev.data.splits import Split
    from lev.prompt import Style
    from lev.train.collate import DecisionCollator, ModeBatcher, RouteCache
    from lev.train.config import PRESETS
    from lev.train.checkpoints import load_checkpoint
    from lev.train.loop import build_head, build_model, candidate_logits, decision_loss, device_of, to_device

    from fla_conv_patch import apply as apply_fla_conv
    print(apply_fla_conv(), flush=True)
    fp8 = os.environ.get("LEV_FP8", "1") == "1"
    bs = int(os.environ.get("LEV_BATCH", "8"))
    cfg = replace(PRESETS["4b-instruct"], per_device_batch=bs, grad_accum=1, max_seq_len=2048)
    torch.manual_seed(17)
    model, tok = build_model(cfg, None)
    import fla_norm_patch as FNP
    if FNP.ENABLED:
        print(FNP.apply(model), flush=True)
    import fused_lora_epilogue as FLE
    import lora_epilogue_patch as LEP
    import swiglu_patch as SWP
    if LEP.ENABLED:
        print(LEP.apply(), flush=True)
    if FLE.ENABLED:
        print(FLE.apply(), flush=True)
    if SWP.ENABLED:
        print(SWP.apply(model), flush=True)
    if fp8:
        from fp8_linear import convert_to_fp8
        print(f"FP8 Linear {len(convert_to_fp8(model, keep_wt8=os.environ.get('LEV_FP8_WT8', '1') == '1'))}개 층", flush=True)
    head = build_head(cfg, model)
    load_checkpoint(model, head, snapshot_download("interfaze-ai/lev"))
    dev = device_of(model)
    routes = RouteCache(tok, cfg.max_label_options, Style(cfg.prompt_style))
    coll = DecisionCollator(tok, max_seq_len=cfg.max_seq_len, routes=routes)
    batcher = ModeBatcher(tok, batch_size=bs, bucket_window=cfg.bucket_window, seed=0, routes=routes)
    train = load_split(ROOT / "data" / "distill_A", Split.TRAIN)
    params = [p for p in model.parameters() if p.requires_grad] + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=2e-5)
    model.train()
    groups = batcher(list(train), epoch=0)

    import lora_autocast_patch as LAP
    if LAP.ENABLED:
        print(f"LoRA autocast 패치 — 입력 캐스트 끈 층 {LAP.disable_input_cast(model)}", flush=True)
    print(f"영역 hook 모듈 {install_regions(model)}개 · 클래스 종류: " + ", ".join(sorted({type(m).__name__ for m in model.modules() if REGION_RE.search(type(m).__name__)})[:30]), flush=True)

    def step():
        batch = to_device(coll(next(groups)), dev)
        with LAP.maybe_autocast():
            logits = candidate_logits(model, batch, head)
        loss = decision_loss(logits, batch.targets, cfg, ordinal=batch.ordinal, soft_targets=batch.soft_targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        return int(batch.attention_mask.sum())

    for _ in range(3):
        step()
    torch.cuda.synchronize()
    NSTEP = 1
    t0 = time.perf_counter()
    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
        toks = step()
        torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    tag = ("fp8" if fp8 else "bf16") + f"_b{bs}" + ("_ac" if LAP.ENABLED else "") + ("_flanorm" if FNP.ENABLED else "") + ("_loraadd" if LEP.ENABLED else "") + ("_lorafused" if FLE.ENABLED else "") + ("_swiglu" if SWP.ENABLED else "")
    trace = f"/tmp/trace_regions_{tag}.json"
    prof.export_chrome_trace(trace)
    total, by_region, by_op_region, by_bwd = parse_trace(trace, NSTEP)
    other = by_region.pop("__meta__ 비-aten(Triton 등) 합", 0.0)
    print(f"\n1스텝 벽시계 {wall * 1000:.0f} ms(프로파일 포함) · 커널 합 {total:.0f} ms(aten {total - other:.0f} + Triton 등 비-aten {other:.0f}) · 토큰 {toks} · trace {os.path.getsize(trace) / 2**20:.0f} MB")
    print("\n== 영역별 GPU ms (상위 30) ==")
    for k, v in sorted(by_region.items(), key=lambda kv: -kv[1])[:30]:
        print(f"  {v:7.1f}  {k}")
    print("\n== (연산, 영역) 상위 40 ==")
    for (op, k), v in sorted(by_op_region.items(), key=lambda kv: -kv[1])[:40]:
        print(f"  {v:7.1f}  {op:28} {k}")
    # elementwise 류만 영역별로
    EW = ("copy", "mul", "add", "dropout", "pow", "mean", "rsqrt", "silu", "sigmoid", "sum", "div", "sub", "neg", "exp", "where", "fill", "cat", "clone", "to_copy")
    ew = defaultdict(float)
    for (op, k), v in by_op_region.items():
        if any(s in op for s in EW):
            ew[k] += v
    print(f"\n== elementwise 류 영역별 (합 {sum(ew.values()):.0f} ms · 상위 20) ==")
    for k, v in sorted(ew.items(), key=lambda kv: -kv[1])[:20]:
        print(f"  {v:7.1f}  {k}")
    out = f"profile_regions_{tag}.json"
    json.dump({"wall_ms": wall * 1000, "kernel_ms": total, "tokens": toks, "by_region": dict(sorted(by_region.items(), key=lambda kv: -kv[1])),
               "by_op_region": [[op, k, v] for (op, k), v in sorted(by_op_region.items(), key=lambda kv: -kv[1])[:200]],
               "elementwise_by_region": dict(sorted(ew.items(), key=lambda kv: -kv[1])), "bwd_nodes": dict(sorted(by_bwd.items(), key=lambda kv: -kv[1]))},
              open(out, "w"), ensure_ascii=False, indent=1)
    if os.environ.get("LEV_KEEP_TRACE", "0") != "1":
        os.remove(trace)
    print("->", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
