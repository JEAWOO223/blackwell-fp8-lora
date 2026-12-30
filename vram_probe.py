# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Woojea (JEAWOO223)
# Made with Theseus. https://github.com/JEAWOO223/blackwell-fp8-lora
"""FP8 판 최대 VRAM +4.2GB 원인 탐침 (RTX 5070 Ti · WSL2) — 변환 순간 피크와 학습 피크를 따로 잰다.

env LEV_FP8=1 이면 FP8 변환 · LEV_FP8_FREE=0 이면 원본을 안 놓는 옛 동작 재현 · LEV_FP8_WT8=0 이면 전치 사본 없이(역전파마다 전치 복사).
결과 한 줄 JSON 을 stdout 끝에 찍는다(모든 수치 GB · max_memory_allocated 기준).
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(os.environ.get("LEV_ROOT", "."))
GB = 2**30


def main() -> int:
    import torch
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
    fp8 = os.environ.get("LEV_FP8", "0") == "1"
    free = os.environ.get("LEV_FP8_FREE", "1") == "1"
    wt8 = os.environ.get("LEV_FP8_WT8", "1") == "1"
    bs = int(os.environ.get("LEV_BATCH", "8"))
    gc = os.environ.get("LEV_GC", "1") == "1"  # gradient checkpointing(lev 기본 켬) — 0 이면 끔(순전파 재계산 제거 · 활성화 메모리 증가)
    tag = (f"fp8_free{int(free)}_wt8{int(wt8)}" if fp8 else "bf16") + f"_b{bs}" + ("" if gc else "_nogc")

    cfg = replace(PRESETS["4b-instruct"], per_device_batch=bs, grad_accum=1, max_seq_len=2048, gradient_checkpointing=gc)
    model, tok = build_model(cfg, None)
    import fla_norm_patch as FNP  # LEV_FLA_NORM=1 → Qwen3.5 RMSNorm 두 종을 FLA Triton 융합으로(커널 3호 후보 B)
    if FNP.ENABLED:
        print(FNP.apply(model), flush=True)
        tag += "_flanorm"
    import lora_epilogue_patch as LEP  # LEV_LORA_ADD=1 → result + lora*scaling 을 add(alpha) 한 패스로(이득 0 · 보류)
    if LEP.ENABLED:
        print(LEP.apply(), flush=True)
        tag += "_loraadd"
    import fused_lora_epilogue as FLE  # LEV_LORA_FUSED=1 → base + s·xA·Bᵀ 를 Triton 한 커널로([M,N] 5회 → 2회 왕복)
    if FLE.ENABLED:
        print(FLE.apply(), flush=True)
        tag += "_lorafused"
    gc_skip = int(os.environ.get("LEV_GC_SKIP", "0"))  # 부분 checkpointing — 끝(손실 가까운) N 층은 재계산 안 함(HF GradientCheckpointingLayer.gradient_checkpointing 플래그)
    if gc_skip:
        layers = [m for m in model.modules() if type(m).__name__ == "Qwen3_5DecoderLayer"]
        for m in layers[-gc_skip:]:
            m.gradient_checkpointing = False
        print(f"부분 checkpointing — 디코더 {len(layers)}층 중 끝 {gc_skip}층 재계산 끔", flush=True)
        tag += f"_gcskip{gc_skip}"
    import swiglu_patch as SWP  # LEV_SWIGLU=1 → Qwen3_5MLP 의 silu(gate)*up 을 FLA swiglu 한 커널로
    if SWP.ENABLED:
        print(SWP.apply(model), flush=True)
        tag += "_swiglu"
    head = build_head(cfg, model)
    load_checkpoint(model, head, snapshot_download("interfaze-ai/lev"))
    torch.cuda.synchronize()
    r = {"tag": tag}
    r["after_load_alloc"] = torch.cuda.memory_allocated() / GB
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    if fp8:
        from fp8_linear import convert_to_fp8
        done = convert_to_fp8(model, free_original=free, keep_wt8=wt8)
        torch.cuda.synchronize()
        r["fp8_layers"] = len(done)
    r["convert_sec"] = round(time.perf_counter() - t0, 1)
    r["convert_peak"] = torch.cuda.max_memory_allocated() / GB
    r["after_convert_alloc"] = torch.cuda.memory_allocated() / GB
    # 매개변수·버퍼 정적 합(바이트 → GB)
    stat = sum(p.numel() * p.element_size() for p in model.parameters()) + sum(b.numel() * b.element_size() for b in model.buffers())
    r["static_params_buffers"] = stat / GB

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
        r["lora_autocast_layers"] = LAP.disable_input_cast(model)
        r["tag"] += "_ac"

    def step():
        batch = to_device(coll(next(groups)), dev)
        with LAP.maybe_autocast():
            logits = candidate_logits(model, batch, head)
        loss = decision_loss(logits, batch.targets, cfg, ordinal=batch.ordinal, soft_targets=batch.soft_targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        return int(batch.attention_mask.sum()), float(loss)

    torch.cuda.reset_peak_memory_stats()
    diag = os.environ.get("LEV_DIAG", "0") == "1"  # 스텝별 ms 를 줄로 찍는다(진행률 창 'step N/M' + 배치 12 느림 진단)
    nwarm = int(os.environ.get("LEV_WARMUP", "1"))  # Triton autotune·컴파일(FLA norm 교체 땐 새 형상 3종 × fwd/bwd)이 측정에 안 섞이게 늘린다
    nsteps = int(os.environ.get("LEV_STEPS", "4"))
    ntot = nwarm + nsteps
    try:
        wm = []
        for w in range(nwarm):  # 워밍업(옵티마이저 상태 생성 · JIT 포함)
            ts = time.perf_counter()
            n0, l0 = step()
            torch.cuda.synchronize()
            wm.append(round((time.perf_counter() - ts) * 1000))
            if diag:
                print(f"step {w + 1}/{ntot} · {wm[-1]} ms(워밍업) · 토큰 {n0} · loss {l0:.4f}", flush=True)
        r["warmup_ms"] = wm[0] if len(wm) == 1 else wm
        r["step1_peak"] = torch.cuda.max_memory_allocated() / GB
        torch.cuda.reset_peak_memory_stats()
        ALLOC_KEYS = ("num_alloc_retries", "num_device_alloc", "num_device_free")  # 캐싱 할당자 재시도·cudaMalloc·cudaFree 횟수(파편화 스톨 진단 · go9)
        st0 = {k: torch.cuda.memory_stats().get(k, 0) for k in ALLOC_KEYS}
        t0 = time.perf_counter()
        toks = 0
        losses, step_ms, step_tok = [], [], []
        for i in range(nsteps):
            ts = time.perf_counter()
            n, l = step()
            torch.cuda.synchronize()
            step_ms.append(round((time.perf_counter() - ts) * 1000))
            step_tok.append(n)
            toks += n
            losses.append(round(l, 4))
            if diag:
                print(f"step {nwarm + i + 1}/{ntot} · {step_ms[-1]} ms · 토큰 {n} · loss {l:.4f}", flush=True)
        wall = time.perf_counter() - t0
        r["step_ms"] = step_ms
        r["step_tok"] = step_tok
        st1 = torch.cuda.memory_stats()
        r["alloc_measured"] = {k.replace("num_", ""): int(st1.get(k, 0) - st0[k]) for k in ALLOC_KEYS}  # 측정 스텝 구간 증분
        r["alloc_total"] = {k.replace("num_", ""): int(st1.get(k, 0)) for k in ALLOC_KEYS}  # 프로세스 누적(워밍업 포함)
        r["alloc_conf"] = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
    except torch.OutOfMemoryError as e:  # 배치 스윕 — OOM 도 결과다
        r["oom"] = str(e).split("\n")[0][:160]
        r["oom_peak"] = torch.cuda.max_memory_allocated() / GB
        print("RESULT " + json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}, ensure_ascii=False), flush=True)
        return 3
    r["steps_peak"] = torch.cuda.max_memory_allocated() / GB
    r["steps_alloc_after"] = torch.cuda.memory_allocated() / GB
    r["reserved"] = torch.cuda.memory_reserved() / GB
    r["tok_s"] = round(toks / wall)
    r["ms_per_step"] = round(wall / nsteps * 1000)
    r["losses"] = losses
    for k, v in r.items():
        if isinstance(v, float):
            r[k] = round(v, 2)
    print("RESULT " + json.dumps(r, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
