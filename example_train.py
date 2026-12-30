# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Woojea (JEAWOO223)
# Made with Theseus. https://github.com/JEAWOO223/blackwell-fp8-lora
"""The patches in a real training loop. Nothing to download.

    python example_train.py

Builds four layers of Qwen3.5-4B (real layer sizes, random weights) with LoRA on top and trains them three times on the same random tokens:
plain bf16, with patches 1 to 3, and with all five (the fused MLP and torch.addmm on top). The first run also compiles the Triton kernels, so give it a few minutes.
"""
import os
import statistics
import time

os.environ["LEV_LORA_AUTOCAST"] = "1"  # patch 2 is off without this
os.environ["LEV_FLA_NORM"] = "1"  # patch 3 is off without this. Set both before the imports below.

import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

import fla_norm_patch as FNP
import fp8_linear
import lora_addmm_patch
import lora_autocast_patch as LAP
import lora_mlp_fused

if torch.cuda.get_device_capability() < (9, 0):  # RTX 40: same speed, same bits as PyTorch. See "RTX 40" in the README.
    import fp8_exact_quant

    fp8_linear.quant_tensorwise = fp8_exact_quant.quant_tensorwise

BATCH, SEQ, VOCAB, WARMUP, STEPS = 8, 512, 32000, 4, 12


def build():
    torch.manual_seed(0)
    config = Qwen3_5TextConfig(vocab_size=VOCAB, hidden_size=2560, intermediate_size=9216, num_hidden_layers=4)
    config.dtype = torch.bfloat16
    with torch.device("cuda"):
        model = Qwen3_5ForCausalLM(config).to(torch.bfloat16)
    lora = LoraConfig(r=32, lora_alpha=64, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, lora)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    return model.train()


def patch(model, fused=False):
    print(FNP.apply(model))  # patch 3: RMSNorm
    print(len(fp8_linear.convert_to_fp8(model)), "layers now FP8")  # patch 1: frozen base weights
    LAP.disable_input_cast(model)  # patch 2: LoRA in bf16, together with maybe_autocast() below
    if fused:
        print(lora_mlp_fused.apply(model))  # patch 4: the whole MLP in fused kernels. After convert_to_fp8()
        print(lora_addmm_patch.apply())  # patch 5: one torch.addmm for the LoRA layers that are left, here in attention


def train(patched, fused=False):
    model = build()
    if patched:
        patch(model, fused)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=1e-4)
    data = torch.Generator("cuda").manual_seed(1)
    losses, ms = [], []
    torch.cuda.reset_peak_memory_stats()
    for _ in range(WARMUP + STEPS):
        ids = torch.randint(0, VOCAB, (BATCH, SEQ), device="cuda", generator=data)
        torch.cuda.synchronize()
        t = time.perf_counter()
        if patched:
            with LAP.maybe_autocast():
                loss = model(input_ids=ids, labels=ids).loss
        else:
            loss = model(input_ids=ids, labels=ids).loss
        loss.backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        ms.append((time.perf_counter() - t) * 1000)
        losses.append(loss.item())
    peak = torch.cuda.max_memory_allocated() / 2**30
    del model, optimizer, params, loss
    torch.cuda.empty_cache()
    return statistics.median(ms[WARMUP:]), losses, peak


if __name__ == "__main__":
    p = torch.cuda.get_device_properties(0)
    print(f"{p.name}, sm_{p.major}{p.minor}, torch {torch.__version__}")
    runs = {"bf16": train(patched=False), "patches 1 to 3": train(patched=True), "patches 1 to 5": train(patched=True, fused=True)}
    plain = runs["bf16"][0]
    print(f"\n{'':<14}{'ms per step':>12}{'speed':>8}{'peak GB':>9}   loss, first and last step")
    for name, (ms, losses, peak) in runs.items():
        print(f"{name:<14}{ms:>12.0f}{plain / ms:>7.2f}x{peak:>9.2f}   {losses[0]:.4f}  {losses[-1]:.4f}")
