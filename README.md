# blackwell-fp8-lora

FP8 training patches for **LoRA fine-tuning on consumer Blackwell (sm_120)** — measured end to end on an RTX 5070 Ti 16 GB.

A full distillation run of a 4B hybrid model (Qwen3.5-4B: Gated DeltaNet x24 + full attention x8, LoRA r=32, batch 8, ~500-token sequences, gradient checkpointing) went from **11:31 to 5:29** per fold (2.1x) with **no measurable quality change**. Everything here is runtime monkey-patching on top of stock `torch` / `transformers` / `peft` / `flash-linear-attention` — no custom CUDA build, no model conversion step.

> Status: working notes turned into a repo. Code comments are in Korean; this README carries the numbers and the how-to. Measured on one machine (2026-10-17). Issues and PRs welcome.

![Full training run, bf16 vs FP8 stack, three runs on an RTX 5070 Ti](docs/results.png)

## Results

| Run (same seed, same data) | bf16 | FP8 stack (this repo) | Speedup |
|---|---|---|---|
| Fold A, 2 epochs | 11:31 | **5:29** | 2.1x |
| Fold B, 2 epochs | 12:13 | **5:33** | 2.2x |
| Fold A, second seed | 11:46 | **4:54** | 2.4x |
| Step throughput (batch 8) | 1,764 tok/s | **~3,600 tok/s** | 2.0x |

Quality gate (fold A and fold B, same seed, same bf16 serving of both checkpoints): per-pair probability deltas stay inside bf16-vs-bf16 seed noise, recall / TPR / FPR identical, Brier score not worse (vs. labels and vs. the teacher). Tables are in `docs/` as they get cleaned up.

GEMM micro-benchmarks on the same card (M=4096, K=2560, N=9216):

| Kernel | TFLOPS | vs bf16 |
|---|---|---|
| bf16 `torch.matmul` | ~95 | 1.0x |
| FP8 `torch._scaled_mm`, tensor-wise scale | ~300 | 3.15x |
| FP8 `_scaled_mm`, row-wise scale | ~190 | 2.0x |
| MXFP8 (cuBLASLt block-scaled, cutlass sm120 kernel) | 322–341 | ~3.4x, no faster than tensor-wise here |

The gap between 3.15x on the GEMM and 2.1x end to end is the rest of the step: LoRA branch, norms, attention, elementwise, optimizer, and ~27% GPU idle that we have not removed yet (see "What did not help").

## Environment

- RTX 5070 Ti 16 GB (Blackwell, compute capability 12.0, consumer part — **not** sm_100: no tcgen05 / TMEM paths)
- WSL2 Ubuntu 24.04 on Windows 11, driver CUDA 13.0
- `torch 2.14.1+cu130`, Triton 3.8, `flash-linear-attention 0.5.2`, `transformers` with Qwen3.5 support, `peft`
- Note: `torch._scaled_mm` also works on native Windows (`torch 2.11+cu130`, 2.02x on the same GEMM), but Triton is not available there, so the FLA-based patches need WSL/Linux.

## Install

The patches are plain Python files — all `*.py` files live at the repo root and import each other by name, so copy the folder next to your training script (or add it to `PYTHONPATH`) and import what you need. Tested versions are in `requirements.txt`; the only hard requirements are a Blackwell (or Hopper) GPU with FP8 support for `torch._scaled_mm`, and Triton/`flash-linear-attention` for the norm and conv patches (Linux or WSL2).

```bash
pip install -r requirements.txt   # torch cu130 wheels: --index-url https://download.pytorch.org/whl/cu130
```

## The three levers that worked

### 1. FP8 frozen base weights — `fp8_linear.py`, `fp8_quant_kernel.py`

LoRA keeps the base weights frozen, so they can be quantized **once** to e4m3 with a tensor-wise scale and the original bf16 tensors freed. Activations are quantized per call by a small Triton kernel that fuses max-reduce → scale → cast (the stock eager path spent 447 ms/step on this; the fused kernel 75 ms). The forward is `torch._scaled_mm`; the backward computes only the input gradient (the weight is frozen, so no wgrad).

```python
from fp8_linear import convert_to_fp8
n = convert_to_fp8(model, free_original=True, keep_wt8=False)   # returns the list of converted Linear layers
```

- `free_original=True` releases the bf16 weights right after conversion. Without it the conversion-time peak is the highest point of the whole run (+4.2 GB).
- `keep_wt8=False` skips the transposed FP8 copy used by the backward and transposes on the fly instead: **−3.4 GB** VRAM for a negligible time cost. Default in our runs.
- bf16 → FP8-only: 1,764 → ~2,300 tok/s.

### 2. LoRA input autocast — `lora_autocast_patch.py`

`peft`'s `lora.Linear` casts the input to the adapter dtype (fp32 masters) on **every** layer, so each LoRA branch ran in fp32 with a hidden copy. The patch disables that cast (`cast_input_dtype_enabled=False`) and wraps the forward in bf16 autocast, keeping the fp32 master weights for the optimizer.

```python
import lora_autocast_patch as LAP
LAP.disable_input_cast(model)          # once
with LAP.maybe_autocast():             # around the forward
    logits = model(**batch)
```

- ~2,300 → 3,101 tok/s. Loss trajectory identical to within seed noise.

### 3. Fused RMSNorm from flash-linear-attention — `fla_norm_patch.py`

Qwen3.5 has two norms per layer (`Qwen3_5RMSNorm` and the gated `Qwen3_5RMSNormGated` inside Gated DeltaNet). Both are replaced by FLA's Triton kernels (`fla.modules.RMSNorm`, `FusedRMSNormGated(activation="swish")`), with the `1 + w` weight convention handled in fp32.

```python
import fla_norm_patch as FNP
print(FNP.apply(model))                # swaps the modules, pins the autotune keys
```

- 3,101 → 3,517–3,605 tok/s. GPU kernel time per step 1,239 → 923 ms.
- **Trap (read this before using any Triton kernel on variable-length batches):** FLA's norm kernels autotune with `key=[..., 'NB', ...]` where `NB` is the number of row blocks. Every new sequence length re-benchmarks 6–9 configs → 9-second spikes that made the *average* step slower than before the swap. `fla_norm_patch.pin_autotune_keys()` removes `'NB'` from the `Autotuner.keys` list (unwrapping the `Heuristics` wrapper first), after which the kernel tunes once. Spikes gone, 1,359 → 1,094 ms/step. `fla_autotune_inspect.py` shows how to find the autotuner objects.

### Minor: causal conv1d via FLA — `fla_conv_patch.py`

Routes Qwen3.5's `causal_conv1d_fn` to FLA's Triton kernel. ~1% — included because it is free.

## What did not help (all measured, same card, same config)

| Idea | Result | Why |
|---|---|---|
| Bigger batch (12, 16) to dilute launch overhead | tok/s flat at ~3,600 | Idle time grows with batch — it is not a fixed per-step launch cost |
| Partial gradient checkpointing (recompute off for the last 8 layers) | −2.6% step time for +5 GB peak | Not worth the VRAM on 16 GB |
| `add(alpha)` LoRA epilogue (`lora_epilogue_patch.py`) | 0 | Bit-identical, no fewer kernels in practice |
| FLA fused SwiGLU (`swiglu_patch.py`) | −2.3% alone; **quality gate failed** combined with other patches | Dropped |
| Fused LoRA epilogue Triton kernel `out = base + s·(xA)Bᵀ` (`fused_lora_epilogue.py`) | GPU kernel time −75 ms/step (−8%), **wall-clock 0** | The step is not GPU-bound; kept as code, off by default |
| MXFP8 block scaling | same TFLOPS as tensor-wise on these shapes, relative error 0.042 vs 0.038 | No reason to switch on sm_120 for this workload |

Remaining idle is ~27% of the step and scales with batch size, so CUDA Graphs will not obviously fix it. Next lever is a trace-timeline look at the gaps between kernels (memcpy / sync / CPU-side collation).

## Two traps worth knowing on this setup

1. **WSL2 CUDA does not OOM at 16 GB.** Allocations past physical VRAM succeed and page to host RAM through the Windows driver (WDDM). The symptom is a 2–3x slower step with high variance, not an error, and `nvidia-smi` cannot show the spilled part. We saw `torch.cuda.memory_reserved()` report 18.7 and 22.7 GB on a 16 GB card. Keep the peak under ~14 GB and treat a sudden slowdown as the OOM signal. (A full checkpointing-off run that needed 28.5 GB *did* OOM — the spill has a ceiling.)
2. **Host memory starvation in WSL2.** With the default WSL memory cap the Windows side was squeezed and a batch-12 run hit 9 s/step. `.wslconfig` with `[wsl2] memory=10GB` and `[experimental] autoMemoryReclaim=gradual` fixed it (the Windows host needs its own RAM for the paged GPU memory above).

## Tools

- `vram_probe.py` — per-step timing, peak / reserved VRAM, allocator retry counters, OOM-as-a-result; env toggles for every patch (`LEV_FP8`, `LEV_FP8_WT8`, `LEV_LORA_AUTOCAST`, `LEV_FLA_NORM`, `LEV_BATCH`, `LEV_GC_SKIP`, ...). Written against the `lev` training loop; adapt the model/data loading for your own.
- `profile_regions.py` — module-region attribution of GPU time from a `torch.profiler` chrome trace, including Triton kernels (correlated via `cuLaunchKernel`). Uses `with record_function(...)` wrapping instead of hooks because non-reentrant checkpointing skips post-hooks during recomputation.
- `test_fla_norm.py`, `test_*.py` — numerical checks (bit-identity or ulp-level) for each patch, plus micro-benchmarks.

## Related work (how this differs)

- [Unsloth `load_in_fp8`](https://unsloth.ai/docs/new/fp8-reinforcement-learning) — FP8 frozen base + bf16 LoRA, scales from TorchAO/FBGEMM, backward through bf16 dequantization, aimed at RL with a shared vLLM copy of the weights. This repo uses `torch._scaled_mm` with a tensor-wise scale and no extra dependency, keeps no transposed FP8 copy, and runs the backward input-gradient GEMM in FP8 as well (`dy` quantized to e5m2 by default, `dx = dy · W` through `_scaled_mm`).
- [FALQON (NeurIPS 2025)](https://arxiv.org/abs/2510.24061) — merges LoRA into an FP8 backbone; LLaMA, patched torchao.
- torchao `Float8Linear` as used by flame / axolotl / NeMo — full-parameter training, H100-class GPUs; on sm_120 row-wise FP8 GEMM fails while tensor-wise works, which matches what we measured.
- We did not find a public FP8-frozen-base LoRA setup for a Gated DeltaNet hybrid on consumer Blackwell; that gap is why the numbers above are here.

## Caveats

- One card, one model family, one task (soft-label distillation for a yes/no judge). Your mileage will vary with shapes and sequence lengths.
- The patches target class names from `transformers`' Qwen3.5 implementation and `peft`'s `lora.Linear`; other architectures need the norm/attention names adjusted.
- Quality was gated on a 1,260-pair held-out set with same-seed A/B against bf16; it is not a benchmark-suite claim.

## License

MIT — see `LICENSE`.
