# blackwell-fp8-lora

[한국어](README.ko.md)

I train small models at home on a gaming card, and it was slow. So I built these with Theseus, my AI partner.

They are small GPU kernels and patches that run the frozen part of LoRA training in FP8. On an RTX 5070 Ti, one full training run of a 4B model went from **11:31 to 5:29**. Quality stayed the same as far as I could measure.

You don't need a custom CUDA build and you don't convert the model. It patches stock `torch`, `transformers`, `peft` and `flash-linear-attention` at runtime.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/results-en-dark.svg"><img alt="Three full training runs on an RTX 5070 Ti. bf16 takes 11:31, 12:13 and 11:46. FP8 takes 5:29, 5:33 and 4:54." src="docs/results-en-light.svg"></picture>

| Run (same seed, same data) | bf16 | FP8 | |
|---|---|---|---|
| Fold A, 2 epochs | 11:31 | **5:29** | 2.1x |
| Fold B, 2 epochs | 12:13 | **5:33** | 2.2x |
| Fold A, second seed | 11:46 | **4:54** | 2.4x |

Model: Qwen3.5-4B (24 Gated DeltaNet layers, 8 attention layers), LoRA r=32, batch 8, about 500 tokens per sequence, gradient checkpointing on. Measured on 2026-10-17.

## Try it on your card

It's quick, needs 1 GB of VRAM, and only `torch` and `triton`.

```bash
git clone https://github.com/JEAWOO223/blackwell-fp8-lora && cd blackwell-fp8-lora
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
pip install triton==3.8.0
python demo.py
```

This is what I get on an RTX 5070 Ti Laptop:

```
Forward, y = x @ W.T
  bf16                                 3.435 ms    1.00x
  FP8, plain PyTorch cast              1.652 ms    2.08x
  FP8, our cast kernel                 1.165 ms    2.95x

Backward, dx = dy @ W
  bf16                                 3.484 ms    1.00x
  FP8, plain PyTorch cast              3.018 ms    1.15x
  FP8, our cast kernel                 1.282 ms    2.72x
```

Look at the backward pass. The FP8 matmul alone gives you almost nothing there, because plain PyTorch spends the saved time on the cast. That is why the cast kernel exists.

| Card | Works? |
|---|---|
| RTX 50 (Blackwell) | Yes. This is what I built it on |
| RTX 40 (Ada) | Yes, tested on an RTX 4070 SUPER. Add two lines, see [RTX 40](#rtx-40) |
| H100 and newer | Should work, I have never tried it |
| RTX 30 and older | No, the card has no FP8 matmul |

I run it on WSL2 and on Linux. I have not run it on Windows itself.

## How it works

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/step-en-dark.svg"><img alt="One LoRA layer in one training step: x is cast to FP8, multiplied by the frozen FP8 weight, and the LoRA part is added at the end. The backward pass goes the same way in reverse." src="docs/step-en-light.svg"></picture>

LoRA never changes the big weight W. So W can be turned into FP8 once and stay that way. Only x (and the gradient on the way back) has to be cast on every call, and that cast is the kernel I wrote. The small LoRA matrices stay in bf16, because those are the ones that learn.

The last green box, the LoRA add, is optional and off by default. `torch.addmm` does nearly the same, see [below](#the-lora-add-and-a-one-line-version).

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/cast-en-dark.svg"><img alt="The cast kernel reads x twice: once for the maximum, once to scale, round and store. The lower half shows why RTX 40 rounds 6.2533 to 6.0 instead of 6.5." src="docs/cast-en-light.svg"></picture>

Plain PyTorch does the cast with six kernels and three fp32 copies. This one reads x twice and writes once. For a whole training step that was 447 ms before and 75 ms after.

## Use it in your training

All files sit in the root and import each other by name. Copy the folder next to your script or add it to `PYTHONPATH`. Then:

```python
import os
os.environ["LEV_LORA_AUTOCAST"] = "1"   # patch 2 is off without this
os.environ["LEV_FLA_NORM"] = "1"        # patch 3 is off without this. Both go before the imports

from fp8_linear import convert_to_fp8
import lora_autocast_patch as LAP
import fla_norm_patch as FNP

# model: Qwen3.5 with LoRA attached by PEFT, base weights frozen
print(FNP.apply(model))         # patch 3
convert_to_fp8(model)           # patch 1
LAP.disable_input_cast(model)   # patch 2

with LAP.maybe_autocast():      # patch 2, around every forward
    loss = model(**batch).loss
loss.backward()
```

| Patch | What it does | RTX 5070 Ti, with everything up to here on |
|---|---|---|
| none | | 1,764 tok/s |
| 1. `fp8_linear.py` | Frozen weights in FP8, forward and backward. Frees the bf16 weights right away | about 2,300 |
| 2. `lora_autocast_patch.py` | PEFT was casting the input to fp32 on every layer. This stops it. The master weights stay fp32 | 3,101 |
| 3. `fla_norm_patch.py` | Swaps Qwen3.5's two norms for the Triton kernels in flash-linear-attention | about 3,600 |

`python example_train.py` runs exactly this on four layers of Qwen3.5-4B with random weights, so there is nothing to download. It needs everything in `requirements.txt`. On my RTX 5070 Ti Laptop:

```
               ms per step   speed  peak GB   loss, first and last step
bf16                   427   1.00x     2.84   10.8557  10.8791
with patches           202   2.11x     2.83   10.8607  10.8791
```

**Other models.** I only ran Qwen3.5-4B. Patch 1 goes by layer names (`FP8_TARGETS` in `fp8_linear.py`) and patch 2 by PEFT's LoRA layers, so I expect other models to need only small edits. Patch 3 is for Qwen3.5 only.

**Tight on VRAM?** `convert_to_fp8(model, keep_wt8=False)` saves another 3.4 GB and costs about 7% speed.

**Changing sequence lengths?** Read this if you use any Triton kernel. Those norm kernels re-tune themselves every time the number of rows changes, and each time costs you nine seconds. `pin_autotune_keys()` in patch 3 turns it off. Before I found it, the average step was slower than with no kernel at all.

## RTX 40

On RTX 40 with Triton 3.8 or older, casting fp32 to FP8 goes through a chopped fp16 value first, so some numbers land one step off. That is the second picture above. `fp8_exact_quant.py` rounds once and gives exactly the same bits as PyTorch. To use it:

```python
import fp8_linear, fp8_exact_quant
fp8_linear.quant_tensorwise = fp8_exact_quant.quant_tensorwise
```

| RTX 4070 SUPER, Triton 3.8.0 | plain `.to(fp8)` | `fp8_exact_quant.py` |
|---|---|---|
| Every finite bf16 value, 1,000,502 cells: wrong | 648 | **0** |
| Random 4096 x 2560 tensor: wrong | 112,763 (1.08%) | **0** |
| Time for that tensor | 0.028 ms | 0.031 ms |

Honestly, I don't expect one step off on 1% of the values to ruin a training run. Use it when you want the same bits on every card. Triton 3.9.0 fixed it too ([#11924](https://github.com/triton-lang/triton/pull/11924)), but torch 2.14 is tied to Triton 3.8, so people on 2.14 still have it. `python test_exact.py` tells you if yours does.

I left out RTX 40 speed. My card does not run at stock settings, so the numbers would not match yours.

## The LoRA add, and a one-line version

`fused_lora_epilogue.py` does `base + s * (xA) @ B.T` in one kernel. I wrote the code myself, but the idea was already out there. [LoRAFusion](https://arxiv.org/abs/2510.00206) and [Unsloth](https://github.com/unslothai/unsloth) merge the LoRA steps too, and both were in my notes from the same day, before I wrote this. [Liger-Kernel #1640](https://github.com/linkedin/Liger-Kernel/pull/1640) came a month later with nearly the same formula, and Triton's own matmul can do it too.

Then I measured it against plain `torch.addmm`:

```
LoRA add, base + s * (xA) @ B.T
  mul, matmul, add (what PEFT does)    0.885 ms    1.00x
  torch.addmm                          0.325 ms    2.72x
  torch.addmm_ (in place)              0.324 ms    2.73x
  our fused kernel                     0.320 ms    2.77x
```

So use `torch.addmm(base, xA, B.T, alpha=s)`. One line gets you almost all of it. I'm leaving the kernel here as a record.

## What did not work

| Tried | Result |
|---|---|
| Bigger batch (12, 16) | No change, about 3,600 tok/s |
| MXFP8 instead of FP8 | Same speed on these shapes |
| Fused SwiGLU (`swiglu_patch.py`) | 2.3% faster, but it failed my quality check together with the others |
| `torch.add(alpha=s)` for the LoRA add (`lora_epilogue_patch.py`) | 0% |
| Fused LoRA add, whole step on the 16 GB card | 0%. The GPU was idle about 15% of the time then, and that ate the gain |
| No recompute for the last 4 layers (`LEV_GC_SKIP=4`) | 4% faster. On a 12 GB card with twice the data it spilled and got 27% slower |

## Two traps on WSL2

**It does not run out of memory, it just gets slow.** Go past the card's memory and Windows quietly moves it to system RAM. No error. It starts at about 78 to 80% of VRAM: around 9.5 GB on a 12 GB card, 13 GB on a 16 GB card. One of my steps went from 2 seconds to 41. If training suddenly slows down, that is your out-of-memory error.

**Windows needs RAM too.** With the default WSL limit one run dropped to 9 seconds per step. `memory=10GB` under `[wsl2]` and `autoMemoryReclaim=gradual` under `[experimental]` in `.wslconfig` fixed it.

## What I corrected

I wrote some things too early in October. Fixed on 2026-12-30:

- The old README did not say that patches 2 and 3 need an environment variable. If you followed it, patch 2 stopped with a dtype error and patch 3 did nothing. The code above runs as it is.
- "About 27% of the step is GPU idle" was old. With this setup I measured 4.4% on the 12 GB laptop card.
- "`keep_wt8=False` costs nothing" was wrong. It costs 6.8% (897 to 958 ms per step).
- "Stay under 14 GB" was only right for 16 GB cards. See the first trap.
- Two files follow a function from PEFT and I had not said so. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Files

| File | What |
|---|---|
| `fp8_linear.py` | FP8 frozen linear layer, forward and backward |
| `fp8_quant_kernel.py` | the cast kernel used in the runs above |
| `fp8_exact_quant.py` | same job, same bits on every card |
| `lora_autocast_patch.py`, `fla_norm_patch.py`, `fla_conv_patch.py` | the other patches. The conv one is worth about 1% |
| `fused_lora_epilogue.py`, `lora_epilogue_patch.py`, `swiglu_patch.py` | tried, off by default |
| `demo.py`, `example_train.py`, `test_*.py` | check it yourself |
| `vram_probe.py`, `profile_regions.py`, `fla_autotune_inspect.py` | my measuring tools. The first two expect my own training loop, so read them, don't run them |
| `docs/` | pictures, the script that draws them, and one step profile as JSON |

Comments in the older files are in Korean.

## Good to know

- One person, a few cards, one model family, one task. Your numbers will be different.
- I checked quality on 1,260 held-out pairs against bf16 with the same seed. The difference was the size of changing the seed.
- Others worth a look: [Unsloth](https://unsloth.ai/docs/new/fp8-reinforcement-learning) (FP8 base with bf16 backward), [FALQON](https://arxiv.org/abs/2510.24061) (LoRA merged into an FP8 model), torchao `Float8Linear` (full training).

Found a mistake or have numbers from another card? Open an issue.

## Credit and license

Made by **Woojea ([JEAWOO223](https://github.com/JEAWOO223))** with **Theseus** (AI).

[MIT](LICENSE). Use it for anything, just keep my name in the file. The few parts that follow other projects are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). To cite it, use "Cite this repository" on the right.
