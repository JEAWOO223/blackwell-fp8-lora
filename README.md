# blackwell-fp8-lora

[한국어](README.ko.md)

I train small models at home on a gaming card, and it was slow. So I built these with Theseus, my AI partner.

They are small GPU kernels and patches for LoRA training. The frozen weights run in FP8, and almost everything in the MLP besides the matmuls is merged into four kernels. With all of it on, one full training run of a 4B model on an RTX 5070 Ti Laptop went from **18:24 to 6:18**. The fused MLP changes the trained model about as much as a different seed does. My limit was "not more than a seed", and it missed that by a hair. The numbers are under [Quality](#quality).

You don't need a custom CUDA build and you don't convert the model. It patches stock `torch`, `transformers`, `peft` and `flash-linear-attention` at runtime.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/results-en-dark.svg"><img alt="One full training run on an RTX 5070 Ti Laptop: bf16 18:24, FP8 with patches 1 to 3 8:04, with the fused MLP and all five patches 6:18. GPU time of one MLP: PEFT 20.0 ms, torch.addmm 17.6 ms, fused MLP 11.2 ms. The part outside the FP8 matmuls goes from 11.0 to 3.2 ms." src="docs/results-en-light.svg"></picture>

| One full run, 314 steps, RTX 5070 Ti Laptop | Two seeds | |
|---|---|---|
| bf16 | 18:24, 18:29 | |
| FP8, patches 1 to 3 | 8:04, 8:04 | 2.3x |
| FP8 and the fused MLP, patches 1 to 5 | 6:50, **6:18** | **2.9x** |

The 6:50 was the very first run. It also had to compile the new kernels. The bf16 runs used other seeds than the FP8 runs, on the same data. No run used `torch.compile`, and I have not tried it on the whole model.

The laptop card is undervolted: about the same clocks at a lower voltage, at its normal 140 W. In my own tests that made it 2 to 3% faster than stock. All laptop numbers here were measured with this one setting, so the ratios are fair, but your times may be a little longer.

Model: Qwen3.5-4B (24 Gated DeltaNet layers, 8 attention layers), LoRA r=32, batch 8, about 500 tokens per sequence, gradient checkpointing on. Measured on 2026-12-31. On my desktop RTX 5070 Ti, patches 1 to 3 took three runs from 11:31, 12:13 and 11:46 to 5:29, 5:33 and 4:54 in October. I did not write down the clock settings of that card, and I have not run the fused MLP on it yet.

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

For the fused MLP, also `pip install peft==0.21.2` and run `python test_fused_mlp.py --bench`. It checks everything first and then times one MLP:

```
One MLP in FP8, 4096 tokens, 2560 -> 9216 -> 2560, rank 32, dropout 0.05, forward and backward
                              with checkpointing   without checkpointing, and what it keeps
  PEFT                         22.71 ms  1.00x    15.69 ms  1.00x   387 MB
  torch.addmm                  19.56 ms  1.16x    13.90 ms  1.13x   387 MB
  torch.addmm, torch.compile   15.85 ms  1.43x    12.34 ms  1.27x   315 MB
  fused MLP                    12.38 ms  1.83x    12.42 ms  1.26x    23 MB
```

These are the middle values of three runs. The first row is PEFT's own code with patches 1 and 2 already on, so it runs in FP8 too.

**Without gradient checkpointing** the fused MLP is only about as fast as `torch.addmm` with `torch.compile`. But it keeps 23 MB for the backward and not 315, and most of that is the input. It computes gate and up again instead of storing them.

| Card | Works? |
|---|---|
| RTX 50 (Blackwell) | Yes. This is what I built it on |
| RTX 40 (Ada) | Yes, tested on an RTX 4070 SUPER. Two more lines give you the same bits as PyTorch, see [RTX 40](#rtx-40) |
| H100 and newer | Should work, I have never tried it |
| RTX 30 and older | No, the card has no FP8 matmul |

I run it on WSL2 and on Linux. I have not run it on Windows itself.

## How it works

### FP8 for the frozen weights

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/step-en-dark.svg"><img alt="One LoRA layer in one training step: x is cast to FP8, multiplied by the frozen FP8 weight, and the LoRA part is added at the end. The backward pass goes the same way in reverse." src="docs/step-en-light.svg"></picture>

LoRA never changes the big weight W. So W can be turned into FP8 once and stay that way. Only x (and the gradient on the way back) has to be cast on every call, and that cast is the kernel I wrote. The small LoRA matrices stay out of FP8, because those are the ones that learn. They compute in bf16, and the weights that the optimizer updates stay fp32.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/cast-en-dark.svg"><img alt="The cast kernel reads x twice: once for the maximum, once to scale, round and store. The lower half shows why RTX 40 rounds 6.2533 to 6.0 instead of 6.5." src="docs/cast-en-light.svg"></picture>

In plain eager PyTorch the cast takes six kernels and three fp32 copies. This one reads x twice and writes once. For a whole training step on the desktop card that was 447 ms before and 75 ms after.

### The fused MLP

Once the matmuls are fast, the rest is what costs you: LoRA, dropout, SiLU, the multiply, the maximum, the cast. Each of these is its own kernel. Most of them read a large tensor from memory, do very little with it, and write it back.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/mlp-en-dark.svg"><img alt="The forward pass of one MLP. With PEFT it takes 26 steps: for gate, up and down each a maximum, cast, matmul, dropout, multiply with A, multiply with B, multiply with s and add, plus silu and a multiply. Fused it takes 8 steps." src="docs/mlp-en-light.svg"></picture>

`lora_mlp_fused.py` does everything it can with a large tensor in one read:

| Kernel | In one pass |
|---|---|
| `cast_project` | FP8 cast, dropout, and the multiply with LoRA A |
| `swiglu_fwd` | the LoRA add for gate and up, SiLU, the multiply, and the maximum for the next cast |
| `swiglu_bwd` | the backward of that, and three LoRA gradients |
| `input_grad` | the gradient of x, and two LoRA gradients |

The matmuls with the frozen weights stay on cuBLAS, and the LoRA add of `down` is one `torch.addmm`. Two more things come for free once the MLP is one block:

- **No second run for checkpointing** (with `use_reentrant=False`, and leave `preserve_rng_state` on). Normally the whole layer runs again before its backward. The fused MLP only needs its input back. It computes gate and up again by itself, and `down` runs once less.
- **No stored dropout masks.** A mask is computed from a seed and the position, so the backward gets the same one again.

It is also a little more accurate, because every value is rounded once and not after each step. Against fp32 math with the same FP8 casts, the relative error of the output goes from 0.0045 to 0.0031 and that of the LoRA gradients from about 0.0063 to 0.0042 (`test_fused_mlp.py` prints it). Peak memory of the 4B model stays the same, 6.7 GB.

## Use it in your training

All files sit in the root and import each other by name. Copy the folder next to your script or add it to `PYTHONPATH`. You need everything in `requirements.txt` and a PEFT model in bf16 on the GPU, with the base weights frozen. Then:

```python
import os
os.environ["LEV_LORA_AUTOCAST"] = "1"   # patch 2 is off without this
os.environ["LEV_FLA_NORM"] = "1"        # patch 3 is off without this. Both go before the imports

from fp8_linear import convert_to_fp8
import fla_norm_patch as FNP
import lora_addmm_patch
import lora_autocast_patch as LAP
import lora_mlp_fused

# model: Qwen3.5 with LoRA attached by PEFT, base weights frozen
print(FNP.apply(model))              # patch 3
convert_to_fp8(model)                # patch 1
LAP.disable_input_cast(model)        # patch 2
print(lora_mlp_fused.apply(model))   # patch 4, after patch 1
print(lora_addmm_patch.apply())      # patch 5

with LAP.maybe_autocast():           # patch 2, around every forward, in evaluation too
    loss = model(**batch).loss
loss.backward()
```

| Patch | What it does | RTX 5070 Ti, October | RTX 5070 Ti Laptop, December |
|---|---|---|---|
| none | | 1.0x | 1.0x |
| 1. `fp8_linear.py` | Frozen weights in FP8, forward and backward. Frees the bf16 weights right away | 1.3x | |
| 2. `lora_autocast_patch.py` | By default PEFT casts the input of every LoRA layer to fp32. This runs LoRA in bf16. The master weights stay fp32 | 1.8x | |
| 3. `fla_norm_patch.py` | Swaps Qwen3.5's two norms for the Triton kernels in flash-linear-attention | 2.0x | 2.1x |
| 4. `lora_mlp_fused.py` | The fused MLP | | |
| 5. `lora_addmm_patch.py` | One `torch.addmm` for PEFT's LoRA add. With patch 4 on, that leaves the attention layers | | **2.8x** |

This is the speed of one training step of the real 4B model, with everything up to that row on. On the laptop a step takes 3,260 ms without patches, 1,550 ms with 1 to 3, 1,444 ms with patch 5 added, and 1,172 ms with all five.

`python example_train.py` runs exactly this on four layers of Qwen3.5-4B with random weights, so there is nothing to download. On my RTX 5070 Ti Laptop:

```
               ms per step   speed  peak GB   loss, first and last step
bf16                   449   1.00x     2.84   10.8557  10.8789
patches 1 to 3         218   2.06x     2.83   10.8607  10.8789
patches 1 to 5         188   2.39x     2.84   10.8610  10.8776
```

The gain is smaller here than in the real model. With only four layers, the output layer and the loss take a larger share.

**When the fused MLP steps aside.** It only takes an MLP that computes exactly `down(silu(gate(x)) * up(x))` on FP8 weights, with plain LoRA of rank 16, 32 or 64. The layer names don't tell you that: Gemma uses GELU and FalconH1 has multipliers, with the same names. So it compares the bytecode of `forward()`. Everything else runs PEFT's own code, for example two adapters at once, merged weights, hooks, wrapped layers or different ranks in one MLP. `apply()` prints how many MLPs it took. If your MLP has `gate_proj`, `up_proj` and `down_proj` and does the same math in other code, use `lora_mlp_fused.fuse(mlp, check=False)`. `torch.compile()` works too, it leaves the fused MLP as it is.

**Saving.** `model.save_pretrained()` writes the LoRA weights as always, and they load into a plain bf16 model. That is also where you merge them. After patch 1 the bf16 weights are gone, so `merge_and_unload()` stops with an error. If you load an adapter into a model that is already patched, call `model.cuda()` after it. PEFT puts a new adapter where the base weight is, and patch 1 has removed that weight.

**Other models.** I only trained Qwen3.5-4B, in my own loop. I have not tried the Hugging Face Trainer. Patch 1 goes by layer names (`FP8_TARGETS` in `fp8_linear.py`), patches 2 and 5 by PEFT's LoRA layers, and patch 4 by the formula above. Patch 3 is for Qwen3.5 only. Patch 1 stops with an error at layers that have a bias, like the attention of Qwen2.5.

**Newer versions.** The numbers here are from torch 2.14.1, Triton 3.8.0 and flash-linear-attention 0.5.2. With torch 2.16.0, Triton 3.9.0 and flash-linear-attention 0.6.2 all tests pass too, and the example is about as fast (430, 210 and 172 ms). Don't mix them: flash-linear-attention 0.5.2 does not import with Triton 3.9.

**Tight on VRAM?** `convert_to_fp8(model, keep_wt8=False)` saves 3.4 GB and costs about 7% speed. The laptop numbers for the 4B model were measured that way.

**Changing sequence lengths?** Read this if you use any Triton kernel. Those norm kernels re-tune themselves every time the number of rows changes. When that happened, a step took 1.6 to 9 seconds instead of 1. Patch 3 turns it off by itself (`pin_autotune_keys()`). Before I found it, the average step was slower than with no kernel at all. The fused MLP has fixed settings and never re-tunes.

## Quality

The task is reranking, on private data. The model reads a query and a note and gives the probability that the note answers the query. All runs were compared with their LoRA on the plain bf16 model.

I wrote the rule down before I looked at the results. Train twice with the same seed, once with patches 1 to 3 and once with the fused MLP on top. Then compare the two on 1,260 pairs of query and note they have not seen. The predictions may differ as much as they do when I only change the seed, and not more.

| Only this was changed | Mean absolute difference in the predicted probability |
|---|---|
| the kernels, 8 seeds | 0.0126 |
| the seed, among the same 8 | 0.0124 |
| the computer, same code and same seed | 0.0119 |

0.0126 is more than 0.0124, so by my own rule it did not pass. The uncertainty of these averages is about 0.0006, so I can't tell the two apart either. Changing the kernels moves the model about as much as a different seed or a different computer.

This tells you how much the model changes. It does not tell you if it gets better or worse. I left the scores of my task out, so please check that on your own. If it bothers you, leave out patch 4. The others don't need it.

One question is still open. The training loss over the last 64 steps is 0.9% higher with the fused MLP (10 runs each, p 0.06). That p is how often chance alone would give a difference this large. With the same weights the two give the same loss, 0.04% apart with an uncertainty of 0.5%. So I think it is chance, but I can't rule out something small.

The first two rows come from eight seeds on an RTX 4070 SUPER, the third compares that card with the laptop. The training loss counts all ten seeds, eight there and two on the laptop. After these runs I changed how the kernels treat NaN and how they number the dropout seeds. With the same dropout masks they still give the same bits.

## RTX 40

On RTX 40 with Triton 3.8 or older, casting fp32 to FP8 goes through a chopped fp16 value first, so some numbers land one step off. That is the lower half of the cast picture above. `fp8_exact_quant.py` rounds once and gives exactly the same bits as PyTorch. To use it, put this anywhere before the training:

```python
import fp8_linear, fp8_exact_quant
fp8_linear.quant_tensorwise = fp8_exact_quant.quant_tensorwise
```

The fused MLP always rounds this way, there is nothing to set.

| RTX 4070 SUPER, Triton 3.8.0 | plain `.to(fp8)` | `fp8_exact_quant.py` |
|---|---|---|
| Every finite bf16 value, in 16 ranges and both FP8 formats, 1,131,064 cells: wrong | 712 | **0** |
| Random 4096 x 2560 tensor: wrong | 112,763 (1.08%) | **0** |
| Time for that tensor | 0.028 ms | 0.031 ms |

Honestly, I don't expect one step off on 1% of the values to ruin a training run. Use it when you want the same bits on every card. Triton 3.9.0 fixed it too ([#11924](https://github.com/triton-lang/triton/pull/11924)), but torch 2.14 is tied to Triton 3.8, so people on 2.14 still have it. `python test_exact.py` tells you if yours does.

I left out RTX 40 speed. My card there has a setup that you can't easily copy, so the numbers would not match yours.

## Who did this before

The code is mine, the idea of merging the LoRA steps is not. My notes from the day I wrote the first kernel already list LoRAFusion and Unsloth.

- [vLLM](https://github.com/vllm-project/vllm/pull/5036) (August 2024) and [SGLang](https://github.com/sgl-project/sglang/pull/3161) (February 2025) have Triton kernels that add LoRA to the base output, for inference.
- [LoRAFusion](https://arxiv.org/abs/2510.00206) (September 2025) merges the memory-heavy LoRA steps for training.
- [Unsloth](https://github.com/unslothai/unsloth) has run the MLP with LoRA as one step with its own backward since 2023. Since November 2026 it can also train LoRA on FP8 weights, with FP8 in the forward and the backward. Try it too.

Also worth a look: [Liger-Kernel #1640](https://github.com/linkedin/Liger-Kernel/pull/1640) (a fused LoRA layer, opened in November 2026), [FALQON](https://arxiv.org/abs/2510.24061) (LoRA merged into an FP8 model) and torchao `Float8Linear` (full training).

**If you only want one line:** `torch.addmm(base, xA, B.T, alpha=s)` does the LoRA add in one go and works on any card. My first kernel from October, `fused_lora_epilogue.py`, does the same at the same speed. I'm leaving it here as a record.

```
LoRA add, base + s * (xA) @ B.T
  mul, matmul, add (what PEFT does)    0.885 ms    1.00x
  torch.addmm                          0.325 ms    2.72x
  torch.addmm_ (in place)              0.324 ms    2.73x
  our fused kernel                     0.320 ms    2.77x
```

## What did not work

| Tried | Result |
|---|---|
| Bigger batch (12, 16) | No change, about 3,600 tok/s |
| MXFP8 instead of FP8 | Same speed on these shapes |
| FP8 e5m2 in the forward too | The matmul is 3 to 5% faster, but its error goes from 2.8% to 4.4% |
| Fused SwiGLU alone (`swiglu_patch.py`) | 2.3% faster. I dropped it after a bad result on one seed, which was too early, see below |
| `torch.add(alpha=s)` for the LoRA add (`lora_epilogue_patch.py`) | 0% |
| Fused LoRA add alone, whole step | 0% on the desktop card in October. The GPU was idle about 15% of the time then, and that ate the gain. The same change gives 7% on the laptop now |
| No recompute for the last 4 layers (`LEV_GC_SKIP=4` in `vram_probe.py`) | 4% faster on the 16 GB card. On the 12 GB card, a run on twice the data spilled and got 27% slower. With `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` it fit and was 3% faster |

## What went wrong on the way

Maybe this saves you some time.

**Speed**

- Switching to FP8 alone gave almost nothing. On the desktop card the matmuls went from 882 to 282 ms per step, and then the casts took 447 ms.
- My first fused kernel saved 75 ms of GPU work per step, and the step took as long as before. The GPU was just idle for longer. One fused spot was not enough.
- A new kernel compiles in its first run. Time only that one and the gain looks small.
- I compared with plain PyTorch only. `torch.compile` closes part of the gap for free, so it belongs in the table.
- Time it for several seconds. Under load my laptop card reaches its power limit and lowers the memory clock from 14.2 to 11.0 GHz. In a short run PEFT takes 20.4 ms, in a long one 22.5, because it reads and writes more. The fused MLP goes from 12.0 to 12.4.

**Accuracy**

- I dropped the October SwiGLU kernel after one bad run on one seed. One run can't tell you that. This time I used eight.
- With four seeds the fused MLP looked worse in one of my scores (p 0.03). With four new seeds the difference was gone. Look at enough scores and one of them will look bad. Check it on new seeds.
- I computed the fp32 reference with autocast still on. So the reference rounded the way PEFT does, and the fused kernels looked less accurate than they are.
- A maximum over floats skips NaN. My cast then turned a broken tensor into ordinary numbers. Take the maximum over the integer bits.
- A more accurate matmul did not give a more accurate gradient. With e4m3 instead of e5m2 in the backward, the error of one matmul fell from 5.5% to 3.5%. The LoRA gradient of the whole model did not move.

**Patching PEFT**

- Don't keep the layers in a closure. After `deepcopy()` the copy computed with the weights of the original, and after `unload()` LoRA was still there. Look them up on every call.
- Tensors for the backward belong in `save_for_backward`. As attributes of `ctx` they stay in memory for as long as you keep the loss.

**Triton 3.8**

- A boolean tensor can't go into `tl.dot`. I use an integer mask of 0 and -1.
- With `TRITON_INTERPRET=1`, `tl.dot` on bf16 gives wrong numbers.
- An integer argument that is a multiple of 16 compiles the kernel a second time. My dropout seeds are always odd for that reason.

**Testing**

- I wrote that I had tested every bf16 value. When I counted, it was 39,124 of 65,280.
- I fixed an overflow for the rows and forgot the columns. That one only shows with a transposed tensor, and no test had one.
- Break your kernel on purpose and see if the tests notice. Mine did not notice a backward that used the wrong dropout mask. Now they do.

## Two traps on WSL2

**It does not run out of memory, it just gets slow.** Go past the card's memory and Windows quietly moves it to system RAM. No error. It starts at about 78 to 80% of VRAM: around 9.5 GB on a 12 GB card, 13 GB on a 16 GB card. One of my steps went from 2 seconds to 41. If training suddenly slows down, that is your out-of-memory error.

**Windows needs RAM too.** With the default WSL limit one run slowed down to 9 seconds per step. `memory=10GB` under `[wsl2]` and `autoMemoryReclaim=gradual` under `[experimental]` in `.wslconfig` fixed it.

## What I corrected

On 2026-12-31:

- The cast kernels turned NaN into ordinary numbers, and the fused LoRA add was wrong past 2^31 elements. If you copied the files before that day, take them again.
- I had written that Unsloth has a bf16 backward. Since November it has an FP8 one.
- The table for one MLP left out `torch.compile`, and it said 1.89x. Measured in turns and with checkpointing, the fused MLP is 1.83x as fast as PEFT and 1.28x as fast as `torch.compile`.
- `lora_mlp_fused.py` uses the same rounding steps from PyTorch as `fp8_exact_quant.py`, and I had not said so. It is in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) now.

On 2026-12-30:

- The old README did not say that patches 2 and 3 need an environment variable. If you followed it, patch 2 stopped with a dtype error and patch 3 did nothing. The code above runs as it is.
- "About 27% of the step is GPU idle" was old. With patches 1 to 3 I measured 4.4% on the 12 GB laptop card.
- "`keep_wt8=False` costs nothing" was wrong. It costs 6.8% (897 to 958 ms per step on the desktop card).
- "Stay under 14 GB" was only right for 16 GB cards. See the first trap.
- `fused_lora_epilogue.py` and `lora_epilogue_patch.py` follow a function from PEFT and I had not said so. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Files

| File | What |
|---|---|
| `lora_mlp_fused.py` | the fused MLP, patch 4 |
| `fp8_linear.py` | FP8 frozen linear layer, forward and backward, patch 1 |
| `fp8_quant_kernel.py` | the cast kernel used by patch 1 |
| `fp8_exact_quant.py` | same job, same bits on every card. The fused MLP builds on it |
| `lora_autocast_patch.py`, `fla_norm_patch.py`, `lora_addmm_patch.py` | patches 2, 3 and 5 |
| `fla_conv_patch.py` | the Triton conv1d of flash-linear-attention 0.5, worth about 1% |
| `fused_lora_epilogue.py`, `lora_epilogue_patch.py`, `swiglu_patch.py` | tried in October, off by default |
| `demo.py`, `example_train.py`, `test_*.py` | check it yourself |
| `vram_probe.py`, `profile_regions.py`, `fla_autotune_inspect.py` | my measuring tools. The first two expect my own training loop, so read them, don't run them |
| `docs/` | pictures, the script that draws them, and one step profile as JSON |

Comments in the older files are in Korean.

One person, a few cards, one model family, one task. Your numbers will be different. Found a mistake or have numbers from another card? Open an issue.

## Credit and license

Made by **Woojea ([JEAWOO223](https://github.com/JEAWOO223))** with **Theseus** (AI).

[MIT](LICENSE). Use it for anything, just keep my name in the file. The few parts that follow other projects are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). To cite it, use "Cite this repository" on the right.
