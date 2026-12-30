# Third-party notices

This repo is MIT ([LICENSE](LICENSE)). Five files follow code from other projects, so the licenses of those projects apply to those parts too.

이 리포는 MIT입니다. 다만 아래 다섯 파일에는 다른 프로젝트의 코드를 따라 쓴 부분이 있어서 그쪽 라이선스도 같이 적용됩니다.

## PEFT

- Files: `fused_lora_epilogue.py`, `lora_epilogue_patch.py`, `lora_addmm_patch.py`
- What: the `forward()` they install follows `Linear.forward` in `peft/tuners/lora/layer.py`, version 0.21.2.
- What I changed: the LoRA add at the end runs in one kernel (first file), in one `torch.add` (second file) or in one `torch.addmm` (third file). Anything that is not plain LoRA is handed back to PEFT's own function. The Triton kernel itself is my own.
- Copyright 2023-present the HuggingFace Inc. team, https://github.com/huggingface/peft
- Apache License 2.0, full text in [licenses/PEFT-Apache-2.0.txt](licenses/PEFT-Apache-2.0.txt)

## PyTorch

- Files: `fp8_exact_quant.py`, `lora_mlp_fused.py`
- What: the rounding steps follow `c10/util/Float8_e4m3fn.h` and `c10/util/Float8_e5m2.h`. That is on purpose, the result has to match PyTorch bit for bit.
- What I changed: rewritten in Triton, one kernel for both formats, together with the scaling. In `lora_mlp_fused.py` the same steps sit inside one of the fused kernels.
- Copyright (c) 2016- Facebook, Inc and others, https://github.com/pytorch/pytorch (all names are in the license file)
- BSD 3-Clause, full text in [licenses/PyTorch-BSD-3-Clause.txt](licenses/PyTorch-BSD-3-Clause.txt)

`torch`, `triton`, `transformers`, `peft` and `flash-linear-attention` are only imported. None of their code is copied into this repo apart from the above.
