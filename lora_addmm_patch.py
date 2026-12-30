# SPDX-License-Identifier: MIT AND Apache-2.0
# Copyright (c) 2026 Woojea (JEAWOO223)
# The forward() in apply() follows peft 0.21.2, changed. Copyright 2023-present the HuggingFace Inc. team. See THIRD_PARTY_NOTICES.md
# Made with Theseus. https://github.com/JEAWOO223/blackwell-fp8-lora
"""PEFT adds the LoRA part with three ops on the full output: matmul, multiply, add. This does it with one torch.addmm.

    import lora_addmm_patch
    lora_addmm_patch.apply()

No Triton needed. Works for every PEFT lora.Linear with plain LoRA; everything else goes to PEFT's own forward. The LoRA part is computed
in the dtype of the base output (bf16 for a bf16 model) and rounded once.
"""
import torch


def apply() -> str:
    from peft.tuners.lora import layer as L

    if getattr(L.Linear.forward, "_addmm", False):
        return "LoRA addmm patch: already on"
    original = L.Linear.forward

    def forward(self, x, *args, **kwargs):
        if (self.disable_adapters or self.merged or kwargs.get("adapter_names") is not None
                or any(a in self.lora_variant for a in self.active_adapters)):
            return original(self, x, *args, **kwargs)
        self._check_forward_args(x, *args, **kwargs)
        for k in ("adapter_names", *L.VARIANT_KWARG_KEYS):
            kwargs.pop(k, None)
        result = self.base_layer(x, *args, **kwargs)
        dtype, shape = result.dtype, result.shape
        for a in self.active_adapters:
            if a not in self.lora_A:
                continue
            lora_A, lora_B, dropout, scaling = self.lora_A[a], self.lora_B[a], self.lora_dropout[a], self.scaling[a]
            low = lora_A(dropout(self._cast_input_dtype(x, lora_A.weight.dtype)))
            hooked = (lora_B._forward_hooks or lora_B._forward_pre_hooks or lora_B._backward_hooks or lora_B._backward_pre_hooks or "forward" in vars(lora_B)
                      or torch.nn.modules.module._has_any_global_hook())
            if type(lora_B) is not torch.nn.Linear or lora_B.bias is not None or hooked:
                result = result + lora_B(low) * scaling
                continue
            now = result.dtype  # the dtype of the base output, or fp32 after an adapter that went the long way above
            with torch.autocast(x.device.type, enabled=False):
                result = torch.addmm(result.reshape(-1, shape[-1]), low.reshape(-1, low.shape[-1]).to(now), lora_B.weight.t().to(now),
                                     alpha=scaling).view(shape)
        return result.to(dtype)

    forward._addmm = True
    L.Linear.forward = forward
    return "LoRA addmm patch on: base + s * (xA) @ B.T is one torch.addmm"
