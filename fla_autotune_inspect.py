"""FLA norm 커널의 Triton Autotuner 객체 구조 — 'NB' 키를 떼어 낼 자리 찾기 (읽기 전용)."""
import fla.modules.fused_norm_gate as G
import fla.modules.layernorm as L
import triton


def unwrap(o):
    chain = []
    while o is not None:
        chain.append(type(o).__name__)
        if hasattr(o, "keys"):
            return chain, o
        o = getattr(o, "fn", None)
    return chain, None


for mod in (L, G):
    for name in dir(mod):
        o = getattr(mod, name)
        if name.endswith("_kernel") and not isinstance(o, type):
            chain, at = unwrap(o)
            print(f"{mod.__name__}.{name}: {' > '.join(chain)} · keys={getattr(at, 'keys', None)} · configs={len(getattr(at, 'configs', []))}")
print("triton", triton.__version__, "·", [a for a in dir(triton.runtime.autotuner.Autotuner) if not a.startswith("_")][:20])
