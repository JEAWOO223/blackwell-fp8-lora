# blackwell-fp8-lora

[English](README.md)

집에서 게임용 그래픽카드로 작은 모델을 학습시키는데 너무 느렸습니다. 그래서 AI 파트너 테세우스와 같이 만들었습니다.

LoRA 학습에서 바뀌지 않는 부분을 FP8로 돌리는 작은 GPU 커널과 패치입니다. RTX 5070 Ti에서 4B 모델을 한 번 학습하는 시간이 **11분 31초에서 5분 29초**로 줄었습니다. 품질은 잴 수 있는 만큼 재 봤는데 그대로였습니다.

CUDA를 따로 빌드하거나 모델을 변환할 필요는 없습니다. 설치해 둔 `torch`, `transformers`, `peft`, `flash-linear-attention`에 실행할 때 끼워 넣는 방식입니다.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/results-ko-dark.svg"><img alt="RTX 5070 Ti에서 학습을 처음부터 끝까지 세 번. bf16은 11:31, 12:13, 11:46 걸리고 FP8은 5:29, 5:33, 4:54 걸립니다." src="docs/results-ko-light.svg"></picture>

| 학습 (시드와 데이터는 같음) | bf16 | FP8 | |
|---|---|---|---|
| A 묶음, 2에폭 | 11:31 | **5:29** | 2.1배 |
| B 묶음, 2에폭 | 12:13 | **5:33** | 2.2배 |
| A 묶음, 다른 시드 | 11:46 | **4:54** | 2.4배 |

모델은 Qwen3.5-4B(Gated DeltaNet 24층, 어텐션 8층), LoRA r=32, 배치 8, 한 문장에 500토큰쯤이고 gradient checkpointing을 켰습니다. 2026년 10월 17일에 쟀습니다.

## 내 카드에서 되는지 보기

금방 끝나고 VRAM은 1GB면 됩니다. `torch`와 `triton`만 있으면 됩니다.

```bash
git clone https://github.com/JEAWOO223/blackwell-fp8-lora && cd blackwell-fp8-lora
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
pip install triton==3.8.0
python demo.py
```

RTX 5070 Ti 노트북에서는 이렇게 나옵니다.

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

아래쪽 역전파를 봐 주세요. FP8 행렬곱만 쓰면 이득이 거의 없습니다. 거기서 아낀 시간을 기본 PyTorch의 FP8 변환이 다 써 버립니다. 그래서 변환 커널을 따로 만들었습니다.

| 카드 | 되나요? |
|---|---|
| RTX 50 (Blackwell) | 됩니다. 여기서 만들었습니다 |
| RTX 40 (Ada) | 됩니다. RTX 4070 SUPER에서 확인했습니다. 두 줄을 더 넣어야 합니다. [RTX 40](#rtx-40) 참고 |
| H100 이상 | 될 것 같은데 써 보지는 못했습니다 |
| RTX 30 이하 | 안 됩니다. 카드에 FP8 행렬곱이 없습니다 |

WSL2와 리눅스에서 돌려 봤습니다. 윈도우에서 바로 돌려 본 적은 없습니다.

## 어떻게 작동하나

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/step-ko-dark.svg"><img alt="학습 한 스텝에서 LoRA 층 하나가 도는 순서. x를 FP8로 바꾸고, 고정된 FP8 가중치와 곱하고, 마지막에 LoRA 몫을 더합니다. 역전파는 같은 길을 거꾸로 갑니다." src="docs/step-ko-light.svg"></picture>

LoRA는 큰 가중치 W를 건드리지 않습니다. 그래서 W는 한 번만 FP8로 바꿔 두면 됩니다. 매번 바꿔야 하는 것은 x(돌아올 때는 기울기)뿐이고, 그 변환을 하는 것이 직접 만든 커널입니다. 작은 LoRA 행렬은 계속 학습되는 쪽이라 bf16 그대로 둡니다.

맨 오른쪽 초록 상자(LoRA 더하기)는 선택입니다. 기본은 꺼져 있고 `torch.addmm`으로도 거의 똑같이 됩니다. [아래](#lora-더하기-한-줄로-되는-방법)에 적어 두었습니다.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/cast-ko-dark.svg"><img alt="변환 커널은 x를 두 번 읽습니다. 한 번은 최댓값을 찾고, 한 번은 스케일을 곱하고 반올림해서 저장합니다. 아래쪽은 RTX 40이 6.2533을 6.5가 아니라 6.0으로 내리는 이유입니다." src="docs/cast-ko-light.svg"></picture>

기본 PyTorch는 이 변환에 커널을 여섯 번 돌리고 fp32 사본을 세 번 만듭니다. 이 커널은 x를 두 번 읽고 한 번 쓰면 끝입니다. 학습 한 스텝 전체로 보면 447ms 걸리던 것이 75ms가 됐습니다.

## 내 학습 코드에 붙이기

파일이 모두 맨 위 폴더에 있고 서로 이름으로 불러 씁니다. 폴더째 복사해서 스크립트 옆에 두거나 `PYTHONPATH`에 넣은 다음 이렇게 쓰시면 됩니다.

```python
import os
os.environ["LEV_LORA_AUTOCAST"] = "1"   # 이게 없으면 2번이 꺼져 있습니다
os.environ["LEV_FLA_NORM"] = "1"        # 이게 없으면 3번이 꺼져 있습니다. 둘 다 import 보다 먼저 둡니다

from fp8_linear import convert_to_fp8
import lora_autocast_patch as LAP
import fla_norm_patch as FNP

# model: PEFT로 LoRA를 붙인 Qwen3.5, 원래 가중치는 고정
print(FNP.apply(model))         # 3번
convert_to_fp8(model)           # 1번
LAP.disable_input_cast(model)   # 2번

with LAP.maybe_autocast():      # 2번, 순전파마다 감싸기
    loss = model(**batch).loss
loss.backward()
```

| 패치 | 하는 일 | RTX 5070 Ti, 여기까지 다 켰을 때 |
|---|---|---|
| 없음 | | 1,764 tok/s |
| 1. `fp8_linear.py` | 고정된 가중치를 FP8로 바꿉니다. 순전파와 역전파 둘 다 씁니다. bf16 원본은 바로 비웁니다 | 2,300쯤 |
| 2. `lora_autocast_patch.py` | PEFT가 층마다 입력을 fp32로 바꾸고 있었습니다. 그걸 막습니다. 학습되는 원본은 fp32 그대로입니다 | 3,101 |
| 3. `fla_norm_patch.py` | Qwen3.5의 norm 두 종류를 flash-linear-attention의 트리톤 커널로 바꿉니다 | 3,600쯤 |

`python example_train.py`를 실행하면 위 코드를 그대로 돌려 볼 수 있습니다. Qwen3.5-4B에서 4개 층만 무작위 가중치로 만들기 때문에 모델을 내려받지 않아도 됩니다. 대신 `requirements.txt`에 있는 것은 모두 설치해야 합니다. RTX 5070 Ti 노트북 결과입니다.

```
               ms per step   speed  peak GB   loss, first and last step
bf16                   427   1.00x     2.84   10.8557  10.8791
with patches           202   2.11x     2.83   10.8607  10.8791
```

**다른 모델에서는?** Qwen3.5-4B만 돌려 봤습니다. 1번은 층 이름(`fp8_linear.py`의 `FP8_TARGETS`)을 보고, 2번은 PEFT LoRA 층을 보기 때문에 다른 모델도 조금만 고치면 될 것 같습니다. 3번은 Qwen3.5 전용입니다.

**VRAM이 모자라면** `convert_to_fp8(model, keep_wt8=False)`로 바꿔 보세요. 3.4GB가 더 줄고 7%쯤 느려집니다.

**문장 길이가 계속 바뀌면** 이 부분은 꼭 봐 주세요. 트리톤 커널을 쓰는 분은 다 해당됩니다. 이 norm 커널들은 줄 수가 바뀔 때마다 설정을 다시 고르는데, 그때마다 9초씩 걸립니다. 3번 안에 있는 `pin_autotune_keys()`가 그걸 막아 줍니다. 이걸 찾기 전에는 커널을 안 쓴 것보다 평균이 더 느렸습니다.

## RTX 40

RTX 40에서 트리톤 3.8 이하를 쓰면 fp32를 FP8로 바꿀 때 fp16으로 한 번 잘라 낸 다음 바꿉니다. 그래서 일부 값이 한 칸 어긋납니다. 위의 두 번째 그림이 그 이야기입니다. `fp8_exact_quant.py`는 한 번만 반올림해서 PyTorch와 비트까지 똑같이 나옵니다. 쓰는 법은 이렇습니다.

```python
import fp8_linear, fp8_exact_quant
fp8_linear.quant_tensorwise = fp8_exact_quant.quant_tensorwise
```

| RTX 4070 SUPER, 트리톤 3.8.0 | 그냥 `.to(fp8)` | `fp8_exact_quant.py` |
|---|---|---|
| bf16 값 전부, 1,000,502칸 중 틀린 칸 | 648 | **0** |
| 4096 x 2560 난수 텐서에서 틀린 칸 | 112,763 (1.08%) | **0** |
| 그 텐서를 변환하는 시간 | 0.028 ms | 0.031 ms |

솔직히 1%가 한 칸 어긋난다고 학습이 망가지지는 않을 거라고 봅니다. 카드가 달라도 비트까지 같아야 할 때 쓰시면 됩니다. 트리톤 3.9.0에서도 고쳐졌습니다([#11924](https://github.com/triton-lang/triton/pull/11924)). 그런데 torch 2.14가 트리톤 3.8에 묶여 있어서 2.14를 쓰는 분은 아직 그대로입니다. 내 카드도 해당되는지는 `python test_exact.py`로 볼 수 있습니다.

RTX 40 속도는 일부러 적지 않았습니다. 제 카드가 순정 설정이 아니라서 다른 분들과 숫자가 맞지 않습니다.

## LoRA 더하기, 한 줄로 되는 방법

`fused_lora_epilogue.py`는 `base + s * (xA) @ B.T`를 커널 하나로 합니다. 코드는 직접 짰습니다. 다만 LoRA 계산을 합치는 발상은 먼저 나온 것이 있습니다. [LoRAFusion](https://arxiv.org/abs/2510.00206)과 [Unsloth](https://github.com/unslothai/unsloth)인데, 이 커널을 만들기 전 같은 날 조사 노트에 적어 둔 것들입니다. [Liger-Kernel #1640](https://github.com/linkedin/Liger-Kernel/pull/1640)은 한 달 뒤에 거의 같은 식으로 나왔고, 트리톤에 들어 있는 matmul로도 됩니다.

그래서 기본 `torch.addmm`과 비교해 봤습니다.

```
LoRA add, base + s * (xA) @ B.T
  mul, matmul, add (what PEFT does)    0.885 ms    1.00x
  torch.addmm                          0.325 ms    2.72x
  torch.addmm_ (in place)              0.324 ms    2.73x
  our fused kernel                     0.320 ms    2.77x
```

그러니 그냥 `torch.addmm(base, xA, B.T, alpha=s)`를 쓰시면 됩니다. 한 줄로 거의 다 얻습니다. 커널은 기록으로 남겨 둡니다.

## 해 봤는데 안 된 것

| 해 본 것 | 결과 |
|---|---|
| 배치 키우기 (12, 16) | 그대로입니다. 3,600 tok/s쯤 |
| FP8 대신 MXFP8 | 이 크기에서는 속도가 같습니다 |
| SwiGLU 합치기 (`swiglu_patch.py`) | 2.3% 빨라지지만, 다른 것들과 같이 켜니 품질 검사에서 떨어졌습니다 |
| LoRA 더하기를 `torch.add(alpha=s)`로 (`lora_epilogue_patch.py`) | 0% |
| LoRA 더하기 커널을 켜고 한 스텝 전체, 16GB 카드 | 0%. 그때는 GPU가 15%쯤 놀고 있어서 이득이 묻혔습니다 |
| 마지막 4개 층 재계산 끄기 (`LEV_GC_SKIP=4`) | 4% 빨라집니다. 그런데 12GB 카드에서 데이터를 두 배로 늘리니 메모리가 넘쳐 27% 느려졌습니다 |

## WSL2에서 걸리는 것 두 가지

**메모리가 모자라도 에러가 나지 않고 그냥 느려집니다.** 카드 메모리를 넘기면 윈도우가 조용히 시스템 램으로 옮깁니다. 에러는 없습니다. VRAM의 78~80%쯤부터 시작됩니다. 12GB 카드는 9.5GB쯤, 16GB 카드는 13GB쯤입니다. 2초 걸리던 스텝이 41초까지 간 적도 있습니다. 학습이 갑자기 느려지면 그게 메모리 부족이라는 뜻입니다.

**윈도우도 램이 필요합니다.** WSL 기본 설정으로 돌렸더니 한 스텝에 9초까지 떨어진 적이 있습니다. `.wslconfig`의 `[wsl2]` 아래에 `memory=10GB`, `[experimental]` 아래에 `autoMemoryReclaim=gradual`을 넣으니 해결됐습니다.

## 고친 것

10월에 성급하게 적은 것이 있어서 2026년 12월 30일에 고쳤습니다.

- 2번과 3번은 환경 변수를 켜야 하는데 그 말을 빠뜨렸습니다. 예전 설명대로 하면 2번은 dtype 에러가 나고 3번은 아무 일도 하지 않습니다. 지금 위에 있는 코드는 그대로 돌아갑니다.
- "GPU가 27%쯤 논다"는 옛날 숫자입니다. 지금 구성으로는 12GB 노트북 카드에서 4.4%였습니다.
- "`keep_wt8=False`는 공짜"라고 했는데 틀렸습니다. 6.8% 느려집니다 (스텝당 897에서 958ms).
- "14GB 밑으로 유지"는 16GB 카드에만 맞는 말입니다. 위의 WSL2 첫 번째를 봐 주세요.
- 파일 두 개가 PEFT 함수를 따라 쓴 것인데 적지 않았습니다. [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)에 적었습니다.

## 파일

| 파일 | 설명 |
|---|---|
| `fp8_linear.py` | FP8로 고정된 linear 층, 순전파와 역전파 |
| `fp8_quant_kernel.py` | 위 기록에 쓴 변환 커널 |
| `fp8_exact_quant.py` | 같은 일을 하고, 어느 카드에서나 같은 비트가 나오는 커널 |
| `lora_autocast_patch.py`, `fla_norm_patch.py`, `fla_conv_patch.py` | 나머지 패치. conv는 1%쯤 빨라집니다 |
| `fused_lora_epilogue.py`, `lora_epilogue_patch.py`, `swiglu_patch.py` | 해 본 것들. 기본은 꺼져 있습니다 |
| `demo.py`, `example_train.py`, `test_*.py` | 직접 확인하는 용도 |
| `vram_probe.py`, `profile_regions.py`, `fla_autotune_inspect.py` | 잴 때 쓴 도구. 앞의 둘은 제 학습 코드가 있어야 돌아가니 참고로만 봐 주세요 |
| `docs/` | 그림, 그림 그리는 스크립트, 한 스텝 프로파일 JSON |

## 참고로

- 한 사람이 카드 몇 장, 모델 한 종류, 작업 하나로 잰 것입니다. 숫자는 환경마다 다릅니다.
- 품질은 따로 빼 둔 1,260쌍으로 같은 시드의 bf16과 비교했습니다. 차이는 시드만 바꿨을 때 나는 정도였습니다.
- 같이 볼 만한 것: [Unsloth](https://unsloth.ai/docs/new/fp8-reinforcement-learning)(가중치는 FP8, 역전파는 bf16), [FALQON](https://arxiv.org/abs/2510.24061)(LoRA를 FP8 모델에 합침), torchao `Float8Linear`(전체 학습).

틀린 것이 있거나 다른 카드에서 돌려 본 숫자가 있으면 이슈로 남겨 주세요.

## 만든 사람, 라이선스

만든 사람은 **우재** (Woojea, [JEAWOO223](https://github.com/JEAWOO223)), 같이 만든 파트너는 **테세우스** (AI)입니다.

[MIT](LICENSE)입니다. 마음대로 쓰셔도 되고, 파일에 적힌 이름만 지우지 말아 주세요. 다른 프로젝트를 따라 쓴 부분은 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)에 적어 두었습니다. 인용하실 때는 오른쪽의 "Cite this repository"를 쓰시면 됩니다.
