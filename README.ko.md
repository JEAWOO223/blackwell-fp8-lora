# blackwell-fp8-lora

[English](README.md)

집에서 게임용 그래픽카드로 작은 모델을 학습시키는데 너무 느렸습니다. 그래서 AI 파트너 테세우스와 같이 만들었습니다.

LoRA 학습을 빠르게 하는 작은 GPU 커널과 패치입니다. 바뀌지 않는 가중치는 FP8로 돌리고, MLP에서 행렬곱을 뺀 나머지는 거의 다 커널 네 개로 합쳤습니다. 전부 켜면 RTX 5070 Ti 노트북에서 4B 모델을 한 번 학습하는 시간이 **18분 24초에서 6분 18초**로 줄어듭니다. 합친 MLP를 켜면 학습된 모델이 시드를 바꿨을 때만큼 달라집니다. 미리 정해 둔 기준은 "시드를 바꿨을 때보다 더 달라지지 않을 것"이었는데, 아주 작은 차이로 통과하지 못했습니다. 숫자는 [품질](#품질)에 그대로 적었습니다.

CUDA를 따로 빌드하거나 모델을 변환할 필요는 없습니다. 설치해 둔 `torch`, `transformers`, `peft`, `flash-linear-attention`에 실행할 때 끼워 넣는 방식입니다.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/results-ko-dark.svg"><img alt="RTX 5070 Ti 노트북에서 학습 한 번 전체 시간. bf16 18:24, FP8에 패치 1~3 8:04, 합친 MLP까지 패치 다섯 개를 다 켜면 6:18. MLP 하나의 GPU 시간은 PEFT 20.0ms, torch.addmm 17.6ms, 합친 MLP 11.2ms. FP8 행렬곱을 뺀 나머지는 11.0ms에서 3.2ms로 줄었습니다." src="docs/results-ko-light.svg"></picture>

| 학습 한 번(314스텝), RTX 5070 Ti 노트북 | 시드 두 개 | |
|---|---|---|
| bf16 | 18:24, 18:29 | |
| FP8, 패치 1~3 | 8:04, 8:04 | 2.3배 |
| FP8에 합친 MLP까지, 패치 1~5 | 6:50, **6:18** | **2.9배** |

6분 50초는 맨 처음 돌린 것이라 새 커널을 컴파일하는 시간이 들어 있습니다. bf16은 데이터가 같고 시드만 FP8 쪽과 다릅니다. 모두 `torch.compile` 없이 돌렸고, 모델 전체에 켜 본 적은 없습니다.

노트북 카드에는 언더볼트가 걸려 있습니다. 비슷한 클럭을 더 낮은 전압으로 돌리는 설정이고, 전력은 원래대로 140W입니다. 직접 재 보니 순정보다 2~3% 빨랐습니다. 여기 있는 노트북 숫자는 모두 이 설정 하나로 쟀기 때문에 배율은 공정하지만, 걸리는 시간은 조금 더 길게 나오실 수 있습니다.

모델은 Qwen3.5-4B(Gated DeltaNet 24층, 어텐션 8층), LoRA r=32, 배치 8, 시퀀스 하나에 500토큰쯤이고 gradient checkpointing을 켰습니다. 2026년 12월 31일에 쟀습니다. 데스크톱 RTX 5070 Ti에서는 10월에 패치 1~3만으로 세 번 학습한 시간이 11:31, 12:13, 11:46에서 5:29, 5:33, 4:54로 줄었습니다. 그 카드의 클럭 설정은 적어 두지 않았고, 합친 MLP는 거기서 아직 돌려 보지 않았습니다.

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

합친 MLP는 `pip install peft==0.21.2`를 더 하고 `python test_fused_mlp.py --bench`로 보시면 됩니다. 먼저 전부 검사한 다음 MLP 하나의 시간을 잽니다.

```
One MLP in FP8, 4096 tokens, 2560 -> 9216 -> 2560, rank 32, dropout 0.05, forward and backward
                              with checkpointing   without checkpointing, and what it keeps
  PEFT                         22.71 ms  1.00x    15.69 ms  1.00x   387 MB
  torch.addmm                  19.56 ms  1.16x    13.90 ms  1.13x   387 MB
  torch.addmm, torch.compile   15.85 ms  1.43x    12.34 ms  1.27x   315 MB
  fused MLP                    12.38 ms  1.83x    12.42 ms  1.26x    23 MB
```

세 번 돌린 가운데 값입니다. 첫 줄의 PEFT도 패치 1과 2를 켠 상태라 FP8로 돕니다.

**gradient checkpointing을 끄면** 합친 MLP는 `torch.addmm`에 `torch.compile`을 켠 것과 비슷한 속도입니다. 대신 역전파까지 들고 있는 메모리가 315MB가 아니라 23MB이고, 그것도 대부분 입력입니다. gate와 up을 저장하지 않고 다시 계산하기 때문입니다.

| 카드 | 되나요? |
|---|---|
| RTX 50 (Blackwell) | 됩니다. 여기서 만들었습니다 |
| RTX 40 (Ada) | 됩니다. RTX 4070 SUPER에서 확인했습니다. 두 줄을 더 넣으면 PyTorch와 비트까지 같아집니다. [RTX 40](#rtx-40) 참고 |
| H100 이상 | 될 것 같은데 써 보지는 못했습니다 |
| RTX 30 이하 | 안 됩니다. 카드에 FP8 행렬곱이 없습니다 |

WSL2와 리눅스에서 돌려 봤습니다. 윈도우에서 바로 돌려 본 적은 없습니다.

## 어떻게 작동하나

### 바뀌지 않는 가중치는 FP8로

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/step-ko-dark.svg"><img alt="학습 한 스텝에서 LoRA 층 하나가 도는 순서. x를 FP8로 바꾸고, 고정된 FP8 가중치와 곱하고, 마지막에 LoRA 몫을 더합니다. 역전파는 같은 길을 거꾸로 갑니다." src="docs/step-ko-light.svg"></picture>

LoRA는 큰 가중치 W를 건드리지 않습니다. 그래서 W는 한 번만 FP8로 바꿔 두면 됩니다. 매번 바꿔야 하는 것은 x(돌아올 때는 기울기)뿐이고, 그 변환을 하는 것이 직접 만든 커널입니다. 작은 LoRA 행렬은 계속 학습되는 쪽이라 FP8로 바꾸지 않습니다. 계산은 bf16으로 하고, 옵티마이저가 고치는 원본은 fp32 그대로입니다.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/cast-ko-dark.svg"><img alt="변환 커널은 x를 두 번 읽습니다. 한 번은 최댓값을 찾고, 한 번은 스케일을 곱하고 반올림해서 저장합니다. 아래쪽은 RTX 40이 6.2533을 6.5가 아니라 6.0으로 내리는 이유입니다." src="docs/cast-ko-light.svg"></picture>

기본 PyTorch는 이 변환에 커널을 여섯 번 돌리고 fp32 사본을 세 번 만듭니다. 이 커널은 x를 두 번 읽고 한 번 쓰면 끝입니다. 데스크톱 카드에서 학습 한 스텝 전체로 보면 447ms 걸리던 것이 75ms가 됐습니다.

### MLP 합치기

행렬곱이 빨라지고 나면 나머지가 시간을 잡아먹습니다. LoRA, 드롭아웃, SiLU, 곱하기, 최댓값, 변환 같은 것들입니다. 이게 전부 따로따로 커널이고, 대부분은 큰 텐서를 메모리에서 읽어 와 아주 조금 계산하고 다시 써 넣습니다.

<picture><source media="(prefers-color-scheme: dark)" srcset="docs/mlp-ko-dark.svg"><img alt="MLP 하나의 순전파. PEFT로는 26단계입니다. gate, up, down마다 최댓값, 변환, 행렬곱, 드롭아웃, A 곱하기, B 곱하기, s 곱하기, 더하기가 있고 그 사이에 silu와 곱하기가 있습니다. 합치면 8단계입니다." src="docs/mlp-ko-light.svg"></picture>

`lora_mlp_fused.py`는 큰 텐서를 한 번 읽었을 때 할 수 있는 계산을 한꺼번에 끝냅니다.

| 커널 | 한 번에 하는 일 |
|---|---|
| `cast_project` | FP8 변환, 드롭아웃, LoRA A 곱하기 |
| `swiglu_fwd` | gate와 up의 LoRA 더하기, SiLU, 곱하기, 다음 변환에 쓸 최댓값 |
| `swiglu_bwd` | 그 역전파와 LoRA 기울기 셋 |
| `input_grad` | x의 기울기와 LoRA 기울기 둘 |

고정된 가중치와의 행렬곱은 cuBLAS에 그대로 맡기고, `down`의 LoRA 더하기는 `torch.addmm` 한 번으로 합니다. MLP를 한 덩어리로 만들면 두 가지가 더 따라옵니다.

- **체크포인팅 때 MLP를 다시 돌리지 않습니다**(`use_reentrant=False`일 때. `preserve_rng_state`는 켜 두세요). 원래는 역전파 직전에 층 전체를 한 번 더 돌립니다. 합친 MLP는 입력만 있으면 됩니다. gate와 up은 역전파 안에서 다시 계산하고 `down`은 한 번 덜 돌립니다.
- **드롭아웃 마스크를 저장하지 않습니다.** 시드와 위치로 계산하기 때문에 역전파에서도 똑같은 마스크가 나옵니다.

조금 더 정확하기도 합니다. 단계마다 반올림하지 않고 한 번만 반올림하기 때문입니다. FP8 변환은 똑같이 하고 나머지를 fp32로 계산한 값과 비교하면, 출력의 상대 오차가 0.0045에서 0.0031로, LoRA 기울기는 0.0063쯤에서 0.0042쯤으로 줄었습니다(`test_fused_mlp.py`가 찍어 줍니다). 4B 모델의 최대 메모리는 6.7GB로 그대로입니다.

## 내 학습 코드에 붙이기

파일이 모두 맨 위 폴더에 있고 서로 이름으로 불러 씁니다. 폴더째 복사해서 스크립트 옆에 두거나 `PYTHONPATH`에 넣으세요. `requirements.txt`에 있는 것이 모두 필요하고, 모델은 GPU에 올린 bf16 PEFT 모델이어야 합니다(원래 가중치는 고정). 그런 다음 이렇게 쓰시면 됩니다.

```python
import os
os.environ["LEV_LORA_AUTOCAST"] = "1"   # 이게 없으면 2번이 꺼져 있습니다
os.environ["LEV_FLA_NORM"] = "1"        # 이게 없으면 3번이 꺼져 있습니다. 둘 다 import 보다 먼저 둡니다

from fp8_linear import convert_to_fp8
import fla_norm_patch as FNP
import lora_addmm_patch
import lora_autocast_patch as LAP
import lora_mlp_fused

# model: PEFT로 LoRA를 붙인 Qwen3.5, 원래 가중치는 고정
print(FNP.apply(model))              # 3번
convert_to_fp8(model)                # 1번
LAP.disable_input_cast(model)        # 2번
print(lora_mlp_fused.apply(model))   # 4번, 1번 다음에
print(lora_addmm_patch.apply())      # 5번

with LAP.maybe_autocast():           # 2번, 순전파마다 감싸기. 평가할 때도요
    loss = model(**batch).loss
loss.backward()
```

| 패치 | 하는 일 | RTX 5070 Ti, 10월 | RTX 5070 Ti 노트북, 12월 |
|---|---|---|---|
| 없음 | | 1.0배 | 1.0배 |
| 1. `fp8_linear.py` | 고정된 가중치를 FP8로 바꿉니다. 순전파와 역전파 둘 다 씁니다. bf16 원본은 바로 비웁니다 | 1.3배 | |
| 2. `lora_autocast_patch.py` | PEFT는 기본으로 LoRA 층마다 입력을 fp32로 바꿉니다. 그 대신 LoRA를 bf16으로 돌립니다. 학습되는 원본은 fp32 그대로입니다 | 1.8배 | |
| 3. `fla_norm_patch.py` | Qwen3.5의 norm 두 종류를 flash-linear-attention의 트리톤 커널로 바꿉니다 | 2.0배 | 2.1배 |
| 4. `lora_mlp_fused.py` | 합친 MLP | | |
| 5. `lora_addmm_patch.py` | PEFT의 LoRA 더하기를 `torch.addmm` 한 번으로 합니다. 4번을 켜면 어텐션 층만 여기에 해당합니다 | | **2.8배** |

실제 4B 모델로 잰 학습 한 스텝의 속도이고, 그 줄까지 다 켰을 때입니다. 노트북에서 한 스텝은 패치 없이 3,260ms, 1~3번을 켜면 1,550ms, 거기에 5번을 더하면 1,444ms, 다섯 개를 다 켜면 1,172ms입니다.

`python example_train.py`를 실행하면 위 코드를 그대로 돌려 볼 수 있습니다. Qwen3.5-4B에서 4개 층만 무작위 가중치로 만들기 때문에 모델을 내려받지 않아도 됩니다. RTX 5070 Ti 노트북 결과입니다.

```
               ms per step   speed  peak GB   loss, first and last step
bf16                   449   1.00x     2.84   10.8557  10.8789
patches 1 to 3         218   2.06x     2.83   10.8607  10.8789
patches 1 to 5         188   2.39x     2.84   10.8610  10.8776
```

실제 모델보다 이득이 작게 나옵니다. 층이 네 개뿐이라 출력층과 손실 계산이 차지하는 몫이 크기 때문입니다.

**합친 MLP가 비켜서는 경우.** 정확히 `down(silu(gate(x)) * up(x))`를 계산하고, 가중치가 FP8이고, 랭크 16, 32, 64의 평범한 LoRA일 때만 맡습니다. 층 이름만 봐서는 알 수 없습니다. Gemma는 이름이 같은데 GELU를 쓰고, FalconH1에는 곱하는 값이 더 있습니다. 그래서 `forward()`의 바이트코드를 비교합니다. 그 밖에는 모두 PEFT의 원래 코드로 돕니다. 어댑터를 두 개 같이 쓸 때, 가중치를 이미 병합했을 때, 훅이 걸렸을 때, 층을 다른 것으로 감쌌을 때, 층마다 랭크가 다를 때가 그렇습니다. MLP를 몇 개 맡았는지는 `apply()`가 알려 줍니다. `gate_proj`, `up_proj`, `down_proj`가 있고 같은 계산을 다른 코드로 쓴 MLP라면 `lora_mlp_fused.fuse(mlp, check=False)`를 쓰세요. `torch.compile()`을 써도 됩니다. 합친 MLP만 컴파일하지 않고 그대로 돌립니다.

**저장할 때.** `model.save_pretrained()`로 하던 대로 LoRA를 저장하면 되고, 보통 bf16 모델에 그대로 붙습니다. 병합도 거기서 하세요. 1번을 켜면 bf16 원본이 없어지기 때문에 `merge_and_unload()`는 에러가 납니다. 이미 패치한 모델에 어댑터를 새로 붙일 때는 그다음에 `model.cuda()`를 한 번 불러 주세요. PEFT는 원래 가중치가 있는 곳에 새 어댑터를 두는데, 1번이 그 가중치를 없앴기 때문입니다.

**다른 모델에서는?** 학습해 본 것은 Qwen3.5-4B뿐이고, 학습 코드도 제가 쓰던 것입니다. Hugging Face Trainer로는 해 보지 않았습니다. 1번은 층 이름(`fp8_linear.py`의 `FP8_TARGETS`)을, 2번과 5번은 PEFT LoRA 층을, 4번은 위의 계산식을 봅니다. 3번은 Qwen3.5 전용입니다. Qwen2.5의 어텐션처럼 bias가 있는 층에서는 1번이 에러를 내고 멈춥니다.

**더 새로운 버전에서는?** 여기 숫자는 torch 2.14.1, 트리톤 3.8.0, flash-linear-attention 0.5.2로 쟀습니다. torch 2.16.0, 트리톤 3.9.0, flash-linear-attention 0.6.2에서도 검사를 모두 통과하고 예제 속도도 비슷합니다(430, 210, 172 ms). 섞어 쓰지는 마세요. flash-linear-attention 0.5.2는 트리톤 3.9에서 import가 안 됩니다.

**VRAM이 모자라면** `convert_to_fp8(model, keep_wt8=False)`로 바꿔 보세요. 3.4GB가 줄고 7%쯤 느려집니다. 노트북에서 잰 4B 모델 숫자는 이렇게 하고 잰 것입니다.

**시퀀스 길이가 계속 바뀌면** 이 부분은 꼭 봐 주세요. 트리톤 커널을 쓰는 분은 다 해당됩니다. 이 norm 커널들은 줄 수가 바뀔 때마다 설정을 다시 고릅니다. 1초 걸리던 스텝이 그때는 1.6초에서 9초까지 걸렸습니다. 3번이 알아서 막아 줍니다(`pin_autotune_keys()`). 이걸 찾기 전에는 커널을 안 쓴 것보다 평균이 더 느렸습니다. 합친 MLP는 설정이 고정이라 다시 고르는 일이 없습니다.

## 품질

과제는 순위 매기기이고 데이터는 비공개입니다. 모델이 질문과 노트를 읽고, 그 노트가 질문의 답이 될 확률을 냅니다. 비교는 모두 학습한 LoRA를 보통 bf16 모델에 붙여서 했습니다.

기준은 결과를 보기 전에 적어 두었습니다. 같은 시드로 두 번 학습합니다. 한 번은 패치 1~3만 켜고, 한 번은 합친 MLP까지 켭니다. 그런 다음 학습에 쓰지 않은 질문과 노트 1,260쌍에 내놓은 답을 비교합니다. 답이 달라진 정도가 시드만 바꿨을 때보다 크지 않아야 통과입니다.

| 이것만 바꿨을 때 | 예측 확률이 달라진 크기(절댓값 평균) |
|---|---|
| 커널, 시드 8개 | 0.0126 |
| 시드, 같은 8개끼리 | 0.0124 |
| 컴퓨터(코드와 시드는 같음) | 0.0119 |

0.0126이 0.0124보다 크니까 정해 둔 기준으로는 통과하지 못했습니다. 그런데 이 평균들의 오차가 0.0006쯤이라 둘 중 어느 쪽이 크다고 말할 수도 없습니다. 커널을 바꾸면 시드나 컴퓨터를 바꾼 만큼 모델이 달라진다고 보시면 됩니다.

이 표로는 모델이 얼마나 달라지는지만 알 수 있고, 좋아지는지 나빠지는지는 알 수 없습니다. 제 과제의 점수는 싣지 않았으니, 쓰실 작업에서 직접 확인해 주세요. 이 차이가 걸리시면 4번만 빼고 쓰시면 됩니다. 나머지는 4번이 없어도 돌아갑니다.

아직 모르는 것이 하나 있습니다. 마지막 64스텝의 학습 손실이 합친 MLP에서 0.9% 높습니다(열 번씩, p 0.06). p는 우연만으로 이만큼 차이가 날 확률입니다. 가중치를 똑같이 두고 재면 두 방식의 손실은 0.04% 차이이고, 그 오차가 0.5%입니다. 그래서 우연이라고 보지만, 아주 작은 차이가 정말 있을 가능성까지 없애지는 못했습니다.

표의 처음 두 줄은 RTX 4070 SUPER에서 시드 여덟 개로 잰 것이고, 셋째 줄은 그 카드와 노트북을 비교한 것입니다. 학습 손실은 노트북의 시드 두 개까지 더해 열 개로 봤습니다. 그 뒤에 커널이 NaN을 다루는 방법과 드롭아웃 시드에 번호를 매기는 방법을 바꿨습니다. 드롭아웃 마스크가 같으면 지금도 비트까지 같은 결과가 나옵니다.

## RTX 40

RTX 40에서 트리톤 3.8 이하를 쓰면 fp32를 FP8로 바꿀 때 fp16으로 한 번 잘라 낸 다음 바꿉니다. 그래서 일부 값이 한 칸 어긋납니다. 위에 있는 변환 커널 그림의 아래쪽이 그 이야기입니다. `fp8_exact_quant.py`는 한 번만 반올림해서 PyTorch와 비트까지 똑같이 나옵니다. 학습을 시작하기 전 아무 데나 이렇게 넣으시면 됩니다.

```python
import fp8_linear, fp8_exact_quant
fp8_linear.quant_tensorwise = fp8_exact_quant.quant_tensorwise
```

합친 MLP는 원래 이렇게 반올림하니 따로 하실 일이 없습니다.

| RTX 4070 SUPER, 트리톤 3.8.0 | 그냥 `.to(fp8)` | `fp8_exact_quant.py` |
|---|---|---|
| bf16 값 전부(범위 16가지, FP8 형식 둘), 1,131,064칸 중 틀린 칸 | 712 | **0** |
| 4096 x 2560 난수 텐서에서 틀린 칸 | 112,763 (1.08%) | **0** |
| 그 텐서를 변환하는 시간 | 0.028 ms | 0.031 ms |

솔직히 1%가 한 칸 어긋난다고 학습이 망가지지는 않을 거라고 봅니다. 카드가 달라도 비트까지 같아야 할 때 쓰시면 됩니다. 트리톤 3.9.0에서도 고쳐졌습니다([#11924](https://github.com/triton-lang/triton/pull/11924)). 그런데 torch 2.14가 트리톤 3.8에 묶여 있어서 2.14를 쓰는 분은 아직 그대로입니다. 내 카드도 해당되는지는 `python test_exact.py`로 볼 수 있습니다.

RTX 40 속도는 일부러 적지 않았습니다. 그쪽 카드는 그대로 따라 하시기 어려운 설정이라 숫자가 맞지 않습니다.

## 먼저 한 사람들

코드는 직접 짰지만, LoRA 계산을 합치는 발상은 먼저 나온 것이 있습니다. 첫 커널을 만든 날의 조사 노트에 이미 LoRAFusion과 Unsloth가 적혀 있습니다.

- [vLLM](https://github.com/vllm-project/vllm/pull/5036)(2024년 8월)과 [SGLang](https://github.com/sgl-project/sglang/pull/3161)(2025년 2월)에는 원래 출력에 LoRA를 더하는 트리톤 커널이 있습니다. 추론용입니다.
- [LoRAFusion](https://arxiv.org/abs/2510.00206)(2025년 9월)은 학습에서 메모리를 많이 읽고 쓰는 LoRA 단계들을 합칩니다.
- [Unsloth](https://github.com/unslothai/unsloth)는 2023년부터 LoRA가 붙은 MLP를 한 덩어리로 처리하고 역전파도 직접 합니다. 2026년 11월부터는 FP8 가중치 위에서 LoRA를 학습할 수 있고 순전파와 역전파 둘 다 FP8입니다. 이것도 써 보세요.

[Liger-Kernel #1640](https://github.com/linkedin/Liger-Kernel/pull/1640)(LoRA 층을 합친 커널, 2026년 11월에 올라옴), [FALQON](https://arxiv.org/abs/2510.24061)(LoRA를 FP8 모델에 합침), torchao `Float8Linear`(전체 학습)도 같이 볼 만합니다.

**한 줄만 쓰고 싶으시면** `torch.addmm(base, xA, B.T, alpha=s)`를 쓰시면 됩니다. LoRA 더하기를 한 번에 하고 어느 카드에서나 됩니다. 10월에 만든 첫 커널 `fused_lora_epilogue.py`도 같은 일을 같은 속도로 합니다. 커널은 기록으로 남겨 둡니다.

```
LoRA add, base + s * (xA) @ B.T
  mul, matmul, add (what PEFT does)    0.885 ms    1.00x
  torch.addmm                          0.325 ms    2.72x
  torch.addmm_ (in place)              0.324 ms    2.73x
  our fused kernel                     0.320 ms    2.77x
```

## 해 봤는데 안 된 것

| 해 본 것 | 결과 |
|---|---|
| 배치 키우기 (12, 16) | 그대로입니다. 3,600 tok/s쯤 |
| FP8 대신 MXFP8 | 이 크기에서는 속도가 같습니다 |
| 순전파도 e5m2로 | 행렬곱이 3~5% 빨라지지만 오차가 2.8%에서 4.4%로 커집니다 |
| SwiGLU만 합치기 (`swiglu_patch.py`) | 2.3% 빨라집니다. 시드 하나에서 결과가 나빠 뺐는데, 아래에 적은 대로 성급했습니다 |
| LoRA 더하기를 `torch.add(alpha=s)`로 (`lora_epilogue_patch.py`) | 0% |
| LoRA 더하기만 합치고 한 스텝 전체 | 10월 데스크톱 카드에서는 0%였습니다. 그때는 GPU가 15%쯤 놀고 있어서 이득이 묻혔습니다. 지금 노트북에서는 같은 변경으로 7% 빨라집니다 |
| 마지막 4개 층 재계산 끄기 (`vram_probe.py`의 `LEV_GC_SKIP=4`) | 16GB 카드에서 4% 빨라집니다. 12GB 카드에서는 데이터를 두 배로 늘려 학습하니 메모리가 넘쳐 27% 느려졌습니다. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`를 켜니 넘치지 않고 3% 빨라졌습니다 |

## 만들면서 겪은 시행착오

같은 데서 시간을 버리지 않으시도록 적어 둡니다.

**속도**

- FP8로 바꾸기만 해서는 거의 빨라지지 않았습니다. 데스크톱 카드에서 한 스텝의 행렬곱은 882ms에서 282ms로 줄었는데, 변환이 447ms를 썼습니다.
- 첫 커널은 한 스텝의 GPU 일을 75ms 줄였는데 걸리는 시간은 그대로였습니다. GPU가 노는 시간만 늘었습니다. 한 군데만 합쳐서는 부족했습니다.
- 새 커널은 처음 돌릴 때 컴파일합니다. 첫 실행만 재면 이득이 작아 보입니다.
- 처음에는 기본 PyTorch하고만 비교했습니다. `torch.compile`만 켜도 차이가 꽤 줄어드니 표에 같이 넣어야 합니다.
- 몇 초는 이어서 재세요. 제 노트북 카드는 계속 돌리면 전력 한도에 닿아 메모리 클럭을 14.2GHz에서 11.0GHz로 내립니다. 메모리를 더 많이 읽고 쓰는 PEFT는 짧게 재면 20.4ms, 길게 재면 22.5ms입니다. 합친 MLP는 12.0ms에서 12.4ms가 됩니다.

**정확도**

- 10월에 만든 SwiGLU 커널은 시드 하나로 한 번 돌려 보고 나빠 보여서 뺐습니다. 한 번으로는 알 수 없는 일이었습니다. 이번에는 시드 여덟 개로 봤습니다.
- 시드 네 개로 봤을 때는 합친 MLP가 점수 하나(p 0.03)에서 나빠 보였습니다. 새 시드 네 개로 다시 재니 차이가 없었습니다. 점수를 여러 개 보면 하나쯤은 나빠 보입니다. 새 시드로 확인하셔야 합니다.
- fp32로 정답을 계산하면서 autocast를 끄지 않았습니다. 정답이 PEFT와 똑같이 반올림하게 되어서, 합친 커널이 실제보다 덜 정확해 보였습니다.
- 최댓값을 실수로 비교하면 NaN을 건너뜁니다. 그래서 변환 커널이 망가진 텐서를 멀쩡한 숫자로 바꿔 버렸습니다. 정수 비트로 비교하셔야 합니다.
- 행렬곱이 정확해져도 기울기까지 정확해지지는 않았습니다. 역전파를 e5m2에서 e4m3로 바꾸니 행렬곱 하나의 오차는 5.5%에서 3.5%로 줄었는데, 모델 전체의 LoRA 기울기는 그대로였습니다.

**PEFT에 끼워 넣기**

- 층을 클로저에 담아 두지 마세요. `deepcopy()`로 만든 사본이 원본의 가중치로 계산하고, `unload()`를 해도 LoRA가 남아 있었습니다. 부를 때마다 층을 다시 찾게 했습니다.
- 역전파에 쓸 텐서는 `save_for_backward`에 넣어야 합니다. `ctx`의 속성으로 두면 손실 값을 들고 있는 동안 메모리에서 빠지지 않습니다.

**트리톤 3.8**

- 참/거짓 텐서는 `tl.dot`에 넣을 수 없습니다. 0과 -1로 된 정수 마스크를 썼습니다.
- `TRITON_INTERPRET=1`에서는 bf16 `tl.dot`이 틀린 값을 냅니다.
- 정수 인자가 16의 배수면 커널을 한 번 더 컴파일합니다. 그래서 드롭아웃 시드는 늘 홀수입니다.

**시험**

- bf16 값을 전부 시험했다고 적었는데, 세어 보니 65,280개 가운데 39,124개였습니다.
- 인덱스가 2^31을 넘는 문제를 행에서만 고치고 열은 잊었습니다. 전치한 텐서에서만 틀리는데, 그런 시험이 없었습니다.
- 커널을 일부러 고장 내 보고 시험이 알아채는지 보세요. 제 시험은 역전파가 엉뚱한 드롭아웃 마스크를 써도 모르고 지나갔습니다. 지금은 잡습니다.

## WSL2에서 걸리는 것 두 가지

**메모리가 모자라도 에러가 나지 않고 그냥 느려집니다.** 카드 메모리를 넘기면 윈도우가 조용히 시스템 램으로 옮깁니다. 에러는 없습니다. VRAM의 78~80%쯤부터 시작됩니다. 12GB 카드는 9.5GB쯤, 16GB 카드는 13GB쯤입니다. 2초 걸리던 스텝이 41초까지 간 적도 있습니다. 학습이 갑자기 느려지면 그게 메모리 부족이라는 뜻입니다.

**윈도우도 램이 필요합니다.** WSL 기본 설정으로 돌렸더니 한 스텝이 9초까지 느려진 적이 있습니다. `.wslconfig`의 `[wsl2]` 아래에 `memory=10GB`, `[experimental]` 아래에 `autoMemoryReclaim=gradual`을 넣으니 해결됐습니다.

## 고친 것

2026년 12월 31일

- 변환 커널이 NaN을 멀쩡한 숫자로 바꾸고 있었고, LoRA 더하기 커널은 원소가 2^31개를 넘으면 틀렸습니다. 그 전에 파일을 복사해 가셨다면 다시 받아 주세요.
- Unsloth의 역전파가 bf16이라고 적었는데, 11월부터는 FP8입니다.
- MLP 하나를 잰 표에 `torch.compile`이 빠져 있었고 배율을 1.89배로 적었습니다. 체크포인팅을 켜고 번갈아 다시 재니 PEFT의 1.83배, `torch.compile`의 1.28배입니다.
- `lora_mlp_fused.py`도 `fp8_exact_quant.py`처럼 PyTorch의 반올림 순서를 따랐는데 적지 않았습니다. 이제 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)에 있습니다.

2026년 12월 30일

- 2번과 3번은 환경 변수를 켜야 하는데 그 말을 빠뜨렸습니다. 예전 설명대로 하면 2번은 dtype 에러가 나고 3번은 아무 일도 하지 않습니다. 지금 위에 있는 코드는 그대로 돌아갑니다.
- "GPU가 27%쯤 논다"는 옛날 숫자입니다. 패치 1~3을 켜고 12GB 노트북 카드에서 재니 4.4%였습니다.
- "`keep_wt8=False`는 공짜"라고 했는데 틀렸습니다. 6.8% 느려집니다 (데스크톱 카드에서 스텝당 897에서 958ms).
- "14GB 밑으로 유지"는 16GB 카드에만 맞는 말입니다. 위의 WSL2 첫 번째를 봐 주세요.
- `fused_lora_epilogue.py`와 `lora_epilogue_patch.py`가 PEFT 함수를 따라 쓴 것인데 적지 않았습니다. [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)에 적었습니다.

## 파일

| 파일 | 설명 |
|---|---|
| `lora_mlp_fused.py` | 합친 MLP, 4번 |
| `fp8_linear.py` | FP8로 고정된 linear 층, 순전파와 역전파, 1번 |
| `fp8_quant_kernel.py` | 1번이 쓰는 변환 커널 |
| `fp8_exact_quant.py` | 같은 일을 하고, 어느 카드에서나 같은 비트가 나오는 커널. 합친 MLP가 이걸 씁니다 |
| `lora_autocast_patch.py`, `fla_norm_patch.py`, `lora_addmm_patch.py` | 2번, 3번, 5번 |
| `fla_conv_patch.py` | flash-linear-attention 0.5의 트리톤 conv1d. 1%쯤 빨라집니다 |
| `fused_lora_epilogue.py`, `lora_epilogue_patch.py`, `swiglu_patch.py` | 10월에 해 본 것들. 기본은 꺼져 있습니다 |
| `demo.py`, `example_train.py`, `test_*.py` | 직접 확인하는 용도 |
| `vram_probe.py`, `profile_regions.py`, `fla_autotune_inspect.py` | 잴 때 쓴 도구. 앞의 둘은 제 학습 코드가 있어야 돌아가니 참고로만 봐 주세요 |
| `docs/` | 그림, 그림 그리는 스크립트, 한 스텝 프로파일 JSON |

10월에 만든 파일은 주석이 한국어이고, 새 파일은 영어입니다.

한 사람이 카드 몇 장, 모델 한 종류, 작업 하나로 잰 것입니다. 숫자는 환경마다 다릅니다. 틀린 것이 있거나 다른 카드에서 돌려 본 숫자가 있으면 이슈로 남겨 주세요.

## 만든 사람, 라이선스

만든 사람은 **우재** (Woojea, [JEAWOO223](https://github.com/JEAWOO223)), 같이 만든 파트너는 **테세우스** (AI)입니다.

[MIT](LICENSE)입니다. 마음대로 쓰셔도 되고, 파일에 적힌 이름만 지우지 말아 주세요. 다른 프로젝트를 따라 쓴 부분은 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)에 적어 두었습니다. 인용하실 때는 오른쪽의 "Cite this repository"를 쓰시면 됩니다.
