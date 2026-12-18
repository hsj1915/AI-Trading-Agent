# AlphaCue 학습 가이드

명령은 저장소의 `hackathon_24h`에서 실행합니다. [설치와 기본 테스트](../README.md)를 마친 뒤 목적에 맞는 절을 선택하세요.

## 1. 시계열 모델을 내 데이터로 학습하기

합성 시세로 파일 형식과 읽기 경로를 먼저 확인합니다. 기존 파일을 덮어쓰지 않습니다.

```powershell
@'
from pathlib import Path
import numpy as np
from fusion.train_market import synthetic
bars, codes, sectors = synthetic()
days = np.busday_offset('2025-01-06', np.arange(len(bars))).astype(str)
Path('data').mkdir(exist_ok=True)
with open('data/example.npz', 'xb') as f:
    np.savez(f, bars=bars, codes=codes, sectors=sectors, days=np.char.replace(days, '-', ''))
'@ | .\.venv\Scripts\python.exe -B -
.\.venv\Scripts\python.exe -B -m fusion.train_market --data example.npz
```

실제 시세를 쓰려면 아래 배열을 같은 구조로 저장합니다. 파일명에는 영문, 숫자, 하이픈, 밑줄을 사용합니다. 날짜별 종목 순서를 고정하고 장중 결측치는 파일을 만들 때 검토하세요.

| 배열 | 형식 |
|---|---|
| days | 오름차순 YYYYMMDD 거래일 문자열. 최소 22일 |
| codes | 중복 없는 종목 코드 문자열. 앞자리 0 유지 |
| sectors | codes 순서의 업종 문자열. 같은 업종에 본인 포함 4개 이상 필요 |
| bars | 거래일 수 × 종목 수 × 72 × 5. 한국 시간 오전 9시부터 5분 단위로 시가, 고가, 저가, 종가, 거래량을 저장 |

처음 10일은 거래대금 비교에 씁니다. 마지막 날을 예측일로 잡고 이틀 전까지의 11시와 11시 30분 자료로 학습합니다. 최소 10개 학습일과 유효한 표본 200개가 필요합니다. 예제는 입력 종목 전체를 후보로 사용합니다.

### 무엇을 예측하나

판단 5분 뒤 시가부터 30분 동안 종목 수익률이 자신을 뺀 동종주 중앙값을 0.30%p 넘게 앞서면 정답을 1로 둡니다. 첫 식은 종목별 30분 수익률을 구합니다. 두 번째 식은 같은 업종의 다른 종목과 비교해 학습 정답을 만듭니다. 시각은 분 단위입니다.

![판단 5분 후부터 35분 후까지의 시가 수익률](equations/return.svg)

![동종주 중앙값을 0.30%p 초과하면 1, 그 외에는 0](equations/label.svg)

[market.py](danseo/market.py)의 `features`는 업종 상대 강도, 거래대금 배수의 로그 변환값, 거래량 가중 평균가와의 차이, 30·15·5분 수익률을 순서대로 만듭니다. `fit`은 학습 구간으로만 표준화하고 로지스틱 회귀를 적합합니다. `score`의 출력은 9B가 참고하는 하나의 확률입니다. [테스트](fusion/test_market.py)는 판단 시각 이후 가격을 바꿔도 예측이 같은지 확인합니다.

표준화한 지표를 각각 −5에서 5 사이로 제한한 뒤 가중합에 시그모이드 함수를 적용합니다. 절편과 여섯 개의 가중치는 학습 데이터로 추정합니다.

![여섯 지표의 가중합과 절편에 시그모이드를 적용한 확률](equations/score.svg)

예를 들어 종목 수익률이 0.8%이고 동종주 중앙값이 0.4%이면 차이는 0.4%p이므로 정답은 1입니다. 차이가 정확히 0.30%p이면 정답은 0입니다.

## 2. 새 공시로 7B 문서 분류기 학습하기

[학습 코드](q7/train.py)는 Qwen2.5 7B Instruct의 4비트 NF4 가중치를 고정하고 쿼리와 값 투영층에 LoRA를 적용합니다. 랭크 8, 스케일 계수 16, AdamW 학습률 0.0001, 누적 배치 4, 1회 학습입니다. 정답 선택지에 해당하는 토큰의 손실만 계산합니다.

### 선택지 손실 함수

모델이 반환한 점수에서 허용된 선택지에 해당하는 값만 꺼내 정답의 음의 로그 확률을 최소화합니다. 분자는 정답 점수의 지수값이고, 분모는 허용한 모든 선택지에 대한 지수값의 합입니다.

![허용된 선택지에서 정답이 선택될 확률의 음의 로그](equations/loss.svg)

### GPU 실행 조건

기존 실행 환경은 Windows, Python 3.13, NVIDIA TITAN RTX, CUDA 12.6용 PyTorch 2.8.0입니다. [경로 검사](ownership.py)는 작업 폴더를 `C:\AI_Trading_Agent\hackathon_24h` 및 그 안의 .venv로 제한합니다. [GPU 검사](q7/device.py)는 장치명, 여유 메모리 15,500 MiB 이상, 사용률 70% 이하와 단독 잠금을 확인합니다. 다른 환경으로 옮길 때는 해당 프로젝트의 전용 경로와 장치를 설정하고 CPU에서 검사 동작을 확인한 뒤 실행하세요.

아래 절차는 **빈 D03 실험 폴더를 가진 새 설치**에서 자체 매출 공시로 시작하는 방법입니다. 기존 결과나 어댑터가 있으면 준비 단계가 중단됩니다. 기존 폴더를 삭제하지 마세요.

1. `data/sales.csv`를 UTF-8로 만듭니다. 실제 학습에는 직접 검수한 자료를 사용하세요. A는 전기 대비 증가, B는 감소, C는 불명확입니다. 아래 두 줄은 형식 예시입니다.

```csv
id,day,text,target
sample1,20260310,"매출액 | 당해실적 | 1,200 | 900 | 33.33",A
sample2,20260415,"매출액 | 당해실적 | 800 | 940 | -14.89",B
```

2. 기준일 이전을 학습용, 기준일 당일부터를 평가용으로 분리합니다. 중복 식별자와 같은 본문은 거절합니다. GPU 설치 전에 이 단계만 실행할 수 있습니다.

```powershell
.\.venv\Scripts\python.exe -B -m fusion.prepare_reader 20260401
```

3. 전용 환경에서 7B 모델을 내려받고 패키지를 설치합니다. [다운로드 코드](q7/download.py)는 가중치와 PyTorch 휠의 해시를 검사합니다. 모델과 설치 파일에 수 GB 이상이 필요합니다.

```powershell
.\.venv\Scripts\python.exe -B -m q7.download
.\.venv\Scripts\python.exe -m pip install --target local/D03/packages local/D03/torch-2.8.0+cu126-cp313-cp313-win_amd64.whl transformers==4.57.3 peft==0.18.0 bitsandbytes==0.48.2 numpy==2.2.6
.\.venv\Scripts\python.exe -B -m q7.train
```

4. `artifacts/models/D03_adapter`에 어댑터가 저장됩니다. `artifacts/experiments/D03`의 `trained.json`에서 손실과 해시를 확인하세요. `base.jsonl`과 `lora.jsonl`의 `fact/0`은 `test.json`의 첫 정답과 비교합니다. 저장된 어댑터가 있으면 재사용합니다. 이 경로는 문서 분류만 학습하므로 매매 입력은 비어 있습니다.

## 3. 문서 분류와 매매 판단 연결하기

기존 통합 실험은 [q7/prepare.py](q7/prepare.py)가 만든 273개 혼합 표본을 사용했습니다. 2절의 매출 전용 학습과 별개의 실행입니다. 전체 재생에는 시점별 분봉, 문서 원문, D01의 signals.sqlite 및 accounts.json, D03과 D04의 모델·입력·응답 기록이 필요합니다. 공개본만으로 당시 손익을 재현할 수 없습니다.

| 순서 | 코드 | 역할 |
|---|---|---|
| 1 | [q7/samples.py](q7/samples.py) | 공시·기업 뉴스와 시점별 종목 후보를 학습 형식으로 변환 |
| 2 | [q7/train.py](q7/train.py), [q7eval/train9.py](q7eval/train9.py) | 7B와 비교용 9B 어댑터 학습. 9B는 별도의 Transformers 5.5.4, PEFT 0.19.1, bitsandbytes 0.49.2 환경 사용 |
| 3 | [fusion/pipeline.py](fusion/pipeline.py) | 7B 어댑터로 발표 분류 후 9B 기본형이 종목 또는 대기, 이후 매도 또는 보유 선택 |
| 4 | [fusion/verified.py](fusion/verified.py) | 공시 표를 직접 읽어 매출 증감과 유보 기한을 대조하고 바뀐 입력만 재계산 |
| 5 | [fusion/report.py](fusion/report.py), [d01_eval/replay.py](d01_eval/replay.py) | 입력 해시, 비용, 수량 한도 및 청산 조건을 확인하고 같은 기간의 계좌별 성과 비교 |

바로 수정할 때는 문서 대조 규칙을 [reconcile](fusion/verified.py)에 추가하고 [테스트](fusion/test_public.py)에 예시를 넣는 방법을 권합니다. 기존 실험의 해시가 바뀌므로 새 데이터와 학습 결과에는 별도 실험 경로를 사용하세요.

### 9B 행렬 연산 참고

[기본 구현](q9/delta.py)은 한 변의 크기가 64인 엄격한 하삼각행렬을 사용합니다. 이 행렬을 64번 곱하면 영행렬이 되므로 아래 곱으로 역행렬을 계산할 수 있습니다. [실험에 사용한 구현](q7eval/triangular.py)은 같은 식을 삼각 선형계 풀이로 계산합니다.

![64차 하삼각행렬의 유한 곱을 이용한 역행렬](equations/inverse.svg)
