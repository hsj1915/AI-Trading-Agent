# AlphaCue 실행 가이드

대표 전략의 진입점은 [`alphacue.strategy`](src/alphacue/strategy.py)입니다. 두 개의 릿지 회귀를 학습하고 9B가 매수를 판단합니다. 청산은 체결 후 30분으로 고정합니다. 모든 명령은 `hackathon_24h` 디렉터리에서 실행하며 증권사 계정이 필요 없습니다.

## 1. CPU에서 전체 흐름 확인

[루트 README](../README.md)의 Python 3.13 설치 절차를 마친 후 PowerShell에서 실행합니다.

```powershell
$env:PYTHONPATH = "src"
$py = ".\.venv\Scripts\python.exe"
& $py -B -m alphacue.strategy demo
& $py -B -m unittest discover -s tests/unit
```

`demo`는 43일의 합성 시세 중 마지막 12일을 평가합니다. 시계열 모델, 후보 선정, 순서 투표와 모의 체결이 실행됩니다. GPU 대신 테스트 함수가 선택지를 반환하므로 이 수익률은 모델 성과로 해석하지 않습니다.

## 2. 학습 데이터 준비

두 입력 형식 중 하나를 선택합니다. **가격 자료를 직접 준비해야** 과거 시장에서 평가할 수 있습니다. 개인 연구에서 사용한 원본 데이터와 9B 응답은 저장소에 포함하지 않습니다.

### 직접 만든 가격 파일

`data/prices.npz`에 다음 네 배열을 저장합니다. 코드는 파일명에서 확장자를 제외한 `prices`를 받습니다.

| 배열 | 입력 규격 |
|---|---|
| `days` | 오름차순 거래일, YYYYMMDD, 1차원 유니코드 문자열 |
| `codes` | 중복 없는 종목 코드, 선행 0을 유지하는 1차원 유니코드 문자열 |
| `sectors` | 종목별 업종, codes 순서와 동일한 1차원 유니코드 문자열 |
| `bars` | 거래일 × 종목 × 72 × 5, 한국 시간 09:00~14:55 봉 시작 시각 순서, 시가·고가·저가·종가·거래량. 결측 봉은 전부 0 |

거래 당시의 종목군과 업종을 사용합니다. 과거 평가에는 평가 시작 전 **최소 31거래일**이 더 필요합니다. 직전 20거래일에 매일 거래됐고 일평균 거래대금이 30억 원 이상인 상위 150종목에서 학습용 관측치를 만듭니다. 적격 표본 200개와 학습일 10일이 필요하며 유동성이 부족하면 더 긴 이력이 필요합니다.

```powershell
# 날짜는 데이터에 실제로 있는 첫 평가일과 마지막 평가일로 바꾸세요.
& $py -B -m alphacue.strategy train study01 prices 20261110 20261218
```

### 수집기 또는 합성 예제로 만든 스냅샷

직접 만든 가격 파일 대신 기존 수집기의 결과를 쓸 수 있습니다. `data/universe.csv`에 `symbol,sector,asof` 열을 준비합니다. symbol은 6자리 종목 코드에 .KS 또는 .KQ를 붙이고 asof에는 첫 관측일 이전 또는 당일의 구성 기준일을 YYYYMMDD로 넣습니다. `& $py -B -m alphacue collect market01 universe`는 Yahoo Finance에서 최근 60일 범위의 5분봉을 요청하고 당일을 제외합니다. 자료 이용 조건을 확인하세요. 이 방식으로 고정된 과거 실험 구간을 항상 내려받을 수 있는 것은 아닙니다.

아래 예시는 인터넷 없이 실행할 수 있습니다. 수집한 자료를 쓸 때는 `sample` 대신 `market01`을 쓰고 실행명과 날짜를 바꿉니다. 각 예제 생성과 학습 명령은 새 파일 또는 실행명으로만 실행됩니다.

```powershell
& $py -B examples/build_fixture.py
& $py -B -m alphacue import-snapshot sample fixture fixture
& $py -B -m alphacue.strategy train cpu_check sample 20270217 20270303 --snapshot
```

## 3. 실제 9B 추론 준비

실제 추론에는 Windows, 프로젝트 내부의 `.venv`, NVIDIA GPU 한 대와 CUDA 호환 드라이버가 필요합니다. 원본 검증 환경은 Windows CPython 3.13, CUDA 12.6용 PyTorch 2.8.0, TITAN RTX입니다. 다른 장비의 호환성이나 동일한 출력은 보장되지 않습니다.

기존 지정 경로 `C:\AI_Trading_Agent\hackathon_24h`는 TITAN RTX에 고정되어 있습니다. **다른 PC에서는 별도 경로에 복제**한 후 `local/gpu.toml`을 직접 작성합니다. `(Get-Location).Path`로 확인한 절대 경로와 `nvidia-smi --query-gpu=name --format=csv,noheader`가 출력한 정확한 GPU 이름을 사용합니다.

```toml
root = 'D:\work\AI-Trading-Agent\hackathon_24h'
gpu = 'NVIDIA TITAN RTX'
```

[장비 검사](src/alphacue/device.py)는 설치 경로, 프로젝트 전용 인터프리터, 모델 해시, GPU 이름, 사용 가능 메모리 15,500 MiB 이상, 사용률 70% 이하와 실행 잠금을 확인합니다. 추론은 CPU로 자동 전환되지 않습니다.

다음 설치 명령은 **빈 전용 환경에서 한 번만** 실행합니다. D03 폴더에는 공통 라이브러리가, D04 폴더에는 9B용 버전이 설치됩니다. 7B 가중치나 문서 분류 과정은 필요 없습니다.

```powershell
& $py -B -m alphacue.strategy check study01
& $py -m pip install --target local/D03/packages --extra-index-url https://download.pytorch.org/whl/cu126 torch==2.8.0+cu126 -r requirements-reader.txt
& $py -m pip install --target local/D04 --no-deps -r requirements-judge.txt
& $py -B -m alphacue fetch-model D04
```

`check`는 CPU에서 경로와 실행 소유권을 검사합니다. GPU 점유와 가중치 전체 해시는 실제 추론 전에 별도로 확인합니다. 모델은 [고정된 4비트 텍스트 체크포인트](src/alphacue/assets.toml)를 사용합니다.

## 4. 추론하고 모의 체결하기

```powershell
& $py -B -m alphacue.strategy infer study01
& $py -B -m alphacue.strategy backtest study01
```

`study01`은 2단계에서 학습한 실행명입니다. 합성 스냅샷이면 두 명령과 `check`에 `cpu_check`를 사용합니다. 추론은 한 번 실행하고 백테스트는 저장된 답으로 다시 실행할 수 있습니다.

| 파일 | 내용 |
|---|---|
| `manifest.json`, `frames.json` | 입력·코드 해시, 날짜별 회귀 계수와 후보별 예측 |
| `answers.json`, `receipt.json` | 질문과 선택지의 해시별 9B 응답 및 검증값 |
| `backtest.json` | 결정과 투표 내역, 일별 계좌 평가액, 체결 기록, 비용 민감도 |

모든 결과는 `artifacts/runs/<실행명>/`에 저장됩니다. 입력·코드·설정이 변경되면 새 실행명으로 다시 학습합니다. 반복 실행 결과가 기존 기록과 다르면 덮어쓰지 않고 중단합니다.

## 5. 결과를 읽는 법

- **학습** — 직전 거래일까지의 거래대금으로 종목군을 정하고, 판단일보다 최소 2거래일 앞선 관측치만 학습에 씁니다. 상대강도, 거래대금 배수의 로그 변환값, 거래량 가중 평균가 대비 괴리, 30·15·5분 수익률, 60분 변동성, 최근 고점 대비 하락률, 시장 수익률 중앙값을 표준화합니다.
- **예측** — 다음 체결 가능 시가를 판단 시점 5분 뒤로 두고, 손절 또는 30분 보유 후 비용 차감 수익률을 계산합니다. 두 회귀의 정답은 이 수익률과 손실 부분 `max(−수익률, 0)`입니다. 진입하지 못하거나 정해진 구간에 청산가를 관측할 수 없던 표본은 학습에서 뺍니다.
- **진입** — 11시에 최대 5종목을 고정합니다. 9B는 종목 코드 대신 별칭을 보고 예상 순수익, 예상 손실, 위험 조정 점수, 최근 등락과 상대강도를 비교합니다. 같은 종목이 과반을 얻지 못하면 11시 30분에 시세를 갱신해 한 번 더 판단합니다. 잘못된 응답이나 누락된 기록은 해당 실험을 중단시킵니다.
- **대조군** — 같은 후보 중 `예상 순수익 − 0.25 × 예상 손실`이 가장 큰 종목을 선택하며, 최고점이 0 이하이면 보류합니다. 양쪽 모두 체결 후 30분 청산과 같은 위험 한도를 적용합니다.
- **위험** — 종목당 20%, 계획 손실 0.5%, 거래량 1%, 허용 가격 상승 2%를 적용합니다. 계좌 고점보다 8% 하락하면 신규 진입을 중단하고 10% 하락하면 비상 매도를 요청합니다. 중단과 갭에 따라 체결 손실은 더 커질 수 있습니다. [설정 파일](src/alphacue/config.toml)
- **단위** — `stats.agent`와 `stats.control`의 `net`, `mdd`, `stress_net`은 퍼센트입니다. `net_difference_pp`는 두 누적 수익률의 차이입니다. `median9_difference_pp`에는 9일 이동 수익률 중앙값 차이와 95% 블록 재표집 구간이 들어갑니다. 9일 미만이면 null입니다. 개별 계좌 원장의 수익률과 낙폭은 소수 비율입니다.

[기존 7B 문서 분류 학습 가이드](https://github.com/hsj1915/AI-Trading-Agent/blob/1d2eda2865c0e9365aa1804605d131e113074bde/hackathon_24h/README.md)는 별도 연구 기록입니다.
