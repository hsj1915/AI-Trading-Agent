# AlphaCue · AI-Trading-Agent

**AlphaCue**는 공시와 주가 흐름에서 초과수익(Alpha)의 실마리가 될 매매 신호(Cue)를 찾겠다는 뜻으로 지은 이름입니다.

국내 주식의 시세와 기업 발표를 함께 읽고 매수 종목, 진입 보류, 매도 시점을 결정하는 연구용 코드입니다. 실제 주문은 전송하지 않습니다.

[학습 가이드](hackathon_24h/README.md) · [시계열 모델](hackathon_24h/danseo/market.py) · [7B 학습](hackathon_24h/q7/train.py) · [9B 판단](hackathon_24h/fusion/verified.py) · [계좌 재생](hackathon_24h/d01_eval/replay.py)

## AlphaCue의 매매 판단 과정

퀀트 규칙이 후보를 추리면 **Qwen2.5 7B**가 기업 발표를 해석합니다. **Qwen3.5 9B**는 원문 발췌와 검증된 해석, 시계열 모델의 추정 확률을 함께 보고 한 종목을 고르거나 매수를 보류합니다. 매수 후에도 9B가 매도 여부를 판단하며, 손절과 보유 기한은 코드가 우선 적용합니다.

[![AlphaCue 전체 파이프라인. 5분봉과 전 거래일 기업 발표로 후보를 추리고, 시계열 분석과 7B 해석을 종합해 9B가 11시에 매수를 결정합니다. 보류 시 11시 30분에 한 번 더 판단합니다. 매수를 선택하면 비중과 가격을 검사하며 매수 결정 30분 뒤 매도 여부를 판단합니다.](hackathon_24h/docs/alphacue-pipeline.svg)](hackathon_24h/docs/alphacue-pipeline.svg)

### 11시 30분에 무엇을 판단하나요?

| 오전 11시의 결정 | 오전 11시 30분의 판단 | 이후 처리 |
|---|---|---|
| 매수 | 11시 5분에 모의 체결한 종목을 계속 보유할지 판단합니다. | 매도하면 11시 35분 시가를 적용합니다. 보유하면 손절과 보유 기한을 따릅니다. |
| 보류 | 같은 후보의 시세와 확률을 갱신해 한 번 더 비교합니다. | 매수를 결정하면 11시 35분 체결을 시도하고 정오에 매도 여부를 판단합니다. 다시 보류하면 그날은 거래하지 않습니다. |

위 시각은 주문 조건을 통과하고 다음 5분봉에서 체결할 수 있을 때의 예시입니다. **매도 판단은 매수 결정 30분 뒤**, **보유 기한은 모의 체결부터 60분**입니다. 도중에 5분봉 종가가 매수가보다 3% 이상 하락하면 AI 판단을 기다리지 않고 다음 봉 시가에 매도를 시도합니다.

### 데이터에서 모의 체결까지

| 단계 | 처리 기준 | 관련 코드 |
|---|---|---|
| 후보 선정 | 직전 20일 평균 거래대금이 30억 원 이상인 상위 150종목에서 업종 주도주와 거래 급증주 등을 고릅니다. 기업 발표는 다음 거래일에 연결하며 관련 종목은 최대 2개를 포함합니다. 사전 실험에서는 하루 4~5개 후보가 남았습니다. | [후보 추리기](hackathon_24h/danseo/market.py#L62) |
| 시계열 분석 | 결정일 이틀 전까지의 자료로 로지스틱 회귀를 학습합니다. 다음 30분 수익률이 같은 업종의 다른 종목 수익률 중앙값을 왕복 비용 가정치인 0.30%p 넘게 앞설 확률을 추정합니다. | [특징과 학습 표적](hackathon_24h/danseo/market.py#L6) |
| 문서 해석 | QLoRA로 학습한 7B가 발표 내용을 분류합니다. KIND 공시에서 당기와 전기 매출액을 직접 비교하고, 공시 유보 기한 변경과 계약 금액 변경을 구분합니다. | [7B 학습](hackathon_24h/q7/train.py) · [원문 대조](hackathon_24h/fusion/verified.py#L8) |
| 매매 판단 | 9B 기본형이 후보 한 종목 또는 보류를 선택합니다. 매수 후에는 매도와 보유 중 하나를 선택합니다. 유효한 매수 판단이 없으면 주문하지 않습니다. | [9B 판단](hackathon_24h/fusion/verified.py#L50) · [신호 처리](hackathon_24h/d01_eval/replay.py#L7) |
| 주문과 계좌 보호 | 종목 비중 20%, 계획 손실 0.5%, 직전 5분봉 거래량 1% 한도를 모두 적용합니다. 다음 시가가 판단 가격보다 2% 넘게 높으면 매수하지 않습니다. 하루 손실 2% 또는 고점 대비 하락률 8%에서 신규 매수를 차단하고, 최대낙폭 10%에서 비상 매도를 요청합니다. | [수량과 체결](hackathon_24h/d01_eval/replay.py#L30) |

**본선 구현 계획** 현재 코드는 과거 시세로 체결을 재생합니다. 본선에서는 운영 측이 발급한 팀 계정 또는 API 키로 허용된 LLM을 두 단계로 호출해 문서 해석과 매매 판단을 맡기고, 주문 조건을 통과한 건만 키움 REST API로 모의투자 계좌에 전송할 계획입니다.

## 처음 실행하기

Python 3.13과 Git을 설치한 뒤 Windows PowerShell에서 실행하세요. 아래 경로는 CPU 학습과 테스트에만 사용되며 API 키, GPU, 별도 데이터가 필요 없습니다.

```powershell
git clone https://github.com/hsj1915/AI-Trading-Agent.git
cd AI-Trading-Agent/hackathon_24h
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -B -m fusion.train_market
.\.venv\Scripts\python.exe -B -m unittest fusion.test_market fusion.test_reader fusion.test_public
```

합성 5분봉에서 240개 사례를 만들고 로지스틱 회귀를 학습합니다. 출력의 `model.w`는 절편과 여섯 개의 가중치이며 `probabilities`에는 마지막 날 오전 11시 기준 가상 종목 12개의 추정 확률이 들어 있습니다. 이 값은 예제 데이터가 정상적으로 처리됐는지 확인하는 용도입니다.

## 다음 작업 선택하기

| 하고 싶은 일 | 시작할 파일 | 바꿀 부분 |
|---|---|---|
| 내 분봉으로 다시 학습 | [train_market.py](hackathon_24h/fusion/train_market.py) | 프로젝트의 data 폴더에 NPZ를 넣고 `--data`로 지정 |
| 수익률 비교 기준 변경 | [market.py](hackathon_24h/danseo/market.py) | `training`에서 30분 수익률과 업종 중앙값 차이로 표적 생성 |
| 내 공시로 7B 추가 학습 | [prepare_reader.py](hackathon_24h/fusion/prepare_reader.py) | 매출액 비교 CSV를 날짜별로 분리한 뒤 QLoRA 학습 |
| 문서 검증 규칙 추가 | [verified.py](hackathon_24h/fusion/verified.py) | `reconcile`에서 숫자와 정정 항목을 확인하고 테스트 추가 |
| 진입과 청산 규칙 비교 | [replay.py](hackathon_24h/d01_eval/replay.py) | `size`와 `account`에서 비중, 비용, 보유 시간 변경 |

**실행 범위** CPU 예제는 공개본만으로 실행할 수 있습니다. GPU 코드는 기존 Windows 연구 환경에 경로와 장치 검증이 적용돼 있습니다. 기존 실험의 원문, 분봉, 모델 가중치, 계좌 기록은 배포하지 않습니다. [입력 규격과 GPU 실행 조건](hackathon_24h/README.md)을 먼저 확인하세요.
