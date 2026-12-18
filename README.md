# AlphaCue · AI-Trading-Agent

**AlphaCue**는 공시와 주가 흐름에서 초과수익(Alpha)의 실마리가 될 매매 신호(Cue)를 찾겠다는 뜻으로 지은 이름입니다.

국내 주식의 시세와 기업 발표를 함께 읽고 매수 종목, 진입 보류, 매도 시점을 결정하는 연구용 코드입니다. 실제 주문은 전송하지 않습니다.

[학습 가이드](hackathon_24h/README.md) · [시계열 모델](hackathon_24h/danseo/market.py) · [7B 학습](hackathon_24h/q7/train.py) · [9B 판단](hackathon_24h/fusion/verified.py) · [계좌 재생](hackathon_24h/d01_eval/replay.py)

## AlphaCue의 매매 판단 과정

퀀트 규칙으로 후보를 좁힌 뒤, 언어 모델이 기업 발표와 시계열 분석 결과를 함께 보고 종목을 고르거나 매수를 보류합니다. 주문 수량과 손절은 코드가 결정합니다.

```mermaid
flowchart TD
    A["국내 주식 5분봉"] --> C["거래대금과 업종 강도로 후보 선정"]
    B["KIND 공시와 기업 뉴스룸"] --> D["발표 다음 거래일에 종목별 원문 연결"]
    D --> C
    C --> E["시계열 모델 · 30분 초과수익 확률 추정"]
    C --> F["문서 해석 LLM · 매출과 계약 변경 분류"]
    D --> F
    F --> G["코드로 숫자와 정정 사유 대조"]
    G --> H["매매 판단 LLM · 종목 선택 또는 보류"]
    E --> H
    H -->|"11시 보류 시 한 번"| I["11시 30분에 시세 갱신"]
    I --> E
    H -->|"매수 선택"| J["비중과 손실 한도 검사"]
    J --> K["현재 구현 · 과거 시세로 모의 체결"]
    J -.-> L["본선 계획 · 키움 REST API 모의 주문"]
```

**진입과 청산** 오전 11시와 11시 30분에 모두 보류하면 당일 거래를 건너뜁니다. 매수 결정 30분 뒤에는 LLM이 매도 또는 보유를 선택합니다. 종목당 비중은 최대 20%이며, 매수가 대비 5분봉 종가가 3% 이상 하락하거나 체결 후 60분이 지나면 코드가 청산을 요청합니다.

**사전 연구와 본선 계획** 개인 연구에서는 QLoRA로 학습한 Qwen2.5 7B가 문서를 해석하고 Qwen3.5 9B 기본형이 매매를 판단했습니다. 본선에서는 운영 측이 발급한 팀 계정 또는 API 키로 허용된 LLM을 두 단계로 호출해 같은 역할을 수행할 계획입니다.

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
