# AlphaCue · AI-Trading-Agent

**AlphaCue**는 공시와 주가 흐름에서 초과수익(Alpha)의 실마리가 될 매매 신호(Cue)를 찾겠다는 뜻으로 지은 이름입니다.

국내 주식의 시세와 기업 발표를 함께 읽고 매수 종목, 진입 보류, 매도 시점을 결정하는 연구용 코드입니다. 실제 주문은 전송하지 않습니다.

[학습 가이드](hackathon_24h/README.md) · [시계열 모델](hackathon_24h/danseo/market.py) · [7B 학습](hackathon_24h/q7/train.py) · [9B 판단](hackathon_24h/fusion/verified.py) · [계좌 재생](hackathon_24h/d01_eval/replay.py)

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
