# AlphaCue

국내 주식의 공시와 가격 흐름에서 초과수익(Alpha)의 신호(Cue)를 찾는 연구 프로젝트입니다. 퀀트가 후보를 고르고 AI가 매수·보류와 매도·보유를 판단합니다. 주문 수량과 손실 한도는 별도 코드가 검사합니다.

[실행 및 학습 가이드](hackathon_24h/README.md) · [검증 방법과 과거 결과](hackathon_24h/docs/validation-release.md) · [소스코드](hackathon_24h/src/alphacue/) · [테스트](hackathon_24h/tests/unit/)

## 매매 판단의 흐름

**7B는 기업 발표를 읽고, 9B는 매매를 판단합니다.** 후보의 순서가 바뀌어도 9B가 같은 종목을 고르는지 확인합니다. 예를 들어 오전 11시에 세 번 물어 같은 종목이 두 번 나오면 주문 한도를 검사합니다. 세 번 모두 다른 종목을 고르면 11시 30분에 새 시세로 다시 판단합니다.

![현재 AlphaCue 파이프라인. 시세와 기업 발표로 최대 5종목을 선별하고, 9B가 과반으로 매수 후보를 결정합니다. 보류 시 한 번 더 판단하며 주문과 손실 한도는 코드로 검사합니다.](hackathon_24h/docs/alphacue-current.svg)

<details>
<summary>단계별 판단 기준과 구현 코드 보기</summary>

| 시점 | 어떤 정보를 보고 무엇을 결정하나 | 구현 |
|---|---|---|
| 장 시작 전 | 이전 20거래일 거래대금과 당시 종목군을 확인합니다. 발표와 실제 수신일을 확인한 공시·기업 뉴스를 종목에 붙입니다. | [시장 데이터](hackathon_24h/src/alphacue/market.py) · [문서 검증](hackathon_24h/src/alphacue/evidence.py) |
| 11시 | 완료된 5분봉에서 후보를 추립니다. 로지스틱 회귀는 업종 대비 30분 초과수익 확률을 추정합니다. 7B는 기업 발표를 분류하고 코드가 매출액과 정정 항목을 검증합니다. | [시계열](hackathon_24h/src/alphacue/timeseries.py) · [QLoRA](hackathon_24h/src/alphacue/training.py) |
| 매수 판단 | 9B에 제시하는 후보 순서를 바꿔 최대 세 번 묻습니다. 종목 코드로 환산해 과반이 같은 종목을 선택할 때만 매수를 검토합니다. | [판단과 투표](hackathon_24h/src/alphacue/agent.py) |
| 11시 30분 | 11시에 보류했다면 기존 후보의 수치를 갱신해 한 번 더 검토합니다. 이미 매수했다면 매도 또는 보유를 결정합니다. | [세션](hackathon_24h/src/alphacue/agent.py) |
| 보유 중 | 판단 시점 30분 뒤 매도 여부를 묻고, 체결 후 최대 60분까지 보유합니다. 손절과 계좌 위험 한도가 우선합니다. | [위험 관리](hackathon_24h/src/alphacue/risk.py) · [체결](hackathon_24h/src/alphacue/replay.py) |

시계열 모델은 판단일보다 최소 2거래일 앞선 자료로 학습합니다. 목표는 향후 30분 수익률이 같은 업종의 다른 종목 중앙값보다 0.3%p 넘게 높은 경우입니다. 문서는 수신 후 첫 거래일에만 연결하며, 해당 종목의 문서가 없으면 시세와 시계열 추정치로 판단합니다.

11시의 정상적인 보류나 의견 불일치만 재검토합니다. 시간 초과나 잘못된 응답이 발생하면 매수하지 않습니다. 손절과 비상 매도는 주문을 요청하는 기준으로, 실제 체결 가격에 따라 손실이 더 커질 수 있습니다.

</details>

[기존 D06 연구의 전체 파이프라인 보기](hackathon_24h/docs/alphacue-pipeline.svg) · [D06 재현 방법](hackathon_24h/docs/validation-release.md)

## 1분 데모

Windows PowerShell과 Python 3.13 기준입니다. 저장소를 내려받은 뒤 루트에서 실행하세요.

```powershell
Set-Location hackathon_24h
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -B -m alphacue demo
.\.venv\Scripts\python.exe -B -m unittest discover -s tests/unit
```

데모는 합성 시세로 시계열 모델을 학습합니다. 문서 해석과 매매 판단에는 고정된 모의 응답을 넣어 **보류 → 매수 → 매도**와 두 번의 체결을 검증합니다. GPU, API 키, 계좌가 필요 없습니다.

## 실행 범위

개인 연구용 로컬 모델과 본선용 LLM 연결을 분리합니다. 키움 모의투자 주문 어댑터는 [paper.py](hackathon_24h/src/alphacue/paper.py)에 있으며 CLI는 증권사로 주문을 보내지 않습니다. 본선에서는 운영 측이 허용한 팀 계정과 모의투자 환경을 사용해야 합니다. [공식 대회 안내](https://openapi.kiwoom.com/m/hackathon/hackathonIntro?dummyVal=0)

원문, 가중치, 실험 원장, API 키는 Git에 포함하지 않습니다. 새 실험에는 새 실행 이름을 씁니다. 기존 D06 결과는 기존 모델과 주문 가정에 대한 기록이며, 변경된 전략의 수익률은 별도로 검증해야 합니다.
