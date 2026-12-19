# AlphaCue 실행 및 학습 가이드

[루트의 설치 절차](../README.md)를 먼저 실행하세요. 모든 명령의 작업 폴더는 `hackathon_24h`입니다. 새 PowerShell 창에서는 아래 두 줄을 다시 실행합니다.

```powershell
$env:PYTHONPATH = "src"
$py = ".\.venv\Scripts\python.exe"
```

## CPU로 데이터 흐름 확인하기

```powershell
& $py -B -m alphacue demo
& $py -B -m alphacue train-market
& $py -B examples/build_fixture.py
& $py -B -m alphacue import-snapshot sample fixture fixture
& $py -B -m alphacue validate sample
& $py -B -m alphacue train-market --data fixture
& $py -B -m alphacue prepare trial labels 20260201
```

예제 생성기는 처음 한 번만 실행합니다. 같은 이름으로 파일이나 실험 폴더를 다시 만들면 중단합니다. `prepare`는 학습 입력만 준비합니다. 네 개의 합성 예시는 형식 확인용입니다.

## 실제 자료를 준비하는 두 가지 방법

- 보유한 아카이브는 `data/prices.npz`와 `data/evidence.csv`로 넣고 `python -m alphacue import-snapshot study prices evidence`를 실행합니다. 파일명 인자는 확장자를 뺀 이름입니다.
- 수집기는 `python -m alphacue collect study universe --documents links`로 실행합니다. `data/universe.csv`의 열은 `symbol,sector,asof`입니다. 종목은 6자리 코드와 .KS 또는 .KQ를 붙입니다. 구성 기준일은 첫 가격 관측일 이하여야 합니다. `data/links.csv`의 열은 `url,issuer,code,doc_id,published,kind,family`입니다. KIND 또는 삼성전자 뉴스룸의 승인된 URL과 기업명 일치 여부를 검사합니다. 문서가 없으면 옵션을 생략할 수 있습니다.

수집기는 Yahoo Finance의 최근 60일 범위에서 오늘을 제외한 5분봉을 요청합니다. 데이터를 제공하는 사이트의 이용 조건과 재배포 권한을 확인하세요. 새로 수집한 문서의 수신일은 수집 당일이므로 이전 날짜의 가격에 소급 적용하지 않습니다. 이전 기간에는 당시 수신 기록이 있는 별도 자료를 사용합니다. 수집 실패 시 완료 명세가 생기지 않습니다. 원인을 확인하고 다른 이름으로 재시도하세요.

### 입력 규격

| 자료 | 규격 |
|---|---|
| days | 실제 거래일의 오름차순 YYYYMMDD 문자열 |
| codes, sectors | 길이가 같은 유니코드 문자열 배열. 6자리 종목 코드의 선행 0을 유지 |
| bars | 거래일 × 종목 × 72 × 5. 09시부터 14시 55분까지 KST 기준 시가·고가·저가·종가·거래량. 전부 0인 봉만 결측 처리 |
| 문서 CSV | code,doc_id,published,received,kind,text,family. UTF-8, 날짜는 YYYYMMDD. family는 한 사건의 정정·수정 기사를 묶는 고유 ID |
| 학습 CSV | 문서 CSV에 target 열 추가. [예제](examples/labels.csv)와 [작업별 정답 목록](src/alphacue/evidence.py) 참조 |

모집단은 직전 20일 거래대금 평균 30억 원 이상인 상위 150개로 제한합니다. 5분 종가와 거래량의 곱을 합산한 근삿값입니다. 동종주가 본인 외 세 종목 이상인 표본으로 이틀의 간격을 두고 회귀를 학습합니다. 최소 10일, 200개 표본 및 두 클래스가 필요합니다. 합성 예제는 스크리닝을 생략합니다.

![30분 수익률](equations/return.svg)
![학습 정답](equations/label.svg)
![로지스틱 회귀 확률](equations/score.svg)

## 개인 연구 장비에서만 실행하는 모델 학습

학습 경로는 Windows의 지정된 프로젝트 루트, 그 안의 .venv, NVIDIA TITAN RTX를 확인합니다. 기존 GPU 잠금을 공유하고 여유 메모리 15,500 MiB 이상, 사용률 70% 이하를 요구합니다. [실행 전 검사](src/alphacue/device.py)와 [가중치·토크나이저 해시](src/alphacue/assets.toml)를 확인하세요. CPU 데모는 다른 경로에서도 실행할 수 있습니다.

아래 설치는 해당 장비의 빈 전용 환경에서만 사용합니다. 기존 패키지와 모델이 있는 경우 설치 단계는 건너뜁니다. PyTorch 2.8.0 CUDA 12.6의 Windows CPython 3.13 휠을 사용합니다.

```powershell
& $py -m pip install --target local/D03/packages --extra-index-url https://download.pytorch.org/whl/cu126 torch==2.8.0+cu126 -r requirements-reader.txt
& $py -m pip install --target local/D04 --no-deps -r requirements-judge.txt
& $py -B -m alphacue fetch-model D03
& $py -B -m alphacue fetch-model D04
```

실제 검수한 `data/reviewed.csv`를 준비합니다. 학습과 평가 구간은 수신일을 기준으로 나눕니다. 같은 이벤트 묶음이 양쪽에 걸치거나 ID, 본문, 프롬프트가 중복되면 중단합니다.

```powershell
& $py -B -m alphacue prepare reader01 reviewed 20261030
& $py -B -m alphacue train-reader reader01 --model D03
& $py -B -m alphacue classify experiment01 study reader01
& $py -B -m alphacue backtest experiment01 20261102
```

날짜 인자는 예시입니다. 시작일은 스냅샷에 존재하고 충분한 이전 거래일이 있어야 합니다. 7B 분류와 9B 판단은 다른 프로세스에서 실행합니다. 기존 D03 어댑터는 `classify`의 마지막 인자로 `original`을 지정합니다. 과거 어댑터는 이전 라벨 체계로 학습했으므로 신설 분류의 정확도는 별도 평가가 필요합니다. D04 비교용 어댑터 학습에도 공통 학습기를 사용할 수 있지만 기본 판단 모델은 9B 기본형입니다.

4비트 기반 모델을 고정한 뒤 q_proj, v_proj에 랭크 8의 LoRA를 붙입니다. 허용된 선택지의 토큰 손실로 한 번 학습합니다. `artifacts/runs/<실행명>` 안에 학습 명세, 평가 내역, 어댑터, 판정 기록과 비교 결과가 분리됩니다. 실행 이름은 재사용하지 않습니다.

![선택지 손실](equations/loss.svg)
![9B 삼각 연산](equations/inverse.svg)

## 검증과 개발

```powershell
& $py -m pip install -r requirements-dev.txt
& $py -B -m unittest discover -s tests/unit
& $py -O -B -m unittest discover -s tests/unit
& $py -m ruff check src/alphacue tests/unit
& $py -m ruff format --check src/alphacue tests/unit
& $py -m mypy
```

기존 연구 장비에서만 `& $py -B -m alphacue audit`로 D06 원장과 대조할 수 있습니다. [검증 방법과 해석](docs/validation-release.md)을 참고하세요.

## 모의주문 연결

[주문 어댑터](src/alphacue/paper.py)는 키움 [매수](https://openapi.kiwoom.com/m/guide/apiguide/13/kt10000) 및 [매도](https://openapi.kiwoom.com/m/guide/apiguide/13/kt10001) 규격의 KRX 지정가 주문만 지원합니다. 모의투자 호스트가 고정되어 있습니다. 확인되지 않은 전송은 SQLite에 UNKNOWN으로 남겨 재전송을 막습니다. 주문번호를 받은 뒤에도 체결로 간주하지 않습니다. 계좌별로 동일한 장부 이름을 계속 사용하고 외부 체결 확인 결과를 `reconcile`로 반영해야 합니다. 대회용 계정 인증, 실시간 시세, 체결 조회는 운영 환경에 맞게 연결해야 합니다.
