# 로컬 실험 재현 안내

실행 위치는 이 저장소의 `hackathon_24h`다. 다른 에디션과 모델·캐시·데이터를 공유하지 않는다. 기존 실험 ID는 새 수집이나 재학습에 사용하지 않는다. 원문·계좌·모델 파일과 상세 결과는 이 PC의 Git 제외 경로에 저장된다.

## 저장 응답 검증

아래 모듈은 네트워크, GPU 추론, 재학습, 증권 주문 없이 같은 원본과 판단 기록을 검사한다. 결과 파일이 존재하면 다시 계산한 결과와 비교한다.

```powershell
.\.venv\Scripts\python.exe -B -m q7eval.test
.\.venv\Scripts\python.exe -B -m q7eval.result
.\.venv\Scripts\python.exe -B -m q7eval.order D03
.\.venv\Scripts\python.exe -B -m q7eval.robust D03
.\.venv\Scripts\python.exe -B -m q7eval.nine_test
.\.venv\Scripts\python.exe -B -m q7eval.nine_result
.\.venv\Scripts\python.exe -B -m q7eval.order D04
.\.venv\Scripts\python.exe -B -m q7eval.robust D04
.\.venv\Scripts\python.exe -B -m q7eval.compare
```

## 데이터와 모델 경로

| 위치 | 내용 |
|---|---|
| data/D03, data/D03_policy | 원문 텍스트·URL·출처·회수 시각·해시 |
| artifacts/experiments/D03 | 7B 실행 기록과 두 모델의 공통 train.json, test.json, inputs.json, manifest.json, probe_inputs.json |
| artifacts/experiments/D04 | 9B 실행 기록과 두 실험 종합 화면 |
| artifacts/models/D03_base, D04_base | 공개 NF4 가중치, 토크나이저, 모델 설정 |
| artifacts/models/D03_adapter, D04_adapter | 학습한 PEFT 어댑터, 모델별 adapter_model.safetensors |
| local/D03/packages, local/D04 | 이 에디션 전용 GPU 의존성 및 임시 저장소 |

두 실험 폴더에서 trained.json은 실제 손실 이력·학습 파라미터 수·최대 할당 메모리·어댑터 해시를 담는다. base.jsonl과 lora.jsonl은 선택지별 로짓, 출력 문자와 지연을 담는다. result.json은 판단·통계, accounts.json은 체결과 일별 계좌, robust.json은 최대 이익 거래 제외 재생, probe.json은 보조 문서 시험이다.

## 최초 실행의 구성

- [7B 다운로드](../q7/download.py), [9B 다운로드](../q9/download.py)는 특정 리비전과 모델 SHA-256을 고정했다. Python 3.13 기반의 기존 가상환경에 격리된 라이브러리 경로를 추가했다. PyTorch 2.8.0+cu126을 사용했다. 7B는 Transformers 4.57.3, PEFT 0.18.0, bitsandbytes 0.48.2, 9B는 Transformers 5.5.4, PEFT 0.19.1, bitsandbytes 0.49.2를 사용했다.
- [원문 수집](../q7/sources.py) 뒤 [데이터 준비](../q7/prepare.py)에서 표본과 시각을 잠갔다. [기존 D01 입력](D01_protocol_ko.md)도 필요하다. [정책뉴스](../q7eval/policy.py)는 보조 시험에 사용했다.
- [7B 학습](../q7/train.py)은 `q7.train`, [7B 보조 시험](../q7eval/probe.py)은 `q7eval.probe`다. 9B는 `q9.train`을 단독으로 실행하면 이 GPU에서 정밀도 문제가 생긴다. [최종 9B 실행기](../q7eval/train9.py)인 `q7eval.train9`가 [학습 루프](../q9/train.py)를 호출한다. 실행기는 GPU 점유와 파일 잠금을 확인한다. 저장된 어댑터가 있으면 다시 훈련하지 않는다.
- 이번 실행은 같은 프로젝트 내의 탐색 연구다. 다른 PC에서 가중치만 받아서는 재현되지 않는다. 과거 시점 복원에 필요한 기존 원문과 분봉 스냅샷을 보존해야 한다.
