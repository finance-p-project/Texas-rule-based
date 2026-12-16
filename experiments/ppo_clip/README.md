# PPO-Clip: 3 대 3 팀 홀덤 자기대결 및 추가 학습 실험

기존 PPO 제안(#4)을 새로운 A/B/C/D 정의(#3, #5)와 연결하고, 자기대결 이후 동일 학습 상태에서 두 종류의 추가 학습을 비교한 독립 실행 실험입니다. 2026-12-12에 실제로 실행한 코드와 결과를 공유합니다. 기존 루트 게임 엔진, 다른 팀원의 브랜치, PR은 수정하지 않습니다.

## 연구 질문과 비교군

각자의 이익을 추구하는 에이전트와 팀 전체 이익을 추구하는 에이전트가 3 대 3 가상 칩 홀덤에서 어떻게 학습하는지를 비교합니다.

| 유형 | 보상 목적 | 팀원 카드 공유 | Actor/Critic 구성 |
|---|---|---|---|
| A | 개인 손익 | X | 선수별 독립 3쌍 |
| B | 개인 손익 | O | 선수별 독립 3쌍 |
| C | 팀 전체 손익 | X | 3명이 공통 1쌍을 공유 |
| D | 팀 전체 손익 | O | 3명이 공통 1쌍을 공유 |

팀 보상 = 팀 3명 순손익 합계 / (3 × BB). 팀 인원은 고정이므로 합계와 평균을 최대화한다는 목표는 같다. 각 개인의 이익을 균등하게 만드는 보상이 아니다. C/D는 별도의 감독이 지시하는 구조가 아닌 **정책 파라미터 공유** 방식이다. 카드 공유에 접은 팀원의 카드도 포함한다. 상대의 비공개 카드와 미래 공용 카드는 입력하지 않는다.

A–B, C–D는 카드 공유 효과를 비교한다. A/B와 C/D 사이에는 보상 목적뿐 아니라 정책망 공유 구조도 바뀌므로 보상 효과만 독립적으로 식별하지는 못한다.

## PPO-Clip 구현

- 고정 리밋 Texas Hold'em: 6명, 3명씩 두 팀, 52장, 초기 100칩, 블라인드 1/2칩. 폴드·체크/콜·베트/레이즈 중 합법 행동만 선택.
- 관측 259차원: 본인 카드 52, 공용 카드 52, 베팅 단계 4, 테이블 5, 선수별 공개 정보 42, 조건부 팀원 카드 104.
- Actor 259→32→3, Critic 259→32→1, NumPy 구현. 정책은 확률적으로 행동한다.
- 한 판의 최종 보상 R을 기록하고, Critic의 추정 가치 V를 뺀 Advantage를 배치 내 정규화한다.
- PPO-Clip 목적함수: min(r × A, clip(r, 0.8, 1.2) × A). r은 새 정책의 선택 행동 확률 / 이전 정책의 확률이다. 클리핑은 실제 확률 자체의 강제 상·하한은 아니다.
- Critic은 몬테카를로 최종 보상 예측 오차를 줄인다. GAE, n-step, 엔트로피 보너스는 사용하지 않았다.
- 128핸드 경험마다 업데이트, 4 epochs, 최대 512개의 행동 기록씩 미니배치, Adam 학습률 0.001.

## 실험 설계

| 조건 | 기본 학습 | 추가 학습 | 최종 누적 판수/유형/시드 |
|---|---|---|---:|
| base | 동일 유형 최신 고정 복사본과 자기대결 100,000판 (1,024판마다 복사본 갱신) | 없음 | 100,000 |
| extra_self | 동일한 base 체크포인트에서 분기 | 해당 유형의 100,000판 고정 모델과 50,000판 | 150,000 |
| extra_mix | 동일한 base 체크포인트에서 분기 | 해당 시드의 A/B/C/D 100,000판 고정 모델을 각각 12,500판 상대 | 150,000 |

두 추가 학습은 Actor, Critic, Adam 상태, 미니배치 RNG까지 동일한 저장 상태에서 독립적으로 출발한다. 동일한 카드·행동 시드 스트림과 학습 예산을 사용하며, 상대는 양쪽 모두 고정한다. 혼합 상대는 네 판 단위로 순서를 무작위화해 균등하게 만난다.

시드 42–46 × 유형 4개, 총 4,000,000 학습판. 평가(2,195,040판)까지 총 6,195,040판이다. 완료 시간 약 5,034초(맥북 사용자 실행).

## 실행 (Python 3.10 이상)

저장소의 해당 브랜치를 체크아웃한 후 이 폴더에서 실행한다. 아래 결과 경로 `runs/`는 새로 생성하며 커밋된 측정값을 덮어쓰지 않는다.

```bash
cd experiments/ppo_clip
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python holdem_marl.py --self-test
python -m unittest -v test_curriculum test_ppo test_experiments
```

처음 짧은 실행:

```bash
python run_experiments.py --base 256 --extra 128 --eval 32 --reference-eval 32 --seeds 42 43 --curve-interval 128 --curve-eval 16 --out runs/smoke
python plot_experiments.py runs/smoke
```

실제 본실험 재현:

```bash
python run_experiments.py --base 100000 --extra 50000 --seeds 42 43 44 45 46 --out runs/ppo_full
python plot_experiments.py runs/ppo_full
```

Windows PowerShell에서는 `py -3 -m venv .venv` 로 환경을 생성하고 이후 `python` 대신 `.\.venv\Scripts\python.exe` 를 사용해도 된다. 같은 조건/경로로 재실행하면 완료된 단계·시드를 건너뛴다. 미완료 배치부터 재개하는 기능은 아니다. [상세 실행 안내](PPO_Advanced_Guide_KO.md).

## 결과 및 분석

[전체 결과 설명](RESULTS.md), [실험 설정](results_20261212/settings.json), [종합 순위](results_20261212/rankings_all.csv), [공통 참조 상대 결과](results_20261212/reference_comparison.csv), [추가 학습 개선량](results_20261212/improvement.csv).

![학습 조건별 점수 비교](results_20261212/figures/experiment_comparison.png)

![동일 참조 상대 대비 추가 학습 효과](results_20261212/figures/improvement.png)

그래프와 분석 자료는 이번에 실제 실행한 결과에서 그대로 가져왔다. 각 단계별 `full_tables.zip`에는 본실험에서 생성한 전체 CSV(시드별 상세 학습 트레이스, 행동, 고정 관측 확률, 대결, 평가 포함)와 평가 시간 JSON이 있다. 쉽게 확인할 주요 CSV는 저장소에서 직접 열 수 있게 함께 보관했다. 가중치/Adam 체크포인트 NPZ 및 정책 JSON은 용량이 큰 생성물이라 이 코드 PR에는 포함하지 않았으며, 위 명령으로 생성할 수 있다. 실제 본실험의 결과를 별도로 보존하며 테스트 실행 결과를 혼입하지 않았다.

## 코드 지도

- `holdem_marl.py`: 게임 엔진의 카드 배분, 베팅 및 칩 정산
- `holdem_reinforce.py`: 259차원 관측 및 행동 확률, 공통 정책 함수
- `holdem_curriculum.py`: 비교군과 보상, 기본 자기대결, 평가 및 저장/복원
- `holdem_ppo.py`: **PPO-Clip Actor/Critic, Advantage, 클리핑 및 Adam 업데이트**
- `run_experiments.py`: 세 실험, 체크포인트, 균등 혼합 상대 샘플링, 동일 참조 상대 평가, 결과표
- `run_ppo.py`: 기반 PPO 실행기 및 측정 함수
- `plot_experiments.py`, `plot_results.py`: 결과 시각화
- `test_*.py`: 게임/보상/관측, PPO 수치 미분, Actor/Critic 학습, 저장/복구, 상대 균형 및 결과 재개 검사

기반 코드: PR #4 커밋 `5bc8949da001fc9308a55f65ae25fdfe622ce4ac`, PR #5 커밋 `293a9afa9c283e17bac5c16deea3382031b9cb9b`. PPO 원 논문: [Schulman et al., 2017](https://arxiv.org/abs/1707.06347).
