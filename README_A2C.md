# 리밋 홀덤 n-step A2C

월요일 설명·비교 실험용으로 기존 환경과 정책망을 재사용한 NumPy 구현입니다.
Stable-Baselines3를 직접 호출하지 않습니다. PPO의 이름만 바꾼 구현도 아닙니다.

## 확인한 새 PR

- PR #3: 검증된 같은 유형 자기대결·새 A/B/C/D 정의 및 리밋 본실험 결과.
- PR #4: NumPy Adam 공통 함수와 PPO 구현. PPO 클리핑/반복 epoch는 A2C에 사용하지 않음.
- PR #5 (`293a9af`): 사전학습→자기대결 실행기. 정보 인코딩·보상 배분·짝지은 평가·CSV 함수를 재사용.
  이 브랜치의 기존 curriculum unittest 4개와 엔진 self-test도 실행 통과.
- PR #6 (`5ece5a`): 노리밋 V4. 338 입력·8 행동·RuleBot 사전학습 등 조건이 달라 이 실험에 병합하지 않음.

PR #5 위에 새 파일을 추가합니다. 기존 학습 코드/게임/결과/HTML은 변경하지 않습니다.
기본은 PR #3과 맞춘 **사전학습 0판 + 자기대결 100,000판**입니다.
`--warmup 20000`이면 #5의 20:80 과정도 실행할 수 있지만 별도 실험으로 기록합니다.

| 유형 | Actor/Critic 쌍 수 | 보상 | 팀원 카드 |
|---|---:|---|---|
| A | 독립 3쌍 | 개인 손익 / BB | X |
| B | 독립 3쌍 | 개인 손익 / BB | O |
| C | 공유 1쌍 | 팀 손익 / (3 × BB) | X |
| D | 공유 1쌍 | 팀 손익 / (3 × BB) | O |

Actor와 Critic은 같은 **허용 관측값**을 봅니다. B/D만 팀원 패를 봅니다.
중앙 Critic이나 MAPPO가 아니며, 미래 카드·상대 패는 사용하지 않습니다.
C/D는 세 좌석에서 하나의 정책/가치 모델을 재사용하며 별도 감독망은 없습니다.

## 배우는 원리

Actor: 259 → tanh 32 → 행동 확률 3개(폴드, 체크/콜, 리밋 레이즈).
Critic: 별도 259 → tanh 32 → 상황 가치 V 1개. Actor에는 Critic 출력이 입력되지 않습니다.

각 선수의 행동 순서만 하나의 궤적으로 취급합니다. n=5, gamma=1이 기본입니다.
여기서 5단계는 다섯 판이 아니라 다섯 번의 자기 의사결정입니다.
5단계 안에 판이 끝나면 실제 종료 보상, 끝나지 않으면 5번째 다음 **자기 의사결정 관측**의 V를 사용합니다.
중간 보상은 0이고 마지막 자기 행동 뒤에 최종 칩 손익이 정산됩니다.
폴드한 선수도 이후 의사결정이 없으므로 마지막 자기 행동을 terminal로 처리합니다.
선수별로 target을 계산한 후 공유 모델의 자료를 합쳐 다른 선수/다른 판으로 bootstrap하지 않습니다.

`target = r_t + gamma*r_(t+1) + ... + gamma^n*V(s_(t+n))`

판이 먼저 끝나면 bootstrap은 0으로 제거하고 실제 마지막 보상까지만 합산합니다.
`advantage = target - V(s_t)`

- Actor는 `advantage × log π(action | observation) + 0.01 × entropy`의 평균을 높입니다.
- Actor 미분에서 advantage는 상수로 취급(stop-gradient)합니다.
- Critic은 `0.5 × (target - V)^2`의 평균을 줄이며 value coefficient는 0.5입니다.
- 128판의 새 경험을 모아 **한 번** 갱신하고 버립니다. replay buffer/다중 epoch/PPO ratio clip 없음.
- Adam 학습률 0.001, Actor와 Critic 각각 gradient norm 최대 5.
- 매 1,024판 상대를 같은 유형의 최신 모델로 복사하고 그 사이에는 상대 고정.

엔진이 완성된 한 판의 기록을 돌려주는 API이므로 실제 업데이트는 완성된 판 배치 후에 일어납니다.
그 안에서 n-step bootstrap target을 사용한다는 의미이며, 매 베팅 직후 실시간 업데이트하는 구현은 아닙니다.
고전 A2C의 동기식 on-policy n-step Actor-Critic 원리를 사용하되 독립 환경 병렬 rollout 대신 완성된 손패 배치를 사용합니다.

## 실행

```bash
python -m pip install numpy
python -m unittest -v test_a2c test_curriculum
python holdem_marl.py --self-test
python holdem_a2c.py --train 2048 --eval 128 --seeds 42 43 --curve-interval 512 --curve-eval 32 --out a2c_results/smoke_new
python holdem_a2c.py --train 100000 --eval 5000 --seeds 42 43 44 45 46 --out a2c_results/full_new
```

출력 경로는 매번 새 폴더를 사용합니다. 기존 폴더가 있으면 중단합니다.
학습 재개는 구현하지 않았습니다. checkpoint JSON은 Actor/Critic 파라미터와 조건을 저장하지만 optimizer/RNG 상태는 없습니다.
기본 본실험은 5시드 × 4유형 × 10만 판 = 200만 학습판입니다. 수렴을 보장하는 횟수가 아닙니다.

## 평가·행동 분석

- 학습 중 약 2만 판 간격으로 고정 초기 동종 모델, 무작위 봇, 항상 체크/콜 봇과 평가.
  평가가 optimizer batch를 쪼개지 않도록 실제 기록 시점은 다음 배치 끝(예: 20,096판)으로 맞춥니다.
- 중간 평가 seed=3000000000, 방향별 256판. 최종 평가 seed=2000000000, 방향별 5000판.
  두 평가 스트림과 학습 스트림은 분리합니다. 중간 평가로 모델을 선택하거나 학습률을 바꾸지 않습니다.
- 각 배분에서 양쪽 팀을 바꾸어 평가. 무작위 행동은 별도로 추첨. 역방향 표 칸은 동일 대결의 반대 손익이며 독립 표본 아님.
- 최종 체크포인트를 다시 불러와 학습 전후 진단과 4×4 대결. mean ± std는 **학습 시드 간 표본 표준편차**입니다.
- 상태별 행동 기록은 street, 콜 비용 유무, 프리플랍 페어/비페어, 공개된 카드로 만든 족보 범주로 구분합니다.
  이는 분석용 라벨이며 Actor 입력에 임의의 패 강도 점수를 추가하지 않습니다. 승률/equity 라벨도 아닙니다.
- 행동 횟수와 그 행동이 합법적이었던 기회 수를 함께 저장합니다.
- 최초 기준 상대 평가의 관측 최대 256개를 고정 probe로 보존하고, 같은 관측에서 masked entropy를 매번 계산합니다.
  실제 경기 중 평균 entropy와 구분합니다. probe는 독립의 대표성 있는 전체 포커 표본이 아니므로 경고 지표로만 사용합니다.

출력:

- `train_<seed>_<type>.csv`: Actor/Critic 손실·가중치 변화·entropy·상대 스냅샷 시점.
- `learning_curves.csv`: 중간 고정 상대 점수와 fixed-probe entropy.
- `behavior.csv`: 중간·최종 평가 상황별 행동 횟수/합법 기회 수.
- `diagnostics.csv`: 최종 평가 카드에서 학습 전후 고정 상대 성과.
- `matches.csv`, `matrix_summary.csv`: 4×4 전체 팀 BB/100과 시드 통계.
- `policy_<seed>.json`, `checkpoint_*.json`: Actor/Critic과 실험 설정. `load_policy(path)`로 복원.
- `probes_*.npz`: probe의 모델 슬롯·관측·마스크. 학습에 재사용하지 않습니다.

## 설명할 때 구분할 점

REINFORCE와 Actor 구조·게임·자기대결/최종 평가 조건은 맞출 수 있지만,
A2C에는 Critic·n-step target·entropy bonus·전이 수 정규화가 추가되어 차이가 알고리즘 구현 묶음 전체에 해당합니다.
Critic 하나만의 인과 효과로 해석하지 않습니다. Critic은 운을 정확히 제거하는 정답 기계가 아닙니다.
고정 상대 점수 향상, 여러 시드, 상황별 행동을 함께 확인합니다. 자기대결 50%/대각선 0만으로 성공 판정하지 않습니다.
엔트로피가 높다고 좋은 전략이라는 뜻도 아닙니다. 정확한 Exploitability는 계산하지 않습니다.
노리밋 V4 결과와는 게임/입력/행동/학습 상대가 달라 직접 알고리즘 우열을 비교할 수 없습니다.

참고: https://github.com/openai/baselines/blob/master/baselines/a2c/a2c.py
및 https://stable-baselines3.readthedocs.io/en/master/modules/a2c.html

## 완료한 본실험

시드 42–46 × 유형별 10만 판 학습·최종 방향별 5000판 평가를 완료했습니다.
[결과와 한계](a2c_validation/full_5seeds/RESULTS.md)에 학습 곡선, 행동 요약, REINFORCE 비교를 정리했습니다.
그래프를 다시 만들려면 선택 의존성 `python -m pip install matplotlib` 설치 후
`python plot_a2c.py a2c_validation/full_5seeds`를 실행합니다.
