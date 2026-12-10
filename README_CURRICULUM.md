# 무작위 사전학습 → 동일 유형 자기대결 (Curriculum)

기존 V3·PPO 및 자기대결 실험과 구분되는 별도 실행기입니다. 기반은 PR #4의 PPO 브랜치이며 기존 엔진, 학습기, 모델 및 HTML은 변경하지 않습니다. 연구용 가상 칩 환경입니다.

| 유형 | 정책망 | 보상 | 팀원 카드 |
|---|---|---|---|
| A | 독립 3개 | 개인 손익 / BB | X |
| B | 독립 3개 | 개인 손익 / BB | O |
| C | 공유 1개 | 팀 손익 / (3 × BB) | X |
| D | 공유 1개 | 팀 손익 / (3 × BB) | O |

B의 정의는 PR #3과 같고 PR #2/#4의 B와 다릅니다. C/D는 별도 감독망이 아니라 단일 정책망을 세 좌석에서 재사용합니다. B/D에만 팀원 카드(폴드한 팀원 포함)를 제공하며 상대 카드 및 미래 공용 카드는 제공하지 않습니다.

## 학습 방식

- 단계 1: 모든 유형이 고정 무작위 행동 팀과 각각 학습합니다.
- 단계 2: **단계 1에서 학습한 동일 모델 및 옵티마이저 상태를 유지**합니다. 자기 유형의 최신 복제본을 상대하고 상대만 고정합니다. 기본 128판마다 학습 팀을 업데이트하고 1,024판마다 상대를 교체합니다. 단계 경계에서는 부분 배치로 업데이트한 후 상대를 바꿉니다.
- 기본 모델별 총 100,000판 = 무작위 20,000판 + 동일 유형 자기대결 80,000판. 비율은 제안값이며 옵션으로 변경 가능합니다.
- PPO-Clip(기본) 또는 REINFORCE를 선택합니다. 기존 NumPy 259→32→3 정책망, Adam 및 합법 행동 마스크 재사용. PPO는 별도 critic, clip 0.2, 4 epoch, minibatch 512를 재사용합니다.
- 같은 초기화·카드 시드, 학습량 및 갱신 간격을 적용합니다. 행동 정책의 차이로 실제 경험은 달라집니다.

## 실행 (Windows PowerShell)

```powershell
git fetch origin
git switch feat/curriculum-personal-sharing
python -m pip install numpy
python -m unittest -v test_curriculum
python holdem_marl.py --self-test

# 소규모 작동 확인
python holdem_curriculum.py --algorithm ppo --train 256 --warmup 64 --eval 32 --batch-size 32 --snapshot-interval 128 --seeds 42 --out curriculum_results/ppo_smoke

# 본실험 예시: 5시드, 총 200만 학습판
python holdem_curriculum.py --algorithm ppo --train 100000 --warmup 20000 --eval 5000 --seeds 42 43 44 45 46 --out curriculum_results/ppo_full

# 동일 조건 REINFORCE 비교
python holdem_curriculum.py --algorithm reinforce --train 100000 --warmup 20000 --eval 5000 --seeds 42 43 44 45 46 --out curriculum_results/reinforce_full
```

출력 폴더가 이미 있으면 중단합니다. 자동 중단 재개는 지원하지 않습니다. 기존 V3 관전 HTML과 호환되지 않는 별도 정책 형식이며 HTML 연동은 포함하지 않습니다. PPO 저장 정책은 추론용 actor 가중치만 포함하므로 critic/optimizer를 복구하는 재개용 파일은 아닙니다.

## 결과 및 해석

- `train_<seed>_<type>.csv`: 단계, 배치 판수, 손익, actor 가중치 변화량, 상대 스냅샷 교체 시점.
- `diagnostics.csv`: 학습 전 / 무작위 사전학습 후 / 최종의 고정 초기 동종 상대, 무작위 상대, 공통 초기 A 상대 평가.
- `matches.csv`, `matrix_summary.csv`: 최종 모델의 전체 대결표 및 학습 시드 간 평균/표본 표준편차. 각 대결에서 동일 카드 배분으로 두 방향 평가; 역방향은 별도 표본이 아님. 대각선은 실력 지표가 아님.
- `settings.json`, `policy_<seed>.json`: 실험 조건과 추론용 가중치. 학습 시드와 평가 카드 스트림은 분리합니다.

본실험 판수와 사전학습 비율은 검토용 기본값입니다. 자기대결의 상대는 유형마다 다르고 A/B와 C/D는 보상·정책 공유 구조·모델 수가 함께 바뀝니다. 따라서 중앙 구조의 단독 효과나 curriculum의 효과를 확정하려면 **동일한 새 A/B/C/D 정의**에서 Random-only / Self-play-only / Curriculum 및 동일 알고리즘 비교가 필요합니다. 최종 성능은 여러 학습 시드와 강한 공통 상대에서 검증해야 합니다.
