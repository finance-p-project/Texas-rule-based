# 3 대 3 팀 포커 — PPO-Clip 추가 학습 실험 실행 가이드

## 0. 이번에 달라진 점

지난 PPO 패키지에 두 가지 추가 학습과 전후 비교 기능을 넣은 독립 실행 버전입니다. 기존 GitHub PR의 코드를 기반으로 하며, GitHub에 직접 올리거나 기존 폴더를 덮어쓰지 않았습니다.

우리 연구의 목적은 에이전트가 추구하는 보상과 정보 공유 조건이 전략과 팀 성과에 어떤 영향을 주는지 비교하는 것입니다. PPO-Clip은 학습 알고리즘이고, 자기대결과 혼합 상대 학습은 경험을 얻는 방식입니다.

| 유형 | Actor/Critic 구성 | 보상 | 팀원 비공개 카드 |
|---|---|---|---|
| A | 세 명이 독립적인 정책망·가치망 3쌍 | 개인 칩 순손익 | 안 봄 |
| B | 세 명이 독립적인 정책망·가치망 3쌍 | 개인 칩 순손익 | 봄 |
| C | 세 명이 정책망·가치망 1쌍 공유 | 팀원 평균 칩 순손익 | 안 봄 |
| D | 세 명이 정책망·가치망 1쌍 공유 | 팀원 평균 칩 순손익 | 봄 |

B와 D는 접은 팀원의 비공개 카드도 볼 수 있습니다. 어느 유형도 상대의 비공개 카드나 아직 공개되지 않은 공용 카드를 볼 수 없습니다. A–B, C–D는 카드 공유 효과를 비교합니다. A/B와 C/D는 보상뿐 아니라 정책 공유 여부까지 함께 바뀌므로 보상의 효과만 분리했다고 말할 수 없습니다.

### 이번 실험 세 가지

| 실험 폴더 | 초기 학습 | 추가 학습 | 유형별 시드당 누적 판수 |
|---|---|---|---:|
| base | 같은 유형의 최근 복사본과 자기대결 100,000판 | 없음 | 100,000 |
| extra_self | 같은 100,000판 모델에서 출발 | 100,000판 시점의 같은 유형 고정 모델과 50,000판 | 150,000 |
| extra_mix | 같은 100,000판 모델에서 출발 | 100,000판 시점의 A, B, C, D 고정 모델과 50,000판 | 150,000 |

1. base는 A vs A, B vs B, C vs C, D vs D로 학습합니다. 처음 상대는 초기 모델의 복사본입니다. 매 1,024판마다 같은 유형의 새로운 복사본으로 바뀝니다. 내 팀은 매 128판마다 PPO로 학습합니다.
2. 각 시드의 A, B, C, D 100,000판 시점을 저장합니다. 두 추가 실험이 같은 출발점에 서도록 Actor/Critic 가중치뿐 아니라 Adam 옵티마이저와 미니배치 난수 상태까지 저장합니다.
3. extra_self는 100,000판 모델을 이어 학습합니다. 상대는 그 시드의 100,000판 시점 **같은 유형** 복사본이며 50,000판 끝까지 고정됩니다.
4. extra_mix도 똑같은 100,000판 모델에서 따로 출발합니다. 같은 시드의 A/B/C/D 고정 모델을 네 판 단위로 무작위 순서로 섞어 만나므로 각 유형과 정확히 12,500판 대결합니다.
5. 두 추가 실험은 카드·행동 난수 시드의 순서, PPO 설정, 출발점, 판수가 같습니다. 상대도 양쪽 모두 고정되어 있으므로 상대 유형 다양화의 효과를 비교하기 적합합니다.

주의: extra_mix는 extra_self에서 이어지는 제3단계가 아닙니다! base에서 두 갈래로 나뉩니다. 그리고 extra_self에서도 기본 자기대결과 달리 상대를 추가 단계 동안 고정하여 extra_mix와 통제 조건을 맞췄습니다. 따라서 base–extra_self는 이 고정 자기대결 추가 훈련의 효과이고, extra_self–extra_mix는 고정 상대 집합의 다양화 효과입니다. 어떤 순위가 나오든 그대로 보고합니다.

## 1. 다운로드하고 VS Code 열기 (맥 기준)

1. 새 ZIP 파일 PPO_Poker_Advanced.zip을 다운로드합니다.
2. Finder(파란 얼굴 아이콘)를 엽니다. 왼쪽에서 '다운로드'를 누릅니다.
3. ZIP을 더블클릭합니다. PPO_Poker_Advanced라는 폴더가 생깁니다.
4. 그 폴더 안에 run_experiments.py, plot_experiments.py, requirements.txt, 이 안내 파일이 있는지 확인합니다.
5. VS Code를 실행합니다. 상단 메뉴에서 File → Open Folder… (파일 → 폴더 열기)를 클릭합니다.
6. 다운로드 폴더로 가서 PPO_Poker_Advanced **폴더 자체**를 선택하고 Open(열기)을 누릅니다. 예전 PPO_Poker_Project 폴더가 아닙니다.
7. VS Code가 폴더를 신뢰할지 묻는다면, 지금 다운로드하여 검토할 이 프로젝트가 맞는지 확인하고 신뢰할 수 있는 경우 진행합니다.
8. 왼쪽 Explorer(탐색기)에서 run_experiments.py를 비롯한 파일 목록이 보이는지 확인합니다.
9. 상단 메뉴 Terminal → New Terminal(터미널 → 새 터미널)을 선택합니다.
10. 화면 아래에 터미널이 나타나면 그 안의 커서가 깜빡이는 곳에 이후 명령을 입력합니다. .py 파일 편집창에 명령어를 붙여 넣는 것이 아닙니다.

**코드 파일을 직접 수정하거나 내용을 옮겨 적을 필요가 없습니다.** 이 폴더에는 필요한 코드가 모두 들어 있습니다.

## 2. 파이썬 확인하기

아래쪽 터미널에 한 줄씩 입력하고 Enter를 누릅니다.

```bash
python3 --version
pwd
ls
```

- 첫 줄에서 Python 3.10 이상 버전이 보이면 됩니다.
- pwd는 현재 열려 있는 경로를 확인합니다.
- ls 목록에 run_experiments.py와 requirements.txt가 있어야 합니다.
- python3를 찾을 수 없다고 하면 [Python 공식 다운로드 페이지](https://www.python.org/downloads/)에서 설치한 뒤 VS Code를 다시 실행합니다.

## 3. 라이브러리 설치하기 (최초 한 번만)

아래 명령 세 줄을 차례대로 실행합니다. 각 명령이 끝나서 터미널 프롬프트가 다시 나오면 다음 줄로 넘어갑니다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

첫째 줄은 이 프로젝트 전용 파이썬 환경을 만듭니다. 둘째 줄은 그 환경을 켭니다. 왼쪽에 (.venv)가 보이면 정상입니다. 셋째 줄은 강화학습 숫자 계산과 그래프를 만드는 NumPy·Matplotlib을 설치합니다.

VS Code를 닫았다가 나중에 다시 열었다면 같은 폴더에서 Terminal → New Terminal을 누른 뒤 보통 다음 한 줄만 실행하면 됩니다.

```bash
source .venv/bin/activate
```

Windows PowerShell이라면 대신 아래를 실행하고, 이후의 모든 python 명령을 .\.venv\Scripts\python.exe로 바꾸어 실행합니다.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## 4. 코드 자체 검사하기

```bash
python holdem_marl.py --self-test
python -m unittest -v test_curriculum test_ppo test_experiments
```

- 첫 번째 줄의 마지막에는 Self-test passed가 나와야 합니다.
- 두 번째 줄은 11개 테스트를 수행합니다. 마지막에 Ran 11 tests, OK가 나오면 성공입니다.
- 중간에 소형 시험용 학습과 순위가 출력됩니다. 이것은 연구 결과가 아닙니다.
- 확인 항목: 게임 규칙·칩 보존, 카드 정보 조건, 보상, PPO 수식, Actor와 Critic 갱신, 저장·복구, 추가학습 양쪽에 동일하게 제공되는 난수 스트림, 정확히 균등한 상대 배분, 고정 상대 모델의 불변성, 결과 파일과 재실행.

## 5. 아주 짧은 테스트 학습 (먼저 해보기)

터미널에 아래 한 줄 전체를 붙여 넣고 Enter를 누릅니다.

```bash
python run_experiments.py --base 256 --extra 128 --eval 32 --reference-eval 32 --seeds 42 43 --curve-interval 128 --curve-eval 16 --out results/ppo_smoke
```

이 명령은 실험을 작게 줄여서 프로그램이 제대로 돌아가는지 확인합니다. 두 시드마다 A/B/C/D를 256판 기본 학습 후 복사해서 각각 128판씩 추가 학습합니다.

화면에 다음과 비슷한 문구가 나타나면 정상입니다.

```text
[base] Seed 42 | A | 0/256 cumulative hands
[base] Seed 42 | A | 256/256 cumulative hands
...
[extra_self] Seed 42 | A | 384/384 cumulative hands
...
[extra_mix] Seed 42 | A | 384/384 cumulative hands
...
Results saved: .../results/ppo_smoke
```

cumulative hands는 **누적 학습 판수**입니다. 384는 기본 256 + 추가 128이라는 뜻입니다.

마지막에 Results saved가 뜬 후 그래프를 생성합니다.

```bash
python plot_experiments.py results/ppo_smoke
```

왼쪽 탐색기의 results → ppo_smoke → figures 안의 그림을 클릭합니다. 짧은 테스트에서는 순위와 성과가 크게 흔들릴 수 있기 때문에 발표용 결과로 쓰지 않습니다.

## 6. 발표용 학습: 권장 본실험

본실험에서는 각 유형을 100,000판 기본 학습하고 두 갈래 각각 50,000판을 추가합니다. 시드 42, 43, 44, 45, 46으로 5번 독립 반복합니다.

### 한 번에 실행

```bash
python run_experiments.py --base 100000 --extra 50000 --seeds 42 43 44 45 46 --out results/ppo_full
```

다른 프로그램을 끄고 맥 전원을 연결한 상태에서 실행하는 것이 좋습니다. Mac에서 유휴 절전 방지를 원한다면 위 한 줄의 맨 앞에 caffeinate -i를 붙일 수 있습니다. 맥북을 닫으면 학습이 중단될 수 있으므로 덮개는 열어 둡니다.

### 기본 자기대결 결과를 먼저 보고 싶다면 (선택)

한 번에 실행하는 대신 먼저 아래 명령으로 base만 완료할 수도 있습니다.

```bash
python run_experiments.py --stage base --base 100000 --extra 50000 --seeds 42 43 44 45 46 --out results/ppo_full
```

완료된 후 같은 결과 폴더에 아래를 실행합니다. 이제 base는 다시 학습하지 않고 두 가지 추가 학습만 진행합니다.

```bash
python run_experiments.py --stage all --base 100000 --extra 50000 --seeds 42 43 44 45 46 --out results/ppo_full
```

같은 --out을 사용하면서 다른 숫자를 바꾸면 기존 결과와 섞이는 것을 막기 위해 프로그램이 중지합니다. 위 두 줄은 --stage만 다릅니다.

### 시간이 부족할 때는 예비 실험

```bash
python run_experiments.py --base 30000 --extra 15000 --eval 1000 --reference-eval 500 --seeds 42 43 44 --curve-interval 10000 --curve-eval 64 --out results/ppo_pilot
```

기본 3만 + 추가 각 1.5만 판, 시드 3개입니다. 72만 학습판 (= 4유형 × 3시드 × (3만 + 1.5만 + 1.5만)). 두 추가 실험 모두 4.5만 누적 판수입니다. 결과와 학습곡선을 본 뒤 시간이 충분하면 본실험을 실행합니다. 예비 실험을 본실험과 동일 조건으로 해석해서는 안 됩니다.

### 명령 숫자의 뜻

| 명령 옵션 | 의미 |
|---|---|
| --base 100000 | 각 유형·각 시드 기본 자기대결 판수 |
| --extra 50000 | 기본 모델에서 각각 독립적으로 이어가는 추가 학습 판수. 4의 배수여야 합니다. |
| --seeds 42 43 44 45 46 | 독립적인 모델 초기화·학습 환경 5번 반복 |
| --stage base / all | 기본만 실행 / 기본 및 두 추가 실험 실행 |
| --eval 5000 (기본값) | 최종 유형끼리 대결할 때 방향별 카드 배분 수 |
| --reference-eval 1000 (기본값) | 추가 학습 개선을 평가할 때 각 고정 참조 상대당 방향별 카드 배분 수 |
| --batch-size 128 | 128판의 경험을 모아 PPO 업데이트 |
| --snapshot-interval 1024 | base의 상대 모델 갱신 간격 |
| --lr .001 | 학습률 |
| --curve-interval 20000 | 중간 평가를 실행하는 기준 간격 |
| --curve-eval 128 | 중간 평가의 방향별 카드 배분 수 |
| --out results/ppo_full | 결과가 저장되는 폴더 |

본실험 학습판수는 유형별·시드당 기본 100,000 + 두 독립 추가 갈래 50,000 + 50,000 = 200,000판 분량입니다. 4유형 × 5시드 = 총 **400만 학습판**입니다. 저장된 각 추가 모델의 누적 학습량은 150,000판입니다. 최종 대결평가 150만 판, 동일 참조 상대 평가 48만 판, 중간평가까지 더해 약 620만 판 규모입니다. 컴퓨터에 따라 몇 시간이거나 그 이상 걸릴 수 있으므로 예비 실험 시간과 진행 로그를 바탕으로 판단합니다.

### 중간에 쉬고 싶다면

- Ctrl+C로 현재 실행을 중단합니다.
- 이후 같은 프로젝트 폴더의 터미널에서 .venv를 다시 켠 후, 동일한 명령어로 재실행합니다.
- 특정 실험·시드의 A~D 학습이 모두 완료되어 저장된 경우 해당 부분은 건너뜁니다. 평가도 시드별 완료 단위로 건너뜁니다.
- 완료되지 않은 실험·시드 부분만 다시 학습합니다. 진행 중인 개별 배치까지 복구하는 기능은 아닙니다.
- incomplete_로 시작하는 폴더가 있으면 중간에 멈춘 이전 작업입니다. 정상 완료 폴더와 혼동하지 마세요. 다시 실행하면 별도 작업 폴더에서 재개합니다.
- 같은 결과 폴더에 여러 터미널에서 동시에 실행하지 마세요.

## 7. 결과 그래프 생성

본실험 명령이 완료되면:

```bash
python plot_experiments.py results/ppo_full
```

예비 실험이라면:

```bash
python plot_experiments.py results/ppo_pilot
```

왼쪽에서 results → ppo_full → figures를 클릭합니다. 아래 그림이 핵심입니다.

| 파일 또는 폴더 | 보는 방법 |
|---|---|
| figures/experiment_comparison.png | 왼쪽: 같은 고정 참조 상대들에 대한 유형별 세 실험 점수. 오른쪽: 실험 내부 A~D 순위 점수. |
| figures/improvement.png | 기본 대비 추가 학습 개선량 및 혼합 상대 vs 같은 유형 추가 학습. 양수이면 같은 참조 상대에 대해 성과가 개선됐다는 뜻입니다. |
| figures/continuation_curves.png | 0~100,000판 기본 학습과 두 갈래 추가 학습의 초기 고정 상대 지표 변화. |
| base/figures, extra_self/figures, extra_mix/figures | 각 실험별 순위, 4×4 대결표, 학습 곡선. |

오차막대는 독립적인 학습 시드 사이의 **표본 표준편차(SD)** 입니다. 신뢰구간이나 유의확률이 아닙니다.

## 8. 결과를 어떤 순서로 해석해야 할까?

### 1번째 — rankings_all.csv

각 실험의 A, B, C, D가 나머지 유형 셋과 대결한 평균 BB/100(100판당 팀 순손익, 빅블라인드 단위)을 보여줍니다. type별 점수를 높은 순서대로 정렬한 결과가 각 실험의 rankings.csv에도 있습니다.

이 환경은 1 BB = 2칩입니다. 예를 들어 +20 BB/100은 평균 100판당 팀 전체가 +40칩을 얻었다는 뜻입니다.
실험 내부 상대 대결은 제로섬이며 네 팀 모두의 상대 순위 점수가 동시에 좋아질 수는 없습니다. 따라서 순위표만으로 학습량 증가가 모두에게 도움이 되었는지 판단하지 않습니다.

### 2번째 — reference_comparison.csv

세 실험의 같은 유형을 **공통 고정 참조 상대 집합**에 대결시킵니다. 다른 시드에서 독립적으로 기본 학습한 A/B/C/D 4개를 상대 집합으로 사용합니다. 예를 들어 시드 42의 기본·추가 모델은 시드 43의 기본 모델 4종을 상대합니다. 시드 46은 시드 42를 상대합니다. 이 참조 모델은 해당 학습자의 혼합 상대 학습에 등장했던 모델과 다른 시드이며, 평가용 카드와 행동 난수도 학습과 분리합니다. 단, 한 시드만 실험하면 같은 시드의 학습 상대를 다시 사용하므로 독립 상대 일반화라고 주장할 수 없습니다. 모든 평가 상대는 가중치를 업데이트하지 않습니다.

같은 참조 상대들을 평가하므로 '각 유형이 추가 학습 후 얼마나 더 잘해졌는지' 비교할 수 있습니다. 참조 모델은 전체 실험에서 완전히 별도의 전용 모델 집합이 아니라 다른 반복 학습의 기본 모델을 재사용한 구조입니다.

### 3번째 — improvement.csv

세 가지 비교가 나옵니다.

| comparison | 해석 |
|---|---|
| more_selfplay | extra_self − base: 같은 유형 고정 상대 추가 학습 후 개선량 |
| mixed_vs_base | extra_mix − base: 혼합 상대 추가 학습 후 개선량 |
| mixed_vs_equal_budget_selfplay | extra_mix − extra_self: 같은 추가 판수 조건에서 상대 다양화의 효과 |

예를 들어 D의 마지막 비교 점수가 +15라면 같은 참조 상대 기준 혼합 추가 학습한 D가 동일 유형 추가 학습한 D보다 100판당 15 BB 높은 평균 손익을 냈다는 의미입니다. **예시 숫자이며 실제 결과가 아닙니다.**

점수가 음수라면 성과가 나빠졌다는 뜻이며, 그 이유에 대해 행동 비율과 불안정성에 비추어 논의할 수 있습니다. 원하는 순위를 만들기 위해 데이터를 수정하지 않습니다.

### 4번째 — 추가로 볼 CSV

| 파일 | 설명 |
|---|---|
| 단계별 opponent_counts.csv | 학습 중 상대 유형별 판수. extra_mix의 본실험 각 상대는 정확히 12,500판입니다. |
| 단계별 training_summary.csv | 추가 또는 기본 학습 판수, PPO 업데이트, Actor/Critic 파라미터 변화량, 학습 시간. 실제 학습 여부를 확인하는 데 활용합니다. |
| 단계별 behavior.csv | 평가 시 카드 강도 분류·베팅 단계·콜 필요 여부·팀원의 마지막 레이즈 유무별 행동 수와 합법 기회 수. 예: raise_count ÷ raise_legal은 가능한 레이즈 중 선택 비율. |
| 단계별 fixed_probes.csv | **같은 상황**의 폴드/콜/레이즈 확률을 해당 실험 전후로 비교. start_로 시작하는 열은 단계 시작 확률입니다. |
| 단계별 learning_curves.csv | 초기 고정 모델, 무작위, 항상 체크/콜 고정 상대에 대한 중간 평가 점수. |
| 단계별 matches.csv, matrix_summary.csv | 시드별 대결 및 평균 4×4 대결표. 대각선은 순위에서 제외합니다. |
| 단계별 seed_42/checkpoint.npz | 학습 재사용에 필요한 Actor/Critic 및 Adam·난수 상태. |
| 단계별 seed_42/policy.json | 저장한 Actor 정책. 평가 프로그램에서 다시 읽습니다. |
| settings.json | 학습과 평가 조건 전체. 팀원에게 실험 설정을 전달할 때 사용합니다. |

## 9. 코드를 이해하는 순서

VS Code 왼쪽에서 각 파일을 클릭합니다. Cmd+F로 아래 함수 이름을 검색하면 됩니다.

| 파일 | 찾아볼 코드 | 역할 |
|---|---|---|
| holdem_marl.py | play_hand | 게임 진행, 카드·베팅·칩 정산 |
| holdem_reinforce.py | encode | 259개 입력값 생성. 자기 카드·공용 카드·베팅 상황·공개 선수 정보·조건부 팀원 카드 |
| holdem_curriculum.py | CONFIG, record, train | A/B/C/D 정의, 개인/팀 평균 보상, 기본 자기대결 |
| holdem_ppo.py | PPOPolicy.learn, clipped_logit_gradient | PPO-Clip 알고리즘, 실제 학습 |
| run_experiments.py | save_checkpoint, load_checkpoint | 기본 학습 상태를 저장하고 동일한 출발점에서 추가 학습 |
| run_experiments.py | shuffled_pool_schedule, train_extra | 추가 단계의 같은 유형 또는 혼합 상대 선택, 자기 팀만 학습 |
| run_experiments.py | evaluate_seed, summarize_all | 독립 평가, 최대한 공통 상대 조건의 전후 비교 |
| plot_experiments.py | main | CSV 결과로 발표용 그림 생성 |

### 알고리즘 자체는 어떻게 학습해?

PPO-Clip의 Actor는 폴드, 체크/콜, 베트/레이즈 중 합법적인 행동에 대한 확률을 출력합니다. Critic은 현재 상황에서 받을 최종 보상의 기대값을 예측합니다. 실제 판이 끝나면 A/B는 자기 손익/2, C/D는 팀 전체 손익/(3×2)으로 보상을 기록합니다.

128판을 모으면 실제 최종 보상 R에서 가치 예측값 V를 뺀 Advantage(행동이 기대보다 좋았는지 나타내는 값)를 구하고 정규화합니다. 같은 배치의 행동 기록을 4번 반복 사용하여, 최대 512개 행동 기록씩 PPO로 Actor·Critic을 업데이트합니다. 이전 행동 확률 대비 새로운 확률의 비율을 0.8~1.2 구간으로 클리핑한 목적함수를 사용합니다. 클리핑은 확률 자체를 절대적으로 해당 범위 안에 제한한다는 뜻이 아니라 목적함수의 변화 이득을 제한하는 방법입니다. Critic은 최종 보상 예측 오차를 줄입니다.

추가 단계에서도 보상, 모델 구조, 이 PPO 학습 알고리즘은 바뀌지 않습니다. 어떤 상대와 대결하며 경험을 쌓는지만 달라집니다.

출처: [PPO 원 논문](https://arxiv.org/abs/1707.06347), [기존 PPO PR #4](https://github.com/finance-p-project/Texas-rule-based/pull/4), [팀 구현 기반 PR #5](https://github.com/finance-p-project/Texas-rule-based/pull/5). 기본 엔진은 고정 리밋 텍사스 홀덤(6명, 초기 100칩, 블라인드 1/2칩)입니다. 이 구현에서 Critic 목표는 몬테카를로 최종 보상이며 GAE, 엔트로피 보너스는 사용하지 않습니다. PPO가 반드시 A2C/REINFORCE보다 우수하다는 전제는 없습니다.

## 10. 오류가 날 때

- command not found: python → source .venv/bin/activate를 실행하고 다시 시도합니다.
- No module named numpy 또는 matplotlib → python -m pip install -r requirements.txt를 실행합니다.
- can't open file run_experiments.py → File → Open Folder로 새 폴더를 정확히 열고, 터미널에서 ls로 파일이 보이는지 확인합니다.
- Different settings → 같은 --out에 새 설정을 덮어쓰지 말고, 원래 명령을 다시 입력하거나 다른 --out을 사용합니다.
- 화면에 출력이 적을 때 → 5,000판 단위로 진행 메시지가 출력됩니다. 평가 중에도 시간이 걸릴 수 있습니다. 학습을 중단할 필요 없이 터미널이 살아 있는지 확인합니다.
- 에러 메시지가 또 나오면 마지막 열 줄을 복사해서 문의합니다.

## 11. 발표 시작 멘트 예시

"저는 PPO-Clip을 사용해 각 유형을 같은 유형과의 자기대결로 먼저 학습시켰습니다. 이후 같은 초기 학습 체크포인트에서 두 갈래로 분기했습니다. 첫 갈래에서는 같은 유형 고정 상대와, 다른 갈래에서는 A·B·C·D의 고정 상대들과 동일한 판수만큼 추가 학습했습니다. 이때 기존 학습 알고리즘과 보상 구조는 동일하게 두고 상대 유형의 다양성만 바꾸었습니다. 마지막으로 각 실험 내 A/B/C/D의 순위와, 동일한 참조 상대에 대한 추가 학습 전후 성과를 비교했습니다."

본실험 결과를 받기 전에는 나올 순위를 단정하지 마세요.
