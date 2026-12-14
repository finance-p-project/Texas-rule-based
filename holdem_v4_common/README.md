# V4 PPO — PR #12 공통 엔진 1.0.0

PR #12의 커밋 `5bd68f7836511b18dda26f8630dfd72d0eb4bb0f`을 고정하여 학습한 A~F 실험이며 대표는 C이다. [결과 문서](results/seed_42/README.md).

## 학습 설정
- seed 42, 유형별 100만 판(고정 RuleBot 10,000 + 동일 유형 frozen self-play 990,000), snapshot 1,000판.
- 338→128→64, Actor 4 / Critic 1, PPO-Clip 0.2, Adam lr=0.0003, gamma=1, GAE λ=.95, entropy=.01, value=.5, epoch 4, minibatch 256, rollout 128판, equity MC 8회.
- A/B 개인 보상 profit/BB, C/D/E/F 팀 보상 sum(team profit)/(3×BB). C/D는 정책망 공유 1개, A/B/E/F는 독립 3개. B/D/E만 팀원 카드 공유.
- Actor/Critic 모두 동일한 허용 관측, 중앙 조율망 없음. 공개 행동 기록으로 V4의 직전 최대 레이즈 증가량을 복원한다.
- 공통 엔진 원본을 수정하지 않고 play_hand와 duplicate_match, 공식 BOTS를 사용한다.

## 실행 (저장소 루트에서)
```cmd
python -m pip install -r holdem_v4_common/requirements.txt
python -m holdem_common.test_engine
python -m unittest -v holdem_v4_common.test_adapter holdem_v4_common.test_selection
python -u -m holdem_v4_common.train --workers 4 --eval-workers 4 --out "%USERPROFILE%\holdem_pr12_results" --evaluate
```

평가 재개: `python -m holdem_v4_common.train --eval-only --eval-workers 4 --out "%USERPROFILE%\holdem_pr12_results"`.
기존 예비 엔진 결과와 별도 경로 사용. 같은 공식 체크포인트 설정으로 재개 가능.

## 대표 모델 연결
```python
from holdem_v4_common.submission import Submission
from holdem_common.match import duplicate_match
from holdem_common.bots import TightBot
model = Submission("holdem_v4_common/results/seed_42/C_model.pt")
print(duplicate_match(model, TightBot(), 10000, 1000))
```
공통 장비 추론 시간 측정: `python -m holdem_v4_common.benchmark --model holdem_v4_common/results/seed_42/C_model.pt`.

## 출처와 제한
업로드한 실제 학습 패키지의 알고리즘은 그대로 유지하고, 저장소 패키지 import 및 공통 엔진 파일 해시 경로, CMD 실행 경로만 정리했다. 학습 시 사용한 엔진은 위 고정 커밋이다. 공식 엔진 테스트 11개와 연결·선정 테스트 8개는 개발 검증에서 통과했고 실제 Windows 실행은 학습 및 평가 완료 로그로 확인했다. PR용 패키지에서 PyTorch 가중치 로드 재실행은 이 작업 환경에 PyTorch가 없어 별도 검증하지 못했다. 엔진 머지 및 공식 평가 장비의 추론 검증 후 제출 인정 여부를 확정한다.
