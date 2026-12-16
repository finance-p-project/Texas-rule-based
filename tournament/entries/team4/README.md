# Team 4 A2C A

Issue #18 형식의 대표 정책 제출입니다. 내부 리그 평균 BB/100 기준으로 선택된 **유형 A**, 각 선수의 개별 정책망과 개인 보상, 팀원 카드 비공유입니다. 새 학습이나 정책 변경 없이 기존 최종 A 모델을 제출합니다.

## 파일과 불러오기

- `entry.json`: 제출 양식, 보상·critic·실제 장비·예산 기록.
- `entry.py`: 공통 `load(entry_dir)` 인터페이스. 같은 PR의 `experiments.a2c_common.model.Team`을 사용합니다. 의존성은 표준 라이브러리와 NumPy입니다.
- `final_policy.json.gz`: 기존 `experiments/a2c_common/results/pinned_20261214/policy_A.json.gz`와 바이트가 동일합니다. 재학습하거나 가중치를 변환하지 않았습니다.

로더는 형식, 공통 엔진 버전·소스 해시, 완료 판수, A 유형을 확인합니다. 반환하는 객체는 `share=False`, `training=False`이며 `act(obs, legal, rng)`의 행동 추첨은 전달받은 `rng`만 사용합니다. Critic은 행동 선택에 사용하지 않습니다.

저장소 루트에서 대회 코드가 포함된 상태로 실행합니다.

```bash
python -m tournament.entries --check
python -m tournament.validate --only team4
```

## 선택과 결과

A~F 각각 시드 42로 100만 판 학습했고, 검증 시드 1000으로 내부 리그·고정 봇 평가 66만 판을 진행했습니다. 내부 평균 순서는 A, C, B, D, F, E입니다. 대표 A의 내부 평균은 +15.3966 BB/100입니다. 학습 시드 하나의 결과이므로 일반적인 알고리즘 우열로 해석하지 않습니다.

전체 대진표와 95% 구간, 설정, 학습 완료 기록은 [기존 결과 문서](../../../experiments/a2c_common/results/pinned_20261214/README.md)에 있습니다. 기존 전체 체크포인트와 원시 로그도 별도로 보관했습니다.

## 장비와 예산의 정확한 범위

실제 학습은 **ChatGPT Linux CPU 컨테이너**에서 순차 실행했으며 사용자 MacBook M2/8GB에서 수행한 것이 아닙니다. 노트북 조건을 충족했다고 주장하지 않습니다. 제출 형식·행동 검사를 통과하더라도 하드웨어 조건 인정과는 별개입니다.

- 물리 코어 수와 CPU 모델은 당시 기록하지 않아 임의로 채우지 않았습니다. `cores=null`, 실제 기록인 논리 CPU 9개는 별도 필드에 있습니다.
- NumPy/BLAS 스레드 1개, 동시 실행 1개입니다. 기록된 메모리 10,451,402,752바이트를 십진 GB로 적었습니다.
- `run_hours`는 대표 A 실행의 경과 시간이며 서버 중단·재연결 대기를 포함합니다.
- `total_training_hands=6,006,656`은 보수적 상한입니다. 본 학습 예약 6,000,512와 개발 연결 검증 6,144의 합이며, 완료된 본 학습 로그 합계는 정확히 6,000,000판입니다. 중단된 배치 예약은 환불하지 않았습니다.
- 검증 판수는 학습 예산과 분리했습니다. 제출 검사의 소규모 봇 대결은 성능 재평가나 정책 선택에 사용하지 않습니다.

## 제출 전 검증

최신 main의 대회 검사 코드를 임시 작업 공간에 모아 제출 양식과 `tournament.validate --only team4`를 실행했고 통과했습니다. 합법 행동, 전달된 RNG의 재현성, 정책 불러오기를 확인했습니다. 로컬 평균 추론 시간은 약 0.0317ms였고 원본 A 정책 상태 및 파일 해시와의 일치, 추가 5핸드 실행 후 모델 상태 불변도 확인했습니다. 대회 검사 2,000핸드와 추가 확인 5핸드는 추론만 했으며 재학습이나 대표 선택에 쓰지 않았습니다.

이 수치는 GitHub 서버의 공식 공통 장비 시간이 아닙니다. PR Checks의 `tournament-validate` 결과를 따로 확인해야 합니다. 상세 로컬 검사 기록은 `validation_local.json`입니다.

## 제출 연결

[제출 안내 이슈 #18](https://github.com/finance-p-project/Texas-rule-based/issues/18)과 [제출 PR #13](https://github.com/finance-p-project/Texas-rule-based/pull/13)을 연결했습니다. 공통 대회 검사 워크플로가 있는 `main`을 기준으로 검토합니다. 공식 추론 시간은 PR Checks의 `tournament-validate` 요약을 기준으로 합니다.
