# 5팀 대회 (GitHub Actions)

PR 11 공통 규칙([`docs/common_match_rules.md`](../docs/common_match_rules.md))의 "대회 방식"대로 5팀 대회를 GitHub에서 자동으로 돌리고, 결과를 GitHub Pages에 게시합니다. 누군가의 컴퓨터를 켜 둘 필요가 없고, 결과 페이지는 계속 열려 있습니다.

## 흐름
```
각자 제출 PR ──▶ 자동 검사 (tournament-validate) ──▶ 머지
                                                      │
제출 마감 ──▶ 평가 시드 공개 ──▶ 대회 실행 (tournament-run, 수동 시작)
                                                      │
      10대진 × 3판 = 30개 작업을 동시에 실행 ──▶ 순위 집계 ──▶ GitHub Pages에 결과 게시
```

## 폴더
| 경로 | 내용 |
|---|---|
| `entries/team<N>/` | 팀별 제출 폴더. 팀 번호 1\~5 |
| `entries/_template/` | 제출 폴더 예시 (대회에는 안 들어감) |
| `entries.py` | 제출 기록 검사, 정책 불러오기, 대진 목록 |
| `validate.py` | 제출 검사: 규칙 항목, 불러오기, 반칙 행동, 재현성, `act()` 시간 |
| `run_pair.py` | 대진 한 판 실행 (복기식, 공통 엔진) |
| `aggregate.py` | 세 판 합산, 순위 집계, 결과 페이지 만들기 |
| `site/index.html` | 결과 페이지 (순위표, 대진 히트맵, 참가 정책) |
| `../.github/workflows/tournament-validate.yml` | PR마다 제출 검사 |
| `../.github/workflows/tournament-run.yml` | 대회 실행과 결과 게시 |

## 제출 방법
1. `entries/_template/`을 `entries/team<팀 번호>/`로 복사합니다.
2. 정책 파일(예: `final_policy.pt`)을 폴더에 넣습니다.
3. `entry.py`의 `load(entry_dir)`가 정책 객체를 돌려주게 고칩니다.
   - 정책 객체는 `act(obs, legal, rng) -> 행동 번호`와 `share`를 가져야 합니다. 공통 엔진 README의 정책 인터페이스와 같습니다.
   - 무작위는 모두 엔진이 넘겨 주는 `rng`에서 뽑습니다. 그래야 같은 시드로 같은 결과가 나옵니다.
   - 필요한 코드는 이 폴더에 넣거나, `main`에 머지된 패키지(예: `holdem_mappo`)를 불러 씁니다.
   - 쓸 수 있는 라이브러리는 파이썬 표준 라이브러리, numpy, torch(CPU)입니다.
4. `entry.json`을 채웁니다. 제출 양식과 같은 항목입니다.

| 항목 | 뜻 | 검사 |
|---|---|---|
| `team`, `team_name` | 팀 번호, 팀 이름 | |
| `algorithm` | 알고리즘 이름 | |
| `type` | A\~F | `share`와 맞는지 (B, D, E만 공유) |
| `trained_hands` | 제출 정책의 학습 판 수 | 100만 이하 (PR 11 규칙 "학습 예산") |
| `total_training_hands` | 시험 포함 총 학습량 | 700만 이하 |
| `seed` | 학습 시드 | 42 |
| `code_commit` | 학습 코드 커밋 | |
| `engine_version` | 공통 엔진 버전 | `1.0.0` |
| `reward`, `critic`, `central_coordinator` | 보상 수식, critic 구조, 중앙 조율망 사용 여부 | |
| `hardware` | `cpu`, `cores`, `threads`, `concurrent_runs`, `ram_gb`, `run_hours` | `run_hours` 12 이하 |

5. PR을 올리면 `tournament-validate`가 자동으로 돕니다. 결과는 PR의 Checks 탭 요약에 표로 나옵니다.
6. 로컬에서 먼저 확인하려면:
```
python -m tournament.entries --check
python -m tournament.validate --only team5
```

## 자동 검사 내용 (`tournament-validate`)
- 공통 엔진 테스트
- `entry.json` 항목과 PR 11 규칙 "학습 예산" 조건
- 정책을 불러올 수 있는지, 신고한 유형과 카드 공유 여부가 맞는지
- 고정 봇 3종과 200배분씩 쳐서 반칙 행동이 없는지 (반칙이면 엔진이 오류를 냄)
- 같은 시드로 두 번 돌려 결과가 같은지
- `act()` 평균 시간이 10ms 이하인지 (스레드 1개, 처음 100번 제외, PR 11 규칙 "제출물"). **GitHub 서버에서 잰 값이 "공통 장비 평균 추론 ms"입니다.**

봇 상대 값은 동작 확인용이라 성적으로 보지 않습니다.

## 대회 실행 (`tournament-run`)
1. 제출 마감 뒤 평가 시드를 정해 공개합니다. 42(학습)와 1000(검증)은 쓸 수 없습니다.
2. 저장소의 Actions 탭 → `tournament-run` → Run workflow에서 시드와 판당 배분 수(기본 50,000)를 넣고 실행합니다.
3. 대진마다 **10만 판 × 3판**을 칩니다. 판 k(0, 1, 2)는 시드 `시드 + k`를 씁니다. 그래서 공개한 시드부터 연속 3개(예: 2026, 2027, 2028)가 42나 1000과 겹치면 안 됩니다.
4. 10대진 × 3판 = 30개 작업이 각각 다른 GitHub 서버에서 돌고, 끝나면 순위를 집계해 Pages에 게시합니다.
   - 대진 결과는 세 판을 합친 값입니다. BB/100은 세 판 평균이고, 95% 구간은 세 판의 배분 15만 개를 한 표본으로 보고 계산합니다.
   - 판별 BB/100과 이긴 판 수(예: 2승 1패)도 결과 페이지와 요약 표에 나옵니다.
   - 순위는 규칙대로 각 팀 4대진(합산 값)의 평균 BB/100입니다.
5. 추가 확인용으로 다른 시드를 돌릴 때는 `publish`를 끕니다. 결과 페이지는 그대로 두고, 결과는 실행 요약과 `tournament-results` 아티팩트에만 남습니다.
6. 실행 요약과 `tournament-results` 아티팩트에 결과 표와 원본 JSON이 남습니다. 결과에는 커밋 번호와 제출 파일 해시가 들어가서, 어떤 파일로 친 결과인지 확인할 수 있습니다.

PR 11 규칙 "대회 방식"의 "한 사람의 기계에서 전부 돌린다"는 "같은 종류의 GitHub 서버에서 전부 돌린다"로 바꿔 적용합니다. 이 부분은 팀 합의가 필요합니다.

## 처음 한 번 설정
- 저장소 Settings → Pages → Build and deployment의 Source를 **GitHub Actions**로 바꿉니다. 게시 주소는 `https://finance-p-project.github.io/Texas-rule-based/`가 됩니다.
- 저장소가 공개 저장소라 GitHub Actions 사용료는 없습니다.

## 시간
- 한 판(10만 판)은 정책 속도에 따라 약 10\~30분 예상입니다.
- 무료 계정은 작업을 동시에 20개까지 돌립니다. 30개 작업이 두 차례에 나눠 돌아서, 대회 전체는 약 30분\~1시간 30분 예상입니다.
- 작업 하나의 제한 시간은 5시간으로 잡았습니다.
