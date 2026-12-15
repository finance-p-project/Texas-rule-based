# PPO-Clip (공통 엔진 1.0.0)

팀 3의 A~F 학습 코드. 기존 고정 리밋 실험과 구분되는 공통 엔진 본실험이다.
`ppo_common/*.py`와 루트 `engine_manifest.json`은 실제 학습에 사용한 원본과 동일하다.
학습 로그의 code_sha256으로 코드를 확인할 수 있다. 공통 엔진 파일은 변경하지 않는다.

## 재현 방법 (macOS/Linux, Python 3.11+, NumPy, Matplotlib)

루트에서 실행한다. 아래 명령은 재현 안내이며 이미 제출한 정책을 다시 학습할 필요는 없다.

```sh
python -m holdem_common.test_engine
python -m unittest -v ppo_common.test_model
python -m ppo_common.run --pilot --engine-confirmed --workers 2
python -m ppo_common.evaluate --pilot
python -m ppo_common.run --main --engine-confirmed --workers 2
python -m ppo_common.evaluate --main
python -m ppo_common.plot --main
```

- A~F 유형별 100만 판, 시드 42, CPU(실행당 BLAS 1스레드).
- 335개 관측 입력, 은닉층 32, 정책 출력 4행동. 합법 마스크 적용.
- 처음 20,000판은 고정 봇, 이후 최신 자기 모델 60%, 과거 자기 모델 25%, 고정 봇 15%.
- PPO-Clip 0.2, batch 256판, 4 epochs, minibatch 512 행동, actor/critic 학습률 0.0003→0.0001, entropy 0.01.
- 판 종료 Monte Carlo 보상: A/B 개별 손익/BB, C/D/E/F 팀 합계/(3×BB).
- 배치 수익에서 critic 예측치를 빼 advantage를 계산하고 배치에서 표준화.
- 과거 정책은 동결 복사본이며, 대회 정책에서는 critic과 학습 업데이트를 사용하지 않는다.
- 단위 테스트는 일회성 폐기 가중치의 학습 384판을 포함한다. 파일럿/본학습 장부에는 별도 기록되지 않는다.

대표 정책과 검증 결과는 `tournament/entries/team3/`에 별도로 제출한다.
