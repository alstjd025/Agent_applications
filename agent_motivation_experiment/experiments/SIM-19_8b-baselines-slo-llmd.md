# SIM-19 — 8B 함대의 Llumnix SLO(수정판)와 llm-d, 표준·절반 budget, 정책 포함 시뮬레이션

작성 2026-12-15, **실행 전에** 적는다. 짝이 되는 실측 기록은 `EXP-183_8b-baselines-vllm-slo-llmd.md`.

## 1. 왜

8B 함대(Llama-3.1-8B × 8, TP=1)에서 Llumnix SLO와 llm-d의 리비전 구성 값이 없다(실측 0회). 사용자 결정(2026-12-15)으로 표준·절반 budget을 시뮬레이션으로
1회씩 돌린다. **결정론적으로 돌리고 잡음이나 시드를 넣지 않는다**(사용자 지시: 일부러 흔들림을 주는 것은 의미 없다).

## 2. 조건

- 엔진: BLIS fork, scenario `sim_inputs/scen/l8-b200-tp1-v012g.yaml`, N = 8, step 모델 `sim_inputs/calib/l8_tp1_b200_v3.json`(SIM-04의 나눈 식 × 1.0526),
  profiling `deploy/profiling/llama31-8b-b200-tp1`. 환경 `BLIS_V012_FREE_ORDER=1 BLIS_ZERO_HOST_OVERHEADS=1 BLIS_RESERVE_FULL_ISL=0 BLIS_EOS_FINISH_CAP=4096`
  (`analysis_scripts/sim/run_policy_sim.sh`가 넣는 값, 기존 8B 시뮬레이션과 같다).
- 요청 표(도착 시각·prompt·출력 길이·요청마다의 SLO는 원본 실측 run에서 가져온다):
  - 표준: 기존 `exp170hr1_poly_8b`(원본 `261120_0341_exp170hr1_polyservept75_shift62`, SLO가 기준선 표준값 5,000/50, 10,000/100, 7,000/75).
  - 절반: **새로 만든다** `exp176hr1_poly_8b_h`(원본 `261122_1804_exp176hr1_polyservept75_shift62h`, SLO 2,500/25, 5,000/50, 3,500/38), 만드는 절차는
    `sim09/build_8b_inputs.sh`와 같다. 기존 절반 표 `exp177bhr1_v061_8b_h`는 FluidServe run에서 만든 것이라 SLO 칸에 tier 키(50/100/25)가 들어 있어 기준선에 쓸 수 없다.
- Llumnix SLO: simhost(정책 코드는 실제 scheduler와 같은 경로) + args `sim_inputs/args/sim19_slot75inc_8b.args` = 70B의 `exp168hr1_slot75inc.args`에서 PolyServe tier 표
  한 줄만 8B 값(`50:403,75:464,100:1094`)으로 바꾼 것(slo 정책은 이 줄을 읽지 않는다). retry/wait 1000/5000 ms(기준선 gateway 값).
- llm-d: `analysis_scripts/sim/run_llmd_sim.sh`(SIM-08 이식, EPP `llmd-paper-epp.yaml`, 예측기 p90), scenario는 **새로 만든다**
  `l8-b200-tp1-v012g-llmd.yaml` = 8B scenario에 70B `-llmd` 파일과 같은 차이(pool label과 router 블록)만 더한 것.
- 채점: `score_sim.py`, 표준 `FS_SWE_TBT_MS=75 FS_SWE_TTFT_S=7`, 절반 `FS_CHAT_TTFT_S=2.5 FS_DR_TTFT_S=5 FS_SWE_TTFT_S=3.5 FS_CHAT_TBT_MS=25 FS_DR_TBT_MS=50 FS_SWE_TBT_MS=38`.
- tag `sim19`. 네 run(Llumnix SLO 표준·절반, llm-d 표준·절반)을 동시에, `nice 19`, GPU를 쓰지 않는다.

## 3. 판정 (실행 전 규칙)

- 표준 budget의 두 run은 EXP-183의 실측 1회와 지표마다 비교한다(전체·클래스별 모든 도착·admitted·거절률, goodput). |시뮬 − 실측| > 문턱(모든 도착·거절률·클래스별
  모든 도착 4점, admitted 1점, goodput 5 %)이면 그 지표는 "다르다". 실측이 1회라 실측의 반복 범위는 넣지 않는다.
- 다른 지표가 0개이면 같은 정책의 절반 budget 시뮬레이션 값을 8B 기준선 값으로 보고한다. 하나라도 있으면 절반 budget 값은 "실측으로 확인되지 않은 값"으로 적고,
  어느 지표가 어느 방향으로 얼마나 다른지를 같이 적는다.
- 알려진 한계: 70B에서 Llumnix SLO 시뮬레이션은 섞인 trace 지표 13개 중 4개가 달랐고(chat admitted +5.6~+9.4), llm-d는 deepresearch만 있는 trace에서 4개 지표 모두
  달랐다(실측은 요청이 엔진 몇 대로 몰려 KV 100 %·preemption, 시뮬은 고르게 나눔). 8B에서 이 시뮬레이터가 실측과 대조된 것은 FluidServe v0.6 하나다(13개 중 2개 다름).

## 4. 결과

(실행 뒤에 적는다)
