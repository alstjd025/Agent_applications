# SIM-05 — [SIM] step 시간 흔들림을 넣은 여러 번의 시뮬레이션으로 실측 반복 범위와 겹치는지 판정 (계획, 2026-11-27 작성, 실행 전)

> **사용자 결정(2026-11-29): step 시간 흔들림은 쓰지 않는다. 시뮬레이션은 결정론적으로 둔다** — "결정론적이면 결정론적인 걸로 두면 돼 … 시키지도 않은 걸 했네 … 제거해".
> 흔들림은 사용자에게 묻지 않고 넣은 것이었다. 코드는 BLIS `8f6099b`(e33fc81 되돌림)로 제거했다. 아래 결과(흔들림을 넣은 시드 앙상블)는 그 실험의 기록으로 남기며,
> 이후의 판정과 보고에는 쓰지 않는다. 결정론적 1회의 판정은 SIM-03·SIM-04의 표와 SIM-06에서 다시 낸다.
> **데이터 삭제(2026-11-29, 사용자 지시 "조심해서 정확히 지워")**: 흔들림 run의 디렉토리 113개(`sim_results/*__sim_{v6n,8bv3n,v62n}-s*`, 309 GB)와 시뮬레이터 출력 230개
> (`out/*_{v6n,8bv3n,v62n}-s*.jsonl`, 230 GB)를 지웠다. 점수·판정 파일(`/home/nxclab/scratch/simreplay/logs/score_P*n-s*`, `sim05_*.jsonl`)과 이 문서는 남았다.
> 필요하면 다시 만들 수 있다: 흔들림 코드 BLIS `e33fc81`, 그때 바이너리 `/home/nxclab/tools/staging/blis.with-step-noise`, 입력은 `sim_inputs/`(git), 시드는 각 run의 기록.

**종류**: 시뮬레이션만(GPU 없음). **사용자 지시(2026-11-27)**: "쭉 계획대로 진행해봐" — SIM-04 후속에서 제안한 순서(흔들림 넣기 → 여러 번 → 범위로 판정 → baseline → D3 연쇄 확률).

**왜**: SIM-04 후속에서 D3 v0.61의 결과가 step 시간 식의 ±1 % 차이로 한 방향이 아니게 뒤집혔다(deepresearch 거절률 44.9 / 65.7 / 48.5, 실측 48.0 / 47.1).
측정값으로 스스로를 조절하는 정책은 결정론적인 시뮬레이션 한 번이 분포의 표본 하나이므로, 한 번의 결과를 실측과 비교해서는 식이 맞는지 판정할 수 없다.
실측에도 step 시간 흔들림이 있고, 실측 반복 두 번도 그 흔들림의 서로 다른 표본이다.

## 무엇을 넣나

- **step 시간 흔들림**: 식이 정한 step 시간에 곱하는 잡음 exp(e − σ²/2), e는 인스턴스마다 따로 도는 AR(1): e ← φ·e + √(1−φ²)·σ·N(0,1). 평균은 바뀌지 않는다(exp의 평균 보정).
  σ·φ는 엔진 직접 재생에서 잰 값(실측 step 시간 ÷ 식의 예측, 로그, 인스턴스 평균을 뺀 것):
  70B 재생 셋 σ 0.052~0.055(중앙값 기반 0.034~0.044), 1단계 자기상관 0.10~0.21; 8B σ 0.051(0.035), 자기상관 0.46.
  **쓰는 값: 70B σ 0.05 · φ 0.15, 8B σ 0.05 · φ 0.45.** 이 잔차에는 식의 오차도 섞여 있으므로 실제 흔들림의 상한이다.
- 시드: run마다 5개(1~5). 시드는 인스턴스마다 시드 + 인스턴스 번호로 나눈다. 같은 시드면 같은 결과(결정론 유지).
- 식: 70B `l70_tp2_b200_v6.json`, 8B `l8_tp1_b200_v3.json`(SIM-04). 나머지 설정은 SIM-03·04와 같다(감사 반영, local account release 수정).

## 대상

70B 9개(shift: v0.6·D3 v0.61·PolyServe, 단일 클래스: v0.6·PolyServe × chat·deepresearch·swe), 8B v0.6 shift62. 이어서 Llumnix·Llumnix SLO의 같은 trace 실측 run이 있으면 그것도.
D3 v0.61은 시드 20개로 늘려 연쇄(deepresearch 거절률이 실측 범위 + 문턱을 넘는 경우)의 비율을 센다.

## 판정 규칙 (실행 전)

지표: 전체·클래스별 모든 도착(미완료도 위반)·admitted·거절률, token goodput. 지표마다
**|시뮬 평균 − 실측 평균| > max(문턱, 실측 반복 범위, 시뮬 시드 범위)** 이면 "다름". 문턱은 한 시간 trace의 것(모든 도착·거절률 4점, admitted 1점, goodput 5 %).
시뮬 시드 범위를 넣는 이유: 실측 반복 범위가 그 계의 흔들림을 나타내는 것과 같은 뜻이다. 다만 시뮬 범위가 문턱의 두 배를 넘는 지표는 "같음"이어도 따로 표시한다
(범위가 넓어서 같다고 나온 것이지 맞아서 같은 것이 아니므로).

- **통과(식 하나로 calibration 끝)**: 모든 run의 모든 지표가 "같음"이고, 그중 시뮬 범위가 문턱의 두 배를 넘는 지표가 D3 v0.61의 연쇄 관련 지표뿐이다.
- **반증**: 흔들림을 넣어도 어떤 run의 지표가 "다름"이면, 그 run이 쓰는 영역(예: PolyServe의 과부하, 긴 deepresearch context)에서 식이 아직 틀린 것이다. 그 영역을 엔진 재생으로 다시 본다.
- **예측**: 70B v6의 결정론 1회에서 다른 지표가 많던 run은 PolyServe shift(6개)와 D3(7개). D3는 흔들림을 넣으면 대부분의 시드가 실측 범위로 들어가고 일부가 연쇄할 것이다.
  PolyServe shift의 chat 거절률(실측 5.0~5.2 %, v6 +8.6점)은 흔들림으로 설명되지 않을 것으로 본다 — 맞으면 PolyServe 쪽 식 오차를 찾아야 한다.

## 실행 제약

다른 세션의 실측(`run_exp175_hour.sh`, 결과 접두어 `exp180h`)이 같은 호스트에서 돌고 있다. 시뮬레이션은 `nice 19`로 동시에 셋까지만 돌린다(클라이언트 부하 생성기가 같은 호스트에 있다).
대시보드는 그 실험이 끝날 때까지 다시 띄우지 않는다(기록기가 그 run의 내부 값을 받고 있다). 결과 판정은 `score_sim.py` 점수와 대시보드가 이미 만든 실측 반복 값으로 한다.

## 실행 중 발견 — 실측 v0.61(dual)에서 인스턴스 하나가 가격 때문에 55분 동안 잠김 (2026-11-27 21시, 실측 run 분석, 정책 결함)

baseline용 요청 표를 만들던 agent가 다른 세션의 실측 run `261126_2358_exp180hr1_fsxdual_onlychat25`(FluidServe v0.61, chat만 한 시간 trace, 스케줄러 md5 `1de94045`)에서
**엔진 8000이 약 306 s 이후 끝까지 요청을 하나도 받지 않은 것**을 찾았다(8000: 106건, 다른 셋: 49,059 / 61,795 / 42,303건; 그 동안 다른 셋은 동시 요청 186~306개).
shed 95,971건 중 95,961건이 8000의 인스턴스를 평가 대상으로 적었고 사유는 거의 전부 `no_feasible`이다.

**대시보드 기록기의 FluidServe 내부 값**(`dashboard-cache/recorder/261126_2358_exp180hr1_fsxdual_onlychat25/fluidserve.jsonl`):
- 8000의 값이 341 s부터 끝까지 그대로다: `live_requests` 1, `obs_kv_tokens` 1,120, `observed_step_ms` 17.05, `kv_price_threshold` 0(KV 가격 λ = 0), `pace_shortage` 0.
- 341 s ~ 1,139 s에 chat 후보가 불가능 판정된 사유 중 **가격 하나 때문(sole)이 3,756 → 604,781건**으로 늘었다. λ가 0이므로 남은 것은 GPU 시간 가격 μ다(μ는 gauge가 없다).

**원인(코드)**: `pkg/scheduler/policy/fluidserve_price.go`의 `nextKvPrice`는 진입·퇴장 기준을 "그 인스턴스에서 decode 중인 요청 중 남은 비용이 가장 큰 값"에서 정하는데,
decode 중인 요청이 없으면(`entryCost == 0`) "기준을 만들 수 없으니 가격을 그대로 둔다"(`return lambda`). 그래서
μ > 0인 인스턴스 → 가격이 모든 요청을 거절 → decode 중인 요청이 없음 → 가격이 그대로 유지 → 계속 거절, 이 고리에서 빠져나올 길이 없다.
기록된 값(시간 부족도 0인데 가격 때문에만 거절)이 이 설명과 맞는다. 8000에 남은 `live_requests` 1(엔진에는 0)은 decode 중이 아닌 상태로 남은 장부 항목으로 보인다(확인 안 함).

**뜻**: v0.61의 결함이다. 그 run의 chat 결과는 인스턴스 3대로 측정한 값이다. 다른 v0.61 run에서도 같은 일이 있었는지 확인해야 한다
(엔진별 routing 수, 또는 기록기의 `live_requests`·`observed_step_ms`가 오래 그대로인 인스턴스). SIM-04에서 본 시뮬레이션의 D3 연쇄와 같은 장치(거절이 가격을 다시 올리거나
가격을 내리지 못함)의 다른 모습이기도 하다. 정책 코드는 고치지 않았다(사용자 판단).

**다른 v0.61 run에서도 있었나 (2026-11-27 23시 30분, 결정 로그의 엔진별 routing 수와 마지막 routing 시각)**: 한 시간 trace의 v0.61(dual) run 11개를 봤다.
- **chat만 trace 두 번 모두에서 생겼다**: `exp180hr1_fsxdual_onlychat25` — 8000의 마지막 routing 08:08:59, 다른 엔진 09:04:54~55(약 56분 놀았다).
  `exp180hr2_fsxdual_onlychat25` — **8003 마지막 12:07:25(약 35분), 8002 마지막 12:34:13(약 8분)**, 다른 엔진 12:42:40~41.
- swe만·deepresearch만(hr1)·섞인 trace 다섯(70B shift 2, 8B shift62 3)에서는 모든 엔진이 끝까지 요청을 받았다. `exp180hr2_fsxdual_onlydr`은 이 시각에 아직 도는 run이라 판단하지 않았다.
- chat만 trace는 모든 요청이 예산이 가장 빡빡한 chat이라 GPU 시간 가격이 올라가기 쉽고, 그때 decode 중인 요청이 빠지면 잠긴다는 설명과 맞는다.

## 결과 1 — 70B 9개 run과 8B 한 run (2026-11-27 21:16 ~ 11-28 00:5x, 시드 5개, D3는 20개)

step 시간 흔들림(70B σ 0.05·φ 0.15, 8B σ 0.05·φ 0.45)을 넣은 시드 5개. 판정은 위 규칙(실측 반복은 대시보드와 같은 기준으로 고른 같은 arm·워크로드의 실측 run 전부).
원자료: `/home/nxclab/scratch/simreplay/logs/sim05_final_part1.jsonl`, `sim05_d3_20seeds.json`; 시뮬 run `/NHNHOME/nxclab_simreplay/sim_results_pending/<실측 run>__sim_{v6n,8bv3n}-s<시드>`.

| 실측 run (실측 반복 수) | 다른 지표 / 전체 | 시뮬 범위가 문턱의 두 배를 넘는 지표 |
|---|---|---|
| FluidServe v0.6, shift (4) | **0 / 13** | — |
| FluidServe D3 v0.61, shift (2) | **0 / 13** | deepresearch 모든 도착·거절률 (연쇄 분포) |
| PolyServe, shift (4) | 2 / 13 — admitted +1.8 (문턱 1.4), chat admitted +1.5 (1.1) | chat 거절률 |
| FluidServe v0.6, chat만 / deepresearch만 / swe만 (2 / 3 / 3) | **0 / 4** 셋 모두 | — |
| PolyServe, chat만 / deepresearch만 / swe만 (2 / 2 / 2) | **0 / 4** 셋 모두 | — |
| FluidServe v0.6, 8B × 8 shift62 (3) | 2 / 13 — admitted +1.3 (1.0), chat admitted +1.9 (1.0) | swe admitted |

**D3 v0.61 시드 20개**: deepresearch 거절률 19개가 45.8~48.3 %(실측 48.0 / 47.1), 1개가 57.6 %(부분 연쇄). 결정론 1회의 v6(65.7 %)는 이 분포의 드문 꼬리였다.
연쇄 확률은 이 trace에서 대략 20번에 1번(시드 20개, 불확실성이 크다).

**판정**: 70B v6 식 하나로 10개 run 중 8개가 모든 지표에서 실측 반복과 같다. 남은 차이는 두 run의 **chat admitted가 시뮬에서 1.3~1.9점 높은 것** 하나의 모양이다 —
PolyServe shift(인스턴스가 chat 예산을 넘는 과부하)와 8B v0.6. 받은 chat 요청 중 마감을 놓치는 비율을 시뮬이 조금 작게 낸다. 후보: chat이 몰린 인스턴스에서의 step 시간
(SIM-03의 PolyServe 과부하 영역), 클라이언트가 늦게 받는 토큰 수(앞 3토큰 hold-back만 반영), 8B의 API server 넷이 만드는 지연(SIM-04 운영 기록). 판정 규칙의 "통과"(모든 run의
모든 지표가 같음)에는 못 미치므로 calibration은 아직 끝나지 않았다.

## 결과 2 — baseline과 v0.61 단일 클래스 (2026-11-28 00:5x ~ 03:21, 시드 5개, 70B v6 + 흔들림)

실측 반복은 대시보드 기준으로 `real_repeats.py`가 골랐다(Llumnix SLO shift는 exp143hr1·exp168hr1·exp168hr2 세 번, 나머지는 hr1·hr2 두 번, v0.61 dr만은 한 번).
원자료 `/home/nxclab/scratch/simreplay/logs/sim05_final_part2.jsonl`.

| 실측 run (반복 수) | 다른 지표 / 전체 |
|---|---|
| Llumnix SLO, shift — exp168hr1 기준 (3) | **4 / 13** — admitted +5.3, goodput +5.0 %, chat 모든 도착 +5.3, **chat admitted +9.4** |
| Llumnix SLO, shift — exp168hr2 기준 (3) | 4 / 13 — 같은 모양 |
| Llumnix SLO + 처리 중 기준, shift (3) | 4 / 13 — admitted +4.2, goodput +5.4 %, chat 모든 도착 +5.4, chat admitted +5.6 |
| Llumnix SLO + 처리 중 기준, chat만 / swe만 / deepresearch만 (2 / 2 / 2) | **0 / 4** 셋 모두 |
| FluidServe v0.61, chat만 / swe만 / deepresearch만 (2 / 2 / 1) | **0 / 4** 셋 모두 (chat만은 모든 도착·거절률·goodput의 시뮬 범위가 넓다) |

**v0.61 chat만의 인스턴스 잠김을 시뮬레이터도 만든다**: 인스턴스별 step 수 — 시드 1·2는 넷 모두 78~92k, **시드 3은 인스턴스 2가 23,554**, 시드 4는 인스턴스 2가 61,362,
시드 5는 인스턴스 3이 61,562(나머지 약 80~92k). 다섯 중 셋에서 한 인스턴스가 run 도중 잠겼다(실측은 두 번 중 두 번). 같은 코드가 시뮬레이터 안에서 같은 결함을 일으키므로,
결함을 고친 정책을 GPU 없이 먼저 시험할 수 있다.

**남은 차이의 모양 — 하나다**: chat이 긴 요청(deepresearch·swe)과 같은 인스턴스에서 많은 동시 요청으로 처리될 때 시뮬이 chat을 좋게 낸다.
- 크기: Llumnix SLO shift(클래스를 섞고 모든 요청을 받는다) chat admitted +5.6~+9.4 > PolyServe shift(클래스를 나눈다) +1.5 ≈ 8B v0.6 shift62 +1.9.
  같은 Llumnix SLO라도 chat만 trace는 0개 다르다.
- Llumnix SLO shift의 시간 순서(시드 1): 0~6분은 엔진 상태가 실측과 같다(동시 요청 11~28, ITL 20.7~21.8 ms). **6~8분**(deepresearch가 들어오기 시작) ITL 실측 49.1 / 시뮬 46.5 ms(−5 %),
  8~10분 73.4 / 59.1, 동시 요청 304~313 / 255~260. Llumnix SLO는 모두 받으므로 엔진이 빠르면 요청이 빨리 끝나고 동시 요청이 줄어 더 빨라지는 되먹임으로 차이가 커진다.
- 확인한 것: 실측에서 클라이언트가 잰 chat 토큰 간격은 엔진이 보고한 토큰 간격과 비슷하다(앞단 지연이 원인은 아닌 것으로 보인다). 엔진 재생 셋의 step을 prefill context 길이로 나누면
  v6 편향은 decode만 −1.0 %, prefill이 있는 step +0.8~+1.5 %이고, 16k를 넘는 prefill context는 4 step뿐이다 — **지금 데이터에는 이 영역(긴 deepresearch와 chat이 같은 batch, 동시
  요청 150~360)의 step이 거의 없어서 원인을 가를 수 없다.**
- 다음(GPU 필요, 사용자 확인 후): Llumnix SLO shift 실측 run을 엔진 직접 재생해(SIM-02와 같은 방법, 0~20분 구간, 약 30분) 이 영역의 step 로그를 얻고 식을 다시 본다.

**종합(지금까지)**: 식 하나(70B v6, 8B v3)와 흔들림으로 19개 실측 run 중 **14개가 모든 지표에서 실측 반복과 같다**. 다른 5개는 모두 위의 한 가지 모양이다
(PolyServe shift 2개 지표, 8B shift62 2개, Llumnix SLO shift 셋 각 4개). Llumnix(load-balance)는 한 시간 trace 실측이 없어 대조하지 못했다.
