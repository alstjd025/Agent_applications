# SIM-07 — 70B 4대 정확도 표: 실측이 있는 모든 조건을 같은 시뮬레이터로 다시 돌린다 (2026-11-29)

## 왜 (사용자 질문 2026-11-29)

규모를 키운 결과(SIM-06, 4~128대)를 논문에 쓰려면, 먼저 같은 시뮬레이터가 실측 testbed(70B TP=2 × 4대)에서 실측과 같은 값을 낸다는 것을
표로 보여야 한다. 다른 논문의 방식(조사 2026-11-29): DistServe(OSDI '24) 표 2는 주 지표인 SLO 달성률을 요청률 7개 × 시스템 2개에서 실측 1회와
나란히 놓고 "less than 2%"(퍼센트포인트)라고 적었다. BLIS 논문은 단일 인스턴스에서 지연 MAPE를 보이고, 다중 인스턴스는 정책 개선의 방향만
확인했다(상대 검증). Vidur는 용량 근처에서 오차가 커진다고 적었다. 셋 다 testbed보다 큰 규모는 검증하지 않았다.

**버전에 대한 사용자 판단(2026-11-29)**: v0.62는 v0.61에서 lock-out 결함(아무것도 decode하지 않는 인스턴스의 사용량 문턱이 내려가지 않아 그 인스턴스가
계속 새 요청을 받지 못하는 것) 하나를 고친 것이므로, 그 결함이 일어나지 않는 조건에서는 둘이 같다. 그래서 70B 혼합 한 시간 trace의 FluidServe 실측은
v0.61 run(2회)으로 v0.62를 대신한다. GPU는 지금 쓸 수 없다. 이 판단이 각 trace에서 성립하는지는 아래 2번 판정으로 시뮬레이터 안에서 확인한다.

## 무엇을 돌리나

모두 SIM-06과 같은 시뮬레이터 구성: BLIS `fluidserve-sim` 바이너리(md5 061288bc), step 식 `calib/l70_tp2_b200_v6.json`, scenario `l70-b200-tp2-v012g.yaml`, 4대,
노이즈 없음(결정론적), 프로파일 `deploy/profiling/llama31-70b-b200-tp2`. 정책 host는 FluidServe v0.61·Llumnix SLO = `simhost`(e3528a74), v0.62 = `simhost-v062`(3966888e).

이미 있는 것(같은 구성, v6): v0.61 혼합(`exp178bhr1`), v0.62 혼합(`sim06_k1`, 집단 1개 = 원래 trace), v0.62 chat만(`exp180hr1_dual62_chat25`),
v0.6 혼합·클래스 하나 셋(`exp161`, `exp164`), PolyServe 혼합·클래스 하나 셋(`exp175`, `exp165`).

새로 돌리는 것(9개, 스크립트 `/home/nxclab/scratch/simreplay/run_sim07.sh`, 3개씩 동시, nice 19):

| key | 정책 | 실측 run(요청 표의 출처) | tag |
|---|---|---|---|
| exp180hr1_dual_chat25 | v0.61 | 261126_2358_exp180hr1_fsxdual_onlychat25 | v6 |
| exp180hr1_dual_dr | v0.61 | 261127_0220_exp180hr1_fsxdual_onlydr | v6 |
| exp180hr1_dual_swe | v0.61 | 261127_0107_exp180hr1_fsxdual_onlyswe | v6 |
| exp180hr1_dual_dr | v0.62 | 같음 | v62 |
| exp180hr1_dual_swe | v0.62 | 같음 | v62 |
| exp168hr1_slot75inc | Llumnix SLO | 261119_1929_exp168hr1_slot75inc_shift | v6 |
| exp165hr1_slot75inc_chat25 | Llumnix SLO | 261117_2229_exp165hr1_slot75inc_onlychat25 | v6 |
| exp165hr1_slot75inc_dr | Llumnix SLO | 261118_0313_exp165hr1_slot75inc_onlydr | v6 |
| exp165hr1_slot75inc_swe | Llumnix SLO | 261118_0048_exp165hr1_slot75inc_onlyswe | v6 |

빠진 것: llm-d(BLIS가 논문 구성을 지원하지 않음, 결정 대기), Llumnix load-balance(이 서버에 70B 실측 run이 없음), 정적 요청률 run(요청 표를 아직 만들지 않음).

## 판정 규칙 (실행 전에 적음)

1. **실측 대조**: 조건 하나(정책 × trace)마다 지표 하나씩 — 모든 도착, admitted, 거절률, token goodput, 클래스별 admitted·모든 도착. 실측 평균과 시뮬레이션 값의
   차이가 max(문턱, 실측 반복 범위)보다 크면 그 지표는 "다르다". 문턱은 한 시간 trace 기준 4점(모든 도착, 거절률, 클래스별 모든 도착), 1점(admitted, 클래스별 admitted),
   goodput 5 %. 다른 지표는 방향(시뮬레이터가 높게/낮게)을 같이 적는다.
2. **v0.61 = v0.62 판단의 확인**: 같은 요청 표에서 v0.62 시뮬레이션과 v0.61 시뮬레이션의 차이가 위 문턱보다 크면 그 trace에서는 결함이 일어난다고 보고,
   그 trace에서 v0.61 실측으로 v0.62를 대신하지 않는다. chat만 있는 trace는 결함이 일어나는 것을 이미 안다(실측 v0.61 60.66/61.50, v0.62 71.95/72.48).
3. **상대 검증**: trace마다 정책 순위와 격차(FluidServe − PolyServe, FluidServe − Llumnix SLO의 모든 도착)가 실측과 같은지. 실측 격차의 범위는 두 정책 반복의 최소·최대 조합으로 잡는다.

## 결과 (2026-11-29 20:02, 9개 모두 성공; 표 전체 `sim07_table.py` 출력)

**v0.61 = v0.62 판단의 확인(판정 2)**
- 실측: 엔진마다 "처리 중인 요청 0"이 이어진 가장 긴 시간. 검출 방법은 lock-out이 알려진 chat만 v0.61 실측에서 55.6분·34.4분을 잡는다(커밋 `4983f00`의 설명과 같다).
  혼합·deepresearch만·swe만의 v0.61 실측 6개 run은 모두 2.1분 이하(v0.62 실측 1.9분 이하와 같은 수준) → **이 세 trace의 실측에서는 lock-out이 없었다.**
- 시뮬레이션: deepresearch만·swe만에서 v0.61과 v0.62의 정책 출력 파일이 **바이트 단위로 같다**(결함 경로가 한 번도 실행되지 않았다).
  혼합 trace에서는 다르다(v0.61 78.85, v0.62 84.84) — 실측에서는 일어나지 않은 결함 경로가 시뮬레이터 안에서는 실행된다. chat만에서는 반대로 실측의 lock-out(61.08)을
  시뮬레이터가 재현하지 못한다(73.41). **결함 경로가 실행되는지는 어느 한 순간에 인스턴스가 비는지에 달려 있어 시뮬레이터가 실측을 따라가지 못한다.** 주 버전 v0.62에는 이 경로가 없다.

**실측 대조(판정 1)** — 모든 도착: 실측 평균 [범위] (반복) / 시뮬레이션, 그리고 지표 중 "다르다"의 수

| 정책 | 혼합 (지표 10) | chat만 (4) | deepresearch만 (4) | swe만 (4) |
|---|---|---|---|---|
| FluidServe v0.62 (혼합·dr·swe 실측은 v0.61) | 84.58 [84.33–84.82] (2) / 84.84 — 0 | 72.21 [71.95–72.48] (2) / 73.17 — 0 | 43.62 [43.37–43.87] (2) / 42.79 — 0 | 65.24 [65.13–65.34] (2) / 64.55 — 0 |
| FluidServe v0.6 | 81.26 [80.60–81.90] (4) / 81.52 — 0 | 68.16 [67.89–68.42] (2) / 69.49 — 0 | 38.10 [37.86–38.32] (3) / 37.22 — 1 (admitted −1.16) | 54.04 [53.78–54.24] (3) / 53.52 — 0 |
| PolyServe (자기 run의 요청 표) | 53.75 [53.37–54.04] (4) / 52.81 — 4 | 19.93 [19.44–20.43] (2) / 20.25 — 0 | 31.66 [31.60–31.72] (2) / 31.83 — 0 | 42.05 [41.98–42.12] (2) / 41.44 — 0 |
| PolyServe (SIM-06 입력: v0.61 run의 요청 표, swe 75) | 53.75 (4) / 56.16 — 2 | | | |
| Llumnix SLO | 43.65 [43.53–43.79] (3) / 44.55 — 4 | 21.48 [21.41–21.55] (2) / 21.69 — 0 | 0.46 [0.45–0.47] (2) / 0.44 — 0 | 2.65 [2.64–2.66] (2) / 2.63 — 0 |
| FluidServe v0.61 (참고) | 84.58 (2) / 78.85 — 5 | 61.08 (2, lock-out) / 73.41 — 3 | 43.62 (2) / 42.79 — 0 | 65.24 (2) / 64.55 — 0 |

- 다른 지표가 나온 곳은 모두 **혼합 trace에서 과부하인 클래스의 admitted**다. PolyServe(자기 표): admitted +2.70, 거절률 +4.70, chat admitted +2.15, deepresearch 모든 도착 +5.31.
  PolyServe(SIM-06 입력): admitted +2.34, chat admitted +3.23. Llumnix SLO: admitted +2.26, chat admitted +5.64, deepresearch 모든 도착 −7.09, **deepresearch admitted −15.55**(실측 99.63, 시뮬 84.09 — 원인 미확인).
- 클래스가 하나만 있는 trace 12개 조건(정책 3 × trace 3, v0.6 포함 시 16개)은 v0.6 deepresearch admitted 하나 말고 모든 지표가 같다.
- **요청 표에 따른 차이**: 같은 trace를 PolyServe 자기 run의 요청 표로 돌리면 52.81, v0.61 run의 요청 표로 돌리면 56.16. 요청 표에는 그 실측 run에서 관찰된 출력 길이가 들어가므로
  run마다 조금씩 다르다. SIM-06은 두 정책에 같은 요청을 주기 위해 v0.61 run의 표를 쓴다.

**상대 검증(판정 3)** — 모든 도착의 정책 순위는 trace 넷 모두에서 실측과 같다(혼합: FluidServe > PolyServe > Llumnix SLO; chat만: FluidServe > Llumnix SLO > PolyServe;
deepresearch만·swe만: FluidServe > PolyServe > Llumnix SLO). 혼합 trace의 격차: FluidServe − PolyServe 실측 30.83 [30.29–31.45], 시뮬 32.03(자기 표) / 28.68(SIM-06 입력);
FluidServe − Llumnix SLO 실측 40.93 [40.54–41.29], 시뮬 40.29. 격차는 실측 범위 밖이지만 모든 도착 문턱 4점 안이다.
