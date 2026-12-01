# SIM-09 — FluidServe v0.62에서 판정 5(사용량 문턱 판정)만 끈 비교 (계획, 2026-12-01, 실행 전)

**종류**: 정책 포함 시뮬레이션(BLIS, 결정론적). 논문 arm 비교가 아니라 설계 질문에 답하는 ablation이다. GPU를 쓰지 않는다.
**사용자 지시(2026-12-01)**: "판정 5를 끈 비교를 시뮬레이터로 좀 해볼 수 있나? 지금 안 되면 llm-d 쪽 작업 끝나면 하게."
**동시에 도는 작업**: 다른 세션이 BLIS로 llm-d 포팅(SIM-08)을 하고 있다. 이 실험은 그 작업 트리(`/home/nxclab/blis`)와 그 세션의 runner·출력 이름을 건드리지 않는다(아래 "격리").

## 물음

v0.62에서 다른 것은 모두 그대로 두고 판정 5만 끄면(물리 stock 메모리 판정, 판정 1~4, 정렬은 그대로; λ = μ = 0; 정렬의 2번째 기준 priceCharge = 0),
결과가 어떻게 달라지는가. 특히 사용자가 물은 세 가지(2026-12-01 대화)에 데이터로 답한다.
1. 판정 5가 바꾸는 것은 받는 요청의 클래스 구성뿐인가, 처리한 토큰 수도 바꾸는가.
2. admitted가 나아지는가.
3. preemption이 줄어드는가.

지금까지의 근거는 다른 것을 함께 바꾼 비교뿐이다(가이드 9.5절): 8B 표준 budget에서 T(μ만, 1회) 76.47 대 D3(λ + μ, 2회) 88.83 / 89.53,
D0(메모리 판정 정의도 다름, 1회) 70.85 대 A(2회) 88.41 / 88.64. 70B 섞인 trace에서는 v0.6 대 v0.61이 총량은 같고 구성만 달랐다(메모리 판정과 class cap도 다름).

## 구성

| arm | 정책 | 바꾼 것 |
|---|---|---|
| `v62` (대조) | FluidServe v0.62 그대로(`--fluidserve-kv-price=dual`) | 없음. 새로 빌드한 같은 정책 host로 다시 돌린다(두 arm이 같은 바이너리에서 나오게) |
| `v62no5` | v0.62 + 새 모드 `--fluidserve-kv-price=stockonly` | 메모리 판정은 `stock`·`dual`과 같은 물리 stock 판정, 판정 5는 끔(`kvPriceDecides` false, `kvPricePaced` false). 그 밖의 플래그는 대조와 같다 |

새 모드는 코드 세 줄이다: `kvPriceStockOnly = "stockonly"`를 `kvPriceStockLike`에만 넣는다. 그러면 `evaluate`의 stock 메모리 판정은 그대로 돌고,
`priceCandidate`의 결과는 가능 여부에 쓰이지 않으며 `priceCharge`는 0이 되어 정렬에 영향을 주지 않는다. 받지 못한 수요 기록과 λ 갱신은 돌지만 결정에 쓰이지 않는다.
단위 테스트: (1) 같은 상태에서 `stockonly`의 가능 여부 = `dual`에서 문턱 판정을 뺀 가능 여부, (2) λ > 0이어도 `stockonly`는 거절하지 않음.

**정책 host**: 바깥 저장소 브랜치 `simhost-v062`(`a32c2b5`, v0.62 정책 + `cmd/simhost`) 위에 새 브랜치 `sim09-stockonly`. 빌드는 새 worktree에서,
바이너리는 `/home/nxclab/tools/staging/simhost-v062-sim09`(새 이름). 대조 arm도 이 바이너리로 돈다.
**BLIS**: 지금 `/home/nxclab/blis/bin/blis`(md5 `061288bc…`, SIM-07의 swe만·자료 조사만 v0.62 run과 같은 바이너리)를 `/home/nxclab/tools/staging/blis-sim09`로 **복사**해 고정한다.
다른 세션이 작업 트리를 다시 빌드해도 이 실험은 영향을 받지 않는다.

**사전 확인(실행 전)**: 새 정책 host의 대조 arm으로 SIM-07의 v0.62 run 하나(자료 조사만, 같은 BLIS md5)를 다시 돌려, 정책 출력 파일 md5가 기록(`805d23c4…`)과 같은지 본다.
다르면 멈추고 원인을 찾는다(바이너리 차이로 결정이 달라지면 이 비교의 대조를 새로 잡아야 한다).

## 조건 (각 arm 결정론 1회)

| 조건 | 입력 | step 시간 식 | 비고 |
|---|---|---|---|
| 70B × 4 섞인 한 시간 trace | SIM-06 4대 입력(`sim06_k1`, 측정 v0.61 run의 요청 표) | `l70_tp2_b200_v6.json` | v0.62 시뮬 84.84 대 실측 84.58(SIM-07) |
| 70B × 4 대화만 2.5배 | SIM-07과 같은 입력 | v6 | |
| 70B × 4 coding agent만 | 같음 | v6 | |
| 70B × 4 자료 조사만 | 같음 | v6 | |
| 8B × 8 표준 budget 한 시간 trace | 실측 v0.61 run `261123_1907_exp178hr1_fsxdual_shift62`의 요청 표로 새로 만든다(기존 도구 `policy_arrivals.py`) | `l8_tp1_b200_v3.json` | 판정 5가 만들어진 조건(KV가 먼저 한계). 8B 정책 포함 시뮬은 v0.6·PolyServe run 재현만 확인됨(SIM-04: 13개 지표 중 2개 다름). v0.62 대조 arm이 실측 v0.61 2회(88.83 / 89.53)를 재현하는지도 같이 본다 |

## 판정 규칙 (실행 전)

지표: 모든 도착, admitted, 거절률, token goodput, 클래스별 모든 도착·admitted·거절률, preemption(시뮬 안에서는 같은 입력이므로 두 arm 사이 비교 가능).
"다르다" = |두 arm의 차이| > 문턱. 문턱은 한 시간 trace 기준 모든 도착·거절률·클래스별 모든 도착 4점, admitted·클래스별 admitted 1점, goodput 5 %.
결정론 1회이므로 반복 범위는 0으로 둔다. SIM-04 후속의 관찰(닫힌 고리 정책은 순간 몰림 구간에서 1 % 차이로 갈라질 수 있다)이 있으므로, 차이가 문턱의 2배 안이면 "잠정"으로 적는다.
(정정, 2026-12-01 실행 전: 처음에는 여기에 "식을 ±1 % 흔든 추가 run을 제안한다"를 적었으나 지웠다. 시뮬레이션은 결정론으로 둔다는 사용자 지시(2026-11-29)에 어긋나는 방법 추가라서다.)

예상과 반증:
- **8B 표준**: `v62no5`의 모든 도착이 대조보다 4점 넘게 낮을 것이다(근거: T 76.47·D0 70.85 대 D3 88.83 / 89.53). 차이가 4점 이하이면 "8B에서 판정 5가 모든 도착을 올린다"는 반증된다.
  token goodput도 대조가 5 % 넘게 많을 것이다(T 75,407 대 D3 83,980 / 84,344). 아니면 "KV가 한계일 때 토큰 수도 늘린다"가 반증된다.
- **70B 섞인 trace**: 모든 도착·token goodput은 차이 없음(4점·5 % 안), chat 모든 도착은 `v62no5`가 낮고 deepresearch는 높을 것이다(각 4점 넘게).
  총량이 4점 넘게 다르면 "70B에서는 구성만 바꾼다"가 반증된다.
- **단일 클래스 trace**: 클래스가 하나라 고를 여지가 작으므로 모든 지표에서 차이 없음을 예상한다. 다르면 같은 클래스 안에서 prompt 길이로 고르는 효과가 있다는 뜻이다.
- **admitted와 preemption**: 판정 5가 admitted를 올린다거나 preemption을 줄인다는 근거는 지금 없다. `v62no5`가 admitted에서 1점 넘게 낮거나 preemption이 뚜렷이 많으면
  그 근거가 처음 생기는 것이다.

## 격리 (다른 세션과 겹치지 않게)

- `/home/nxclab/blis` 작업 트리, `run_llmd_sim.sh`, SIM-08 출력 이름을 건드리지 않는다. `run_policy_sim.sh`는 고치지 않고 환경 변수(`BLIS_BIN`, `SIMHOST_BIN`)로만 바이너리를 지정한다.
- 출력 태그는 `sim09v62`, `sim09no5`로 새로 쓴다(기존 run 디렉토리와 이름이 겹치지 않는지 실행 전에 확인).
- 동시에 3개까지, `nice 19`. 시작 시점 부하 21 / 72코어, 메모리 여유 약 2.1 TB.

## 추가 조건 (2026-12-01, 실행 전, 사용자 지시)

사용자 지시(2026-12-01, 어떤 결과도 나오기 전): 8B × 8에서 두 조건을 더 돌린다. 두 arm(`v62` 대조, `v62no5`) 각각 결정론 1회, 격리 규칙과 판정 규칙은 위와 같다
(한 시간 trace 문턱 4점 / admitted 1점 / goodput 5 %, 차이가 문턱의 2배 안이면 "잠정"). 잡음을 넣거나 식을 흔든 run은 돌리지 않는다.

| 조건 | 요청 표의 출처(실측 run) | 정책 인자(`sim_inputs/args/`, 새 파일) | 채점 환경 |
|---|---|---|---|
| 8B × 8 **절반 budget** = 제출 논문의 8B 조건(chat 2.5 s / 25 ms, deepresearch 5 s / 50 ms, swe 3.5 s / 38 ms) | v0.61 `261123_1510_exp177bhr1_fsxdual_shift62h` | 그 run의 기동 인자 그대로 `exp177bhr1_v061_8b_h.args`(`--fluidserve-class-budgets 25:decode:38,50:decode:25,100:decode:50`, 표준 budget 8B 인자와 이 줄 하나만 다르다); `v62no5`는 `--fluidserve-kv-price stockonly` 한 줄만 다른 `exp177bhr1_v061_8b_h_stockonly.args` | `FS_CHAT_TTFT_S=2.5 FS_DR_TTFT_S=5 FS_SWE_TTFT_S=3.5 FS_CHAT_TBT_MS=25 FS_DR_TBT_MS=50 FS_SWE_TBT_MS=38`(evidence §12의 절반 budget 채점, `/home/nxclab/scratch/exp176/score.py`와 같은 값) |
| 8B × 8 **더 빡빡한 budget**(chat 2.5 s / 15 ms, deepresearch 5 s / 35 ms, swe 3.5 s / 25 ms; evidence §12.4) | v0.6 `261123_0809_exp176hr2_fsg10dl_shift62t`(같은 trace) | 8B 표준 budget의 v0.62 인자 `exp178hr1_v061_8b.args`에서 `--fluidserve-class-budgets`만 `25:decode:25,50:decode:15,100:decode:35`로 바꿔 만든 `v062_8b_tight_built.args`(어느 실측 run의 기동 인자도 아니다); `v62no5`는 `v062_8b_tight_built_stockonly.args` | `FS_CHAT_TTFT_S=2.5 FS_DR_TTFT_S=5 FS_SWE_TTFT_S=3.5 FS_CHAT_TBT_MS=15 FS_DR_TBT_MS=35 FS_SWE_TBT_MS=25` |

- 요청 표는 8B 표준 budget과 같은 절차(SIM-04에서 `exp170hr1_v06_8b`를 만든 순서: `collect_output_lengths.py` → `build_prompts.py` → `build_requests.py` → `policy_arrivals.py`)로 만든다.
  요청마다의 첫 토큰 budget(2.5 / 5 / 3.5 s)은 그 run의 워크로드 설정에서 요청 표로 들어가고, 토큰 간격 budget은 정책 인자의 `--fluidserve-class-budgets`에서 정책이 읽는다.
- **절반 budget**: 대조 arm이 실측 v0.61 1회(모든 도착 87.43, admitted 99.80, 거절률 12.28 %, token goodput 81,883 tok/s, 클래스별 모든 도착 chat 96.8 / deepresearch 58.1 / swe 89.0;
  evidence §13.2)를 재현하는지도 SIM-04의 문턱으로 본다(실측 1회이므로 반복 범위는 0).
- **더 빡빡한 budget: 이 budget에는 FluidServe v0.61·v0.62의 실측 run이 없다.** 그래서 대조 arm을 실측과 대조할 수 없고, **시뮬레이터 안에서 두 arm을 비교한 결과만 뜻이 있다.**
  도착과 출력 길이는 v0.6 run의 요청 표에서 온다(그 run에서 거절되어 관찰되지 않은 출력 길이는 같은 trace의 다른 run들에서 모은 값으로 채우는 것이 다른 조건과 같다).
- 예상: 사용자는 두 조건의 예상을 따로 적지 않았다. 관련된 실측은 절반 budget에서 T(GPU 시간 쪽 문턱만, 1회) 87.28과 D3(두 문턱, 1회) 87.43이 같았다는 것(§13.2) 하나이고,
  판정 5 전체를 끈 실측은 어느 budget에도 없다. 두 조건은 위의 지표별 판정 규칙으로만 읽는다.

## 결과

(실행 후)
