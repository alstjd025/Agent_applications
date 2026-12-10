# SIM-14 — v0.7-alpha slack-now를 SIM-09의 나머지 여섯 조건에서 (계획·실행 2026-12-11, 비교용, 채택 아님)

**종류**: 정책 포함 시뮬레이션(BLIS, 결정론적, CPU).
**사용자 지시(2026-12-11)**: "다른 조건들도 해봐 시뮬로".
**앞 실험**: SIM-13. 70B 섞인 한 시간 trace에서 slack-now(prefill 지연은 처리 중 요청이 지금 앞서 있는 여유 안에서만 받고, 지금 step 시간이 각 요청의 필요 속도 이하여야 하며, 필요 속도가 빈 인스턴스 step보다 빨라야 하는 요청만 뺌; step 시간은 지금 구성 + q로 고정)가 v0.62와 모든 도착 84.84 대 84.84, admitted 99.49 대 99.97로 같은 수준이었다(문턱 안). 그 결과가 조건 하나, 결정론 1회라 다른 조건에서 성립하는지 본다.

## 구성

정책 host `/home/nxclab/tools/staging/simhost-v07a-r11` md5 `e70cb1e9d8efd01fe85c9a943524ae86`(Llumnix `502b0f1`), BLIS `blis-v07a-progress-r2`. 진행 보고 켬, 정책 지표 10초, 실제 상태 기록 끔, trace 끔. 태그 `sim14s`.
인자: SIM-09 대조 인자 파일 그대로 + slack-now 플래그 여섯 줄(`sim_inputs/args/sim14s_<원래 이름>.args`). 절반·더 빡빡한 budget은 SIM-09와 같은 채점 환경 변수.

| 조건 | 요청 표(key) | 대조 (SIM-09, 같은 입력) |
|---|---|---|
| 8B × 8 표준 budget | `exp178hr1_v061_8b` | `sim09v62`, `sim09no5` |
| 8B × 8 절반 budget (chat 2.5 s / 25 ms, deepresearch 5 s / 50 ms, swe 3.5 s / 38 ms) | `exp177bhr1_v061_8b_h` | 같음 |
| 8B × 8 더 빡빡한 budget (chat 2.5 s / 15 ms, deepresearch 5 s / 35 ms, swe 3.5 s / 25 ms) | `exp176hr2_v06_8b_t` | 같음 |
| 70B × 4 자료 조사만 | `exp180hr1_dual_dr` | 같음 |
| 70B × 4 대화만 2.5배 | `exp180hr1_dual62_chat25` | 같음 |
| 70B × 4 coding agent만 | `exp180hr1_dual_swe` | 같음 |

## 판정 규칙 (실행 전)

문턱: 모든 도착·거절률·클래스별 모든 도착·클래스별 거절률 4점, admitted·클래스별 admitted 1점, token goodput 대조 값의 5 %. 결정론 1회라 반복 범위 0, 문턱보다 크고 2배 이하이면 "다르다(잠정)". 지표마다 따로 판정한다. ladder95(주)와 ladder100을 같이 낸다.

예상과 반증:
- **admitted**: 모든 조건에서 v0.62보다 1점 넘게 낮지 않을 것이다. 1점 넘게 낮은 조건이 있으면 "slack-now가 받은 요청을 v0.62만큼 지킨다"가 그 조건에서 반증된다.
- **70B 단일 클래스 셋**: 판정 5가 단일 클래스에서는 효과가 작았으므로(SIM-09) 모든 도착은 v0.62와 차이 없을 것이다.
- **8B 셋**: KV가 먼저 한계인 조건이라 판정 5(사용량 문턱)가 크게 도왔다(SIM-09 8B 표준: 켬 89.95, 끔 74.92). slack-now에는 판정 5가 없으므로 모든 도착이 v0.62보다 낮고 `sim09no5` 근처일 것이다. `sim09no5`보다 4점 넘게 높으면 물리 KV 판정 D와 slack-now가 판정 5의 몫을 일부 대신한다는 뜻이다.
- **결정 시간**: 8B는 인스턴스 8대에 요청이 많아 결정 시간이 70B보다 길 것이다. 값만 적는다.

## 실행

`/home/nxclab/scratch/simreplay/sim11/run_sim14.sh`(동시에 세 개까지, nice 19). 출력 태그 `sim14s`는 쓰인 적이 없음을 확인했다.

## 결과

(실행 중)
