# sim_inputs — BLIS 시뮬레이션의 입력 (2026-11-27부터 git으로 관리, 사용자 결정)

정책 포함 시뮬레이션(`analysis_scripts/sim/run_policy_sim.sh`)이 읽는 작은 입력 파일들이다. 시뮬레이션 run마다
`sim_manifest.json`이 이 파일들의 경로와 md5를 기록하므로, **한 번 쓴 파일은 고치지 않고 새 이름으로 만든다**(측정 입력 파일과 같은 규칙).
2026-11-27 이전 시뮬레이션의 manifest에는 `/home/nxclab/scratch/simreplay/{blis-inputs/scen,calib,args}` 경로가 적혀 있다. 이 디렉토리의 파일은
그 사본이고 md5가 같다(26개 확인).

| 디렉토리 | 내용 |
|---|---|
| `scen/` | BLIS scenario. `l70-b200-tp2-v012g.yaml`(Llama-3.1-70B TP=2, vLLM 0.12 맞춤), `l8-b200-tp1-v012g.yaml`(Llama-3.1-8B TP=1). 나머지 둘은 SIM-01의 비교용(0.12 기본값 / 0.34 기본값) |
| `calib/` | step 시간 식(`BLIS_STEP_MODEL`). 아래 표 |
| `args/` | 재현할 실측 run의 스케줄러 인자(대시보드 기록기가 남긴 기동 인자). `@파일`로 정책 host에 준다 |
| `dummy.yaml`, `dummy.csv` | `blis replay`가 요구하는 trace 인자 자리채움. 정책 포함 모드에서는 도착을 `BLIS_POLICY_ARRIVALS`에서 읽는다 |

스케줄러 profiling 디렉토리(`--sim-profiling-dir`)는 바깥 저장소의 `deploy/profiling/<model>`이다(ConfigMap과 md5가 같다).

## step 시간 식

모두 계측 클래스가 남긴 step 로그로 맞췄다(SIM-02 70B, SIM-04 8B). 시간 단위 ms.

| 파일 | 형태 | 맞춘 데이터 | 상태 |
|---|---|---|---|
| `l70_tp2_b200_v1.json` | decode context를 요청마다 전부 센다 | 70B 통제 칸(순수 decode·순수 prefill) | 이전 70B 기준 식. FluidServe v0.6·D3 v0.61 재현, PolyServe 과부하 run과 FluidServe swe만 run은 벗어남(SIM-03) |
| `l70_tp2_b200_v2~v4.json` | v1 + 항 하나씩 | 재생 포함 | 시험용, 쓰지 않는다(SIM-02·SIM-03) |
| `l70_tp2_b200_v5.json` | 사용 중인 KV + 공유 재읽기(0.405배) | 70B 통제 칸 + 공유 칸 | 재생에서 약 5 % 과소, 배율 없이 쓰지 않는다 |
| `l70_tp2_b200_v6.json` | v5 × 1.0526 | 배율은 70B 엔진 재생 셋에서 | 70B 기준 식(2026-11-27부터). PolyServe chat만·FluidServe swe만 재현. D3 v0.61의 결정론 1회는 burst에서 연쇄해 벗어나지만 식을 ±1 % 흔들면 실측 범위 — 식의 오차가 아니라 정책의 되먹임이 갈라지는 것(SIM-04 후속) |
| `l8_tp1_b200_v1.json` | v1과 같은 형태 | 8B 통제 칸 | 8B 재생 +10.4 % |
| `l8_tp1_b200_v2.json` | 사용 중인 KV + 공유 재읽기(0.418배) | 8B 통제 칸 + 공유 칸 | 재생 −5.5 % |
| `l8_tp1_b200_v3.json` | v2 × 1.0526(70B에서 정한 배율) | 8B 데이터로는 맞추지 않음 | 8B 기준 식. 8B 재생 −0.5 %, 8B v0.6 한 시간 run 13개 지표 중 2개만 다름(SIM-04) |
