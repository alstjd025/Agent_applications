# EXP-181 — 실측: v0.62를 70B 섞인 trace에서 처음 재고, 수정 뒤 v0.7-alpha slack-now를 70B 섞인 trace와 8B 표준에서 잰다 (계획 2026-12-12)

**사용자 지시(2026-12-12)**: "지금 상태(수정뒤 slack now)로 한번 GPU써서 70B 섞인거랑 8B표준 한번 돌려봐. v0.62도 70B만 한번 돌려서 예전이랑 상태가 다른건 없는지 확인하고." GPU 사용은 2026-12-10부터 허락됨(필요할 때, `gpu_idle.sh stop`과 사전 점검, 다른 사용자 확인).

## 미리 알아 둔 것

- **"예전"은 v0.61 실측이다.** 시뮬레이터가 재현하는 70B 섞인 trace의 실측 run은 EXP-178b(`261123_2138_exp178bhr1_fsxdual_shift`, `..._2248_exp178bhr2_...`)이고 v0.61(arm `fsxdual`, 스케줄러 `1de94045`)으로 쟀다: 모든 도착 84.82 / 84.33, admitted 99.97 / 99.95(EXP-178 기록). v0.62는 이 trace에서 실측한 적이 없다(v0.62 명세 §2, 2026-11-29 사용자 결정으로 다시 재지 않음). v0.62와 v0.61의 차이는 빈 인스턴스의 문턱 변수를 0으로 두는 것 하나이고, 그 run들에서는 인스턴스가 비는 일이 없었다고 기록되어 있다. 시뮬레이터의 v0.62는 84.84(`sim09v62`, 같은 채점).
- 8B 표준도 실측은 v0.61뿐이다(EXP-178 `261123_1907_exp178hr1_fsxdual_shift62` 88.83, r2 89.53).
- 클러스터 상태(2026-12-12): 스케줄러 deployment가 EXP-180 이후 9일째 CrashLoopBackOff(bin/의 idle 바이너리 3251836a가 남은 인자 `--fluidserve-gate-utilisation`을 모름). 체인이 바이너리를 넣고 다시 시작하므로 측정에는 영향 없다.

## 구성

| run | 체인 | arm | 스케줄러 | 게이트웨이 | 함대·변형 |
|---|---|---|---|---|---|
| 1 | A | `fsxdual62` (v0.62) | `scheduler-exp180-v062` `7617e00d` | `gateway-connreuse2` `3590c1af` | 70B × 4, `shift` |
| 2 | A | `fsxv07a` (v0.7-alpha slack-now, B8 수정 뒤) | `scheduler-v07a-41665e7` `611ba2d1` | `gateway-v07a-41665e7` `3b906d25`, `--notify-progress=true` | 70B × 4, `shift` |
| 3 | B | `fsxv07a` | 같음 | 같음 | 8B × 8, `shift62` |

- v0.7-alpha 바이너리: Llumnix 브랜치 `v07-alpha` `41665e7`. 게이트웨이 코드는 v0.62 게이트웨이(연결 재사용 포함)에 진행 보고만 더한 것이다(`git diff b2cf6b4 41665e7 -- cmd/gateway pkg/gateway`: 7 파일, 추가만).
- arm `fsxv07a`(`/home/nxclab/scratch/exp172/arms/fsxv07a.env`) = `fsxdual62` + `FS_TRAJECTORY=true FS_TRAJ_SLACK=slack-now FS_TRAJ_DEADLINE=arrival FS_TRAJ_ROUTING=loss FS_PROGRESS_SOURCE=report FS_TRAJ_PACE=now GW_NOTIFY_PROGRESS=1`. 드라이버 기본 env와 합쳐 배포될 스케줄러 인자를 미리 계산해 시뮬레이터 arm `sim15s` 인자(결정 trace 제외)와 플래그마다 대조했다: 같다.
- 바뀐 실행 도구(측정 전에, 측정 중에는 손대지 않음): `ms_dev/scripts/set_scheduler_profiling.py`에 위 여섯 플래그와 시작 줄 검사, `GW_NOTIFY_PROGRESS` → 게이트웨이 `--notify-progress`(원지 않으면 제거) 추가(C14; 백업 `/home/nxclab/tools/bin-backup/set_scheduler_profiling.py.pre-exp181`). 드라이버 `k8s/exp07/run_exp181_hour.sh` = `run_exp175_hour.sh`의 사본, prep 단계가 v0.7-alpha 플래그도 지운다. 체인 A `/home/nxclab/scratch/exp181/c70/run.sh`(EXP-180 체인 사본, 줄마다 게이트웨이 지정, 끝에서 v0.7-alpha 인자 제거), 체인 B `/home/nxclab/scratch/exp181/c8/run.sh`(EXP-178 체인 사본, A가 끝난 뒤 시작). 세션 접두어 `exp181h`(쓰인 적 없음 확인).
- 같은 시간에 CPU에서 SIM-16 시뮬레이션 넷이 nice 19로 돈다(GPU 안 씀).

## 판정 규칙 (실행 전)

채점은 ladder95, swe는 `FS_SWE_TBT_MS=75 FS_SWE_TTFT_S=7`. 반복 1회씩이라 반복 범위 대신 기록된 편차를 쓴다: 한 시간 trace의 같은 arm 세션 간 차이 최대 4.6점(CLAUDE.md), 문턱 모든 도착·거절률·클래스별 모든 도착 4점, admitted·클래스별 admitted 1점, token goodput 5 %.

1. **클러스터가 예전과 같은가 (run 1)**: v0.62 run 1의 모든 도착이 v0.61 실측 두 번의 범위(84.33~84.82)에서 4.6점 넘게 벗어나지 않고 admitted가 99.95보다 1점 넘게 낮지 않으면 "예전과 다르지 않다". 벗어나면 run 2·3의 해석을 멈추고 원인(엔진, 게이트웨이, 바이너리, 부하 생성)을 먼저 찾는다. 시뮬레이터 `sim09v62` 84.84와의 차이도 적는다.
2. **v0.7-alpha 70B (run 2 대 run 1, 같은 세션)**: 지표마다 위 문턱으로 판정한다. 시뮬레이터 예상(`sim15s` 대 `sim09v62`)은 모든 도착 86.93 대 84.84(차이 없음), admitted 99.31 대 99.97(차이 없음)이었다. admitted가 run 1보다 1점 넘게 낮으면 "slack-now가 받은 요청을 v0.62만큼 지킨다"는 시뮬레이터 결론이 실측에서 반증된다.
3. **v0.7-alpha 8B (run 3)**: v0.62 8B 실측이 없으므로 v0.61 실측(88.83, 89.53)과 시뮬레이터 `sim15s`(81.89)·`sim09v62`(89.95)를 나란히 적는다. 시뮬레이터 예상대로면 v0.61 실측보다 약 8점 낮다.
4. **실측에서만 볼 수 있는 것**: (a) 정책 결정 시간이 실제 지연에 더해지는 영향 — 시뮬레이터는 결정 시간을 지연에 넣지 않았다(8B 표준 p99 71.8 ms). 스케줄러 지표와 게이트웨이의 대기·fallback을 적는다. 게이트웨이 fallback(스케줄러 응답 실패로 round-robin)이 2,000을 넘으면 체인이 멈춘다. (b) 진행 보고가 실제로 흘렀는지: 게이트웨이 인자에 `--notify-progress`, 스케줄러 지표 `scheduler_fluidserve_traj_progress_fallback_total`(보고 없이 추정으로 돌아간 횟수)이 0이어야 하고, 아니면 run 2·3은 report 모드 결과로 쓰지 않는다. (c) 완료된 요청을 궤적에서 뺀 횟수(`..._completed_skipped_total`)가 0보다 커야 한다(B8 수정 경로가 실측에서도 쓰였는지).

## 실행

체인 A 2026-12-12 17:30 KST 시작. Sionna 종료 뒤 엔진 4대 응답까지 14분(평소 8~9분), GPU 최고 29 °C. 결과 디렉토리 이름은 러너 파드 시계(미국 태평양)라 9시간 늦게 찍힌다.

### run 1: v0.62, 70B 섞인 trace (`261212_0047_exp181hr1_fsxdual62_shift`, 부하 17:46~18:56 KST)

점검: `stack ok`, 적용한 FluidServe 플래그 전부 `verified`(kvprice=dual, instancecap=false), 정책 fluidserve 확인, 파드 안 스케줄러 `7617e00d`·게이트웨이 `3590c1af`, 게이트웨이 재시작 0, fallback 0, 엔진 4대 serving, 워크로드 `7000 25 None dyn60_shift_m2Am1B_b1045.csv 12`.

| 지표 (ladder95) | 값 |
|---|---|
| 모든 도착 | 84.80 |
| admitted | 99.98 |
| 거절률 | 15.00 |
| token goodput (tok/s) | 11,706 |
| chat 모든 도착 | 96.90 |
| chat admitted | 99.99 |
| deepresearch 모든 도착 | 52.25 |
| deepresearch admitted | 100.00 |
| swe 모든 도착 | 77.73 |
| swe admitted | 99.89 |
| preemption | 25 |

**판정 1(클러스터가 예전과 같은가)**: 모든 도착 84.80은 v0.61 실측 범위(84.33~84.82) 안이고, admitted 99.98은 99.95보다 낮지 않다 → **예전과 다르지 않다.** 시뮬레이터 `sim09v62`(84.84, admitted 99.97, preemption 16)와도 모든 도착 차이 0.04점이다. 스케줄러의 iteration 예측 ÷ 실측 1.002.

### run 2: v0.7-alpha slack-now(B8 수정 뒤), 70B 섞인 trace (`261212_0202_exp181hr1_fsxv07a_shift`, 부하 19:01~20:14 KST)

점검: `stack ok`, 여섯 v0.7-alpha 플래그 포함 전부 `verified`(시작 줄 trajectory=true, trajslack=slack-now, trajpace=now, progresssource=report), 파드 안 스케줄러 `611ba2d1`·게이트웨이 `3b906d25`, 게이트웨이 인자에 `--notify-progress=true`, 게이트웨이 재시작 0, fallback 0. 진행 보고: 스케줄러가 받은 보고 약 410만 건(run 중간), 보고 없이 추정으로 돌아간 횟수 0, 완료 통지로 궤적에서 뺀 횟수 225,543 → 판정 4(b)(c) 충족, report 모드 결과로 쓴다.

| 지표 (ladder95) | run 1 v0.62 | run 2 v0.7-alpha | 시뮬레이터 v0.62 `sim09v62` | 시뮬레이터 v0.7-alpha `sim15s` |
|---|---|---|---|---|
| 모든 도착 | 84.80 | 86.89 | 84.84 | 86.93 |
| admitted | 99.98 | 99.39 | 99.97 | 99.31 |
| 거절률 | 15.00 | 12.39 | 15.03 | 12.35 |
| token goodput (tok/s) | 11,706 | 12,282 | 11,732 | 12,305 |
| chat 모든 도착 | 96.90 | 96.67 | 96.82 | 96.60 |
| chat admitted | 99.99 | 99.18 | 99.98 | 99.10 |
| deepresearch 모든 도착 | 52.25 | 61.46 | 52.90 | 61.58 |
| deepresearch admitted | 100.00 | 100.00 | 100.00 | 99.99 |
| swe 모든 도착 | 77.73 | 79.74 | 77.44 | 80.22 |
| swe admitted | 99.89 | 99.89 | 99.85 | 99.78 |
| preemption | 25 | 88 | 16 | 109 |

**판정 2 (run 2 대 run 1, 같은 세션)**: 모든 도착 차이 없음(86.89 대 84.80), admitted 차이 없음(99.39 대 99.98, 0.59점), 거절률 차이 없음, token goodput 차이 없음(4.9 %), chat·swe 모든 도착과 admitted 차이 없음(chat admitted 0.81점), **deepresearch 모든 도착 다르다(61.46 대 52.25, 높음)·거절률 다르다(38.18 대 47.39)**. admitted가 1점 넘게 낮지 않으므로 "slack-now가 받은 요청을 v0.62만큼 지킨다"는 시뮬레이터 결론은 실측에서 반증되지 않았다. 시뮬레이터 예측과 실측이 모든 지표에서 1점 안으로 맞는다(모든 도착 86.93 대 86.89).
- 관측: chat 가운데 평균 토큰 간격이 budget 50 ms를 넘은 요청이 run 1 5.3 %에서 run 2 26.7 %로 늘었다(ladder95로는 대부분 성공; 마감을 어긴 chat 8건 대 513건). 평균 토큰 간격 p50 46.4 → 49.6 ms. slack-now가 지금 step 시간을 필요 속도까지 허용하므로 budget 가까이에서 돈다는 뜻이다.
- **결정 시간(실측, 스케줄러 `request_full_mode_schedule_duration`)**: v0.62 평균 0.35 ms(98.8 %가 0.1 ms 이하), v0.7-alpha 평균 30.1 ms, 10 ms 이하 45.5 %, 20 ms 이하 68.7 %, 100 ms 초과 7.9 %. 시뮬레이터가 잰 정책 호출만의 시간(p50 2.55 ms, p99 19.6 ms)보다 훨씬 길다. 이 trace에서는 TTFT p50 0.35 s·p99 5.45 s로 run 1(0.36 / 5.52 s)과 같아 점수에 드러나지 않았지만, 요청이 초당 약 171건 오는 8B 표준(run 3)에서는 결정이 밀릴 위험이 있다(C13). 게이트웨이의 스케줄링 대기 횟수는 14,476(run 1 7,893), 평균 1.54 s(run 1 1.59 s).

### run 3: v0.7-alpha slack-now, 8B 표준 — **측정 무효(스케줄러 과부하)**

- **1차 시도**(체인 B, `/home/nxclab/scratch/exp181/c8/`, 결과 디렉토리 `261212_0328_exp181hr1_fsxv07a_shift62`): 러너가 run 시작 때 엔진을 처음부터 다시 띄웠는데 포트 8001 엔진이 1,200초 안에 요청을 받지 않아(`engines NOT serving after 1200s: [8001]`) 부하 없이 끝났다. 측정값 없음. 알려진 간헐적 엔진 재시작 실패(`exp-run` §4d)이며 v0.7-alpha와 무관하다(바이너리·플래그 검증은 통과).
- **재시도**(체인 B 사본, `/home/nxclab/scratch/exp181/c8b/`, `261212_0404_exp181hr2_fsxv07a_shift62`, 부하 21:03~22:14 KST): 엔진 8대 serving, `verified` 전부 통과, 파드 안 스케줄러 `611ba2d1`·게이트웨이 `3b906d25`(`--notify-progress`), 워크로드 `7000 25 dyn60_shift_m2Am1B_b1045_x620.csv 36`. 그러나 스케줄러가 결정을 따라가지 못했다.
  - 스케줄러 `request_full_mode_schedule_duration`(run 끝): 호출 855,992번, 평균 4.41 s, 100 ms 이하 15.5 %(10 ms 이하 8.9 %). run 시작 24분 뒤에는 호출 137,436번에 평균 12.5 s, 100 ms 초과 78 %였다. 70B run 2는 평균 30.1 ms였다.
  - 게이트웨이가 스케줄러 응답을 기다리다 시간 초과(`context deadline exceeded`)로 round-robin을 쓴 횟수(`gateway_scheduling_fallback_total`) 351,944(21:27에 1분당 약 4,093). 체인이 미리 정한 규칙(> 2,000)으로 멈췄다.
  - 기록용 점수(ladder95, 판정에 쓰지 않음): 모든 도착 54.20, admitted 79.12, 거절률 31.38 %, token goodput 63,362 tok/s, preemption 36,910. TTFT p50 2.45 s, p90 12.24 s, p99 23.18 s(budget 5 s). 실패의 대부분이 첫 토큰 마감 위반(chat 58,894건)이다 — 결정 대기와 admission 없이 들어온 요청이 만든 것이다.
  - 진행 보고는 흘렀다(추정 대체 0, 완료 요청 제외 6,443,481).
- **판정 3**: 이 run은 v0.7-alpha의 admission 판정을 잰 것이 아니라 결정 비용 때문에 스케줄러가 밀린 상태를 잰 것이므로 v0.7-alpha 8B 결과로 쓰지 않는다. 대신 **판정 4(a)의 답**이다: 요청이 초당 약 171건 오는 8B 표준에서 v0.7-alpha의 결정 비용은 시스템을 무너뜨린다. 시뮬레이터는 정책 계산만 쟀고(8B 중앙값 5 ms) 결정 시간을 지연에 더하지 않아(`BLIS_ZERO_HOST_OVERHEADS=1`) 이것을 보이지 못했다. 실측에서 스케줄러 서버가 한 결정에 쓴 시간은 70B에서도 정책 계산의 약 10배였다(평균 30 ms 대 시뮬레이터 p50 2.55 ms) — 원인(스케줄러 안의 잠금 대기, 상태 처리, 동시 요청)은 아직 확인하지 않았다.
- 체인 정리: 70B 함대 객체 복원(PROFILE_DIR `llama31-70b-b200-tp2`), bin/ idle(3251836a, 590242b0), 스케줄러 인자에서 v0.7-alpha 플래그 제거, Sionna 재시작(22:15). 결과·지표 파일은 `c8b/`에 둔다.

## 요약 (2026-12-12)

1. 클러스터는 예전과 같다(v0.62 70B 84.80, v0.61 실측 범위 안).
2. 수정 뒤 v0.7-alpha slack-now는 70B 섞인 trace 실측에서 v0.62와 지표마다 차이 없음(deepresearch 모든 도착만 높음)이고 시뮬레이터 예측과 1점 안으로 맞는다.
3. 8B 표준에서는 결정 비용 때문에 스케줄러가 밀려 측정이 성립하지 않았다. 결정 비용(C13)을 줄이기 전에는 v0.7-alpha를 8B 규모에서 잴 수 없다.
