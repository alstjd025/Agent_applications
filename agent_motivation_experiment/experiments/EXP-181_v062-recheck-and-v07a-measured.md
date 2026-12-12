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
