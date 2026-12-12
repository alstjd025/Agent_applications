# EXP-182 — 실측: 결정 비용을 고친 v0.7-alpha slack-now를 70B 섞인 trace와 8B 표준에서 (계획 2026-12-13 04:2x)

**사용자 지시(2026-12-13 새벽)**: "저 스케줄링 오버헤드부터 해결해봐 … 구현하고 실험해." EXP-181에서 v0.7-alpha의 8B 표준 run은 스케줄러가 결정을 따라가지 못해(평균 4.41 s, round-robin 351,944건) 측정이 무효였다. SIM-17에서 원인(기준 궤적을 거의 매 결정 모든 인스턴스에 대해 다시 만듦, 결정 경로 CPU의 87 %)을 재고 두 단계로 고쳤다.

## 구성

| run | 체인 | arm | 스케줄러 | 게이트웨이 | 함대·변형 |
|---|---|---|---|---|---|
| 1 | A (`/home/nxclab/scratch/exp182/c70/`) | `fsxv07af` | `scheduler-v07a-r14` `71705aea` (v07-alpha `1c622b1`) | `gateway-v07a-41665e7` `3b906d25`, `--notify-progress` | 70B × 4, `shift` |
| 2 | B (`/home/nxclab/scratch/exp182/c8/`, A가 끝난 뒤) | 같음 | 같음 | 같음 | 8B × 8, `shift62` |

- arm `fsxv07af` = EXP-181의 `fsxv07a` + `FS_TRAJ_FAST=on`(후보 판정을 기준 궤적 + q의 몫으로; 결정 비트 단위 동일, SIM-17) + `FS_TRAJ_BASE_REFRESH=status`(기준 궤적을 그 인스턴스의 엔진 상태가 올 때만 다시 만들고, 그 사이 배치는 덧붙이며, 여유·완료는 결정 때 진행 보고에서 다시 읽음; 결정이 조금 바뀜). 시뮬레이터 arm `sim17s`와 같은 플래그.
- `set_scheduler_profiling.py`에 `FS_TRAJ_FAST`, `FS_TRAJ_BASE_REFRESH`와 시작 줄 검사(`trajfast`, `trajbaserefresh`)를 더했다. 드라이버는 EXP-181의 `run_exp181_hour.sh`(prep 단계가 `--fluidserve-traj-*`를 지움). 체인은 EXP-181 체인 A·B 재시도본의 사본(출력 디렉토리, 백업 이름, 세션 접두어 `exp182h`만 다름).
- 같은 시간에 CPU에서 SIM-17 시뮬레이션 4개와 `sim17f` 8B가 nice 19로 돈다.

## 판정 규칙 (실행 전)

1. **결정이 따라가는가(주 질문)**: 8B 표준 run에서 게이트웨이 round-robin fallback(`gateway_scheduling_fallback_total`)이 2,000 이하(체인의 기존 멈춤 기준)이고, 스케줄러 결정 시간(`request_full_mode_schedule_duration`, 잠금 대기 포함) 평균이 50 ms 미만이면 "결정 비용 문제가 해결됐다". fallback이 2,000을 넘으면 해결되지 않았다.
2. **70B (run 1)**: EXP-181 run 2(같은 판정, 고치기 전; 모든 도착 86.89, admitted 99.39)와 지표마다 비교(문턱 4 / 1점 / 5 %, 세션이 다르므로 4.6점까지는 세션 간 차이). 결정 시간 평균이 EXP-181 run 2의 30.1 ms보다 낮을 것이다.
3. **8B (run 2)**: 측정이 성립하면(판정 1) v0.61 실측(EXP-178 88.83 / 89.53)과 시뮬레이터(`sim17s` 8B 표준, 진행 중; `sim15s` 81.89)를 나란히 적는다. 시뮬레이터 예상대로면 v0.61 실측보다 약 8점 낮다(배치·판정 D·판정 5 몫, SIM-16).
4. 진행 보고: 추정 대체 0, 게이트웨이 인자에 `--notify-progress`.

## 실행

### run 1: 70B 섞인 trace (`261212_1126_exp182hr1_fsxv07af_shift`, 부하 04:26~05:35 KST)

점검: `stack ok`, `verified`(trajfast=on, trajbaserefresh=status 포함), 파드 안 스케줄러 `71705aea`·게이트웨이 `3b906d25`(`--notify-progress`), 재시작 0, fallback 0, 진행 보고 추정 대체 0, 워크로드 `7000 25 None dyn60_shift_m2Am1B_b1045.csv 12`.

| 지표 (ladder95) | EXP-181 run 1 v0.62 | EXP-181 run 2 v0.7-alpha 고치기 전 | **EXP-182 run 1 v0.7-alpha 고친 뒤** |
|---|---|---|---|
| 모든 도착 | 84.80 | 86.89 | 86.29 |
| admitted | 99.98 | 99.39 | 99.47 |
| 거절률 | 15.00 | 12.39 | 13.07 |
| token goodput (tok/s) | 11,706 | 12,282 | 12,216 |
| chat 모든 도착 | 96.90 | 96.67 | 95.99 |
| chat admitted | 99.99 | 99.18 | 99.27 |
| deepresearch 모든 도착 | 52.25 | 61.46 | 61.14 |
| swe 모든 도착 | 77.73 | 79.74 | 79.08 |
| swe admitted | 99.89 | 99.89 | 99.98 |
| preemption | 25 | 88 | 76 |
| 스케줄러 결정 시간 평균 (ms, 잠금 대기 포함) | 0.35 | 30.1 | 1.08 |
| 1 ms 미만 비율 | 98.8 % | 2.1 % | 83.4 % |
| 10 ms 이하 비율 | 100 % | 45.5 % | 99.1 % |
| 100 ms 초과 | 0 | 7.9 % | 0 |

**판정 2**: 고친 뒤 대 고치기 전(EXP-181 run 2, 다른 세션): 모든 지표 차이 없음(모든 도착 0.60점, admitted 0.08점). v0.62(EXP-181 run 1) 대비도 EXP-181 run 2와 같은 결론(deepresearch 모든 도착만 높음). 결정 시간 평균 30.1 → 1.08 ms(약 28배). 결정 호출 267,745번, 게이트웨이 스케줄링 대기 15,984번.
