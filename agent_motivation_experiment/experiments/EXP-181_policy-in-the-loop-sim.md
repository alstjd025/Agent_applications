# EXP-181 — [SIM] 실제 Llumnix 정책 코드를 시뮬레이터 안에서 돌려 실측 70B run 셋을 재현 (2026-11-27)

**종류**: 시뮬레이션(GPU 사용 없음). BLIS fork `/home/nxclab/blis` 브랜치 `fluidserve-sim`(`c95328a`), 정책 host는 Llumnix 브랜치 `feat/simhost`(`aeed2fe`,
worktree `.claude/worktrees/agent-a8c3071d171018e65`, 바이너리 `/home/nxclab/tools/staging/simhost`).

**사용자 지시(2026-11-27)**: "둘다 해봐"(step 시간 보정 A와 정책 포함 시뮬레이션 B). 이 기록은 B다. A는 `EXP-180`.

**물음**: 정책 결정까지 시뮬레이터 안에서 내리면(실측의 배치·거절을 따르지 않고), 같은 trace의 실측 run을 지표마다 재현하는가.
EXP-179의 고정 재생에는 정책의 부하 조절이 없어 step 시간 1~3 % 오차가 결과 10~20 %로 증폭되었다. 정책이 들어가면 그 증폭이 줄어드는지도 본다.

## 구성

- **정책 host**(`cmd/simhost`): 실측과 같은 생성자(`NewSchedulingPolicy`)로 FluidServe·PolyServe·Llumnix 정책을 만들고, 시각은 시뮬레이터가 주는 가상 시각(`pkg/clock`),
  CMS(Redis)는 메모리 안의 같은 protobuf 저장소로 바꿨다. 스케줄러가 CMS를 500 ms마다 읽는 갱신 코드는 실제 코드를 그대로 한 번씩 부른다. 정책 테스트 308개는 수정 전후 같다.
  결정이 실행마다 달라지던 곳(FluidServe의 map 순회 순서에 따른 셋)은 시뮬레이션에서 정렬했다.
- **인스턴스 상태**(`sim/llumnixstatus`): Llumnix가 vLLM 안에서 step 단계마다 계산하는 상태 필드를 BLIS 엔진의 대기열로 같은 식으로 계산한다. llumlet이 40 ms마다
  가장 최근 상태를 쓰는 동작도 따른다. async scheduling 때문에 마지막 prefill chunk가 막 scheduling된 요청이 prefill로 세어지지 않는 것까지 실제와 같다.
- **게이트웨이**: 대기 결정이면 같은 ID로 다시 묻는다. FluidServe는 500 ms 간격·35 s 제한, 그 밖의 arm은 1 s·5 s(run마다 기록된 게이트웨이 인자에서 확인).
  제한을 넘기면 503(클라이언트는 거절로 센다). 완료 통지(`/complete`)를 보낸다.
- **플래그**: run마다 대시보드가 기록한 스케줄러 인자(`/home/nxclab/scratch/simreplay/args/`). profiling 파일은 ConfigMap과 md5가 같은 `deploy/profiling/llama31-70b-b200-tp2`.
- **엔진**: scenario `v012g`(vLLM 0.12 맞춤 다섯 가지), step 시간 `BLIS_STEP_MODEL`(EXP-180의 식), 클라이언트가 출력 앞 3토큰을 늦게 받는 것 반영.
- **입력**: 실측 run의 모든 도착 99,242건(실측에서 거절된 것 포함), 실제 토큰 ID, 클라이언트 시작 시각 + 측정된 클라이언트→스케줄러 지연.

## 붙이면서 찾아 고친 것 (둘 다 처음 2분부터 거절을 만들었다)

1. **요청 ID 형식**: 실제 엔진은 대기 요청을 `cmpl-<id>-0`으로 보고하고, Llumnix는 마지막 `-` 뒤를 잘라 스케줄러 ID로 되돌린다(`pkg/cms/instance_status_local_account.go:318`).
   시뮬레이터가 맨 uuid를 보내자 uuid의 마지막 부분이 잘려 "보냈지만 엔진이 아직 받았다고 보고하지 않은 요청"의 장부가 지워지지 않았고 prefill 대기열 추정이 부풀었다.
2. **첫 상태**: 실측은 엔진이 run 전부터 떠 있어 CMS에 모든 인스턴스의 상태가 있다. 시뮬레이터에서는 요청을 받지 않은 인스턴스의 첫 상태가 llumlet의 30 s 제한 뒤에야 써져,
   FluidServe가 그 인스턴스로 갈 요청을 대기시켰다가 한꺼번에 보냈다. 시작 시각에 모든 인스턴스의 유휴 상태를 쓴다.

고친 뒤 처음 2분: 실측 거절 0·인스턴스 0에 1,140건, 시뮬 거절 0·1,148건.

## 결과 (한 시간 trace `shift`, 70B TP=2 × 4, 각 run 1회; 4대 한 시간이 5~7분)

step 시간 식 v1은 EXP-180의 통제 측정 칸으로만 맞췄다 — 이 세 run의 결과를 보지 않았다. 판정 문턱은 한 시간 trace 기준(모든 도착·거절률·클래스별 모든 도착 4점, admitted 1점, goodput 5 %).

| run (실측 / 시뮬 v1) | 모든 도착 | admitted | 거절률 % | chat 모든 도착 / admitted / 거절률 | deepresearch | swe | goodput tok/s |
|---|---|---|---|---|---|---|---|
| D3 v0.61 | 84.82 / 84.98 | 99.97 / 99.98 | 14.97 / 14.90 | 96.67 / 99.98 / 3.21 — 96.42 / 99.99 / 3.54 | 52.52 / 100.00 / 47.14 — 54.05 / 99.98 / 45.68 | 78.64 / 99.88 / 21.18 — 78.56 / 99.90 / 21.35 | 11,722 / 11,789 |
| v0.6 | 80.78 / 80.98 | 99.92 / 99.92 | 18.94 / 18.78 | 85.64 / 99.99 / 14.30 — 85.49 / 100.00 / 14.46 | 68.52 / 99.85 / 30.71 — 69.70 / 99.87 / 29.64 | 76.63 / 99.61 / 22.96 — 76.90 / 99.55 / 22.64 | 11,767 / 11,844 |
| PolyServe | 53.84 / 57.44 | **65.83 / 73.19** | 18.01 / 21.43 | 52.18 / **55.15** / **5.24** — 55.79 / **63.62** / **12.23** | **42.72** / 98.78 / **56.48** — **49.49** / 99.17 / **49.96** | 80.46 / 99.39 / 18.97 — 78.81 / 99.31 / 20.62 | 8,666 / 9,084 |

**판정**: FluidServe 두 run은 **모든 지표가 같다**. PolyServe는 모든 도착·거절률·swe·goodput은 같고, admitted(+7.4), chat admitted(+8.5)·chat 거절률(+7.0),
deepresearch 모든 도착(+6.8)·거절률(−6.5)이 다르다. PolyServe는 토큰 간격을 보고 받는 양을 줄이는 장치가 없어 chat 인스턴스가 과부하로 도는데, v1 식은 바로 그 영역
(동시 decode 150~450개)에서 실제보다 3~5 % 빠르다(EXP-180 엔진 직접 재생). FluidServe는 budget 근처에서 부하를 조절하므로 이 오차에 덜 민감하다.

**식에 따른 민감도**: 같은 세 run을 다른 step 시간 식으로 돌리면 FluidServe의 거절 결정이 먼저 움직인다 — D3를 v3(평균 편향 약 +1 %)로 돌리면 거절률 23.0 %, v4(재생 세 번까지 넣어 맞춘 식)로는
22.9 %(실측 15.0). v4는 PolyServe chat admitted를 55.38로 맞추지만 D3를 벗어난다. **FluidServe는 관측한 엔진 속도로 받을 양을 정하므로, 시뮬레이터의 step 시간이 인스턴스별로
몇 % 틀리면 그 인스턴스의 수용량 판단이 바뀐다.** 지금 단계에서 FluidServe 계열 비교는 v1로, 실측 수준의 재현이 확인된 상태다.

## 한계

- 70B TP=2 × 4, trace 한 계열(`shift`), run마다 1회. 다른 trace(단일 클래스 trace, 논문 trace), 8B 함대, 다른 인스턴스 수는 아직 검증하지 않았다.
- PolyServe·v0.6 run의 스케줄러 바이너리는 `7dc2355c`(v0.5.8 기반)이고 정책 host는 지금 코드(revision_scheduler + v0.61 병합)다. 이후 commit이 기본값이 꺼진 플래그만 더했다는 가정에 기댄다.
- 스케줄러 결정 시간은 가상 시각에서 0이다.
- 근거 파일: 시뮬 출력 `/home/nxclab/scratch/simreplay/<run>/policy_v{1,3,4}.jsonl`, run 디렉토리 `/home/nxclab/scratch/simreplay/runs/simP*`, 점수 `/home/nxclab/scratch/simreplay/logs/score_P*`.
