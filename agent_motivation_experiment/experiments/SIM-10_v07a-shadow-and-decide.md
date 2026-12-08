# SIM-10 — FluidServe v0.7-alpha: 그림자 판정(1단계)과 직접 결정(2단계) (계획 2026-12-08; 1단계 실행 2026-12-08 13:33~, 2단계 실행 전)

**종류**: 정책 포함 시뮬레이션(BLIS, 결정론적). GPU를 쓰지 않는다(모든 프로세스 `CUDA_VISIBLE_DEVICES=""`, 시작 전과 끝난 뒤 `nvidia-smi --query-compute-apps`를 기록한다. llm-d 예측기 도구는 쓰지 않는다).
**사용자 지시(2026-12-07~08)**: v0.7-alpha를 시뮬레이터로만 실험하고, 검토에서 나온 우려(연구 티켓 C3~C17)를 하나씩 해결한다. GPU를 쓰지 않게 조심한다.
**관련**: 설계 D3, 버전 문서 `project/versions/fluidserve-v0.7-alpha.md`, 검토 기록 `project/versions/fluidserve-v0.7-alpha-review-20261207.md`, 실험 티켓 X2.
**격리**: 다른 세션이 `/home/nxclab/blis`에서 llm-d 작업(SIM-08)을 한다. 그 작업 트리, `run_llmd_sim.sh`, SIM-08 출력 이름을 건드리지 않는다. BLIS는 별도 clone(`/home/nxclab/tools/blis-v07a`, 브랜치 `v07a-progress`)에서 빌드한 바이너리를 staging에 고정해 쓴다. `run_policy_sim.sh`는 고치지 않고 `BLIS_BIN`·`SIMHOST_BIN`으로만 바이너리를 지정한다. 출력 태그는 `sim10*`이며 실행 전에 겹치지 않는지 확인한다.

## 물음

1. (그림자) v0.62가 결정하는 그대로의 상태에서, v0.7-alpha의 판정은 어디서 무엇 때문에 v0.62와 갈리나. 검토 우려가 실제로 일어나나(C3, C4, C6, C13, C15, C16).
2. (직접 결정) v0.7-alpha가 결정하면 v0.62와 비교해 지표마다 어떻게 다르나. h와 판정 5를 없앤 대가 또는 이득은 어느 조건에서 나오나.

## 바이너리 (실행 전에 md5를 이 문서에 적는다)

| 무엇 | 경로 | 비고 |
|---|---|---|
| BLIS | `/home/nxclab/tools/staging/blis-v07a-progress-r*` | 진행 보고 옵션을 끄면 고정 바이너리 `blis-sim09`(`061288bc…`)와 출력이 같아야 한다(구현 단계의 사전 확인: 자료 조사만 조건 v0.62 정책 출력 md5 `805d23c4…`) |
| 정책 host | `/home/nxclab/tools/staging/simhost-v07a-r*` (브랜치 `v07-alpha`) | 플래그를 끈 v0.62 결정이 SIM-09 대조 arm과 바이트 단위로 같아야 한다(1단계 사전 확인) |

## 1단계: 그림자 run

v0.62 인자(SIM-09 대조 arm과 같은 인자 파일) + `--fluidserve-traj-shadow` + `--exact-progress`(SIM-09 인자에 이미 있음을 확인) + v0.7-alpha 기본값(여유 사용 `prefill`, 마감 `arrival`, routing `loss`).
결정은 v0.62가 한다. BLIS 진행 보고 옵션과 실제 상태 기록(truth log)을 켠다.

| arm | 진행 정보 출처 |
|---|---|
| `sim10se` | `--fluidserve-progress-source estimate` |
| `sim10sr` | `--fluidserve-progress-source report` |

조건: 70B × 4 섞인 한 시간 trace, 8B × 8 표준 budget 한 시간 trace(SIM-09와 같은 입력). 4 run.

**사전 확인**: 두 arm의 정책 결정 기록(받음·대기·거절과 인스턴스)이 SIM-09 대조 arm(`sim09v62`)과 바이트 단위로 같아야 한다. 다르면 멈추고 원인을 찾는다(그림자 계산이나 진행 보고가 결정을 바꾼 것이므로 결함이다).

**관측과 판정 규칙(실행 전)** — 그림자 run은 점수가 v0.62와 같으므로 점수를 판정하지 않고, 아래만 본다.

| 우려 | 관측 | 해결로 볼 조건 / 다음 행동 |
|---|---|---|
| C4 진행 정보 추정 | 같은 요청의 (추정 j − 보고 j), (추정 첫 토큰 − 보고 첫 토큰)의 분포(중앙값, 95분위), BLIS truth log 대비 보고값의 오차 | 보고값과 truth의 차이가 보고 주기 안이면 보고 경로가 정확한 것으로 본다. 추정 오차의 95분위가 5토큰 이상이거나 첫 토큰 오차가 200 ms 이상이면 2단계 기본을 `report`로 한다 |
| C3 첫 토큰 전 대기열 요청 | 판정 A 거절을 정한 요청 종류(`traj_a_bind_total{kind}`) | queued_unstarted가 A 거절의 10 % 미만이면 해결 |
| C5 늦은 요청 | 늦은 요청으로 빠진 수, 대기열 길이 구간별 v0.7-alpha 통과율 | 대기열이 길수록 통과율이 오르는 구간이 없으면 해결 |
| C13 결정 비용 | 정책 host가 돌려주는 결정 시간(`decide_ns`), 그림자 켬 대 SIM-09 대조 | 값만 적는다(문턱 없음). 인스턴스 4·8대에서 결정 하나의 중앙값과 99분위 |
| 궤적 예측 정확도 | `traj_forecast_*`: 깨끗한 구간(그 사이 배치 없음)의 예측 경과 시간·KV 대 관측 | 평균 오차가 ±10 %를 넘으면 step 모델이나 생존 확률 처리를 먼저 본다 |
| 갈림 | v0.62가 받았는데 v0.7-alpha는 거절할 결정, 반대 경우, 같은 받음인데 다른 인스턴스를 고른 비율. 거절 사유별 | 값만 적는다. 2단계 해석에 쓴다 |

## 2단계: 직접 결정 run

| arm | 인자 | 조건 |
|---|---|---|
| `sim10d` | v0.62 인자 + `--fluidserve-trajectory` + 기본값(`prefill`, `arrival`, `loss`) + 진행 정보 출처(1단계 결과로 정한 것) | SIM-09의 일곱 조건 전부(70B 섞인 trace, 70B 대화만·coding agent만·자료 조사만, 8B 표준·절반·더 빡빡한 budget) |
| `sim10dv` | `sim10d` + `--fluidserve-traj-routing v062` (routing만 v0.62 정렬) | 70B 섞인 trace, 8B 표준 budget |
| `sim10dx` | `sim10d`에서 진행 정보 출처만 반대로 | 70B 섞인 trace, 8B 표준 budget |

대조: SIM-09의 `sim09v62`(v0.62)와 `sim09no5`(v0.62에서 판정 5만 끔) 기록을 그대로 쓴다(같은 입력, 결정론). BLIS 바이너리가 다르므로, 1단계 사전 확인(v0.62 결정 기록이 바이트 단위로 같음)이 통과해야 이 대조가 성립한다.

**채점**: 정책 규칙과 같은 ②a를 토큰 100 %로(ladder100, 주 지표), 그리고 SIM-09와 비교할 수 있도록 ladder95, 요청별 평균 규칙(③), TBT 99분위를 같이 낸다. 규칙이 다른 표끼리 섞지 않는다. swe는 `FS_SWE_TBT_MS=75 FS_SWE_TTFT_S=7`, 절반·더 빡빡한 budget은 SIM-09와 같은 채점 환경 변수.
채점 스크립트에 첫 토큰 기준 규칙(②b)과 매 토큰 간격(①) 옵션을 더하는 것은 analysis_scripts 변경이며 측정 경로가 아니다.

**지표**: 모든 도착, admitted, 거절률, token goodput, 클래스별 모든 도착·admitted·거절률, preemption, prompt 크기 구간별 admission, 인스턴스별 클래스 구성(3분 창), 인스턴스별 admission 열림·닫힘 전환 빈도, 결정 시간.

**판정 규칙(실행 전)**: "다르다" = |`sim10d` − 대조| > 문턱. 문턱은 모든 도착·거절률·클래스별 모든 도착·클래스별 거절률 4점, admitted·클래스별 admitted 1점, token goodput은 대조 값의 5 %.
결정론 1회라 반복 범위는 0으로 둔다. 차이가 문턱보다 크고 2배 이하이면 "다르다(잠정)". preemption은 문턱이 없어 값만 적는다. 지표마다 따로 판정하고 모든 도착 하나로 결론 내지 않는다.

**예상과 반증 (실행 전)**:
- **admitted**: v0.7-alpha의 판정은 받아들인 요청을 보호하는 것이 목적이므로 모든 조건에서 admitted가 `sim09v62`보다 1점 넘게 낮지 않을 것이다. 1점 넘게 낮은 조건이 있으면 "궤적 판정이 받은 요청을 v0.62만큼 보호한다"가 반증되고, 1단계의 예측 정확도·C4·C6를 먼저 본다.
- **70B 섞인 trace, 모든 도착**: 판정 5는 이 조건에서 총량을 바꾸지 않았다(SIM-09). 그래서 차이는 h를 없앤 판정 A·B·C에서 나온다. 방향은 예상하지 않는다(과거 비슷한 시도 v0.6-후보1·2는 낮았고, 이번에는 판정선·메모리 판정·늦은 요청 처리가 다르다). 4점 넘게 낮으면 1단계 갈림 기록에서 어느 판정이 원인인지 찾는다.
- **8B 표준·절반 budget, 모든 도착**: 판정 5가 없으므로 `sim09no5`(판정 5만 끈 v0.62) 근처로 내려갈 것으로 예상한다. capacity 손실 routing이 그 차이를 되찾는다는 가설은 `sim10d`가 `sim09no5`보다 4점 넘게 높을 때만 지지된다. `sim10dv`(routing만 v0.62)와의 차이가 routing의 몫이다.
- **클래스 분리(C16)**: 70B 섞인 trace에서 인스턴스별 클래스 순도가 v0.62보다 낮으면 빈 인스턴스로 클래스가 섞이는 우려가 실제로 일어나는 것이다.
- **C15 열림·닫힘**: 값만 적는다. 1분에 여러 번 열고 닫는 인스턴스가 대부분이면 판정 B의 상한을 다시 본다.

## 자원과 순서

동시에 3개까지, `nice -n 19`. 70B 한 run 약 7~10분, 8B 한 run 약 40분(SIM-09 기준). 1단계 4 run → 사전 확인 → 판정 규칙대로 진행 정보 출처 결정 → 2단계 11 run.
결과 수치는 `project/evidence.md`에 새 절로 옮기고, 우려 티켓마다 결론을 적는다.

## 실행 기록

### 1단계 (2026-12-08 13:33 시작)

- 사용자 확인: "estimate이랑 report를 비교해봐야겠네"(2026-12-08), report 모드에서 첫 토큰 보고가 없는 요청은 첫 토큰 전으로 본다(같은 날 결정, Llumnix `15d7c96`).
- 바이너리: BLIS `/home/nxclab/tools/staging/blis-v07a-progress-r2` md5 `6fe372b9279bca44661ed1534cd53320`(clone `1fdd420c`), 정책 host `/home/nxclab/tools/staging/simhost-v07a-r6` md5 `62a5366f68fbb7770d080c0256d5276d`(Llumnix `15d7c96`).
- 인자: `sim_inputs/args/sim10{se,sr}_{fluidserve_v061_exp178b,exp178hr1_v061_8b}.args` = SIM-09 대조 인자 파일 그대로 + 그림자 플래그 다섯 줄(새 파일, 기존 파일은 고치지 않음).
- 실행: `/home/nxclab/scratch/simreplay/sim10/run_stage1.sh` → `run_one.sh`(`run_policy_sim.sh`는 고치지 않고 `BLIS_BIN`·`SIMHOST_BIN`과 BLIS 환경 변수 `BLIS_POLICY_PROGRESS=1`, `BLIS_POLICY_PROGRESS_MS=100`, `BLIS_POLICY_TRUTH_LOG`, `BLIS_POLICY_METRICS_LOG`(10초마다)로만 지정). 네 run 동시, nice 19, `CUDA_VISIBLE_DEVICES=""`.
- 실제 상태 기록과 지표 기록: `/NHNHOME/nxclab_simreplay/sim10_truth/{truth,metrics}_<tag>_<key>.jsonl`.
- GPU: 시작 전 기록(`logs/sim10_stage1_gpu_before.txt`)에 이미 `/home/nxclab/powertest`의 sglang 프로세스(13:21 시작)가 있다. GPU를 같이 쓰는 다른 프로젝트이며 이 실험의 프로세스는 BLIS와 simhost(CPU)뿐이다.

- **중단(2026-12-08 15:5x, 사용자 결정)**: 70B 두 run은 끝났고(사전 확인 통과: 정책 출력 md5 `6c8828ec…`가 SIM-09 `sim09v62`와 같음), 8B 두 run은 각각 약 45 %·35 % 진행에서 멈췄다. 결정마다 v0.7-alpha 궤적을 같이 계산하고 요청별 실제 상태를 0.5초마다 기록하느라 SIM-09보다 6~7배 느렸다(C13의 근거). 출력은 지우지 않았다(`out/exp178hr1_v061_8b_status_sim10s{e,r}.jsonl`, `sim10_truth/`의 8B 파일은 미완성).
- 이유: 70B에서 궤적의 step 시간 예측이 실제보다 짧게 나와(그 사이 배치가 없던 구간에서 인스턴스 넷 가운데 셋이 약 14~15 %, 하나 3 %) 계획의 ±10 % 기준을 넘었으므로, 원인을 먼저 고치고 8B는 그 뒤에 가볍게 다시 돌린다.

### 2단계 첫 run (수정 전, 2026-12-08)

- 사용자: v0.7-alpha도 직접 돌려 보자. step 시간 예측 수정 전이므로 태그를 `sim10d0`으로 하고 "수정 전"으로 표시한다. 정식 판정은 수정 뒤의 `sim10d` run으로 한다.
- 조건: 70B 섞인 한 시간 trace. 인자 `sim_inputs/args/sim10d_fluidserve_v061_exp178b.args`(SIM-09 대조 인자 + `--fluidserve-trajectory=true`, 여유 사용 prefill, 마감 arrival, routing loss, 진행 정보 report). 진행 정보 출처를 report로 한 근거: 1단계 70B에서 추정이 토큰 수를 평균 3~4개 많게 셈(계획의 95분위 기준은 분포 계산 뒤 확인).
- 실행: `/home/nxclab/scratch/simreplay/sim10/run_d70_prefix.sh`(같은 `run_one.sh`, 같은 바이너리).

## 결과

### 2단계 첫 run `sim10d0` (수정 전, 정식 판정 아님) — 70B 섞인 한 시간 trace, ladder95 채점, 결정론 1회

시뮬레이터 16:31 종료, 오류 없음. 대조는 SIM-09 기록(같은 입력). ladder95는 run_policy_sim.sh의 기본 채점이며, 계획의 주 지표(ladder100)는 재채점 후 적는다.

| 지표 | v0.62 (`sim09v62`) | v0.62 판정 5 끔 (`sim09no5`) | v0.7-alpha 수정 전 (`sim10d0`) |
|---|---|---|---|
| 모든 도착 | 84.84 | 84.53 | 69.53 |
| admitted | 99.97 | 99.99 | 77.83 |
| 거절률 | 15.03 | 15.32 | 10.53 |
| token goodput (tok/s) | 11,732 | 12,072 | 11,016 |
| 처리량 (tok/s) | 11,733 | 12,074 | 12,755 |
| 마감 안 토큰 비율 | 99.99 | 99.98 | 86.37 |
| chat 모든 도착 | 96.82 | 92.22 | 73.14 |
| chat admitted | 99.98 | 100.00 | 74.70 |
| chat 거절률 | 3.11 | 7.73 | 2.00 |
| deepresearch 모든 도착 | 52.90 | 64.07 | 67.36 |
| deepresearch admitted | 100.00 | 100.00 | 99.71 |
| deepresearch 거절률 | 46.92 | 35.58 | 32.20 |
| swe 모든 도착 | 77.44 | 79.70 | 55.02 |
| swe admitted | 99.85 | 99.93 | 66.91 |
| swe 거절률 | 22.37 | 20.15 | 17.69 |
| preemption (엔진 넷 합) | 16 | (미확인) | 1,663 |
| 정책 결정 시간 p50 (ms) | 0.080 | (미확인) | 4.358 |
| 정책 결정 시간 p99 (ms) | 0.659 | (미확인) | 23.562 |

해석(잠정): v0.7-alpha 수정 전은 덜 거절하고 더 받았지만 받은 요청의 SLO를 지키지 못했다(admitted 77.83, chat 74.70, swe 66.91). 1단계에서 본 step 시간 과소 예측과 같은 방향이다. 원인 조사(같은 날, 아래)는 엔진 status가 "마지막 prompt chunk가 schedule됐지만 아직 실행되지 않은" prefill을 보여 주지 못해 궤적이 그 prefill을 0으로 본다는 것이다. 계획의 판정 규칙(admitted 1점 하락 시 반증)으로 보면 이 상태의 v0.7-alpha는 받은 요청을 보호하지 못한다. 정식 판정은 수정 뒤의 `sim10d`로 한다.

### 숨은 마지막 chunk 수정 뒤 (2026-12-08 17:3x~17:52, 정책 host `simhost-v07a-r7` md5 `3f163a8f…`, Llumnix `4ed328e`)

- `sim10sr2`(v0.62 결정, 궤적 옆 계산, report): 정책 결정 기록 md5 `6c8828ec…`로 v0.62와 같다. 그 사이 배치가 없던 구간의 step 시간 예측/관측: 수정 전 0.861 / 0.972 / 0.854 / 0.864 → 수정 후 1.036 / 1.067 / 1.019 / 1.012. KV 예측/관측 0.9926 / 0.9976 / 0.9938 / 0.9916. 계획의 ±10 % 기준 안.
- `sim10d1`(v0.7-alpha 결정, report), ladder95, 결정론 1회:

| 지표 | v0.62 (`sim09v62`) | v0.62 판정 5 끔 (`sim09no5`) | v0.7-alpha 수정 전 (`sim10d0`) | v0.7-alpha 수정 후 (`sim10d1`) |
|---|---|---|---|---|
| 모든 도착 | 84.84 | 84.53 | 69.53 | 72.74 |
| admitted | 99.97 | 99.99 | 77.83 | 81.46 |
| 거절률 | 15.03 | 15.32 | 10.53 | 10.59 |
| token goodput (tok/s) | 11,732 | 12,072 | 11,016 | 11,238 |
| 처리량 (tok/s) | 11,733 | 12,074 | 12,755 | 12,766 |
| chat 모든 도착 | 96.82 | 92.22 | 73.14 | 77.46 |
| chat admitted | 99.98 | 100.00 | 74.70 | 79.24 |
| chat 거절률 | 3.11 | 7.73 | 2.00 | 2.15 |
| deepresearch 모든 도착 | 52.90 | 64.07 | 67.36 | 68.20 |
| deepresearch admitted | 100.00 | 100.00 | 99.71 | 99.88 |
| deepresearch 거절률 | 46.92 | 35.58 | 32.20 | 31.55 |
| swe 모든 도착 | 77.44 | 79.70 | 55.02 | 56.60 |
| swe admitted | 99.85 | 99.93 | 66.91 | 69.39 |
| swe 거절률 | 22.37 | 20.15 | 17.69 | 18.36 |
| preemption (엔진 넷 합) | 16 | 83 | 1,663 | 1,546 |
| 정책 결정 시간 p50 (ms) | 0.080 | 0.084 | 4.358 | 3.923 |
| 정책 결정 시간 p99 (ms) | 0.659 | 0.706 | 23.562 | 24.096 |

- 해석(잠정): 예측 오차는 고쳐졌지만 admitted는 77.83에서 81.46으로만 올랐다. 숨은 prefill은 원인의 일부였고 주원인이 아니다. 받은 요청이 SLO를 놓치는 다른 원인을 찾아야 한다(후보: preemption 1,546회 — 판정 D가 기대 KV 최댓값만 보는 문제(C6), 늦은 요청이 판정 A에서 빠지는 문제(C5), 판정 B가 평균만 보는 문제). 계획의 판정 규칙으로는 admitted 1점 하락 조건에 계속 걸린다.

### step 시간 과소 예측 원인 (2026-12-08, 기존 출력만 읽은 분석, 스크립트 `/tmp/claude-3092/-home-nxclab-llumnix-reproduce/b0b225f9-4bb9-5e09-b1e7-0448acfb4194/scratchpad/stepfc/`)

- step 시간 모델의 항(c0, KV 계수, 요청 수 계수)과 보정 계수(마지막 값 1.0007~1.0051)는 원인이 아니다. prefill이 없는 구간에서 모델/관측은 0.970~1.011.
- vLLM V1은 chunk를 schedule하는 순간 계산한 토큰 수를 올리고, Llumnix status 수집기는 그 수가 prompt보다 작을 때만 미계산 prompt로 센다. 그래서 마지막 chunk가 schedule됐지만 실행 전인 요청은 대기 prefill 어디에도 없고 prompt 전체가 decode로 잡힌다. 그 배치 구간의 실제 계산 토큰의 거의 절반이 status의 대기량에 보이지 않았다(inst0 3.91M 대 7.26M 등). 이 숨은 chunk를 넣어 다시 계산하면 예측/관측이 0.822 → 1.007 등으로 맞는다.
- 실측 Llumnix + vLLM에서도 같은 status 로직이므로 시뮬레이터만의 문제가 아니다. v0.62도 같은 대기량을 쓰므로 같은 맹점이 있을 수 있다(미확인).
- 제안된 수정: report 모드에서 첫 토큰 보고가 없고 엔진에 들어간 요청마다 마지막 chunk 크기를 더해 running prefill 양의 하한으로 쓴다(상한: chunk 두 개). 패치 `/tmp/claude-3092/-home-nxclab-llumnix-reproduce/b0b225f9-4bb9-5e09-b1e7-0448acfb4194/scratchpad/stepfc/hidden_prefill.patch`(아직 적용 안 함).
