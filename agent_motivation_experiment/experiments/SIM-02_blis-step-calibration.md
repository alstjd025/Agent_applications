# SIM-02 — [SIM 보정] BLIS의 step 시간 계수를 batch 구성을 통제한 측정으로 맞춘다 (계획, 2026-11-26 작성, **미실행**)

> 번호: 2026-11-27까지 EXP-180로 불렀다. 시뮬레이터 실험은 실측 실험(EXP-NN)과 구분해 SIM-NN으로 번호를 매긴다(2026-11-27 사용자 지시). 이 번호 이전의 커밋 메시지와 `sim_inputs/`의 입력 파일 주석에는 옛 번호가 남아 있다.

**종류**: 시뮬레이터 보정용 실측(GPU 사용). 논문 실험이 아니다. 결과 수치는 시뮬레이터 계수로만 쓰고 논문 arm 비교에 섞지 않는다.

**상태**: 실행(2026-11-27 11:28 시작, 70B). 사용자 지시 2026-11-27: "지금 지피유 비었어. 용량이랑 클럭이나 이런거 확인하고 진행해줘."

**실행 전 확인(2026-11-27 11:28)**: GPU 8장 모두 사용 메모리 0 MiB(183,359 MiB 중), 온도 27~28 °C, 전력 제한 1000 W, persistence mode 켜짐,
성능 상태 P0, clock을 낮추는 원인(전력 상한, 열, 하드웨어 slowdown) 모두 비활성, 열·하드웨어 slowdown 누적 0, application clock SM 1965 MHz·HBM 3996 MHz(최대).
Sionna worker 0, 엔진 replica 0, 실행 중인 실험 chain 없음, 디스크 여유 127 GB.

**계획에서 바꾼 것(실행 전)**:
- 묶음 E(게이트웨이 경유 대 엔진 직접)는 하지 않는다. 지금 클러스터에 게이트웨이 pod가 없다. 엔진 밖 지연은 기존 run들의 엔진 지표
  (`vllm:time_to_first_token_seconds`)와 클라이언트 첫 토큰 시간의 차이로 정한다(SIM-01 뒤 분석: 인스턴스마다 0.18~0.37초).
- 판정 규칙 1(계측이 결과를 바꾸지 않는다)은 이렇게 잰다. 같은 decode 칸 두 개(N=128·L=2k, N=8·L=8k)를 순정 엔진과 계측 엔진에서 각각 돌려,
  엔진 자신의 토큰 간격 counter로 잰 평균 토큰 간격의 차이가 2 % 이하인지 본다. 그리고 계측 클래스가 step마다 쓴 시간(`ov_ns`)이 step 시간의
  1 % 미만인지 본다. 결정을 바꾸지 않는다는 것은 코드로 보장한다. 이 클래스는 `super().schedule()`의 결과를 읽기만 한다.
- 작성한 파일: 계측 클래스 `patches/vllm-sched/llumnix_sched_profile.py`, 엔진 설정 전환 `ms_dev/scripts/set_engine_profile.py`,
  측정 스크립트 `analysis_scripts/sim/profile_sweep.py`, 칸 계획 `/home/nxclab/scratch/exp180/plans/`(인스턴스 8000: L=512, 8001: L=2k,
  8002: L=8k·16k, 8003: L=32k·prefill·mixed·chain).

## 왜 하나

SIM-01에서 BLIS 시뮬레이터로 실측 70B run 셋을 재생했다. 입력과 채점 경로는 정확했지만, step 시간 전체에 배율 하나(0.90)를 곱하는 방식으로는
재현하지 못했다(`project/evidence.md` §14). 틀린 곳은 세 가지다.

- **동시 decode가 약 250개인 인스턴스**: batch가 196개에서 259개로 커질 때 실측 step은 45 ms에서 59 ms로 늘지만 시뮬레이터는 44 ms에서 51 ms로만 는다.
  그래서 PolyServe chat admitted가 실측 55인데 시뮬레이터는 99다.
- **context가 긴 swe의 토큰 간격 꼬리.**
- **첫 토큰 시간.** 엔진 지표로 나눠 보면, 클라이언트가 본 값은 엔진이 잰 값보다 0.18~0.37초 길다(엔진 밖 경로). 엔진 안 첫 토큰 시간도 시뮬레이터가 20~35 % 짧다.

배율 하나는 BLIS가 따로 두는 여러 계수를 하나로 뭉쳐 한 run의 batch 구성에 맞춘다. 그래서 batch 구성이 다른 run에서는 틀린다.
**이 실험은 BLIS가 스스로 "측정이 아니다"라고 표시한 계수를, trace와 무관하게 batch 구성을 통제한 측정으로 맞춘다.** 그러면 trace, 클래스 비율,
데이터셋, SLO, 인스턴스 수, 정책이 바뀌어도 다시 보정하지 않는다. 다시 보정하는 것은 모델, TP, GPU, vLLM 버전과 step에 영향을 주는 엔진 설정,
Llumnix engine patch, GPU 전력 제한이 바뀔 때뿐이다(`project/simulator.md` 6절).

## 무엇을 맞추나

우리 scenario(B200, Llama-3.1-70B TP=2)로 BLIS가 쓰는 계수 43개 중 출처가 측정이 아닌 것과, 없는 것을 대상으로 한다
(실행 결과의 `selected_entries`에서 읽음. 측정 29, 가정 9, vendor spec 5).

| 계수 | BLIS 표시 | 무엇을 정하나 | 맞추는 데이터 |
|---|---|---|---|
| `host_step_per_request` | 없음(0). BLIS에 맞춤 스크립트 `substrate/registry/scripts/fit_host_step_per_request.py`가 있다 | step마다 요청 수에 비례하는 CPU 비용. vLLM scheduler와 출력 처리가 요청 목록을 여러 번 순회하고, 우리 스택에서는 Llumnix patch가 매 step 인스턴스 상태를 갱신하며 요청 목록을 순회한다 | 순수 decode 격자(A)의 batch 방향 잔차 |
| `hbm_derate` (0.8) | vendor spec | B200 HBM의 실효 대역폭 비율. decode step 대부분이 메모리 대역폭에 묶이므로 step 시간 전체를 움직인다 | 순수 decode 격자의 작은 batch 칸 |
| `host_launch_per_kernel` (B200), `host_replay_graph_per_step`, `host_launch_eager_per_layer` | 가정 | kernel launch와 CUDA graph replay 비용. 0.12는 512 토큰까지만 graph로 실행하므로, 그보다 큰 step에서 커진다 | 순수 prefill 격자(B)에서 512 토큰 앞뒤 칸 |
| attention decode·prefill 계수 | 측정(공개 데이터, 다른 구성) | context 길이에 따른 attention 비용 | A의 context 방향, B의 prefix 길이 방향. **확인만 하고**, 잔차가 문턱을 넘을 때만 맞춘다 |
| all-reduce(NCCL 경로) | 측정 | TP=2 통신 비용. 우리는 `--disable-custom-all-reduce` | A·B 전체의 잔차로 확인만 |
| 엔진 밖 지연 | (BLIS 밖) | 게이트웨이 → API 서버 → engine core, 출력 streaming. 그리고 vLLM이 stop 문자열 때문에 출력 앞 3토큰을 늦게 보내는 것 | E 측정과 기존 run의 엔진 지표. 3토큰은 시간이 아니라 **토큰 수**로 모델링한다. 그래야 토큰 간격이 바뀌어도 맞는다 |

맞추지 않는 것: 메모리 계수(KV block 수를 실측 값으로 직접 넣는다), MLA attention(Llama는 쓰지 않는다), 요청 앞뒤 host 계수
(`host_admission_*`, `host_output_token`, `host_completion` — 0으로 두고 엔진 밖 지연을 따로 넣는다).

**넣는 방법**: BLIS의 registry overlay(같은 이름의 계수를 덮어쓰는 BLIS 기능, `--registry-overlay`)로 넣는다. 비용 계산의 형태(무엇이 batch 크기에,
무엇이 context 길이에 비례하는가)는 BLIS의 것을 그대로 쓰고 값만 바꾼다. overlay 항목에는 BLIS 규칙대로 방법(`measured`), 출처(이 실험), 적용 범위
(b200, 모델), engine code id를 적는다. **대안**: overlay로 나타낼 수 없는 잔차가 남으면, 측정 표로 맞춘 우리 함수를 `vllm.Pricer`로 넣는다(`project/simulator.md` 4절 3번).

## 측정 설계

**계측**: 새 scheduler 클래스 `StepProfileScheduler`(새 파일 `patches/vllm-sched/llumnix_sched_profile.py`. 기존 `llumnix_sched.py`는
바이트 단위로 그대로 둔다). 이미지의 `AsyncScheduler`(Llumnix patch가 들어간 것)를 상속하고 **결정은 바꾸지 않는다**. 엔진 포트마다 다른 파일에
step당 한 줄씩 쓴다.

| 필드 | 왜 |
|---|---|
| `schedule()` 들어간 시각·나온 시각, `update_from_output()` 들어간 시각·나온 시각 | GPU 시간과 CPU 시간을 나눈다(아래) |
| 이번 step의 요청별 scheduled 토큰 수, 그 요청의 이미 계산된 토큰 수, prompt 길이 | BLIS `engine.Batch`와 같은 모양. BLIS로 같은 batch의 예측 시간을 계산하는 입력 |
| decode 요청 수, decode 요청들의 context 길이 합, prefill 토큰 수(캐시 제외), prefill 요청들의 prefix 길이 | 회귀의 특징 |
| 실행·대기 요청 수, 사용 중 KV block 수, 이번 step의 preemption 수, 새로 받은 요청의 prefix cache hit 토큰 | 상태 확인과 검증 |
| 이번 step의 총 토큰 수가 512 이하인지(CUDA graph 실행 여부) | launch 비용 분리 |

**GPU 시간 계산**: async scheduling에서는 batch 두 개가 겹쳐 돈다. 그래서 `schedule()` 호출 사이의 간격은 0.5 ms와 forward 시간 두 값으로
갈린다(EXP-129 기록). 대신 batch k의 출력이 도착한 시각 u_k와 batch k를 다 만든 시각 s_k를 쓴다. batch k가 GPU에서 돈 시간은
u_k − max(u_{k−1}, s_k)다(앞 batch가 끝나고 batch k가 준비된 뒤부터 출력이 올 때까지). CPU 시간은 한 loop에서 GPU를 기다리지 않은 시간의 합이다.
`schedule()` 안, `update_from_output()` 안, 그리고 그 밖(여기에 Llumnix 상태 갱신이 들어간다)으로 나눈다. **CPU 시간이 GPU 시간보다 길면 step이
CPU에 묶인다**. PolyServe chat 인스턴스에서 일어난다고 의심하는 현상이 이것이다.

**부하 생성**: 새 스크립트 `analysis_scripts/sim/profile_sweep.py`. 게이트웨이와 스케줄러를 거치지 않고 엔진 포트(8000~8003)에 직접 보낸다.
prompt는 토큰 ID 목록으로 보내고(`/v1/completions`, `prompt: [ids]`), 출력 길이는 `max_tokens`와 `ignore_eos`로 정한다. prefix를 공유하지 않는
칸은 무작위 토큰을 쓰고, prefix를 공유하는 칸만 의도한 길이를 공유한다. 인스턴스 4대에 칸을 나눠 동시에 돈다.

| 묶음 | 칸 | 무엇을 맞추나 | 용도 |
|---|---|---|---|
| A 순수 decode | decode 요청 N ∈ {1, 2, 4, 8, 16, 32, 64, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512} × context L ∈ {512, 2k, 8k, 16k, 32k}. 단 N × L ≤ KV 용량의 85 %(70B는 인스턴스당 584,928 토큰). 요청 N개를 넣고 prefill이 끝난 뒤 20초 동안의 step만 쓴다 | `hbm_derate`, `host_step_per_request`, decode attention | **맞춤** |
| B 순수 prefill | prompt P ∈ {128, 256, 512, 1k, 2k, 4k, 8k} × prefix hit h ∈ {0, 2k, 8k, 16k}, 한 번에 하나 | prefill GEMM·attention, 512 토큰 경계의 launch 비용 | **맞춤** |
| C 섞인 step | A의 일부 칸(N ∈ {64, 192, 320}, L ∈ {2k, 8k})에 prefill을 일정 속도로 섞어 chunk 크기 0~8192가 나오게 | — | **검증만**(맞춤에 쓰지 않음) |
| D prefix 공유 | 같은 prefix 길이를 가진 요청 연속, 실제 agentic 패턴(앞 turn + 새 입력) | prefix hit와 계산량 | 검증 |
| E 엔진 밖 지연 | 같은 요청을 게이트웨이 경유와 엔진 직접으로 각각 보내 첫 토큰 시간 차이를 잰다 | 엔진 밖 지연 | 맞춤 |

칸 수는 약 60(A 50, B 28 중 가능한 것, C 6, D 4, E 2), 칸마다 30~60초다. 인스턴스 4대에 나누면 측정 시간은 약 40분이다.
측정하는 동안 `nvidia-smi`의 전력, clock, 온도를 1초마다 기록한다.

## 판정 규칙 (실행 전)

1. **계측이 결정을 바꾸지 않는다.** 칸 하나를 순정 클래스와 계측 클래스로 각각 돌렸을 때 scheduled 토큰 순서와 출력 토큰 수가 같다. 계측 클래스의 step당
   CPU 비용이 step 시간의 1 % 미만이다. 넘으면 계측을 가볍게 고치고 다시 한다.
2. **맞춤 품질**: 맞춤에 쓰지 않은 C·D 칸에서 step 시간 상대 오차의 중앙값 ≤ 5 %, p90 ≤ 10 %.
3. **재생 검증(SIM-01 표를 그대로 다시)**: SIM-01의 세 run(D3, PolyServe, v0.6)을 보정 계수로 다시 재생한다. **배율을 곱하지 않고 run에 다시
   맞추지도 않는다.** 판정 문턱은 SIM-01와 같다. admitted(전체, 클래스별)는 max(1점, 실측 반복 범위), goodput은 5 %, 토큰 간격·첫 토큰 시간 p50·p90은
   15 %, 인스턴스별 KV 사용률 평균은 0.05, preemption은 2.6배 또는 둘 다 100회 미만이다.
   **핵심 판별 칸은 PolyServe chat admitted(실측 55.15)다.**
4. **민감도**: 보정 계수로 step 시간을 ±3 %, ±5 % 흔들어 세 run을 다시 재생하고, 정책 사이의 순위와 차이의 방향이 유지되는지 적는다. 수백 인스턴스
   결과를 논문에 쓸 때 함께 적을 불확실성이다.

**예측**: `host_step_per_request`가 우리 스택에서 0이 아니게 나온다. 50~200 µs/요청 범위로, BLIS가 공개 데이터로 본 vLLM 값보다 클 것이다.
Llumnix 상태 갱신이 더해지기 때문이다. 이 값을 넣으면 PolyServe chat 인스턴스의 step 증가가 재현된다.

**반증과 그 뜻**:
- 맞춘 `host_step_per_request`가 0에 가깝고 PolyServe chat admitted가 여전히 10점 넘게 다르면 → 원인은 CPU가 아니라 GPU 쪽이다(큰 batch의
  attention이나 GEMM 모양). 우리 `Pricer`로 넘어간다.
- 측정에서 CPU 시간이 GPU 시간을 넘는 step이 큰 batch에서 나오면 → step 시간이 CPU에 묶인다는 직접 증거다. 이 경우 Llumnix 상태 갱신 비용을 따로 잰다
  (그 함수를 감싼 계측, 또는 `py-spy` 표본).

## 실행 순서 (사용자 명령 뒤)

**준비 (GPU 없음, 약 1.5~2시간. GPU 슬롯 전에 끝내 둔다)**

1. `StepProfileScheduler`(새 파일)를 작성하고, 계측 필드를 가짜 scheduler 출력으로 단위 시험한다.
2. `profile_sweep.py`(칸 정의, 엔진 직접 전송, 칸마다 시작·끝 시각 기록, `nvidia-smi` 기록)를 작성하고, 로컬 가짜 HTTP 서버로 dry-run한다.
3. 엔진 설정 전환 스크립트 `ms_dev/scripts/set_engine_profile.py`(새 파일; archive의 `set_engine_sched.py`를 바탕으로). 켜기는 `SCHED_EXTRA_ARGS`에
   계측 클래스, 포트별 `SCHED_STEP_LOG`. 끄기는 둘 다 비운다. 끈 뒤 논문 드라이버의 사전 점검(`SCHED_EXTRA_ARGS`가 비어 있어야 통과)을 그대로
   불러 통과하는지 확인한다.
4. 분석: step 기록 parser, GPU·CPU 시간 계산. BLIS fork에 `blis price`(batch 모양 목록과 overlay를 받아 BLIS의 예측 step 시간을 항목별로 낸다)를
   더한다. 맞춤 스크립트는 BLIS `fit_host_step_per_request.py`의 방법(순수 decode로 맞추고 섞인 step으로 검증)을 따른다.
5. 이 파일의 판정 규칙을 사용자가 확인한다.

**GPU 슬롯 — 70B (약 1.5시간)**

| 시각 | 단계 | 확인 |
|---|---|---|
| T+0 | `ms_dev/scripts/gpu_idle.sh stop` | 스크립트가 엔진 4대 응답, 스케줄러 바이너리 md5, 전력 제한 1000 W, 온도 35 °C 이하까지 확인한다(약 10분 이상) |
| T+15 | `set_engine_profile.py on` → 엔진 재시작 | 엔진 4대 응답. 엔진 로그에 계측 클래스 이름. 포트별 기록 파일이 생기는가. 게이트웨이 트래픽 0 |
| T+25 | smoke: A의 한 칸, 그리고 판정 규칙 1(순정 대 계측) | 기록 필드가 채워지는가, GPU 시간이 두 값으로 갈리지 않는가 |
| T+35 | 묶음 A → B → C → D → E | 칸마다 끝난 뒤 기록 줄 수 확인. 전력·온도 기록 |
| T+75 | `set_engine_profile.py off` → 엔진 재시작 | 논문 드라이버 사전 점검 통과. 엔진 로그에 계측 클래스가 없다 |
| T+85 | GPU를 Sionna로 돌리거나(`gpu_idle.sh start`) 다른 실험에 넘긴다 | — |

선택(GPU 시간이 더 있을 때, +75분): 계측 클래스를 켠 채로 `shift` trace를 D3 구성으로 한 시간 돌린다. 실제 워크로드의 step 기록이 생기고, 시뮬레이터와
step 단위로 비교할 수 있다. 같은 arm의 기존 2회와 점수를 비교하면 계측이 결과를 바꾸지 않는지도 확인된다. 이 run에는 논문 드라이버의 사본(새 이름,
계측 클래스를 명시적으로 허용하고 그 사실을 run에 기록)을 쓴다. 논문 드라이버는 고치지 않는다.

**GPU 슬롯 — 8B (별도, 약 1.5~2시간)**: `ms_dev/scripts/switch_model.py`로 8B TP=1 × 8로 전환한 뒤 같은 절차를 따른다. 격자의 N은 max_num_seqs
4096까지 넓히고(KV 용량 안에서), KV 용량은 엔진 시작 로그에서 읽는다. 끝나면 70B로 되돌리는 것까지 확인한다.

**분석과 기록 (GPU 없음, 약 반나절)**: 계수 맞춤 → overlay 파일(측정 조건 — vLLM 버전, 엔진 설정, 이미지 tag, 전력 제한, 날짜 — 을 머리말에 적는다)
→ 판정 규칙 2·3·4 → 결과를 이 파일에, 수치를 `evidence.md`에.

## 위험과 대응

- **계측이 엔진을 바꾼다**: 결정 로직을 바꾸지 않는 상속만 하고, 판정 규칙 1로 확인한다. 기록은 버퍼에 모았다가 별도 thread가 1초마다 쓴다(기존
  `InstrumentedScheduler`와 같은 방식).
- **계측 엔진이 그대로 남아 논문 실험에 쓰인다**: 끄기 단계에서 논문 드라이버의 사전 점검을 실제로 불러 통과를 확인하고, `project/revision.md`의
  지금 상태에 켜짐·꺼짐을 적는다.
- **측정 조건이 다르다**: 전력 제한과 온도는 `gpu_idle.sh stop`이 확인한다. 측정 중의 전력·clock을 기록하고, 다른 프로젝트(powertest)가 GPU를 빌리는
  시간과 겹치지 않는지 시작 전에 본다.
- **격자 밖의 batch**: 시뮬레이터에 측정 범위 밖 step의 비율을 결과에 적는 검사를 넣는다.
- **GPU 슬롯이 짧다**: 우선순위는 A > B > E > C > D. A와 B만으로도 맞춤은 가능하다. C·D가 빠지면 검증은 재생 검증(판정 규칙 3)으로만 한다.

## 결과 (2026-11-27, 70B; GPU 11:28~12:29, 그 뒤 Sionna로 반환)

**경과**: 11:28 `gpu_idle.sh stop` → 11:36 순정 엔진 4/4(스케줄러 pod의 실행 바이너리 `1de94045` ≠ `bin/` `3251836a` 경고 — 이 측정은 스케줄러를 거치지 않는다)
→ 11:42 순정 엔진 기준 칸 → 11:44 계측 클래스 켬(새 pod, 엔진 프로세스에 `--scheduler-cls llumnix_sched_profile.StepProfileScheduler`, 파일 md5 `35bfc293`)
→ 11:48~11:55 측정 칸 81개(오류 0) → 12:02~12:19 엔진 직접 재생(아래) → 12:25 계측 끔, 순정 엔진 4/4, 논문 드라이버 사전 점검 통과 → 12:30 Sionna.
측정 중 GPU: SM 1965 MHz(최대) 유지, 전력 약 700 W(제한 1000 W), 38~39 °C, clock을 낮추는 원인 없음(`gpu_telemetry.csv`).
기록: `/home/nxclab/scratch/exp180/`(칸 기록 `cells_*.jsonl`, step 기록 `steps/`·`steps_replay/`, 표 `table/`).

**판정 규칙 1(계측이 결과를 바꾸지 않는다) — 통과.** 같은 decode 칸에서 엔진이 잰 평균 토큰 간격: 순정 26.52 / 계측 26.59 ms(+0.25 %),
순정 18.66 / 계측 18.71 ms(+0.29 %). 계측 코드의 step당 시간 5~11 µs.

**측정에서 본 것**
- 순수 decode는 512개까지 GPU에 묶여 있다(연속 출력 간격 = GPU 시간). scheduler와 출력 처리의 CPU 시간은 512개에서 2.8 ms.
- BLIS(보정 전) 대비 실측: 순수 decode 0.74~0.80(작은 batch), 320개 이상에서 0.86~0.94. prefill만 있는 step은 큰 prefill(2k~8k)이 1.09~1.15, 작은 prefill이 0.72.
  그래서 배율 하나로는 맞지 않는다(SIM-01의 실패 원인).

**맞춘 step 시간 식** (`/home/nxclab/scratch/simreplay/calib/`): 고정비 + decode 요청당 + decode context 1k당 + 256개 초과 요청당 + prefill 토큰당
+ prefill attention(t × (c + t/2)) + prefill이 있는 step의 고정비. BLIS 비용 모델 대신 이 식을 쓴다(`BLIS_STEP_MODEL`, fork `fluidserve-sim`).
- **v1**(측정 칸의 순수 decode·prefill로만 맞춤): 판정 규칙 2 **통과** — 맞춤에 쓰지 않은 섞인 step 오차 중앙값 1.3 %·p90 4.5 %, chain 1.5 %·6.1 %.
  계수: 고정 16.6 ms, decode 요청당 0.033 ms, context 1k당 0.021 ms, 256 초과 요청당 0.035 ms, prefill 토큰당 0.055 ms.
- 원래 계획한 registry overlay 대신 driver의 step 가격을 바꿨다. overlay는 계수마다 engine code id와 범위를 맞춰야 하고, 4항 보정(BLIS 가격 × a + …)을 먼저 시도했으나
  decode 가격·요청 수·상수가 서로 거의 비례해 회귀가 구분하지 못했다(a_d = 0.12, context 의존이 사라짐).

**판정 규칙 3(실측 run 재생) — 실패.** v1로 SIM-01의 세 run을 다시 맞추지 않고 재생: PolyServe chat admitted 실측 55.15 / 시뮬 96.21,
v0.6 swe 99.61 / 53.74, D3 swe 99.88 / 75.62. 원인을 가르려고 계측 엔진에서 **엔진 직접 재생**을 했다: 실측 PolyServe run의 처음 15분 요청 18,705건을
배치된 인스턴스 포트로 같은 시각, 같은 토큰, 같은 출력 길이로 보냈다(`engine_replay.py`; 게이트웨이·스케줄러 없음).
- **엔진 직접 재생은 실측을 재현한다**: 요청이 체감한 토큰 간격(토큰 가중) — 인스턴스 0 chat 실측 59.41 / 재생 59.95 ms, 인스턴스 2 chat 58.07 / 57.39,
  인스턴스 1 deepresearch 36.07 / 36.33, 인스턴스 3 swe 20.05 / 20.23. 엔진이 잰 토큰 간격과 클라이언트 값도 1 % 안으로 같다. → 게이트웨이·스케줄러·streaming은 원인이 아니다.
- 같은 요청의 시뮬(v1): 47.53 / 49.35 / 33.88 / 20.23 ms — chat 인스턴스에서 약 20 % 빠르다.
- 일의 양은 같다: 캐시를 뺀 prefill 토큰 수가 시뮬과 재생에서 0.2 % 안, decode 토큰 수도 같다(prefix cache 동작은 같다). 실행 중인 요청은 매 step 빠짐없이 decode된다.
  바쁜 step에서 GPU가 CPU를 기다린 시간은 0이다(GPU에 묶임). 다른 것은 step 수다(인스턴스 0: 재생 15,337 / 시뮬 17,101).
- 재생 step에 v1을 대 보면 decode 150~450개 구간에서 일관되게 3~5 % 낮다(측정 칸이 이 구간을 듬성듬성 덮었다: 순수 decode는 context가 짧을 때만, 섞인 칸은 192개까지).

**민감도 — 이 실험의 가장 중요한 결과.** 재생 step을 맞춤에 더하고 가장 긴 decode context 항을 넣은 v3는 step 평균 편향이 +1.2 %(v1은 약 −3 %)인데,
재생 결과의 토큰 간격은 v1이 실측보다 10~20 % 빠르고 v3는 5~20 % 느리다(D3 인스턴스 2: 실측 50.79, v1 59.46, v3 67.51 ms; PolyServe 15~60분 인스턴스 0: 61.03 / 50.05 / 65.34).
**요청을 실측 인스턴스에 고정한 재생에서는 step 시간 1~3 %의 차이가 결과에서 10~20 %로 증폭된다.** 용량 한계 근처에서는 step이 조금 빠르면 요청이 일찍 끝나
동시 처리 수가 줄고 step이 더 빨라지는 되먹임이 있고, 고정 재생에는 그것을 막는 장치(정책의 부하 조절)가 없기 때문이다.

**뜻**: (1) step 시간 식을 1 % 수준으로 맞추지 않으면 고정 재생으로는 엔진 단계 검증이 성립하지 않는다. (2) 정책을 넣은 시뮬레이션에서는 FluidServe가 느려진 인스턴스로
덜 보내므로 이 증폭이 줄어들 것으로 보지만, 그것도 확인해야 한다. (3) 엔진 직접 재생은 실측을 1 % 안으로 재현하므로, 그 자체가 step 식을 맞추고 검증하는 가장 정확한 데이터다.

## 2차 (2026-11-27 12:46~13:32, GPU; 사용자 지시 "둘다 해봐")

- **엔진 직접 재생 두 번 더**: D3 run 15~30분(클래스가 고르게 섞인 구간), v0.6 run 30~45분. 순정 복구·논문 드라이버 사전 점검 통과·Sionna 반환까지 chain이 자동으로 했다
  (`/home/nxclab/scratch/exp180/run_chain_b.sh`, 로그 `chain_b.log`).
- **v1(통제 측정만으로 맞춤)의 처음 보는 재생에서의 정확도**: 평균 편향 D3 +1.0 %, v0.6 −2.8 %, step 오차 중앙값 약 4 %. 인스턴스별로는 chat 위주(동시 decode 235개)에서 −5.8 %,
  deepresearch·swe 위주(D3 8002)에서 +7.1 %.
- **식의 형태를 바꿔 본 것**(재생 하나씩 빼고 맞춘 뒤 빠진 재생으로 평가): 최대 context, 요청 수 제곱, 대기 요청 수, batch 크기에 따른 context 비용 효율 — 어느 것도 D3 8002의 약 11 % 편향을 줄이지 못했다.
- **cascade attention 가설 — 소스로 기각**: vLLM 0.12는 B200(compute capability 10)에서 FlashInfer backend를 먼저 쓰고(`vllm/platforms/cuda.py:70-76`), FlashInfer의
  `use_cascade_attention`은 항상 False다(`v1/attention/backends/flashinfer.py:978-980`, "Cascade attention doesn't work, disable it for now"). 배포에 backend를 바꾸는 설정은 없다.
- **찾은 것 — prefix 공유가 decode 비용을 바꾼다**: 논리 context 합(요청마다 자기 context 전체) ÷ 물리 KV(사용 중인 block, 공유 block은 한 번)의 비율이 D3 재생 1.85, PolyServe 1.30,
  v0.6 1.38, 측정 칸 1.0(무작위 prompt). D3 8002에서 식이 크게 틀리는 곳은 평균 context 4~8k·동시 decode 100~300개의 decode step(16~22 % 비싸게 예측)이고, 이 구간의
  논리 context 합은 KV 용량보다 크다. 물리 KV로 비용을 세면 D3는 ±4.5 % 안으로 맞지만 PolyServe 인스턴스 3이 −12.5 %가 된다 — 실제 비용은 둘 사이(공유 block을 여러 요청이
  읽을 때 일부가 GPU 캐시에서 처리되는 정도)이고 지금 데이터로는 분리되지 않는다.
- **다음 측정(GPU 약 30분)**: 공유 비율을 통제한 decode 칸 — 요청 N개가 길이 S인 앞부분을 공유하고 뒷부분만 다르다(N ∈ {32, 128, 256}, S ∈ {0, 2k, 8k}, 고유 부분 1~4k).
  계측 클래스에 사용 block 수는 이미 있다(`fb`).
- 식 파일: `/home/nxclab/scratch/simreplay/calib/l70_tp2_b200_v{1,2,3,4}.json`. **쓰는 식은 v1**(FluidServe 두 run을 정책 포함으로 재현, SIM-03).

## 3차 계획 (2026-11-27 오후, 사용자 지시 "둘다 해줘" — 공유 비율 통제 측정과 8B 보정; 실행 전)

**물음**: 요청들이 앞부분을 공유하면 decode step이 논리 context(요청마다 자기 context 전체) 기준 식보다 얼마나 빠른가. 비용이 물리 KV(공유 block을 한 번)와 논리 context 중 어느 쪽에
얼마나 비례하는가.

**칸**(`/home/nxclab/scratch/exp180/plans_c/`, 70B 4대): `shared` — 앞부분 S ∈ {2k, 4k, 8k, 16k}를 먼저 캐시에 넣고 요청 N ∈ {32, 64, 128, 192, 256}개가 고유 부분 U ∈ {1k, 2k, 4k}를
붙여 decode. 논리/물리 비율은 칸마다 약 1.5~10. `hetero` — 공유 없이 길이가 섞인 batch(N 64·128·256, 길이 200~12k 균등). 기존 칸(무작위 prompt, 길이가 같은 batch)과 비교한다.

**판정 규칙**: (1) 공유 칸의 decode step이 같은 논리 context 합의 무공유 칸보다 짧으면 공유 효과가 있다 — 그 비율을 물리/논리 비율의 함수로 적는다. (2) 비용을 a × 물리 KV + b × 논리 context로
두고 측정 칸만으로 맞춘 뒤, 엔진 직접 재생 세 번에서 인스턴스별 편향을 본다. **통과**: 재생 셋의 인스턴스별 편향이 모두 ±5 % 안(지금 v1은 최대 11.4 %). **반증**: 공유 칸과 무공유 칸의
차이가 3 % 미만이면 공유 효과 가설은 틀렸고, D3 인스턴스 2의 편향은 다른 원인이다.

## 3차 결과 (2026-11-27 13:5x~14:13, GPU; chain `run_chain_c.sh` 1단계)

**측정한 칸**: 실제로 돈 것은 계획의 일부다 — 공유 칸 12개(앞부분 S ∈ {2k, 4k, 8k, 16k}, 요청 N ∈ {32, 64, 128, 192, 256}, 고유 부분 U ∈ {1k, 2k, 4k})와 길이 혼합 칸 3개
(N 64·128·256). 칸마다 20 s, 계측 클래스의 step 로그 `/home/nxclab/scratch/exp180/steps_c/`, 칸 기록 `cells_c_<port>.jsonl`.

**판정 (1) 공유 효과 — 있다, 크다.** v1 식(논리 context 합으로 비용을 셈)이 공유 칸에서 실제보다 **8~54 % 비싸게** 예측했고, 그 차이가 논리/물리 비율에 따라 커졌다
(비율 1.46 → +9.8 %, 2.2~2.5 → +8~18 %, 5.5~7.4 → +17~52 %, 12.7 → +54 %). 공유가 없는 길이 혼합 칸은 v1과 맞는다(N 128·256에서 −0.2 %, N 64에서 −6.4 %).
반증 조건(차이 3 % 미만)에 걸리지 않는다.

**비용을 물리 KV와 공유 재읽기로 나눈 식**: 사용 중인 KV(사용 중인 block 수 × 16토큰, 공유 block은 한 번) 1k토큰당 0.0229 ms, 그 위에 다른 요청이 같은 block을 다시 읽는 몫
(논리 − 물리) 1k토큰당 0.0093 ms — **공유 부분을 다시 읽는 비용이 처음 읽는 비용의 0.405배**다(측정 칸 전부로 공동 맞춤, 식 파일 `calib/l70_tp2_b200_v5.json`; v1 계수에 할인만 얹은 맞춤은 0.427배).

**판정 (2) 재생 셋에서의 인스턴스별 편향 — 통과 못함, v1보다 나쁘다.**

| 엔진 직접 재생 | v1 평균 편향 | v1 + 공유 할인 0.427 | v5(공동 맞춤) | v5 인스턴스별 |
|---|---|---|---|---|
| PolyServe 15~25분 | −2.6 % | −3.9 % | −4.4 % | −2.6 ~ −5.1 % |
| D3 v0.61 15~30분 | +1.0 % (8002 +7.1 %) | −4.7 % | −4.8 % | −2.8 ~ −6.2 % |
| v0.6 30~45분 | −2.8 % | −5.5 % | −5.8 % | −3.7 ~ −8.1 % |

공유 할인을 넣으면 D3 인스턴스 2의 +7.1 %는 −2.8 %로 줄지만, 나머지 인스턴스 전부가 4~8 % 빠르게 예측된다. 실제 run의 논리/물리 비율(1.3~1.85)이면 통제 칸에서는 v1이 5~10 % 비싸게
예측해야 하는데, 실제 재생에서 v1은 −2.8~+1.0 %다. **즉 실제 workload의 공유는 통제 칸만큼 decode 비용을 줄이지 않는다.**

**왜 다른가 — 가설(검증 안 함)**: 통제 칸에서는 batch의 모든 요청이 **하나의** 앞부분을 공유한다. attention kernel이 요청을 차례로 처리할 때 다음 요청도 같은 block을 읽으므로, 그 block이
GPU L2 캐시에 남아 있는 동안 다시 읽힌다. 실제 batch에서는 공유하는 요청이 몇 개씩 작은 묶음(같은 세션, 같은 system prompt)이고, 그 사이에 다른 요청 수백 개가 끼어 있다. 층(layer) 하나에서 batch
전체가 읽는 KV는 수백 MB~GB로 L2보다 훨씬 크므로, 같은 block을 읽는 다음 요청이 올 때는 이미 L2에서 밀려나 HBM에서 다시 읽힐 가능성이 높다. 이 가설이 맞으면 공유의 효과는 "공유 비율"이 아니라
**같은 block을 읽는 요청들이 batch 안에서 얼마나 가까이 있는가**로 정해지고, 지금 로그(step마다 사용 block 수만 있고 요청별 block 목록은 없음)로는 셀 수 없다.

**다른 설명 — 두 오차의 상쇄**: 실제 재생에는 통제 칸에 없는 비용(예: 요청마다 다른 sampling 상태, 대기열 처리)이 있고, 그것이 공유 할인과 우연히 상쇄되어 v1이 맞아 보일 가능성.
그러면 공유 구조가 다른 trace에서 v1이 틀린다. 위 가설과 이 설명을 가르려면 **공유 묶음이 작고 섞여 있는 칸**(묶음 G개 × 묶음당 요청 k개, 도착 순서를 섞음)을 재야 한다 — 다음 측정 후보.

**결정**: **쓰는 식은 그대로 v1이다.** v5와 공유 할인은 기록으로만 남긴다. 다른 trace로 넘어갈 때 논리/물리 비율과 공유 묶음 크기가 이 세 run과 크게 다르면(예: 모든 요청이 긴 공통 system
prompt를 공유하는 trace) v1의 정확도를 다시 확인해야 한다 — 그것이 지금 시뮬레이터의 적용 범위의 한계다.

**운영 기록**: chain 2단계(8B 전환)는 `switch_model.py --to`가 전환 직후 확인에서 아직 남아 있던 70B 파드를 읽어 MISMATCH로 실패 종료했고, chain이 복구(70B 순정 객체 적용, Sionna 반환)로
넘어갔다. 복구 중의 확인도 지워지기 전의 옛 파드를 읽어 `SCHED_EXTRA_ARGS`가 계측 클래스로 찍혔으나, LWS 정의는 빈 값임을 따로 확인했다(14:2x). 8B 단계는 이 세 곳을 고친
`run_chain_d.sh`로 다시 돈다(SIM-04).
