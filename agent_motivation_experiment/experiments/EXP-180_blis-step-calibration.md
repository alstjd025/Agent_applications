# EXP-180 — [SIM 보정] BLIS의 step 시간 계수를 batch 구성을 통제한 측정으로 맞춘다 (계획, 2026-11-26 작성, **미실행**)

**종류**: 시뮬레이터 보정용 실측(GPU 사용). 논문 실험이 아니다. 결과 수치는 시뮬레이터 계수로만 쓰고 논문 arm 비교에 섞지 않는다.

**상태**: 계획. 사용자가 GPU가 빌 때 명령한다(2026-11-26 사용자: "내일 오전에 GPU가 비면 그때 명령할께. 잘 계획만 해줘.").

## 왜 하나

EXP-179에서 BLIS 시뮬레이터로 실측 70B run 셋을 재생했다. 입력과 채점 경로는 정확했지만, step 시간 전체에 배율 하나(0.90)를 곱하는 방식으로는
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
3. **재생 검증(EXP-179 표를 그대로 다시)**: EXP-179의 세 run(D3, PolyServe, v0.6)을 보정 계수로 다시 재생한다. **배율을 곱하지 않고 run에 다시
   맞추지도 않는다.** 판정 문턱은 EXP-179와 같다. admitted(전체, 클래스별)는 max(1점, 실측 반복 범위), goodput은 5 %, 토큰 간격·첫 토큰 시간 p50·p90은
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
