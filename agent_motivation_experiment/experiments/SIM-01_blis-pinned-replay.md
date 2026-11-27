# SIM-01 — BLIS 시뮬레이터로 실측 70B run 재현: 요청마다 실측의 인스턴스 배치를 그대로 따라 넣는 엔진 단계 검증 (2026-11-25)

> 번호: 2026-11-27까지 EXP-179로 불렀다. 시뮬레이터 실험은 실측 실험(EXP-NN)과 구분해 SIM-NN으로 번호를 매긴다(2026-11-27 사용자 지시). 이 번호 이전의 커밋 메시지와 `sim_inputs/`의 입력 파일 주석에는 옛 번호가 남아 있다.

**사용자 지시(2026-11-25)**: "임시 Pod 띄워. 그리고 차이 4개 저렇게 바꾸고, 우리 실측 Run을 재현해서 결과를 보자."
배경과 시뮬레이터 선택(BLIS, 사용자 결정)은 `project/simulator.md`.

**물음**: BLIS의 vLLM 엔진 모델을 우리 엔진(vLLM 0.12)에 맞춘 뒤, 실측 run에서 요청이 실제로 도착한 시각과 배치된 인스턴스를
그대로 넣으면 엔진이 만드는 결과(클래스별 admitted 점수, token goodput, preemption, KV 사용량, 첫 토큰 시간과 토큰 간격)가 실측과 같은가.
이것은 FluidServe 정책을 시뮬레이터 안에서 돌리기 **전** 단계다. 거절과 배치는 실측의 결정을 그대로 쓰므로 모든 도착 점수와 거절률은
구조상 실측과 같아지고, 이 실험은 그것을 판정하지 않는다. 판정하는 것은 **엔진 모델이 같은 입력에서 같은 지연과 같은 KV 동작을 내는가**다.

## 구성

- **시뮬레이터**: BLIS fork `/home/nxclab/blis`, 브랜치 `fluidserve-sim` `8838de3`(upstream `c5d3106`, vLLM 0.34.0 모델). 바이너리 `/home/nxclab/blis/bin/blis`.
  추가한 것(환경 변수로 켜고, 끄면 upstream과 같다): 요청마다 인스턴스를 지정해 재생(`BLIS_PINNED_REQUESTS`), vLLM 0.12의 대기 요청 admission
  (`BLIS_RESERVE_FULL_ISL=0`), BLIS가 가정한 host 지연을 0으로(`BLIS_ZERO_HOST_OVERHEADS=1`).
- **scenario**: `/home/nxclab/scratch/simreplay/blis-inputs/scen/l70-b200-tp2-v012.yaml` — B200, Llama-3.1-70B bf16, TP=2, `max_model_len 40960`,
  `max_num_batched_tokens 8192`, `block_size 16`, `max_num_seqs 1024`, async scheduling, custom all-reduce 끔, prefix cache·chunked prefill 켬, FCFS.
  KV 용량은 실측 엔진이 보고한 값으로 준다(값은 실행할 때 아래에 적는다).
- **step 시간**: BLIS 자체 cost model(roofline + registry 계수)을 **보정하지 않고** 쓴다. 이 실험의 결과가 우리 데이터로 step 시간을 맞출 필요가 있는지를 정한다.
- **입력**: 실측 run의 요청마다 (스케줄러 dispatch 로그 시각, 배치된 인스턴스, prompt 토큰 ID, 출력 토큰 수). prompt 토큰 ID는 부하 생성기의 요청 생성 코드를
  같은 seed로 다시 실행해 prompt를 만들고 Llama-3.1 tokenizer로 토큰화해 얻는다. dispatch 로그의 `prompt=` 토큰 수와 일치하는 비율을 적는다.
  스크립트 `analysis_scripts/sim/`, 출력 `/home/nxclab/scratch/simreplay/`.
- **채점**: 시뮬레이터가 낸 토큰 시각을 클라이언트 기준으로 옮겨(클라이언트 시작 시각 → dispatch 시각은 실측 값을 쓰고, 그 뒤는 시뮬레이터 값)
  `metrics.csv`·`tbt_events.jsonl` 형식으로 쓰고, 기존 `score_run`(ladder95, `FS_SWE_TBT_MS=75 FS_SWE_TTFT_S=7`)으로 채점한다. 시뮬레이션 run 디렉토리는
  대시보드의 자동 채점을 피하려고 `results/` 밖(`/home/nxclab/scratch/simreplay/runs/`)에 둔다.

**재현할 실측 run (같은 trace `shift`, 70B 4대; 실측 값은 `project/evidence.md` §13.3, §11)**

| run | 정책 | 왜 고르나 |
|---|---|---|
| `261123_2138_exp178bhr1_fsxdual_shift` (r2 `261123_2248_...`) | v0.61 (D3) | 받아들인 요청이 거의 다 SLO를 지킨다(admitted 99.97). 엔진 모델이 틀려도 같은 점수가 나올 수 있어 판별력이 낮다 |
| `261122_0648_exp175hr1_polyservept75_shift` (r2 `261122_1040_...`) | PolyServe | chat admitted 약 55 — 과부하된 chat 인스턴스에서 토큰 간격이 budget(50 ms)을 넘는다. **토큰 간격 모델을 시험한다** |
| `261116_1027_exp161hr1_fsg10dl_shift` (r2 `261116_1140_...`) | v0.6 | preemption 약 1,600회 — **KV와 preemption 모델을 시험한다** |

**변형** (vLLM 버전 차이가 결과를 얼마나 바꾸는지 보려고)

- A: 0.12 맞춤(위 scenario, `BLIS_RESERVE_FULL_ISL=0`) — 본 비교.
- B: A에서 대기 요청 admission만 0.34 방식(`BLIS_RESERVE_FULL_ISL=1`).
- C: 0.34 기본값 그대로(토큰 예산 16384, block 64, prompt 전체 확인) — 차이를 맞추지 않았다면 어떻게 됐을지.

## 판정 규칙 (실행 전)

지표마다 따로 판정한다. 실측의 반복 범위는 같은 정책의 r1·r2 차이다. 시뮬레이터는 같은 입력이면 같은 결과를 내므로 시뮬레이터 쪽 범위는 0이다.

| 지표 | "실측과 같다"의 조건 |
|---|---|
| admitted(전체, 클래스별 chat·deepresearch·swe) | \|시뮬 − 실측 r1\| ≤ max(1점, 실측 r1·r2 범위) |
| token goodput | ≤ max(5 %, 실측 범위) |
| preemption(합계, 인스턴스별) | 둘 다 100회 미만이거나, 비가 1/2.6~2.6 안(같은 조건의 세션 간 변동이 2.1~2.6배였다) |
| 클래스별 첫 토큰 시간 p50·p90, 토큰 간격 p50·p90(클라이언트 chunk 기준) | 상대 차이 ≤ 15 % |
| 인스턴스별 KV 사용률 평균(5~55분) | 절대 차이 ≤ 0.05 |

- **예측**: D3는 모든 지표가 같다(여유가 커서). PolyServe의 chat admitted와 토큰 간격은 보정하지 않은 step 시간 때문에 문턱을 넘어 다를 수 있다.
  BLIS의 B200 계수 상당수가 가정값이고 all-reduce를 custom kernel로 계산하기 때문이다. v0.6 preemption은 같은 자릿수다.
- **반증과 그 뜻**:
  - PolyServe chat admitted 또는 토큰 간격 p50이 문턱을 넘어 다르면 → step 시간을 우리 데이터로 보정해야 한다(보정 run 필요).
  - v0.6의 preemption이 2.6배 넘게 다르거나 KV 사용률 평균이 0.05 넘게 다르면 → KV 용량이나 block 할당 모델이 다르다.
    그다음 B와 비교해 admission 방식 탓인지 가린다.
  - A와 B·C가 모든 지표에서 같으면 → 이 run들에서는 vLLM 버전 차이가 결과를 바꾸지 않는다.
- 시뮬레이터 실행은 GPU를 쓰지 않는다. 측정 경로(`bin/`, 드라이버, `workloads/`, `workload_configs/`, trace)는 읽기만 한다.

## 결과 (2026-11-25)

### 입력과 채점 경로는 정확하다

- **prompt 재구성**: 세 run 모두 99,242 도착 전부를 재구성했다. FluidServe 두 run은 요청마다 Llama 토큰 수가 스케줄러 로그의 `prompt=`와 100 % 같다.
  PolyServe는 로그에 `prompt=`가 없어 인스턴스별 합으로 검증했다(엔진 `vllm:prompt_tokens_total`과 네 인스턴스 모두 정확히 같다).
  재구성하다 알게 된 것: **엔진은 BOS 토큰을 두 번 받는다.** 클라이언트 prompt 문자열이 `<|begin_of_text|>`로 시작하는데 게이트웨이가
  `addSpecialTokens=true`로 다시 토큰화하기 때문이다(`request_completion_convertor.go:61`). BOS를 하나로 세면 어떤 요청도 일치하지 않는다.
- **출력 길이**: 클라이언트 chunk 수 + 3. 엔진의 생성 토큰 counter가 클라이언트 chunk 합보다 요청당 3.10~3.18개 많다
  (vLLM이 stop 문자열 `<|eot_id|>`가 설정되어 있으면 출력 앞부분을 붙잡아 두고, 클라이언트는 빈 delta를 버린다). 이 run에서 끝나지 않은 요청은
  같은 trace의 다른 70B run 78개에서 같은 task의 길이 중앙값을 썼다.
- **KV 용량**: 세 run 모두 인스턴스당 584,928 토큰(16 토큰 block 36,558개). BLIS가 스스로 계산한 값(38,057 block)보다 4 % 작아, 실측 값을 넣었다.
- **채점 스크립트 검증**: `score_sim.py`로 실측 D3 r1을 채점하면 `evidence.md` §13.3의 값(모든 도착 84.82, admitted 99.97, 클래스별 값까지)이 그대로 나온다.
- **속도**: 70B 4대 한 시간 trace(요청 약 8.4만 건)의 재생이 약 80초.
- 입력 표: `/home/nxclab/scratch/simreplay/{exp178bhr1,exp175hr1_poly,exp161hr1_v06}/`, 시뮬레이션 run 디렉토리: `/home/nxclab/scratch/simreplay/runs/`,
  채점·비교 값: `/home/nxclab/scratch/simreplay/logs/`.

### 보정하지 않은 BLIS는 실측과 크게 다르다 (D3 r1, 변형 A)

admitted 84.76(실측 99.97), swe admitted 50.93(실측 99.88), preemption 2,734회(실측 38회). 처리량은 같다(11.8k 대 11.7k tok/s).
원인은 step 시간이다. 동시 처리 요청 수가 같은 10초 구간끼리 비교해도 시뮬레이터의 토큰 간격이 약 15 % 길다(100~125개에서 53.9 대 48.3 ms).
그리고 **오차가 증폭된다**: step이 느리면 요청이 오래 머물러 동시 처리 수와 KV가 늘고(인스턴스 1: 123 → 171개, KV 0.60 → 0.81), 그러면 step이 더 느려지고
preemption과 엔진 대기열이 생긴다. step 시간 배율 1.00 → 0.85로 바꾸면 토큰 간격이 실측 대비 +19 %에서 −17 %로 뒤집힌다.

### 다섯 번째 버전 차이: CUDA graph를 캡처하는 batch 크기 상한

vLLM 0.12는 상한이 min(max_num_seqs × 2, 512) = **512 토큰**이고(`vllm/config/vllm.py:994@4fd9d6a85`), BLIS(0.34 기준)는 B200에서 8192를 가정한다.
prefill이 섞여 512 토큰을 넘는 step은 우리 엔진에서 CUDA graph 없이(piecewise) 실행되는데 시뮬레이터는 graph로 실행된 것처럼 계산하고 있었다.
scenario `l70-b200-tp2-v012g.yaml`에 0.12의 캡처 크기 목록을 넣었다. `project/simulator.md` 4.1절의 넷과 함께 다섯이 된다.

### 배율 하나(0.90, D3 r1에서만 정함)를 세 run에 적용한 결과 (scenario `v012g`, 0.12 admission, 클라이언트가 앞 3토큰을 늦게 받는 것 반영)

| 지표 | D3 실측 / 시뮬 | PolyServe 실측 / 시뮬 (검증용) | v0.6 실측 / 시뮬 (검증용) |
|---|---|---|---|
| admitted | 99.97 / 99.30 | **65.83 / 99.14** | 99.92 / 99.23 |
| chat admitted | 99.98 / 99.99 | **55.15 / 98.89** | 99.99 / 100.00 |
| deepresearch admitted | 100.00 / 100.00 | **98.78 / 99.98** | 99.85 / 100.00 |
| swe admitted | **99.88 / 94.26** | 99.39 / 99.85 | **99.61 / 93.81** |
| token goodput tok/s | 11,722 / 11,699 | **8,666 / 11,031** | 11,767 / 11,752 |
| 토큰 간격 p50 (chat / dr / swe) | −2 / −4 / +0 % | **−19** / −5 / +5 % | −8 / **−18** / −10 % |
| 첫 토큰 시간 p50 (엔진 도착 기준, 클래스별) | **−50 ~ −59 %** | **−48 ~ −65 %** | **−57 ~ −64 %** |
| KV 사용률 평균, 인스턴스별 최대 차이 | 0.039 | **0.070** | **0.106** |
| preemption (인스턴스별 실측 / 시뮬) | 38 / 0 (둘 다 100 미만) | 0 / 0 | **1,082 / 20, 492 / 1** |

굵은 칸은 판정 규칙의 문턱을 넘은 것이다. 실측 r2와의 반복 범위는 이 표의 차이들보다 훨씬 작아서(§13.3, §11) 판정을 바꾸지 않는다.

**판정**: 엔진 단계 재현은 **아직 실패**다. 맞는 것과 틀리는 것이 다음과 같이 갈린다.

- **맞는 것**: FluidServe가 토큰 간격을 budget 아래로 유지하는 run(D3, v0.6)의 chat·deepresearch admitted와 goodput.
- **틀리는 것 ①**: 동시 decode가 약 250개인 PolyServe chat 인스턴스. 실측 토큰 간격은 62 ms, 시뮬레이터는 50 ms다. 실측은 batch가 196 → 259개로 커질 때
  step이 45 → 59 ms로 늘지만, 시뮬레이터는 44 → 51 ms만 는다. 요청 수에 비례하는 비용을 시뮬레이터가 적게 계산하고 있다.
  후보는 vLLM scheduler와 출력 처리, 그리고 Llumnix patch가 매 step 요청 목록을 순회하며 인스턴스 상태를 갱신하는 CPU 비용이다.
  BLIS의 요청당 host 비용 `host_step_per_request`는 registry에 없어 0이다.
- **틀리는 것 ②**: swe(context가 긴 요청)의 토큰 간격 p90이 실측보다 길다(+11 ~ +22 %). context 길이에 따른 attention 비용의 모양이 다르다.
- **틀리는 것 ③**: 첫 토큰 시간이 세 run 모두 실측의 약 40~50 %다. 엔진 밖 경로(게이트웨이 → vLLM API 서버 → engine core, 출력 streaming)와
  prefill 경로의 비용이 빠져 있다.
- **틀리는 것 ④**: v0.6의 preemption. 배율 0.92(그래프 수정 전)에서는 KV 사용률(최대 차이 0.047)과 preemption이 많은 인스턴스(1,082 대 831)가 맞았는데,
  0.90에서는 step이 조금 빨라져 KV가 덜 차고 preemption이 사라진다. 결과가 step 시간에 그만큼 민감하다.

**vLLM 버전 차이 중 admission 방식(0.12의 첫 chunk 확인 대 0.34의 prompt 전체 확인)**: D3에서는 A와 B가 모든 지표에서 같고,
v0.6에서도 차이가 작다(swe 84.18 대 84.77, 배율 0.92). 이 run들은 KV 사용률이 0.8 이하라 두 조건이 갈리는 경우가 드물다. 토큰 예산 16384와 block 64까지
0.34 기본값으로 둔 C는 D3 swe를 4.6점 더 낮춘다.

**배율 하나로는 맞출 수 없다는 것이 이 실험의 결론이다.** 10초 구간 평균의 실측 지표로 step 시간 함수를 맞추면 설명력이 R² 0.34에 그친다.
엔진 지표의 prompt 토큰 수에 prefix cache hit 토큰이 섞여 있어, 실제로 계산한 prefill 양도 알 수 없다.

**다음**: step 단위 보정 데이터가 필요하다(GPU). step마다 forward 시간과 host 시간, prefill·decode 토큰 수, decode 요청의 context 길이 합,
요청 수, preemption, prefix hit 토큰을 기록하는 짧은 rate sweep을 돌린다. 거기서 맞춘 step 시간 함수를 `vllm.Pricer`로 넣고,
이 세 run을 **다시 맞추지 않고** 재생해 같은 표로 판정한다.
