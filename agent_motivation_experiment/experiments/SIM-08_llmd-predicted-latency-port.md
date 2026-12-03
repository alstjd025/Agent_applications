# SIM-08 — llm-d 논문 구성(예측기 기반 routing)을 BLIS에 이식 (2026-12-01~)

## 왜 (사용자 결정 2026-12-01: "논문 구성으로 이식하자", A안)

llm-d는 70B 4대 혼합 한 시간 trace에서 가장 강한 기준선이다(실측 모든 도착: 논문 구성 54.99·58.52, PolyServe 53.37~54.04). 규모 실험(SIM-06, 4~128대)에 llm-d가
없으면 "인스턴스가 많아지면 지연을 예측해 고르는 방식이 나아지지 않느냐"는 질문에 답할 수 없다. BLIS는 실제 llm-d-router 코드를 fork(`inference-sim/llm-d-router v1.0.0-blis.6`)로
내장하지만, 논문 구성의 플러그인 넷(`predicted-latency-producer`, `latency-scorer`, `slo-headroom-tier-filter`, `latency-slo-admitter`)은 "외부 지연 예측 서비스를 부른다"는 이유로
거부한다(`pkg/embed/support.go:139-142`). upstream llm-d에도, 최신 BLIS에도 이 지원은 없다(2026-12-01 확인; BLIS 논문의 "merged"는 BLIS가 찾은 정책 두 개 — probabilistic
admitter PR #959, soft-reflective ceiling PR #1956 — 가 llm-d에 들어갔다는 뜻이다).

## 무엇을 옮기나 — 실측과 같은 것

| 부분 | 실측 (EXP-165, `deploy/llmd/`) | 시뮬레이션 |
|---|---|---|
| EPP 플러그인 코드 | llm-d-router `644a8856` (2026-08-29) | fork `v1.0.0-blis.6`의 같은 플러그인. 결정 경로 차이: 요청 ID를 header 대신 필드에서 읽음, 잘린 스트림의 completion 콜백이 토큰을 더하지 않음, e2e를 마지막 토큰 시각으로 잼, 학습 표본에 그 요청의 예측값을 덧붙임(선택 필드). 그 밖의 diff는 로그·metric |
| EPP 설정 | `epp-config-slo.yaml` (upstream predicted-latency-slo 값 그대로) | 같은 파일의 plugin 블록 |
| 예측기 | `llm-d-latency-predictor` `ec7626b` 이미지 (학습 서버 1 + 예측 서버 3), xgboost, 분위수 0.9, 재학습 1 s·최소 표본 100(새로 시작하면 코드가 10으로 낮춤), 모델 동기화 10 s | 같은 커밋의 Python 코드를 같은 패키지 버전(requirements.txt 해시 고정; Python 3.11, xgboost 3.2.0)으로 하위 프로세스 하나에 올림. 학습 서버·예측 서버의 HTTP endpoint를 프로세스 안에서 ASGI로 부름 |

## 실측과 다르게 둘 수밖에 없는 것 (기록하고 진행)

1. **시계**: 재학습(실측: 시작 10 s 뒤부터, 학습이 끝난 뒤 1 s 쉬고 다시)과 모델 동기화(10 s마다)를 시뮬레이션 시각으로 실행한다. 학습 자체는 시뮬레이션 시각 0초에 끝난다
   (실측은 0.1~0.6 s 정도로 추정, EXP-165: 10분에 374·528회). 예측 서버가 10 s마다 모델을 받으므로 영향은 작다고 본다.
2. **예측 서버 수**: 실측 3개(각자 10 s마다 동기화해 순간마다 모델 버전이 다를 수 있음) → 1개.
3. **묶음 요청(coalescing, 1 ms 창)**: 끈다. 예측 값은 묶음과 무관하다.
4. **무작위성**: seed 하나(사용자 결정 2026-12-01). tier filter의 1 % 탐색, 학습 표본 무작위 추출, 예측 서버 선택(1개라 없음)은 BLIS runtime의 seed 난수로,
   학습/시험 분할의 `hash(str(sample))`은 `PYTHONHASHSEED=0`으로, XGBoost는 코드의 `random_state=42`와 고정 thread 수로.

## 단계와 판정

1. 예측기 하위 프로세스 — 같은 입력이면 같은 예측(두 번 돌려 바이트 비교).
2. fork 수정 — hosting-lint 목록의 해당 항목(시계·주기 작업·난수·map 순회 약 30곳)을 runtime으로 옮김, 거부 해제. 같은 입력이면 같은 결정.
3. BLIS 연결 — 예측기 주소로 가는 요청을 하위 프로세스로.
4. 우리 입력·채점 경로 연결 — 도착 기록(token ID, 클래스, SLO header, 우선순위)을 llm-d gateway에 넣고 결과를 지금 채점 경로 형식으로.
5. **정확도 판정**(SIM-07과 같은 규칙): 실측 llm-d 논문 구성 run(혼합 2회, 클래스 하나만 있는 trace 각 2회)과 지표마다 |시뮬 − 실측 평균| > max(문턱, 실측 반복 범위)이면
   "다르다". 실측 반복 범위가 넓다(혼합 54.99·58.52)는 것을 같이 적는다. 시뮬이 실측 범위 밖이면 원인을 찾기 전까지 규모 실험에 넣지 않는다.
6. 규모 실험 4~128대.

## 진행 (2026-12-01)

1. **예측기 하위 프로세스** — BLIS `tools/llmdpredictor/host.py`(`b964b822`). Python 3.11 + 예측기 requirements.txt(해시 고정, xgboost 3.2.0, scikit-learn 1.9.0) venv `/home/nxclab/tools/llmd-predictor/venv`,
   소스 `/home/nxclab/tools/llmd-predictor/src`(`ec7626b`). 합성 표본 시험: 같은 입력이면 예측이 비트 단위로 같다. `PYTHONHASHSEED`를 바꾸면 달라진다(학습/시험 분할이 `hash(str(sample))`).
2. **fork 수정** — `/home/nxclab/llmd-router-fork` 브랜치 `fluidserve-sim-llmd` `acb7da21`. 예측기 client(주기 작업 → runtime ticker, HTTP → `hosting.Transport`, 난수 → runtime stream,
   coalescing 끔), producer(요청·토큰 시각 → runtime 시계, context TTL 5분 → runtime 시계로 1초마다), tier filter 탐색 난수, 네 플러그인 거부 해제. 실측 경로(hosted가 아닌 경우)는 그대로(패키지 시험 통과).
3. **BLIS 연결** — `1a401068`. `BLIS_POLICY_ROUTER=llmd`: 정책 포함 시뮬레이션의 도착 기록을 내장 llm-d 라우터로 보낸다(요청마다 TTFT·TPOT header, objective `sheddable`, 스트리밍).
   **스트리밍 조각**: BLIS gateway는 첫 조각과 끝 조각만 라우터에 전했다. producer는 조각 수로 요청의 평균 TPOT(= (e2e − TTFT) / (조각 수 − 1))를 학습 표본으로 만드므로 그대로면
   표본이 출력 길이만큼 부풀려진다. llm-d 모드에서 중간 조각을 끝에 실제 조각 수만큼 전한다(이 구성에서 중간 조각을 읽는 플러그인은 producer 하나이고 수와 마지막 시각만 쓴다; in-flight load는 첫·끝만).
4. **EPP 설정 한 줄 차이** — 실측 EPP(`644a8856`)는 default profile에 `predicted-latency-producer`를 넣는 것을 받았고, fork(v1.0.0 기반)는 producer를 profile 밖에서 돌리며 안에 있으면 거부한다.
   `sim_inputs/scen/router/llmd-paper-epp.yaml`은 그 한 줄만 뺀 실측 설정이다(fork의 자체 chart와 같은 플러그인·순서).
5. **입력** — llm-d run은 요청 표가 없다(build_requests.py는 Llumnix 스케줄러 로그를 읽는다). 같은 trace의 FluidServe run 요청 표를 llm-d가 보낸 SLO로 쓴다: 혼합 = `sim06_k1poly`(exp178b, swe 75),
   chat·deepresearch만 = `exp180hr1_dual_*`, swe만 = `exp180hr1_dual_swe75`(llmd_inputs.py로 swe TPOT 25 → 75, 99,242건). 채점 frame은 그 FluidServe run의 행을 이름만 바꾼 합성 frame(`sim08_frames/`, NOT_A_MEASUREMENT).
6. 3,000건 시험: 학습 데이터 전송 148회·재학습 180회·동기화 19회, 두 번 돌려 출력 바이트 동일. 4대 한 시간 trace 넷 시작(`run_sim08.sh`, tag `llmd1`).

## 시작과 중단의 기록 (2026-12-01~02)

- 첫 시작(tag `llmd1`, 12-01 17:16): 넷 중 셋이 "router returned an outcome BLIS cannot classify"로 멈췄다 — latency-slo-admitter의 거절이 Internal 오류("request cannot be admitted:
  no valid endpoint available to serve the request")로 감싸져 나오고 BLIS가 그것을 분류하지 못했다. 실측 client는 이 응답(HTTP 500 + 그 문구)을 거절로 센다(`agent.py` `_REJECTION_BODIES`).
  fork `4f17d344`에서 Admission으로 분류. deepresearch만은 끝까지 돌았다.
- 두 번째 시작(`llmd2`, 18:3x): **예측기 하위 프로세스가 GPU에 CUDA context(프로세스당 616 MiB)를 만들고 있는 것을 사용자가 지적해 중단**했다. 예측기가 고정한 xgboost wheel이 CUDA를 포함해
  보이는 GPU에 context를 만든다. 학습은 CPU(`hist`)라 결과에는 영향이 없다(GPU를 숨긴 run의 출력이 숨기기 전과 바이트 단위로 같다: 3,000건 시험, deepresearch만 한 시간). 12-01 16:56부터 18:4x까지
  최대 4개 프로세스가 공용 GPU에 context를 잡고 있었다. 이후 `host.py`와 `run_llmd_sim.sh`에서 `CUDA_VISIBLE_DEVICES`를 비우고(BLIS `98429596`, 안쪽 `0891b38`), 감시 작업이 2분마다 `nvidia-smi`를 확인한다.
- 세 번째 시작(`llmd3`, 12-02 13:3x)의 첫 실행은 제 스크립트 실수로 바이너리 이름이 틀려 즉시 실패했고(출력 없음), 그 빈 로그 `logs/blis_llmd3_*.log` 4개는 다시 시작한 run이 같은 이름으로 덮어썼다.

## 결과 — 실측 대조 (llm-d 논문 구성, 70B × 4, 2026-12-02, 각 1회, 결정론적)

| trace | 모든 도착: 실측 [범위] (2회) / 시뮬 | 지표 중 "다르다" |
|---|---|---|
| 혼합 (지표 10) | 56.76 [54.99–58.52] / 54.40 | 1 — deepresearch 모든 도착 66.43 [65.75–67.10] / 62.20 (−4.23, 문턱 4.00) |
| chat만 (4) | 61.18 [60.60–61.77] / 62.12 | 0 |
| swe만 (4) | 42.53 [40.36–44.70] / 43.92 | 0 |
| deepresearch만 (4) | 15.06 [11.83–18.29] / 30.57 | **4** — admitted 86.70 [86.50–86.91] / 100.00, 거절률 82.60 [78.91–86.29] / 69.35, goodput 4,547 [3,578–5,516] / 8,130 |

**deepresearch만이 다른 이유 — 지금까지 확인한 것**: 실측 llm-d는 엔진 KV가 100 %에 닿고 preemption이 엔진마다 수백~2,600회(r1 0·2,602·0·1,573, r2 834·920·1,277·696) 일어나 받은 요청의 13 %가
실패했고, r1은 받은 요청의 94 %가 엔진 두 대로 갔다(EXP-165). 시뮬레이션은 네 인스턴스에 고르게 보냈고(7,759·7,754·7,756·7,788건) preemption이 0이며, 인스턴스마다 동시에 처리 중인 요청이 평균 약 124개다.
BLIS 엔진은 같은 trace의 다른 정책에서 실측 preemption을 재현한다(v0.61: 시뮬 1,706·1,465·1,284·1,678 / 실측 1,194·1,852·1,759·2,002; Llumnix SLO: 5,217~5,274 / 5,034~5,235). 그래서 차이는 엔진이
아니라 llm-d가 요청을 어디에, 얼마나 받느냐(예측기와 그 위의 판정)에서 생긴다고 본다. 아직 확인하지 않은 후보: 예측 서버 수(실측 3, 시뮬 1)와 학습 소요 시간에서 오는 예측의 지연, 스트리밍 조각 수(실측 vLLM 조각당
토큰 수)에 따른 TPOT 학습 표본의 차이, prefix 친화 필터가 처음 몇 분의 배치를 이어 가는 성질(EXP-165의 추정).

## deepresearch만 차이 분석 (2026-12-02)

- **받은 요청의 TTFT가 다르다**: 실측 평균 6.46 s(r1)·3.52 s(r2)(EPP 지표 `inference_objective_request_ttft_seconds`), 시뮬 0.94 s(p90 1.78 s). TPOT는 같다: 실측 68.1·60.0 ms, 시뮬 59.4 ms.
  실측 EPP의 예측 평균은 TTFT 6.45·4.38 s, TPOT 71.8·72.5 ms.
- **스트리밍 조각 수는 맞다**: 실측 EPP의 ResponseStreaming 호출이 받은 요청당 967회(r2: 20,764,995 / 21,467) = 출력 토큰 수와 같다. 시뮬의 "중간 조각을 실제 개수만큼 전한다"와 일치.
- **실측은 짧은 시간 동안 한 엔진에 몰아 보냈다** (Envoy access log의 200 응답, 10초 구간별 엔진 배정 수):
  가장 많이 받은 엔진의 몫 평균/p90 — 실측 r1 0.68/1.00, r2 0.53/0.79, 시뮬 0.33/0.38(고르면 0.25). 엔진별 10초 배정 수의 변동계수 — 실측 r2 0.78~1.01, 시뮬 0.28~0.31.
  r2는 한 시간 합계로는 고른데(5,257·5,364·6,199·4,647) 10초 단위로는 한 엔진이 절반 이상을 받았다. 그 엔진에 대기가 쌓여 TTFT가 길어지고 KV가 포화되어 preemption이 났다고 본다.
- **실측의 거절은 대부분 HTTP 429**(saturation detector가 sheddable 요청을 거절하는 legacy admission)였다(access log). latency-slo-admitter의 500은 일부.
- **아직 모르는 것**: 몰림이 왜 실측에서만 생기는가. 지표 수집 주기는 두 쪽 모두 라우터 자체 기본값(--refresh-metrics-interval 미지정)이다. 후보: 예측 서버 3대가 10 s마다 따로 모델을 바꾸는 것,
  학습에 걸리는 실제 시간, 실측 엔진 지표(대기·실행 수)가 변하는 시점과 시뮬 엔진의 차이, latency-scorer의 "least"(budget에 가장 가깝게 남는 엔진에 몰아 넣음) 전략이 예측 지연과 겹칠 때의 양성 되먹임.

## llm-d 실패 메커니즘 (2026-12-02, 실측 deepresearch만 r1·r2와 코드)

1. **배치 규칙이 bin-packing이다.** latency-scorer 기본 전략 `least`는 예측상 SLO를 지키는 엔진 중 여유가 가장 적은(가장 바쁜) 엔진에 가중치를 몰아 준다:
   가중치 = int((1 − 정규화 여유) × 100) + 1 (`scorer/latency/plugin.go`, wMax 100, minWeight 0)이라 가장 바쁜 엔진 101, 가장 한가한 엔진 1이다. weighted-random-picker가 이 가중치로 고른다.
2. **그래서 한가한 엔진은 거의 받지 못한다.** 실측 10초 구간에서 배정의 5 % 미만을 받은 엔진은 KV 0.09(r2)·0.01(r1), 실행 중 13·1.5, 대기 0.1·0.0이었고,
   많이 받은 엔진은 KV 0.81·0.97, 실행 중 123·149, 대기 7.5·12.7이었다(r2는 310개 중 296개 구간에서 굶은 엔진이 KV 0.5 미만·대기 0).
3. **포화 감지기가 풀 평균으로 거절한다.** 거절은 거의 전부 HTTP 429(r1 85,219, r2 77,774; latency-slo-admitter의 500은 r2에 1건)다. 감지기 점수 = 엔진별
   max(대기 수 / 5, KV / 0.8)의 **평균**이라, 꽉 찬 두 대의 점수가 크면 나머지 두 대가 비어도 평균이 1을 넘어 우선순위 −1 요청이 모두 429가 된다. 예: 두 실측 run 모두 시작 40~70초에 모든 요청이 429(r1 308건, r2 287건 중 200 응답 20건).
   거절되면 한가한 엔진에 보낼 요청도 없으므로 그 상태가 이어진다(r1은 한 시간 내내 엔진 1·3만 일함).
4. **시뮬레이션도 짧게는 같은 몰림이 생긴다**(시작 20~60초: 두 대가 5초에 25~30건, 나머지 두 대 0~3건). 다만 몰리는 쌍이 약 20초마다 바뀌어 한가한 엔진이 비거나 꽉 찬 엔진에 대기가
   쌓이기 전에 풀린다. 같은 40~70초에 시뮬은 274건을 받고 34건을 거절했다.
5. **버전 차이 하나**: 포화 감지기의 대기 수 계산이 다르다. 논문 EPP(`644a8856`)는 scrape된 대기 수만 쓰고, fork(v1.0.0)는 거기에 "dispatch했지만 아직 scrape에 안 보이는 요청"(in-flight credit)을 더한다.
   이 차이는 시뮬을 실측보다 **더 일찍** 포화로 판단하게 만드는 방향이라, 몰림이 덜한 이유는 되지 못한다. staleness 정책 기본값(saturated)은 같다.
6. **아직 모르는 것**: 실측에서 몰림이 몇 분~한 시간 유지되고 시뮬에서는 약 20초 만에 풀리는 이유. 진단 run(앞 15분, 예측 기록 `scratch/llmddiag/pred_dr15.jsonl`)에서 시뮬의 예측값은 엔진마다 다르다
   (요청마다 엔진 간 TTFT 예측 차이 중앙값 약 1.1 s) — "예측이 같아서 고르게 나눴다"는 가설은 틀렸다.

## 규모 결과 (llm-d 논문 구성, 2026-12-02~03, 결정론적 1회씩, tag `llmd3`)

| 인스턴스 | 모든 도착 | admitted | 거절률 | tok/s/인스턴스 | chat (모든 도착/admitted/거절률) | deepresearch | swe |
|---|---|---|---|---|---|---|---|
| 4 | 54.40 | 98.89 | 44.96 | 2,130 | 52.6 / 98.9 / 46.8 | 62.2 / 99.8 / 37.6 | 50.4 / 97.0 / 48.0 |
| 8 | 61.52 | 98.90 | 37.79 | 2,356 | 63.7 / 99.1 / 35.7 | 64.2 / 99.4 / 35.4 | 46.0 / 96.4 / 52.3 |
| 16 | 54.61 | 98.12 | 44.34 | 2,218 | 51.1 / 98.0 / 47.8 | 69.6 / 99.2 / 29.9 | 47.4 / 96.1 / 50.7 |
| 32 | 52.51 | 97.33 | 46.05 | 2,130 | 50.5 / 98.0 / 48.4 | 65.6 / 97.8 / 32.9 | 40.8 / 92.3 / 55.8 |
| 64 | 52.93 | 97.23 | 45.56 | 2,153 | 49.8 / 97.6 / 48.9 | 67.4 / 98.1 / 31.3 | 44.6 / 93.3 / 52.2 |
| 128 | 45.17 | **63.92** | 29.33 | 1,969 | 37.3 / **49.1** / 24.0 | 60.9 / 99.8 / 39.0 | 58.5 / 97.4 / 39.9 |

**128대는 예측기가 꺼진 상태로 돌았다.** 예측기 client의 한 번에 예측할 후보 수 상한 `MaxBulkSize`가 기본 100이고(`latencypredictorclient/types.go:82`, 논문 EPP `644a8856`도 같다),
후보가 128개면 `PredictBulkStrict`가 요청을 보내기 전에 "too many requests: 128 (max: 100)"로 실패한다. 예측기 하위 프로세스의 예측 호출 수: 32대 777,673회, 64대 1,492,689회, **128대 0회**.
예측이 없으면 admitter는 받아들이고(fail-open), tier filter는 모두 남기고, scorer는 KV·대기·prefix 점수로 대신한다. 그래서 128대는 더 받고(거절률 29 %) 받은 chat의 74 %가 평균 TPOT budget(50 ms)을
넘었다(받은 요청 평균 TPOT chat 63.1, deepresearch 65.8, swe 67.5 ms; 32대·64대는 39~51 ms). 이 상한은 환경 변수 `LATENCY_MAX_BULK_SIZE`로 바꿀 수 있다.

## 128대 재실행(`llmd3bulk`)과 데이터 정리 (2026-12-03)

- 128대를 `LATENCY_MAX_BULK_SIZE=128`로 다시 돌렸지만(사용자 선택 (나)), 예측기 client가 이 값을 **100 이하일 때만** 받는다(`types.go:130`, `size <= 100`; 논문 EPP `644a8856`, fork, 2026-11-30 upstream 모두 같다).
  그래서 예측 호출 0회, 정책 출력이 `llmd3` 128대와 바이트 단위로 같았다. **현재 llm-d의 예측 기반 routing은 한 pool의 후보가 100대를 넘으면 예측하지 못한다.**
- `/NHNHOME` 99 % → 사용자 지시("중복이거나 무효인거랑, 보정 전 기록은 지워도 돼")로 지움(약 195 GB): `llmd3bulk` 출력(정책 출력 17 GB, run 디렉토리 61 GB; `llmd3`와 같음),
  SIM-06 실패 run 중간 출력(`out/failed_1844_*`, `out/failed_2014_*`, 15 GB), `sim_results_invalid`(swe 25로 돈 PolyServe, 26 GB), `sim06_frames_broken`, `superseded_*`, `simdash_test`,
  `runs/`(step 식 v1~v4 시기의 재생 출력, 68 GB). 점수 JSON과 로그(`scratch/simreplay/logs`)는 남겼다. 남은 공간 36 GB → 226 GB.
