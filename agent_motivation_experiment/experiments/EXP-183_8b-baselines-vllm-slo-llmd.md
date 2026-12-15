# EXP-183 — 8B 함대의 기준선: vLLM router(표준·절반 budget 각 2회), Llumnix SLO·llm-d(표준 budget 1회, 시뮬레이션 확인용)

작성 2026-12-15, **실행 전에** 적는다. 짝이 되는 시뮬레이션 기록은 `SIM-19_8b-baselines-slo-llmd.md`.

## 1. 왜

리비전 기간(2026-10 이후)에 8B 함대(Llama-3.1-8B × 8, TP=1)에서 잰 시스템은 PolyServe와 FluidServe뿐이다. 논문의 8B 결과(그림 11(c),
절반 budget, EXP-125·126·128)는 옛 gateway(scheduler 호출 실패 시 판정 없이 인스턴스에 보내는 결함이 있던 바이너리)로 쟀고, 그 run은 이 서버에 없다.
사용자 결정(2026-12-15): Llumnix SLO(수정판, 처리 중 요청 기준 판정)와 llm-d는 시뮬레이션으로 표준·절반 budget을 돌리고(SIM-19), vLLM router는
시뮬레이터에서 검증된 적이 없으므로 실측으로 표준·절반 budget 각 2회, 그리고 시뮬레이션이 8B에서 맞는지 보려고 Llumnix SLO와 llm-d를 표준 budget에서
실측 1회씩 돌린다. 시뮬레이션은 결정론적으로 조건마다 1회다(잡음·시드를 넣지 않는다, 사용자 지시).

## 2. 조건 (모두 기존 구성, 새로 정한 숫자 없음)

- 함대: `switch_model.py --to llama31-8b-b200-tp1` (8 × Llama-3.1-8B-Instruct, TP=1, 포트 8000~8007), API server 4개, max-num-seqs 4096.
- trace: `dyn60_shift_m2Am1B_b1045_x620.csv`(70B용 한 시간 trace를 6.20배로 늘린 것, 도착 615,228건, 채점되는 도착 약 608,000건), 부하 생성 프로세스 36개.
- 기준선 workload 파일(요청마다 SLO를 싣는다):
  - 표준 budget `shift62`: `mix_dyn60_shift_m2Am1B_b1045_x620_t75fair.json` (chat 5,000 ms / 50 ms, deepresearch 10,000 / 100, swe 7,000 / 75)
  - 절반 budget `shift62h`: `mix_dyn60_shift_m2Am1B_b1045_x620_c25d50s38ftc2500d5000s3500fair.json` (chat 2,500 / 25, deepresearch 5,000 / 50, swe 3,500 / 38)
- 바이너리: scheduler `/home/nxclab/tools/staging/scheduler-gateutil` (md5 `7dc2355c`, `--slo-incumbent-tpot-gate`와 `--vllm-cache-*` 포함), gateway `gateway-connreuse2`
  (md5 `3590c1af`, scheduler 연결 재사용). EXP-174·176과 같다.
- arm:
  - **vLLM router** = `vllmcachet75` (`--scheduling-policy vllm-cache`, vllm-router 0.1.15의 기본값: threshold 0.3, balance abs 64 / rel 1.5, eviction 120 s, tree 2^26). 거절하지 않는다.
  - **Llumnix SLO** = `slot75inc` (`--scheduling-policy slo`, `--slo-incumbent-tpot-gate=true`: 새 요청의 예측 TPOT를 min(자기 budget, 처리 중 요청의 가장 빡빡한 budget) × 0.9와 비교).
  - **llm-d** = `llmdslot75` (논문 구성: EPP `644a8856`, 예측기 p90, 요청마다 TTFT/TPOT SLO header, sheddable).
- 드라이버: Llumnix 계열 `k8s/exp07/run_exp176_hour.sh onerep`, llm-d `k8s/exp07/run_exp167_llmd.sh full <session> shift62`(2026-12-15에 `shift62`·`shift62h` 항목을 더함,
  procs 36). 체인 `/home/nxclab/scratch/exp183/run.sh`(EXP-176 체인에서 변형만 바꾸고, run마다 거절이 아닌 오류 비율을 적는 확인과 마지막 llm-d 단계를 더함).
- 순서: vLLM r1 표준 → vLLM r1 절반 → Llumnix SLO r1 표준 → vLLM r2 표준 → vLLM r2 절반 → llm-d r1 표준. run마다 약 75분, 전체 약 7.5시간.
- 채점: ladder95, `/home/nxclab/scratch/exp176/score.py` (절반은 `FS_CHAT_TTFT_S=2.5 FS_DR_TTFT_S=5 FS_SWE_TTFT_S=3.5 FS_CHAT_TBT_MS=25 FS_DR_TBT_MS=50 FS_SWE_TBT_MS=38`,
  표준은 `FS_SWE_TBT_MS=75 FS_SWE_TTFT_S=7`). 대시보드 점수는 절반 budget을 표준으로 채점하므로 절반 run에는 쓰지 않는다.

## 3. run이 유효한지 (실행 전 규칙)

1. 엔진 8대가 run 내내 지표를 보고한다(`run_health.py`), 전달된 도착률이 trace와 맞는다.
2. Llumnix 계열은 gateway의 `gateway_scheduling_fallback_total`이 2,000 이하(체인이 넘으면 멈춘다).
3. workload 확인: run_config의 SLO 6개 값·trace·부하 프로세스가 위 표와 같다.
4. **거절이 아닌 오류**(`is_error`이고 `is_rejected`가 아닌 요청)가 모든 도착의 10 %를 넘으면 그 run은 정책을 잰 것이 아니라 부하 생성기·gateway의 연결 한계를 잰
   것으로 보고 결과 표에 넣지 않는다. vLLM에서 넘으면 체인이 남은 vLLM run을 건너뛴다. 근거: 논문 때 8B vLLM은 도착의 59.4 %가 `client connection exhausted`로
   끝났고(archive EXP-128 §5.3), 이번 gateway 수정은 gateway→scheduler 연결만 고쳐서 client→gateway 쪽에는 효과가 없을 가능성이 크다.

## 4. 보고와 판정

- vLLM(2회)은 지표마다 두 run의 값과 범위를 적는다. 모든 도착, admitted, 거절률(vLLM은 0), token goodput, 클래스별 모든 도착·admitted, preemption(같은 체인 안에서만).
- 다른 시스템과의 비교는 기록된 run으로 한다(PolyServe·FluidServe를 같은 세션에서 다시 돌리지 않는다): 표준은 EXP-174(PolyServe 2회, v0.6 1회), EXP-178(v0.61 2회),
  EXP-181·182(v0.7-alpha); 절반은 EXP-176(PolyServe·v0.6 각 2회). 세션 간 문턱 = 모든 도착·거절률·클래스별 모든 도착 4.6점(한 시간 trace 4점과 세션 간 최대 4.6점 중 큰 것),
  admitted·클래스별 admitted 1점, goodput 5 %, 그리고 두 구성 각각의 반복 범위 중 큰 것.
- **시뮬레이션 확인(Llumnix SLO, llm-d, 표준 budget)**: 실측 1회와 SIM-19의 시뮬레이션 1회를 지표마다 비교해 |시뮬 − 실측| > 문턱(4점 / admitted 1점 / goodput 5 %)이면 "다르다".
  실측이 1회라 실측 반복 범위는 넣지 못한다는 것을 같이 적는다. 다른 지표가 없으면 SIM-19의 절반 budget 결과를 8B 기준선 값으로 쓸 수 있다고 보고, 있으면 어느
  지표가 얼마나 다른지와 함께 절반 budget 시뮬레이션 값을 "검증되지 않은 값"으로 적는다.
- 예상(근거: 논문 때 8B 절반 budget, 옛 gateway): vLLM 모든 도착 20.3~21.1, Llumnix SLO 논문판 19.1~19.6, llm-d 58.5~61.3. 이번 구성은 gateway·Llumnix SLO 판정이
  달라 같은 값을 예상하지 않으며, 이 숫자는 반증 조건이 아니라 참고다.

## 5. 결과

(실행 뒤에 적는다)
