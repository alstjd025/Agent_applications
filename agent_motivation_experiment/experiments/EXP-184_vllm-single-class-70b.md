# EXP-184 — 70B 클래스 하나만 있는 trace의 vLLM router (chat만·deep research만·swe만, 각 1회)

작성 2026-12-16, **실행 전에** 적는다.

## 1. 왜

70B(Llama-3.1-70B × 4, TP=2)의 클래스 하나만 있는 한 시간 trace(EXP-163~167, 180)에는 PolyServe, Llumnix SLO(수정판), llm-d,
FluidServe가 2회씩 있고 vLLM router만 없다. 사용자가 발표용 표에 vLLM 칸을 채우려고 각 trace에서 1회씩 실측하기로 했다(2026-12-16).
시뮬레이터의 vLLM router 정책은 컴파일만 되어 있고 실측과 맞춰 본 적이 없어서 실측으로 한다.

## 2. 조건 (모두 기존 구성, 새 숫자 없음)

- 함대: 70B × 4(지금 배포 그대로), 스케줄러 메모리 상한 64 GiB(EXP-183에서 올린 값, 8B에서 vLLM의 prefix tree가 4 GiB를 넘어 죽었기 때문).
- arm: `vllmcachet75`(`--scheduling-policy vllm-cache`, vllm-router 0.1.15 기본값), 드라이버 `k8s/exp07/run_exp165_hour.sh onerep vllmcachet75 1 <변형>`.
- 변형과 workload(EXP-165 기준선과 같은 fair 설정): `onlychat25`(chat만, 도착률 2.5배, `mix_dyn60_onlychat_b25112_t75fair.json`),
  `onlydr`(`mix_dyn60_onlydr_b1045_t75fair.json`), `onlyswe`(`mix_dyn60_onlyswe_b1045_t75rfair.json`, swe 반복 번호 켬).
- 바이너리: 스케줄러 `7dc2355c`, gateway `3590c1af`(연결 재사용판; EXP-165는 옛 gateway `05745270`였다. vLLM router는 hold·retry를
  하지 않으므로 gateway 차이가 결정을 바꾸지 않는다고 보며, 이 차이는 결과 옆에 적는다).
- 순서: chat만 → deep research만 → swe만, run마다 약 75분, 전체 약 4시간. 체인 `/home/nxclab/scratch/exp184/run.sh`.
- 채점: 대시보드 채점(ladder95, 표준 budget, swe는 TTFT 7 s + 75 ms/token). 거절하지 않으므로 끝나지 않은 요청과
  부하 생성기 연결 고갈로 끝난 요청은 실패로 센다(사용자가 정한 vLLM 규칙, 2026-12-15).

## 3. 보고

조건마다: 모든 도착, admitted, 거절률(0), request goodput, token goodput, 거절이 아닌 오류 비율(연결 고갈), 스케줄러 재시작 횟수,
gateway의 판정 없는 배치(fallback) 수. 다른 시스템과는 기록된 run(다른 세션)과 나란히 놓고 세션 간 문턱으로 읽는다.
1회라 반복 범위가 없다는 것을 같이 적는다.

## 4. 결과

(실행 뒤에 적는다)
