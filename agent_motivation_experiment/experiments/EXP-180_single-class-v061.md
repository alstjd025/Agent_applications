# EXP-180 — FluidServe v0.61을 클래스 하나만 있는 한 시간 trace 셋에서 (70B, 2026-11-27 사전 등록)

**사용자 지시(2026-11-27)**: "어 단일 클래스 실험 해봐. 어떻게 할건지 계획 알려줘."

## 물음

원고 4판의 서사는 다음 순서로 되어 있다.
1. 클래스가 하나뿐인 workload에서도 기존 scheduler는 두 방향으로 틀린다.
   - 메모리 판정이 넉넉한 미래 가정을 쓰면 너무 적게 받는다.
   - 시간 판정이 낙관적인 미래 가정을 쓰거나, 미래 해제를 미리 세면 너무 많이 받는다.
2. FluidServe는 받을 수 있는지를 측정한 지금 상태로만 판정하므로 두 오류가 모두 없다.

기준선의 단일 클래스 측정은 이미 있다. PolyServe, Llumnix SLO 변형, llm-d를 EXP-165에서, 미래 해제를 미리 세는 v0.6을 EXP-164에서 쟀다. 그러나 **v0.61로는 재지 않았다**(원고 4판 6.1절의 "가정" 자리). 이 실험이 그 자리를 채운다.

## 구성

| 항목 | 값 |
|---|---|
| 함대 | Llama-3.1-70B × 4 (TP2), 프로파일 `llama31-70b-b200-tp2` |
| 정책 | FluidServe v0.61 (arm `fsxdual`, `/home/nxclab/scratch/exp172/arms/fsxdual.env`: `FS_INSTANCE_CAP=false FS_KV_PRICE=dual`), 스케줄러 `scheduler-exp177-dual` `1de94045` |
| gateway | `gateway-connreuse2` `3590c1af` (EXP-178b와 같음) |
| trace (EXP-164·165와 같은 파일) | `onlychat25`: 대화만, 도착 2.5배(`dyn60_onlychat_b25112.csv`, 249,234건, 부하 생성 36 프로세스)<br>`onlyswe`: coding agent만(`dyn60_onlyswe_b1045.csv`, 12 프로세스, swe 반복 번호 켬)<br>`onlydr`: 자료 조사만(`dyn60_onlydr_b1045.csv`, 12 프로세스) |
| workload 설정 | FluidServe용 `_t75` 설정(`mix_dyn60_onlychat_b25112_t75.json`, `mix_dyn60_onlyswe_b1045_t75r.json`, `mix_dyn60_onlydr_b1045_t75.json`). 드라이버의 fail-closed 검사가 이 파일인지 확인한다 |
| 드라이버 | `run_exp175_hour.sh onerep fsxdual <rep> <variant>`. 고치지 않는다. 단일 클래스 변형과 fsx* arm의 설정 선택이 이미 들어 있다 |
| 체인 | `/home/nxclab/scratch/exp180/run.sh`, 로그 `/home/nxclab/tools/exp180_chain.log` |
| 반복과 순서 | 반복이 바깥이다. r1 = onlychat25 → onlyswe → onlydr, r2 = 같은 순서. 6 run, run당 약 70분, 합계 약 7.5~8시간 |
| 채점 | ladder95, `FS_SWE_TBT_MS=75 FS_SWE_TTFT_S=7`, 대시보드 점수 |

## 비교 기준 (모두 다른 세션, 2회씩)

| trace | v0.6 (EXP-164) 모든 도착 / admitted / 거절 % | PolyServe (EXP-165) | llm-d (EXP-165) | Llumnix SLO 변형 `slot75inc` (EXP-165) |
|---|---|---|---|---|
| 대화만 2.5배 | 68.16 / 99.94 / 31.75 | 19.94 / 29.09 / 31.3 | 61.19 / 99.47 / 38.5 | 21.48 / 31.34 / 31.4 |
| coding agent만 | 54.01 / 97.68 / 44.6 | 42.05 / 99.78 / 57.8 | 42.53 / 93.64 / 54.5 | 2.65 / 4.83 / 44.8 |
| 자료 조사만 | 38.09 / 97.35 / 60.6 | 31.66 / 100.00 / 68.3 | 15.06 / 86.70 / 82.6 | 0.46 / 0.95 / 51.3 |

이 기준선들은 옛 gateway(`05745270`)에서 쟀다. 70B 섞인 trace에서는 gateway를 바꿔도 PolyServe 값이 달라지지 않았다(evidence.md §11.2: 0.1점 차이). 판정 문턱은 세션 간 기준을 쓴다. 모든 도착과 거절률은 max(4.6, 반복 범위), admitted는 max(1, 반복 범위), token goodput은 max(5 %, 반복 범위)이다.

## 판정 규칙 (실행 전)

**예측**
1. **P1 (받을 수 있는지가 정확하다)**: 대화만과 자료 조사만에서 v0.61의 admitted ≥ 99.0 (2회 평균). **coding agent만은 예외로 둔다.** v0.61의 시간 판정은 v0.6과 같은데, v0.6은 coding agent만에서 받은 요청의 약 2.3 %가 평균 토큰 간격을 넘겨 admitted 97.68이었다. 판정선이 budget의 1.0배라서, 긴 prefill(3,700~6,800 토큰)이 만드는 iteration 출렁임을 흡수할 여유가 없기 때문이다(v0.6 명세 3절). 그래서 coding agent만의 admitted는 97~98로 예측하고, 99 미만이어도 P1 반증으로 세지 않는다. 다만 원고에는 "시간 판정에 남은 오류"로 그대로 적는다.
2. **P2 (v0.6의 메모리 쪽 오류가 없어진다)**: 자료 조사만에서 admitted가 v0.6보다 1점 넘게 높다(97.35 → 98.35 초과). 받은 요청의 첫 토큰 실패(v0.6 약 1,000건)가 크게 줄어든다. preemption은 세션을 넘어 비교하지 않으므로 값만 적는다.
3. **P3 (덜 받지 않는다)**: 세 trace 모두 모든 도착이 v0.6보다 max(4.6, 범위) 넘게 낮지 않다.
4. **P4 (기준선보다 낫다)**: 세 trace 모두 모든 도착이 PolyServe와 llm-d보다 max(4.6, 범위) 넘게 높다.

**반증**
- 대화만이나 자료 조사만에서 admitted < 99.0이면 P1 반증이다. 그 trace에서는 원고 3절의 "FluidServe는 두 방향 오류가 없다"를 쓸 수 없다. coding agent만에서 admitted가 v0.6(97.68)보다 1점 넘게 낮으면 시간 판정이 나빠진 것으로 보고 반증으로 센다.
- 어느 trace에서든 모든 도착이 v0.6보다 max(4.6, 범위) 넘게 낮으면 P3 반증이다. 지금 상태 판정이 단일 클래스에서 너무 적게 받는다는 뜻이다.
- P4가 어느 trace에서든 성립하지 않으면, 그 trace에서는 "기준선보다 높다"고 쓰지 않는다.

**함께 볼 것 (판정에는 쓰지 않음)**
- **판정 조건 하나만으로 막힌 평가 수**: 사용량 문턱, 토큰 간격, 메모리, 첫 토큰, capKv 비교(`pace_kv`). 클래스가 하나여도 prompt 길이와 prefix hit에 따라 c가 달라서 사용량 문턱이 켜질 수 있다. 켜진다면 그 크기를 적는다.
- **KV 사용률과 preemption의 시계열**: Ao et al. "Service-Induced Congestion"(arXiv 2606.15555)은 지금 메모리만 보고 받으면 eviction 주기가 생긴다고 증명했다. 단일 클래스, 특히 자료 조사만에서 그런 주기가 보이는지 본다.
- 클래스별 TTFT·토큰 간격 분포, 엔진별 KV.

## 유효성 확인 (run마다, 체인이 기록)

- 파드 안 스케줄러 `md5sum /proc/1/exe` = `1de94045`, gateway = `3590c1af`, 기동 줄 `verified`(kv-price=dual, instancecap=false)
- `run_config.json`의 class plan 파일, 부하 생성 프로세스 수, swe TTFT 7000
- gateway 대체 배치 counter `gateway_scheduling_fallback_total` = 0
- configmap `PROFILE_DIR` = 70B, 엔진 4대 응답

## 운영 조건

- **GPU**: 2026-11-27 현재 다른 학생의 작업이 GPU 8장을 쓰고 있다. 체인은 다음 두 조건이 모두 맞을 때까지 기다린다.
  - `/home/nxclab/scratch/exp180/GO` 파일이 있다. 사용자가 GPU를 돌려받았다고 확인한 뒤에 만든다.
  - GPU에 Sionna worker가 아닌 compute 프로세스가 없다.
- **디스크**: 기존 run 크기는 대화만 약 10 GB, coding agent만 약 3.5 GB, 자료 조사만 약 4~6 GB였다. 6 run이면 약 37 GB다. 지금 남은 공간은 135 GiB이고, kubelet은 80 GiB 아래에서 파드를 내보낸다. 체인은 각 run 전에 남은 공간이 100 GiB 미만이면 기다린다.
- **끝난 뒤**: `bin/`을 idle 상태(3251836a·590242b0)로 되돌리고, gateway replica를 원래대로 하고, Sionna를 다시 켠다(`gpu_idle.sh start`).

## 결과

(실행 뒤 기록)
