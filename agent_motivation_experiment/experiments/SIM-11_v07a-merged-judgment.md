# SIM-11 — FluidServe v0.7-alpha: prefill과 decode를 합친 판정 M, 앞선 요청의 여유를 쓰는 변형과 쓰지 않는 변형 (계획·실행 2026-12-09)

**종류**: 정책 포함 시뮬레이션(BLIS, 결정론적). GPU를 쓰지 않는다(`CUDA_VISIBLE_DEVICES=""`, 시작 전후 `nvidia-smi --query-compute-apps` 기록).
**사용자 지시(2026-12-09)**: (1) KV는 물리 단위로 통일, (2) 대기 요청의 prefill KV를 넣음, (3) prefill과 decode 판정을 하나로, (4) 앞서 있는 요청의 여유는 쓰는 변형과 쓰지 않는 변형을 둘 다 돌려 비교, (5) 느슨한 요청이 자기 클래스 쪽으로 모이지 않는 문제(C20)는 일단 둔다. 그림자 run 없이 수정본만 바로 돌린다.
**앞 실험**: SIM-10(`SIM-10_v07a-shadow-and-decide.md`). 진단 `project/research/2026-12-08_v07a-diagnosis/diagnosis.md`, 연구 티켓 C18(판정 A·B를 나눠 prefill 유입 속도 제한이 없음), C19(뒤처진 요청의 필요 속도가 없음), C10(KV pool 단위).

## 바뀐 것 (v0.7-alpha, 브랜치 `v07-alpha`)

- `c73346c`: 판정 D를 물리 KV 기대 궤적 대 물리 용량으로. 대기 요청과 q의 prompt block은 prefill chunk가 처리되는 step부터. routing 손실 KV 항도 물리 단위. step 시간은 논리 KV 그대로(attention 계산량).
- `995ca38`: 판정 M(`--fluidserve-traj-slack merged` / `merged-cap`). 처리 중 요청 x와 q마다, q를 넣은 궤적에서
  - R_x = 생존 확률로 가중한 남은 토큰 수, T_x = 그 토큰을 내는 데 걸리는 기대 시간(prefill이 실린 step의 추가 시간 포함)
  - 예산 B_x = R_x × TBT_x + s_x (`merged`, 앞선 여유를 씀) 또는 R_x × TBT_x + min(s_x, 0) (`merged-cap`, 앞선 여유는 쓰지 않고 뒤처짐은 반영)
  - 필요 속도 p_x = B_x ÷ R_x가 빈 인스턴스 step 시간(c0 × 보정 계수)보다 작으면 구할 수 없는 요청으로 판정에서 뺌(v0.62 판정 2와 같은 기준). 아니면 T_x ≤ B_x를 요구.
  - 옛 늦은 요청 제외와 판정 A·B는 이 모드에서 쓰지 않음. 판정 C, D(물리), stock 판정은 그대로.

## 구성

| 태그 | 인자 (`sim_inputs/args/`) | 판정 |
|---|---|---|
| `sim11m` | `sim11m_fluidserve_v061_exp178b.args` | M, 앞선 여유를 씀 |
| `sim11mc` | `sim11mc_fluidserve_v061_exp178b.args` | M, 앞선 여유를 쓰지 않음 |

두 인자 파일은 SIM-09 대조 인자(v0.62)에 v0.7-alpha 플래그 다섯 줄(궤적 결정, 여유 모드, 마감 arrival, routing loss, 진행 정보 report)을 더한 새 파일이다.
조건: 70B × 4대 섞인 한 시간 trace(SIM-06 입력 `sim06_k1`, 요청 표는 실측 run `261123_2138_sim06k1_fsxdual62_shift`), 결정론 1회씩.
바이너리: 정책 host `/home/nxclab/tools/staging/simhost-v07a-r9` md5 `472be524b8de59a93ec7d4b4ee1d89c6`(`995ca38`), BLIS `/home/nxclab/tools/staging/blis-v07a-progress-r2` md5 `6fe372b9279bca44661ed1534cd53320`.
BLIS 옵션: 진행 보고 켬(`BLIS_POLICY_PROGRESS=1`, 100 ms), 정책 지표 기록 켬(10 s), **요청별 실제 상태 기록은 끔**(SIM-10에서 시뮬레이션을 6~7배 느리게 만든 원인).
대조: SIM-09의 `sim09v62`(v0.62), `sim09no5`(v0.62에서 판정 5만 끔), SIM-10의 `sim10d1`(v0.7-alpha, 판정 A·B 분리, B7 수정 후). 같은 입력의 결정론 run이다.

## 판정 규칙 (실행 전)

채점: ladder95(SIM-09·10과 비교하려고), 그리고 정책 규칙과 같은 ②a 토큰 100 %(ladder100)를 같이 낸다. swe는 `FS_SWE_TBT_MS=75 FS_SWE_TTFT_S=7`.
지표: 모든 도착, admitted, 거절률, token goodput, 클래스별 모든 도착·admitted·거절률, preemption, 정책 결정 시간, 판정별 거절 수, 구할 수 없는 요청 수.
"다르다" = |차이| > 문턱. 문턱은 모든 도착·거절률·클래스별 모든 도착·클래스별 거절률 4점, admitted·클래스별 admitted 1점, token goodput 대조 값의 5 %. 결정론 1회라 반복 범위 0, 차이가 문턱보다 크고 2배 이하이면 "다르다(잠정)". 지표마다 따로 판정한다.

예상과 반증:
- **admitted**: 판정 M은 뒤처진 요청의 필요 속도를 판정선으로 쓰고 prefill step까지 넣으므로, `sim10d1`(81.46)보다 높아질 것이다. `merged-cap`이 v0.62(99.97)에서 1점 안으로 오면 "A·B 분리와 필요 속도 누락이 admitted 하락의 주원인이었다"(진단 원인 1·3)가 지지된다. 두 변형 모두 `sim10d1`보다 1점 넘게 높지 않으면 그 진단이 반증된다.
- **두 변형의 차이**: `merged`는 앞선 여유를 prefill과 속도에 함께 쓰므로 `merged-cap`보다 덜 거절하고(거절률 낮음, 모든 도착은 방향 미정) admitted는 같거나 낮을 것이다. `merged`의 admitted가 `merged-cap`보다 1점 넘게 낮으면 "앞선 여유를 쓰게 하면 요청들이 마감 직전까지 몰려 놓친다"가 지지된다.
- **preemption**: 물리 KV 판정 D로 `sim10d1`(1,546)보다 크게 줄 것이다. 줄지 않으면 물리 궤적 예측 오차(지표 `traj_forecast_*_physical_*`)를 먼저 본다.
- 클래스 분리는 이 실험의 질문이 아니다(C20을 둔다는 사용자 결정). 값만 적는다.

## 실행

`/home/nxclab/scratch/simreplay/sim11/run_sim11.sh`(두 run 동시, nice 19). 출력 태그 `sim11m`, `sim11mc`는 실행 전에 쓰인 적이 없음을 확인했다.

## 결과

(실행 중)
