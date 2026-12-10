# SIM-12 — FluidServe v0.7-alpha 판정 M에서 step 시간을 "지금 구성 + q"로 고정한 변형 (계획·실행 2026-12-10, 비교용, 채택 아님)

**종류**: 정책 포함 시뮬레이션(BLIS, 결정론적). GPU를 쓰지 않는다(`CUDA_VISIBLE_DEVICES=""`, 시작 전후 `nvidia-smi --query-compute-apps` 기록).
**사용자 지시(2026-12-10)**: "지금으로 고정한 걸로 한번 돌려봐. 이걸 채택한건 아니야."
**앞 실험**: SIM-11(`SIM-11_v07a-merged-judgment.md`). 거기서 판정 M은 swe admitted와 preemption을 고쳤지만 chat admitted가 74.3~74.6으로 내려갔다. 긴 chat일수록 놓쳤고(출력 0~99토큰 실패율 1.3 %, 1,000토큰 이상 49.2 %), 새 요청을 보낸 구간에서 궤적의 step 시간 예측 ÷ 실제가 0.855였다. 해석(잠정): 궤적은 처리 중 요청이 끝날 확률만큼 부하가 줄어 step이 빨라진다고 예측하지만 새로 들어올 요청은 예측하지 않으므로, 판정 M이 매번 "앞으로 빨라질 몫"을 여유로 쳐 주고 그 빨라짐은 오지 않는다. 받아 준 요청은 조금씩 계속 뒤처져 결국 구할 수 없는 상태로 판정에서 빠진다.

## 바뀐 것

`--fluidserve-traj-pace now`(Llumnix `5c0c75c`; 기본 `forecast`는 이전과 같음). 판정 M, 판정 C, routing 손실이 쓰는 step 시간을
f_now = 보정 계수 × (c0 + c_kv × 지금 논리 KV + c_n × 지금 요청 수)로 고정한다. 요청 수와 KV는 decode 중인 요청, 대기·preemption·전송 중 요청, 익명 나머지, q를 모두 가중치 1로 센 값이고, 앞으로의 증가도 끝나는 몫도 넣지 않는다. prefill이 실린 step의 추가 시간은 그대로 더한다. 판정 D(물리 KV)와 지금 쥔 양 판정은 지금처럼 끝날 확률을 반영한 궤적을 쓴다(메모리는 매 판정에서 측정값으로 다시 시작하는 수준 조건이라 낙관이 쌓이지 않음).

## 구성

| 태그 | 인자 | 판정 |
|---|---|---|
| `sim12n` | `sim12n_fluidserve_v061_exp178b.args` = SIM-11 `sim11m` 인자 + `--fluidserve-traj-pace now` | M, 앞선 여유 씀, step 시간 고정 |
| `sim12nc` | `sim12nc_fluidserve_v061_exp178b.args` = `sim11mc` 인자 + `--fluidserve-traj-pace now` | M, 앞선 여유 안 씀, step 시간 고정 |

조건, BLIS 옵션(진행 보고 켬, 정책 지표 10초, 실제 상태 기록 끔), 채점은 SIM-11과 같다. 70B × 4대 섞인 한 시간 trace, 결정론 1회씩.
바이너리: 정책 host `/home/nxclab/tools/staging/simhost-v07a-r10` md5 `6624564a22fab2f8397c750471df6e4d`(`5c0c75c`), BLIS `blis-v07a-progress-r2` md5 `6fe372b9…`.
대조: `sim09v62`(v0.62), `sim09no5`, `sim11m`, `sim11mc`.

## 판정 규칙 (실행 전)

문턱: 모든 도착·거절률·클래스별 모든 도착·클래스별 거절률 4점, admitted·클래스별 admitted 1점, token goodput 5 %. 결정론 1회라 반복 범위 0, 문턱보다 크고 2배 이하이면 "다르다(잠정)". 지표마다 따로 판정한다. ladder95와 ladder100 둘 다 낸다.

예상과 반증:
- **chat admitted**: 빨라짐을 여유로 쓰지 않으므로 `sim11mc`(74.29)보다 높을 것이다. 1점 넘게 오르지 않으면 "앞으로 빨라질 몫을 쳐 주는 것이 chat 실패의 원인"이라는 해석이 반증된다.
- **긴 chat의 실패율**: 출력 600토큰 이상 chat의 실패율이 SIM-11보다 내려갈 것이다(같은 스크립트 `longchat.py`·요청별 판정으로 비교).
- **거절률**: 더 엄격해지므로 SIM-11(약 16 %)보다 높을 것이다. 모든 도착이 v0.62(84.84)에 얼마나 가까운지가 이 변형의 대가를 보여 준다.
- **preemption**: 판정 D가 그대로이므로 SIM-11(187~214)과 비슷할 것이다.

## 실행

`/home/nxclab/scratch/simreplay/sim11/run_sim12.sh`(두 run 동시, nice 19). 출력 태그 `sim12n`, `sim12nc`는 쓰인 적이 없음을 확인했다.

## 결과

(실행 중)
