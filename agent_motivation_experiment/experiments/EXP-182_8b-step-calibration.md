# EXP-182 — [SIM 보정] Llama-3.1-8B TP=1 × 8 함대의 step 시간 보정과 정책 포함 재현 (계획, 2026-11-27, 실행 전)

**종류**: 시뮬레이터 보정용 실측(GPU) + 시뮬레이션. 논문 arm 비교가 아니다. **사용자 지시(2026-11-27)**: "어 둘다 해줘"(70B 공유 비율 측정과 8B 보정).

**물음**: EXP-180의 방법(통제 측정 칸으로 step 시간 식을 맞춤)이 다른 구성(8B, TP=1, 인스턴스 8대, `--max-num-seqs 4096 --api-server-count 4`)에서도 통하는가. 그리고 정책 포함
시뮬레이션(EXP-181)이 인스턴스 8대 함대의 실측 run을 재현하는가 — 4대보다 큰 클러스터에서의 첫 확인이다.

## 구성

- 함대 전환: `switch_model.py --to llama31-8b-b200-tp1` + `set_api_server_count.py --count 4 --max-num-seqs 4096`(EXP-170·176 chain과 같은 절차). 계측 클래스는
  `set_engine_profile.py on exp182_8b`. 끝나면 70B 객체를 전환 전 저장본으로 되돌리고 계측을 끈 뒤(논문 드라이버 사전 점검 통과 확인) Sionna로 반환.
- 측정 칸(`/home/nxclab/scratch/exp180/plans_8b/`, 엔진 8대에 나눔): 순수 decode(context 512~32k × 요청 1~1,024), 순수 prefill(128~8k × 캐시 0~16k), 섞인 step, chain, 공유 칸, 길이 혼합 칸.
- 엔진 직접 재생: 8B 실측 run 둘(`261120_0230_exp170hr1_fsg10dl_shift62` v0.6, `261120_0341_exp170hr1_polyservept75_shift62` PolyServe)의 15~25분 구간. 요청 표는 agent가 만든다
  (`/NHNHOME/nxclab_simreplay/exp170hr1_{v06,poly}_8b`).
- scenario: BLIS의 `llama-3.1-8b-instruct`, b200, TP=1, 0.12 맞춤 다섯 가지(토큰 예산·block·첫 chunk admission·CUDA graph 512·KV 용량은 엔진 시작 로그에서) + max_num_seqs 4096.

## 판정 규칙 (실행 전)

1. 계측 클래스의 step당 자기 시간(`ov_ns`)이 8B step 시간의 1 % 미만.
2. 측정 칸의 순수 decode·순수 prefill로 맞춘 식이 섞인 step·chain·공유·길이 혼합 칸에서 오차 중앙값 ≤ 5 %, p90 ≤ 10 %.
3. 정책 포함 시뮬레이션으로 8B run 둘(각 1회 실측; 같은 arm의 r2가 있으면 반복 범위로)을 재현: 지표마다 한 시간 trace 문턱(모든 도착·거절률·클래스별 모든 도착 4점, admitted 1점,
   goodput 5 %). 재생 구간(15~25분)을 맞춤에 쓰면 그 사실을 판정과 같이 적는다.
- **예측**: 1·2는 통과(70B와 같은 방법). 3은 FluidServe run은 통과, PolyServe는 과부하 인스턴스 때문에 일부 지표가 벗어날 수 있다(70B와 같은 양상).
- **반증과 그 뜻**: 2가 실패하면 8B에서는 다른 비용 항(예: 8B는 step이 짧아 CPU 쪽 비용 비중이 크다)이 필요하다. 3에서 FluidServe run이 벗어나면 인스턴스 8대에서 새로 생기는 요인
  (상태 갱신 시점, 결정 순서)을 찾아야 한다.
