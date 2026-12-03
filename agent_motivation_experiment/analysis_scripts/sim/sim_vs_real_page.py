"""HTML page of sim_vs_real_full.py's output: every condition, every measured run and the simulation, every metric.

usage: python sim_vs_real_page.py <sim_vs_real_full.json> <out.html>
"""
import html
import json
import sys

ROWS = [
    ("점수 — 전체 (ladder95)", [
        ("all_arrivals", "모든 도착 (offered) %", 2), ("admitted", "admitted %", 2),
        ("rejected_pct", "거절률 %", 2), ("goodput_tok_s", "token goodput (tok/s)", 0)]),
    ("점수 — 클래스별", [
        ("chat_all_arrivals", "chat 모든 도착 %", 2), ("chat_admitted", "chat admitted %", 2), ("chat_rejected_pct", "chat 거절률 %", 2),
        ("deepresearch_all_arrivals", "deepresearch 모든 도착 %", 2), ("deepresearch_admitted", "deepresearch admitted %", 2),
        ("deepresearch_rejected_pct", "deepresearch 거절률 %", 2),
        ("swe_all_arrivals", "swe 모든 도착 %", 2), ("swe_admitted", "swe admitted %", 2), ("swe_rejected_pct", "swe 거절률 %", 2)]),
]
LAT_GROUPS = [("all", "전체"), ("chat", "chat"), ("deepresearch", "deepresearch"), ("swe", "swe")]
LAT_ROWS = [("n", "받아 처리한 요청 수", 0), ("ttft_mean", "TTFT 평균 (s)", 3), ("ttft_p50", "TTFT p50 (s)", 3),
            ("ttft_p90", "TTFT p90 (s)", 3), ("ttft_p99", "TTFT p99 (s)", 3),
            ("tbt_mean", "TBT 평균 (ms)", 1), ("tbt_p50", "TBT p50 (ms)", 1), ("tbt_p90", "TBT p90 (ms)", 1), ("tbt_p99", "TBT p99 (ms)", 1)]


def fmt(v, d):
    if v is None or (isinstance(v, float) and v != v):
        return "—"
    return f"{v:,.{d}f}"


def run_label(r, i):
    if r["kind"] == "시뮬":
        return "시뮬레이션", r["name"].split("__sim_")[-1]
    n = r["name"]
    return f"실측 {i}", f"{n[:6]} {n[7:11]}"


def table(cond):
    runs = cond["runs"]
    heads = []
    k = 0
    for r in runs:
        if r["kind"] == "실측":
            k += 1
        heads.append(run_label(r, k))
    out = ['<div class="tw"><table><thead><tr><th class="m">지표</th>']
    for (a, b), r in zip(heads, runs):
        cls = "sim" if r["kind"] == "시뮬" else ""
        out.append(f'<th class="{cls}" title="{html.escape(r["name"])}">{html.escape(a)}<span>{html.escape(b)}</span></th>')
    out.append("</tr></thead><tbody>")

    def row(label, vals, d, first=False):
        cells = "".join(f'<td class="{"sim" if r["kind"] == "시뮬" else ""}">{fmt(v, d)}</td>' for v, r in zip(vals, runs))
        out.append(f'<tr class="{"g" if first else ""}"><th class="m">{html.escape(label)}</th>{cells}</tr>')

    for gname, items in ROWS:
        present = [it for it in items if any(r["scores"].get(it[0]) is not None for r in runs)]
        if not present:
            continue
        out.append(f'<tr class="sec"><th colspan="{len(runs) + 1}">{gname}</th></tr>')
        for key, label, d in present:
            row(label, [r["scores"].get(key) for r in runs], d)
    for g, gl in LAT_GROUPS:
        if not any(g in r["latency"] for r in runs):
            continue
        if g != "all" and sum(1 for gg, _ in LAT_GROUPS if any(gg in r["latency"] for r in runs)) == 2:
            continue  # single-class trace: the class rows repeat the overall ones
        out.append(f'<tr class="sec"><th colspan="{len(runs) + 1}">지연 — {gl} (받아 처리한 요청)</th></tr>')
        for key, label, d in LAT_ROWS:
            row(label, [(r["latency"].get(g) or {}).get(key) for r in runs], d)
    out.append("</tbody></table></div>")
    return "".join(out)


def main(src, dst):
    conds = json.load(open(src))
    policies = list(dict.fromkeys(c["policy"] for c in conds))
    traces = list(dict.fromkeys(c["trace"].split(" (")[0] for c in conds))
    sections = []
    for i, c in enumerate(conds):
        tr = c["trace"].split(" (")[0]
        note = f'<p class="note">{html.escape(c["note"])}</p>' if c["note"] else ""
        nreal = sum(1 for r in c["runs"] if r["kind"] == "실측")
        sections.append(f'<section data-p="{html.escape(c["policy"])}" data-t="{html.escape(tr)}" id="c{i}">'
                        f'<h2>{html.escape(c["policy"])} <em>{html.escape(c["trace"])}</em></h2>'
                        f'<p class="meta">실측 {nreal}회 · 시뮬레이션 1회 (결정론적)</p>{note}{table(c)}</section>')
    chips_p = "".join(f'<button class="chip" data-f="p" data-v="{html.escape(p)}">{html.escape(p)}</button>' for p in policies)
    chips_t = "".join(f'<button class="chip" data-f="t" data-v="{html.escape(t)}">{html.escape(t)}</button>' for t in traces)
    page = TEMPLATE.replace("%%CHIPS_P%%", chips_p).replace("%%CHIPS_T%%", chips_t).replace("%%SECTIONS%%", "\n".join(sections))
    open(dst, "w").write(page)
    print(f"wrote {dst}: {len(conds)} conditions")


TEMPLATE = r"""<title>시뮬레이터 대 실측 70B</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans+KR:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
/* layout: one long column of condition tables, a sticky filter bar; measured runs plain, the simulation column tinted */
:root{
  --bg:#f6f7f9; --panel:#ffffff; --fg:#1b2330; --muted:#5d6878; --line:#dde2ea; --sec:#eef1f6;
  --sim:#e6f0fb; --simfg:#14467d; --accent:#1f5fa8;
  --sans:"IBM Plex Sans KR",system-ui,-apple-system,"Apple SD Gothic Neo","Noto Sans KR",sans-serif;
  --mono:"IBM Plex Mono",ui-monospace,SFMono-Regular,Menlo,monospace;
}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){
  --bg:#12161d; --panel:#1a2029; --fg:#e4e8ef; --muted:#9aa5b5; --line:#2c3440; --sec:#212833;
  --sim:#16314f; --simfg:#bcd8f7; --accent:#7fb1ea; color-scheme:dark}}
:root[data-theme="dark"]{
  --bg:#12161d; --panel:#1a2029; --fg:#e4e8ef; --muted:#9aa5b5; --line:#2c3440; --sec:#212833;
  --sim:#16314f; --simfg:#bcd8f7; --accent:#7fb1ea; color-scheme:dark}
body{background:var(--bg);color:var(--fg);font-family:var(--sans);font-size:14px;line-height:1.5}
.wrap{max-width:1180px;margin:0 auto;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px));padding-block:24px 48px}
h1{font-size:22px;font-weight:600;margin:0 0 6px;text-wrap:balance}
.lead{color:var(--muted);max-width:72ch;margin:0 0 6px}
.lead b{color:var(--fg);font-weight:500}
.bar{position:sticky;top:env(safe-area-inset-top,0px);z-index:5;background:var(--bg);padding-block:10px;border-bottom:1px solid var(--line);margin-bottom:16px;display:flex;flex-wrap:wrap;gap:6px 14px;align-items:center}
body::before{content:"";position:fixed;inset:0 0 auto;height:env(safe-area-inset-top,0px);z-index:10;background:var(--bg)}
.grp{display:flex;flex-wrap:wrap;gap:6px;align-items:center}
.grp>span{font-size:12px;color:var(--muted);letter-spacing:.04em;margin-right:2px}
.chip{font:inherit;font-size:13px;border:1px solid var(--line);background:var(--panel);color:var(--fg);border-radius:999px;padding:3px 11px;cursor:pointer}
.chip[aria-pressed="true"]{background:var(--accent);border-color:var(--accent);color:var(--panel)}
.chip:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
section{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:14px 14px 6px;margin-bottom:18px;min-width:0}
h2{font-size:16px;font-weight:600;margin:0}
h2 em{font-style:normal;color:var(--accent);margin-left:6px}
.meta,.note{font-size:12.5px;color:var(--muted);margin:2px 0 0}
.tw{overflow-x:auto;margin-top:10px}
table{border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:13px;min-width:100%}
th,td{padding:4px 10px;border-bottom:1px solid var(--line);white-space:nowrap}
thead th{font-weight:600;text-align:right;vertical-align:bottom;font-size:12.5px}
thead th span{display:block;font-family:var(--mono);font-weight:400;font-size:11px;color:var(--muted)}
th.m{text-align:left;font-weight:400;color:var(--fg);position:sticky;left:0;background:var(--panel)}
td{text-align:right;font-family:var(--mono)}
td.sim,th.sim{background:var(--sim);color:var(--simfg)}
thead th.sim span{color:var(--simfg)}
tr.sec th{text-align:left;background:var(--sec);font-size:12px;font-weight:600;letter-spacing:.03em;color:var(--muted);padding-top:6px}
.defs{font-size:12.5px;color:var(--muted);max-width:90ch;margin:0 0 14px}
.defs li{margin-bottom:2px}
@media (prefers-reduced-motion: reduce){*{transition:none!important}}
</style>
<div class="wrap">
<h1>시뮬레이터 대 실측 — Llama-3.1-70B, 4 인스턴스</h1>
<p class="lead">실측 run이 있는 모든 조건에서 <b>실측 반복마다의 값</b>과 <b>시뮬레이션 값</b>을 나란히 놓았다. 차이나 범위로 줄이지 않았다. 파란 열이 시뮬레이션이다.</p>
<ul class="defs">
<li>점수: ladder95(i번째 출력 토큰의 마감 = TTFT 예산 + i × TBT 예산, 토큰의 95 % 이상이 마감 안이면 성공). budget: chat 5 s / 50 ms, deepresearch 10 s / 100 ms, swe 7 s / 75 ms. 모든 도착 = 거절과 미완료도 위반으로 센 비율(offered), admitted = 받은 요청 중 성공 비율.</li>
<li>지연: 채점기가 "받아 처리한" 요청(분석 구간 안, 거절·오류·run 끝 절단 아님)의 스트리밍 조각 기록에서. TTFT = 첫 조각 도착, TBT = (마지막 − 첫 조각) / (조각 수 − 1), 요청 하나의 평균 조각 간격.</li>
<li>시뮬레이터: BLIS fluidserve-sim, step 식 v6, 실제 정책 코드(FluidServe·PolyServe·Llumnix SLO는 정책 host, llm-d는 내장 라우터와 예측기). 클래스 하나만 있는 trace는 클래스별 행을 생략했다.</li>
</ul>
<div class="bar" role="toolbar" aria-label="조건 고르기">
<div class="grp"><span>정책</span><button class="chip" data-f="p" data-v="*" aria-pressed="true">전부</button>%%CHIPS_P%%</div>
<div class="grp"><span>trace</span><button class="chip" data-f="t" data-v="*" aria-pressed="true">전부</button>%%CHIPS_T%%</div>
</div>
%%SECTIONS%%
</div>
<script>
(function(){
  var sel={p:"*",t:"*"};
  function apply(){
    document.querySelectorAll("section").forEach(function(s){
      s.hidden=!((sel.p==="*"||s.dataset.p===sel.p)&&(sel.t==="*"||s.dataset.t===sel.t));
    });
    document.querySelectorAll(".chip").forEach(function(c){
      c.setAttribute("aria-pressed", String(sel[c.dataset.f]===c.dataset.v));
    });
  }
  document.querySelectorAll(".chip").forEach(function(c){
    c.addEventListener("click",function(){ sel[c.dataset.f]=c.dataset.v; apply(); });
  });
  apply();
})();
</script>
"""

if __name__ == "__main__":
    main(*sys.argv[1:3])
