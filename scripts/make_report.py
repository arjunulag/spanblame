"""Writes site/index.html from results/results.json. No data is typed by hand."""

from __future__ import annotations

import html
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "results.json"
OUT = ROOT / "site" / "index.html"

# Palette roles. Light/dark steps come from one validated categorical set.
S1 = "var(--series-1)"
S2 = "var(--series-2)"

FAULT_LABEL = {
    "exception": "raised",
    "retry_storm": "retry storm",
    "latency": "slow call",
    "bad_data": "bad input",
    "silent_degradation": "empty result",
}
FAULT_ORDER = ["exception", "retry_storm", "latency", "bad_data",
               "silent_degradation"]

METHOD_LABEL = {
    "innermost_error": "blame the span that threw",
    "deepest_error": "blame the deepest error span",
    "first_error": "blame the first error in time",
    "last_error": "blame the last error in time",
    "slowest_self_time": "blame the slowest span",
    "slowest_vs_baseline": "blame the most unusually slow span",
    "predecessor_of_error": "blame the call before the one that threw",
    "error_then_slow": "threw, else unusually slow",
    "learned": "ranker, 15 span features",
    "learned_no_predecessor_feature": "ranker, without the 'call before' feature",
    "learned_timing_only": "ranker, timing and shape only",
}

SHORT_LABEL = {
    "innermost_error": "threw",
    "deepest_error": "deepest error",
    "first_error": "first error",
    "last_error": "last error",
    "slowest_self_time": "slowest",
    "slowest_vs_baseline": "unusually slow",
    "predecessor_of_error": "call before",
    "error_then_slow": "threw, else slow",
    "learned": "ranker (all)",
    "learned_no_predecessor_feature": "ranker (no 'before')",
    "learned_timing_only": "ranker (timing)",
}

# One blue hue, light to dark, stepped for each surface. Low values sit
# nearest the surface in both modes, so "near zero" always recedes.
SEQ_LIGHT = ["#f3f8fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd",
             "#1757ac", "#0e3d7e"]
SEQ_DARK = ["#141d2b", "#1b2c48", "#1d3c6c", "#1b4d92", "#2766b1", "#4b84ca",
            "#78a6dc", "#a5c6ec"]
# Ink that keeps a cell label readable on its own step, per mode.
INK_LIGHT = ["#191919"] * 4 + ["#ffffff"] * 4
INK_DARK = ["#efefef"] * 4 + ["#efefef", "#0b0b0b", "#0b0b0b", "#0b0b0b"]


def esc(text) -> str:
    return html.escape(str(text))


def pct(x) -> str:
    return f"{100 * x:.1f}%"


def load():
    data = json.loads(RESULTS.read_text(encoding="utf-8"))
    rows = []
    for key, value in data["heuristics"].items():
        rows.append({"key": key, "kind": "rule", **value})
    for key in ("learned", "learned_no_predecessor_feature",
                "learned_timing_only"):
        rows.append({"key": key, "kind": "ranker", **data[key]})
    rows.sort(key=lambda r: -r["top1"])
    return data, rows


# --------------------------------------------------------------------------
# charts


def bar_chart(rows, width: int, variant: str) -> str:
    """Top-1 accuracy per method, with a 95% bootstrap interval.

    variant 'wide' puts the method name in a left column; 'narrow' puts it on
    its own line above each bar, so a phone keeps full-size type.
    """
    pad_l = 236 if variant == "wide" else 8
    pad_r = 54
    row_h = 26 if variant == "wide" else 40
    bar_h = 11
    top = 30
    plot_w = width - pad_l - pad_r
    height = top + row_h * len(rows) + 16

    def x(v):
        return pad_l + plot_w * v

    out = [
        f'<svg class="chart {variant}" viewBox="0 0 {width} {height}" '
        f'role="img" aria-label="Top-1 accuracy by method" '
        f'preserveAspectRatio="xMinYMin meet">'
    ]
    for g in (0, 0.25, 0.5, 0.75, 1.0):
        gx = x(g)
        out.append(f'<line class="grid" x1="{gx:.1f}" y1="{top - 10}" '
                   f'x2="{gx:.1f}" y2="{height - 14}"/>')
        out.append(f'<text class="tick" x="{gx:.1f}" y="{top - 16}" '
                   f'text-anchor="middle">{int(g * 100)}%</text>')

    for i, r in enumerate(rows):
        base = top + i * row_h
        if variant == "wide":
            cy = base + bar_h / 2 + 4
            out.append(
                f'<text class="rowlab" x="{pad_l - 10}" y="{cy:.1f}" '
                f'text-anchor="end">{esc(METHOD_LABEL[r["key"]])}</text>')
            by = base
        else:
            out.append(
                f'<text class="rowlab" x="{pad_l}" y="{base + 10}">'
                f'{esc(METHOD_LABEL[r["key"]])}</text>')
            by = base + 18
        color = S1 if r["kind"] == "rule" else S2
        w = max(x(r["top1"]) - pad_l, 1.5)
        out.append(
            f'<g class="mark"><title>{esc(METHOD_LABEL[r["key"]])}: top-1 '
            f'{pct(r["top1"])} (95% CI {pct(r["top1_ci"][0])} to '
            f'{pct(r["top1_ci"][1])}), top-3 {pct(r["top3"])}</title>'
            f'<rect x="{pad_l}" y="{by:.1f}" width="{w:.1f}" height="{bar_h}" '
            f'rx="4" fill="{color}"/>'
            f'<line class="ci" x1="{x(r["top1_ci"][0]):.1f}" '
            f'y1="{by + bar_h / 2:.1f}" x2="{x(r["top1_ci"][1]):.1f}" '
            f'y2="{by + bar_h / 2:.1f}"/>'
            f'<text class="val" x="{x(r["top1"]) + 7:.1f}" '
            f'y="{by + bar_h - 1:.1f}">{pct(r["top1"])}</text></g>')
    out.append("</svg>")
    return "".join(out)


def heatmap(rows, keys, width: int, variant: str) -> str:
    """Top-1 accuracy for each method against each kind of fault."""
    by_key = {r["key"]: r for r in rows}
    cols = FAULT_ORDER
    pad_l = 196 if variant == "wide" else 104
    pad_r = 6
    cell_w = (width - pad_l - pad_r) / len(cols)
    cell_h = 34 if variant == "wide" else 30
    top = 54
    height = top + cell_h * len(keys) + 10
    label = METHOD_LABEL if variant == "wide" else SHORT_LABEL

    out = [f'<svg class="chart {variant}" viewBox="0 0 {width} {height}" '
           f'role="img" aria-label="Top-1 accuracy by method and fault kind" '
           f'preserveAspectRatio="xMinYMin meet">']
    for j, col in enumerate(cols):
        cx = pad_l + cell_w * (j + 0.5)
        words = FAULT_LABEL[col].split()
        for k, word in enumerate(words):
            out.append(f'<text class="tick" x="{cx:.1f}" '
                       f'y="{top - 26 + k * 13}" text-anchor="middle">'
                       f'{esc(word)}</text>')
    for i, key in enumerate(keys):
        r = by_key[key]
        y = top + i * cell_h
        out.append(f'<text class="rowlab" x="{pad_l - 10}" '
                   f'y="{y + cell_h / 2 + 4:.1f}" text-anchor="end">'
                   f'{esc(label[key])}</text>')
        for j, col in enumerate(cols):
            v = r["by_fault"][col]["top1"]
            step = min(int(v * len(SEQ_LIGHT)), len(SEQ_LIGHT) - 1)
            cx = pad_l + cell_w * j
            out.append(
                f'<g class="mark"><title>{esc(label[key])} on '
                f'{esc(FAULT_LABEL[col])} failures: top-1 {pct(v)} '
                f'(n={r["by_fault"][col]["n"]})</title>'
                f'<rect x="{cx + 1:.1f}" y="{y + 1:.1f}" '
                f'width="{cell_w - 2:.1f}" height="{cell_h - 2}" rx="3" '
                f'class="q{step}"/>'
                f'<text class="cell t{step}" x="{cx + cell_w / 2:.1f}" '
                f'y="{y + cell_h / 2 + 4:.1f}" text-anchor="middle">'
                f'{int(round(v * 100))}</text></g>')
    out.append("</svg>")
    return "".join(out)


def grouped_chart(rows, keys, width: int, variant: str) -> str:
    """Top-1 against top-3 for a few methods."""
    by_key = {r["key"]: r for r in rows}
    pad_l = 236 if variant == "wide" else 8
    pad_r = 54
    group_h = 44 if variant == "wide" else 62
    bar_h = 11
    top = 30
    plot_w = width - pad_l - pad_r
    height = top + group_h * len(keys) + 10

    def x(v):
        return pad_l + plot_w * v

    out = [f'<svg class="chart {variant}" viewBox="0 0 {width} {height}" '
           f'role="img" aria-label="Top-1 against top-3 accuracy" '
           f'preserveAspectRatio="xMinYMin meet">']
    for g in (0, 0.25, 0.5, 0.75, 1.0):
        gx = x(g)
        out.append(f'<line class="grid" x1="{gx:.1f}" y1="{top - 10}" '
                   f'x2="{gx:.1f}" y2="{height - 8}"/>')
        out.append(f'<text class="tick" x="{gx:.1f}" y="{top - 16}" '
                   f'text-anchor="middle">{int(g * 100)}%</text>')
    for i, key in enumerate(keys):
        r = by_key[key]
        base = top + i * group_h
        if variant == "wide":
            out.append(f'<text class="rowlab" x="{pad_l - 10}" '
                       f'y="{base + bar_h + 6}" text-anchor="end">'
                       f'{esc(METHOD_LABEL[key])}</text>')
            by = base
        else:
            out.append(f'<text class="rowlab" x="{pad_l}" y="{base + 10}">'
                       f'{esc(METHOD_LABEL[key])}</text>')
            by = base + 18
        for n, (metric, color) in enumerate((("top1", S1), ("top3", S2))):
            yy = by + n * (bar_h + 2)
            w = max(x(r[metric]) - pad_l, 1.5)
            out.append(
                f'<g class="mark"><title>{esc(METHOD_LABEL[key])}: '
                f'{"top-1" if metric == "top1" else "top-3"} '
                f'{pct(r[metric])}</title>'
                f'<rect x="{pad_l}" y="{yy:.1f}" width="{w:.1f}" '
                f'height="{bar_h}" rx="4" fill="{color}"/>'
                f'<text class="val" x="{x(r[metric]) + 7:.1f}" '
                f'y="{yy + bar_h - 1:.1f}">{pct(r[metric])}</text></g>')
    out.append("</svg>")
    return "".join(out)


def legend(items) -> str:
    dots = "".join(
        f'<span class="key"><span class="swatch" style="background:{c}">'
        f'</span>{esc(t)}</span>' for t, c in items)
    return f'<div class="legend">{dots}</div>'


def table(rows) -> str:
    head = ("<tr><th>Method</th><th>Kind</th><th>Top-1</th>"
            "<th>95% CI</th><th>Top-3</th><th>MRR</th>"
            + "".join(f"<th>{esc(FAULT_LABEL[f])}</th>" for f in FAULT_ORDER)
            + "</tr>")
    body = []
    for r in rows:
        cells = "".join(
            f'<td>{pct(r["by_fault"][f]["top1"])}</td>' for f in FAULT_ORDER)
        body.append(
            f'<tr><td class="name">{esc(METHOD_LABEL[r["key"]])}</td>'
            f'<td>{r["kind"]}</td><td><b>{pct(r["top1"])}</b></td>'
            f'<td>{pct(r["top1_ci"][0])}–{pct(r["top1_ci"][1])}</td>'
            f'<td>{pct(r["top3"])}</td><td>{r["mrr"]:.3f}</td>{cells}</tr>')
    return (f'<div class="scroll"><table><thead>{head}</thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


CSS = """
:root{color-scheme:light dark}
*{box-sizing:border-box}
body{margin:0;background:var(--plane);color:var(--ink);
 font:16px/1.6 system-ui,-apple-system,"Segoe UI",sans-serif;
 --plane:#f9f9f9;--surface:#ffffff;--ink:#191919;--ink-2:#666666;
 --grid:#e7e7e7;--rule:rgba(11,11,11,0.10);
 --series-1:#257de0;--series-2:#f47230}
@media (prefers-color-scheme:dark){
 body{--plane:#0b0b0b;--surface:#191919;--ink:#efefef;--ink-2:#9c9c9c;
  --grid:#303030;--rule:rgba(255,255,255,0.10);
  --series-1:#338ced;--series-2:#e76624}
 .chart .q0{fill:#141d2b}.chart .t0{fill:#efefef}
 .chart .q1{fill:#1b2c48}.chart .t1{fill:#efefef}
 .chart .q2{fill:#1d3c6c}.chart .t2{fill:#efefef}
 .chart .q3{fill:#1b4d92}.chart .t3{fill:#efefef}
 .chart .q4{fill:#2766b1}.chart .t4{fill:#efefef}
 .chart .q5{fill:#4b84ca}.chart .t5{fill:#0b0b0b}
 .chart .q6{fill:#78a6dc}.chart .t6{fill:#0b0b0b}
 .chart .q7{fill:#a5c6ec}.chart .t7{fill:#0b0b0b}}
.wrap{max-width:820px;margin:0 auto;padding:28px 18px 72px}
header{padding:12px 0 4px}
.eyebrow{font-size:12px;letter-spacing:.09em;text-transform:uppercase;
 color:var(--ink-2);margin:0 0 10px}
h1{font-size:30px;line-height:1.2;letter-spacing:-0.02em;margin:0 0 10px}
.lede{color:var(--ink-2);margin:0 0 4px;font-size:17px}
h2{font-size:19px;letter-spacing:-0.01em;margin:0 0 6px}
.card{background:var(--surface);border:1px solid var(--rule);border-radius:12px;
 padding:20px 18px;margin:20px 0}
.hero{display:flex;gap:20px;align-items:baseline;flex-wrap:wrap}
.hero .big{font-size:62px;line-height:1;letter-spacing:-0.03em;font-weight:650}
.hero p{margin:0;max-width:420px}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));
 gap:12px;margin:18px 0}
.tile{background:var(--surface);border:1px solid var(--rule);border-radius:12px;
 padding:14px}
.tile .v{font-size:26px;font-weight:650;letter-spacing:-0.02em;display:block}
.tile .k{font-size:13px;color:var(--ink-2);display:block;margin-top:2px}
.note{color:var(--ink-2);font-size:14px;margin:10px 0 0}
.chart{width:100%;height:auto;display:block;margin:6px 0 2px;overflow:visible}
.chart .grid{stroke:var(--grid);stroke-width:1}
.chart .tick{fill:var(--ink-2);font-size:11px}
.chart .rowlab{fill:var(--ink);font-size:13px}
.chart .val{fill:var(--ink-2);font-size:12px;font-variant-numeric:tabular-nums}
.chart .cell{font-size:12px;font-variant-numeric:tabular-nums}
.chart .ci{stroke:var(--ink);stroke-width:1.5;opacity:.45}
.chart .q0{fill:#f3f8fe}.chart .t0{fill:#191919}
.chart .q1{fill:#cce3fd}.chart .t1{fill:#191919}
.chart .q2{fill:#9dc8f7}.chart .t2{fill:#191919}
.chart .q3{fill:#6aabf1}.chart .t3{fill:#191919}
.chart .q4{fill:#338ced}.chart .t4{fill:#ffffff}
.chart .q5{fill:#2370cd}.chart .t5{fill:#ffffff}
.chart .q6{fill:#1757ac}.chart .t6{fill:#ffffff}
.chart .q7{fill:#0e3d7e}.chart .t7{fill:#ffffff}
.chart .mark{cursor:default}
.chart .mark:hover rect{stroke:var(--surface);stroke-width:2}
.legend{display:flex;gap:16px;flex-wrap:wrap;color:var(--ink-2);font-size:13px;
 margin:2px 0 12px}
.key{display:inline-flex;align-items:center;gap:7px}
.swatch{width:11px;height:11px;border-radius:3px;display:inline-block}
.narrow{display:none}
svg.narrow{max-width:420px;margin-inline:auto}
table{border-collapse:collapse;font-size:13px;min-width:720px}
th,td{text-align:right;padding:7px 9px;border-bottom:1px solid var(--rule);
 font-variant-numeric:tabular-nums;white-space:nowrap}
th{color:var(--ink-2);font-weight:550}
td.name,th:first-child{text-align:left}
.scroll{overflow-x:auto}
ul{padding-left:20px}
li{margin:7px 0}
footer{color:var(--ink-2);font-size:13px;margin-top:28px}
a{color:var(--series-1)}
@media (max-width:700px){
 .wide{display:none}.narrow{display:block}
 h1{font-size:25px}.hero .big{font-size:50px}.wrap{padding:20px 14px 56px}}
"""


def main() -> None:
    data, rows = load()
    corpus = data["corpus"]
    cfg = data["config"]
    best_rule = max((r for r in rows if r["kind"] == "rule"),
                    key=lambda r: r["top1"])
    learned = next(r for r in rows if r["key"] == "learned")
    no_pred = next(r for r in rows
                   if r["key"] == "learned_no_predecessor_feature")
    threw = next(r for r in rows if r["key"] == "innermost_error")
    culprit_err = corpus["pct_culprit_span_has_error_status"]
    bad = data["per_fault_culprit_has_error"]["bad_data"]

    heat_keys = ["innermost_error", "slowest_vs_baseline",
                 "predecessor_of_error", "error_then_slow",
                 "learned_timing_only", "learned"]
    group_keys = ["innermost_error", "error_then_slow",
                  "learned_no_predecessor_feature", "learned"]

    tiles = [
        (f'{cfg["n_failed"]:,}', "failed requests, one known cause each"),
        (f'{corpus["n_spans_total"]:,}', "OpenTelemetry spans in the corpus"),
        (pct(best_rule["top1"]), "best single rule, top-1"),
        (pct(learned["top1"]), "15-feature ranker, top-1"),
        (pct(learned["top3"]), "ranker, true cause in its top 3"),
        (f'{corpus["median_root_duration_ms"]:.0f} ms',
         "median healthy request"),
    ]
    tile_html = "".join(
        f'<div class="tile"><span class="v">{esc(v)}</span>'
        f'<span class="k">{esc(k)}</span></div>' for v, k in tiles)

    body = f"""<div class="wrap">
<header>
<p class="eyebrow">spanblame · fault localization in distributed traces</p>
<h1>The span that throws the error is the span that caused the failure
only {culprit_err:.0f}% of the time.</h1>
<p class="lede">I built a small instrumented service, broke it
{cfg["n_failed"]:,} times in five different ways, and measured how often each
way of reading the trace points at the span that actually caused the
failure.</p>
</header>

<section class="card hero">
<div class="big">{culprit_err:.0f}%</div>
<p>of these {cfg["n_failed"]:,} failed requests have an error status on the
span that actually caused the problem. In the other {100 - culprit_err:.0f}%
the errors sit somewhere else in the tree, or there is no error status at
all.</p>
</section>

<div class="tiles">{tile_html}</div>

<section class="card">
<h2>How often each rule blames the right span</h2>
<p class="note">Top-1 accuracy: the fraction of failed requests where the
method's first pick is the span that caused the failure. Whiskers are 95%
bootstrap intervals over requests. The root span is excluded for every
method, since the request handler is never the answer.</p>
{legend([("rule of thumb", "var(--series-1)"), ("learned ranker", "var(--series-2)")])}
{bar_chart(rows, 780, "wide")}
{bar_chart(rows, 360, "narrow")}
</section>

<section class="card">
<h2>It depends entirely on how the thing broke</h2>
<p class="note">Top-1 accuracy, as a percentage, split by the kind of fault
injected. Each column holds {cfg["n_failed"] // 5} requests.</p>
{heatmap(rows, heat_keys, 780, "wide")}
{heatmap(rows, heat_keys, 360, "narrow")}
<p class="note"><b>Raised</b>: a call throws and the exception travels up.
<b>Retry storm</b>: a flaky call is retried until the budget runs out.
<b>Slow call</b>: one call hangs and the request times out, with no errors
anywhere. <b>Bad input</b>: a call returns malformed output and the
<em>next</em> call throws on it. <b>Empty result</b>: a lookup returns
nothing, nothing errors, and the answer is just wrong.</p>
</section>

<section class="card">
<h2>A shortlist is a much better answer than one span</h2>
<p class="note">Top-1 against top-3 for four methods. The ranker almost
always has the true cause somewhere in its first three picks, even when it
puts the wrong one first.</p>
{legend([("top-1", "var(--series-1)"), ("top-3", "var(--series-2)")])}
{grouped_chart(rows, group_keys, 780, "wide")}
{grouped_chart(rows, group_keys, 360, "narrow")}
</section>

<section class="card">
<h2>What I take from this</h2>
<ul>
<li><b>"Blame the span that threw" is perfect on one failure mode and useless
on another.</b> It is right
{pct(threw["by_fault"]["exception"]["top1"])} of the time when a call
actually raised, and
{pct(threw["by_fault"]["bad_data"]["top1"])} of the time when a call returned
bad data and the <em>next</em> call threw on it. In those
{bad["n"]} requests the span carrying the error is the victim, every single
time.</li>
<li><b>One structural feature closes most of that gap.</b> Marking the call
that ran immediately before the span that threw lifts the ranker from
{pct(no_pred["top1"])} to {pct(learned["top1"])} overall, and from
{pct(no_pred["by_fault"]["bad_data"]["top1"])} to
{pct(learned["by_fault"]["bad_data"]["top1"])} on bad-input failures. It
costs one pass over the tree.</li>
<li><b>Timing alone gets you surprisingly far.</b> A ranker that never looks
at error status reaches {pct(next(r for r in rows if r["key"] == "learned_timing_only")["top1"])},
close to the best rule that does look at it
({pct(best_rule["top1"])}).</li>
<li><b>Nothing here handles the quiet failure.</b> On requests where a lookup
returned nothing and no span errored, the best method still only gets
{pct(learned["by_fault"]["silent_degradation"]["top1"])}. Finding those needs
something the trace does not contain, like what a good answer looks like.</li>
<li><b>Rank, do not pick.</b> Top-3 for the ranker is
{pct(learned["top3"])} against {pct(learned["top1"])} top-1. If something
expensive reads the trace next, handing it three spans instead of one is
nearly free and far more likely to be right.</li>
</ul>
</section>

<section class="card">
<h2>Every number</h2>
<p class="note">Written by <code>scripts/run_all.py</code> to
<code>results/results.json</code>. Sorted by top-1.</p>
{table(rows)}
</section>

<section class="card">
<h2>What this is not</h2>
<p class="note">The traces are generated. One service, one fixed request
shape, five hand-written fault types, and exactly one cause per request.
Real systems have several things going wrong at once, more services, and
causes that never get a span. The numbers say how these rules behave on
<em>this</em> corpus; they are not a claim about production. The spans
themselves are real OpenTelemetry spans, emitted through the Python SDK and
read back from its in-memory exporter.</p>
</section>

<footer>spanblame · seed {cfg["seed"]} ·
{cfg["n_failed"]:,} failed and {cfg["n_healthy"]:,} healthy requests ·
request budget {cfg["sla_ms"]:.0f} ms · all figures from
results/results.json</footer>
</div>"""

    page = f"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>spanblame — which span actually broke the request?</title>
<meta name="description" content="Measuring how often simple rules find the
span that caused a failed request in a distributed trace.">
<style>{CSS}</style>
</head><body>{body}</body></html>
"""
    OUT.write_text(page, encoding="utf-8")
    print(f"wrote {OUT} ({len(page):,} bytes)")


if __name__ == "__main__":
    main()
