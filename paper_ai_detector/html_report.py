"""Single-file, offline HTML and SVG. Source text is always HTML-escaped."""
from html import escape
from itertools import groupby

from .engine import HIGH, ELEVATED, HUMAN

CSS = """
:root{color-scheme:light;--ink:#18343a;--muted:#52666a;--teal:#007b74;--line:#cfdbd8;--paper:#fafbf7;--red:#972c2f;--amber:#935500}
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.5 'Segoe UI',sans-serif}main,header>div{max-width:1180px;margin:auto;padding:24px}header{background:#143f42;color:white}header h1{font:clamp(30px,4vw,50px)/1.12 Georgia,serif;margin:.35em 0;overflow-wrap:anywhere}header p{color:#cae4de;margin:.3em 0}nav{display:flex;flex-wrap:wrap;gap:16px;margin-top:14px}nav a{color:white}a{color:#006d67}h2{font:30px Georgia,serif;margin:32px 0 12px}h3{margin:20px 0 4px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:10px}.card,article,figure,aside,details{border:1px solid var(--line);background:white;padding:16px;border-radius:6px}.card strong{display:block;font-size:22px}.muted,small,figcaption{color:var(--muted)}aside{margin:16px 0;border-left:4px solid var(--teal)}figure{margin:0}.scroll{overflow-x:auto}svg{width:100%;min-width:640px;height:auto}table{border-collapse:collapse;width:100%;background:white}td,th{text-align:left;border-bottom:1px solid var(--line);padding:9px;vertical-align:top}th{font-size:13px}button,select,input,textarea{font:inherit}button{cursor:pointer;color:white;background:#09635e;border:0;padding:8px 15px;border-radius:4px}details{margin:8px 0}summary{cursor:pointer;font-weight:600}.hi{background:#ffc9c9;color:#5d0b13}.el{background:#ffe6ad;color:#594000}article{max-width:92ch;margin:14px auto}article p{font:18px/1.8 Georgia,serif}article span:target{outline:3px solid #087f83}article span{scroll-margin-top:50px}.plain .hi,.plain .el{background:transparent;color:inherit}.tag{font-size:.85em;padding:2px 6px;border-radius:3px}.note{color:#556b69}.legend{display:flex;gap:16px;flex-wrap:wrap}code{font-size:.9em}form{background:white;padding:24px;border:1px solid var(--line);border-radius:6px}label{display:block;margin:12px 0 4px}textarea{width:100%;padding:12px}input,select{max-width:100%}@media print{nav,button{display:none}header{background:white;color:black}.scroll{overflow:visible}details{break-inside:avoid}}
"""
LABELS = {HIGH:"High · 1% cutoff", ELEVATED:"Elevated · 5% cutoff", HUMAN:"Human-consistent",
          "INSUFFICIENT_LENGTH":"Insufficient length", "TOO_SHORT":"Too short"}


def esc(x):
    return escape(str(x), quote=True)


def pct(value):
    return "—" if value is None else f"{value:.1%}"


def num(value):
    return "—" if value is None else f"{value:.2f}"


def color(t):
    return "hi" if t == HIGH else "el" if t == ELEVATED else ""


def chart(loc):
    rows = loc["sentences"]
    if not loc["windows"]:
        return "<p>Four eligible sentences are required for a probability profile.</p>"
    n = len(rows)
    x = lambda i: 55 + (i-1)*865/max(1,n-1)
    y = lambda p: 200-p*170
    parts = ['<svg viewBox="0 0 1020 238" role="img" aria-label="Peak covering-window probability by sentence">']
    for seg in loc["segments"]:
        left, right = x(max(1,seg["sent_start"]-.5)), x(min(n,seg["sent_end"]+.5))
        parts.append(f'<rect x="{left:.2f}" y="30" width="{right-left:.2f}" height="170" fill="#f8dfbe"/>')
    for p in (0,.25,.5,.75,1):
        parts.append(f'<path d="M55 {y(p)}H920" stroke="#d9e1dc"/><text x="4" y="{y(p)+4}">{p:.0%}</text>')
    for sec in loc["section_scores"]:
        if sec["sent_start"]:
            left = x(sec["sent_start"])
            parts.append(f'<path d="M{left:.2f} 30V200" stroke="#9aa9a6" stroke-dasharray="2 4"><title>{esc(sec["section"])}</title></path>')
    for rate, ink in ((1,"#a02b36"),(5,"#9a620c")):
        p = loc[f"threshold_{rate}pct_fpr"]
        parts.append(f'<path d="M55 {y(p):.2f}H920" stroke="{ink}" stroke-dasharray="7 5"/><text x="927" y="{y(p)+4:.2f}" fill="{ink}">{rate}% FPR</text>')
    path = " ".join(f'{x(i):.1f},{y(r["peak_ai_prob"]):.1f}' for i,r in enumerate(rows,1))
    parts.append(f'<polyline points="{path}" fill="none" stroke="#006e68" stroke-width="2.6"/>')
    switch = loc["switch_points"]["hybrid"]["after_sentence"]
    parts.append(f'<path d="M{x(switch+.5):.2f} 19V200" stroke="#433669" stroke-width="2"/><text x="{min(x(switch),820):.1f}" y="15">Switch {switch}</text>')
    for i in sorted({1,n,*[round(1+(n-1)*q/4) for q in (1,2,3)]}):
        parts.append(f'<text x="{x(i):.1f}" y="222" text-anchor="middle">{i}</text>')
    return "".join(parts)+"</svg>"


def report_html(result, known_source=None):
    doc = result["document_level"]
    loc = result["segment_localization"]
    rhythm, audit = doc["rhythm_profile"], doc["homoglyph_audit"]
    switches = loc["switch_points"]
    kpis = [
        ("Document verdict", LABELS[doc["risk_tier"]], f'{pct(doc["routed_ai_prob"])} routed probability'),
        ("High-risk sentence coverage", pct(loc["ai_flagged_sentence_rate_1pct"]), f'{pct(loc["ai_flagged_sentence_rate_5pct"])} above the 5% cutoff'),
        ("Window / calibration bin", f'{loc["window_sents"]} sentences', f'Bin {loc["length_bin"] or "—"} · stride {loc["stride"]}'),
        ("Hybrid switch estimate", f'After {switches["hybrid"]["after_sentence"]}' if switches else "—", "Candidate boundary in source order"),
        ("Homoglyph audit", "Review text" if audit["obfuscation_alert"] else "Clear", f'{audit["homoglyph_count"]} lookalikes · {audit["zero_width_count"]} invisible marks'),
        ("Rhythm / grounding", num(rhythm["sent_len_iqr"]), f'Sentence-length IQR in words · sink grounding {pct(rhythm["paragraph_dag_sink_grounding"])}')]
    cards = "".join(f'<div class="card"><small>{esc(k)}</small><strong>{esc(v)}</strong>{esc(s)}</div>' for k,v,s in kpis)
    segment_rows = []
    for seg in sorted(loc["segments"],key=lambda s:-s["peak_ai_prob"]):
        segment_rows.append(f'<tr><td><a href="#s{seg["sent_start"]}">{seg["sent_start"]}–{seg["sent_end"]}</a></td>'
            f'<td>{esc(", ".join(seg["sections"]))}</td><td>{pct(seg["peak_ai_prob"])}</td><td>{pct(seg["mean_ai_prob"])}</td>'
            f'<td class="{color(seg["risk_tier"])}">{LABELS[seg["risk_tier"]]}</td></tr>'
            f'<tr><td colspan="5"><details><summary>Excerpt and structural observations</summary><p>{esc(seg["excerpt"])}</p>'
            f'<small>{esc(" ".join(seg["structural_drivers"]))}</small></details></td></tr>')
    sec_html = "".join(f'<tr><td>{esc(s["section"])}</td><td>{s["n_sents"]}</td><td>{pct(s["routed_ai_prob"])}</td>'
                       f'<td>{LABELS[s["risk_tier"]]}</td></tr>' for s in loc["section_scores"])
    ig = "".join(f'<li><a href="#s{r["sentence_idx"]}">Sentence {r["sentence_idx"]}</a> · {esc(r["explanation"])} '
                 f'({esc(r["dominant_channel"])}, magnitude {r["magnitude"]:.3g})</li>' for r in loc["integrated_gradients_top5"])
    contexts = "".join(f'<p><strong>{m.upper()} · after {switches[m]["after_sentence"]}</strong><br>'
                       f'{esc(switches[m]["before_text"])} <b>│</b> {esc(switches[m]["after_text"])}</p>'
                       for m in ("cusum","block","hybrid")) if switches else "Insufficient length."
    section_starts = {s["sent_start"]:s["section"] for s in loc["section_scores"]}
    reader = []
    for _,group in groupby(loc["sentences"],lambda r:r["paragraph_idx"]):
        group=list(group)
        first=group[0]["sentence_idx"]
        if first in section_starts:
            reader.append(f'<h3>{esc(section_starts[first])}</h3>')
        reader.append("<p>")
        for r in group:
            p = r["peak_ai_prob"]
            tip = (f'Sentence {r["sentence_idx"]} · peak {p!r} · mean {r["mean_ai_prob"]!r} · {r["structural_driver"]}'
                   if p is not None else "Insufficient length")
            reader.append(f'<span id="s{r["sentence_idx"]}" class="{color(r["risk_tier"])}" title="{esc(tip)}">{esc(r["text"])}</span> ')
        reader.append("</p>")
    source=esc(result["source"])
    truth = ""
    if known_source is not None:
        a,b = known_source["ai_sentence_ranges"][0]
        truth = (f'<aside><strong>Known-source demonstration.</strong> Sentences {a}–{b} came from synthetic text. '
                 f'The source changes after sentence {known_source["truth_switch_after"]}. '
                 f'Red covers {pct(known_source["ai_half_red_coverage"])} of the synthetic half and '
                 f'{pct(known_source["human_half_red_coverage"])} of the human half. '
                 'This example had the largest red-coverage difference across the tested hybrids and presets.</aside>')
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{source} · ProseShield</title><style>{CSS}</style><header><div><p>ProseShield v2.2 / Scientific prose</p>
<h1>{source}</h1><p>{result['n_sentences']} eligible sentences · {doc['n_sents']} in the frozen document route · {esc(result['discipline'])}</p>
<nav><a href="#profile">Probability profile</a><a href="#segments">Flagged segments</a><a href="#reader">Manuscript reader</a></nav></div></header>
<main><div class="grid">{cards}</div>{truth}<aside><strong>Scientific interpretation.</strong> Coverage counts sentences touched by a flagged window.
The 1% and 5% labels refer to calibration false-positive rates for individual windows. Overlap can increase manuscript coverage.
Genre, editing and layout affect these scores. Authorship requires independent evidence. The switch estimator always proposes a split in eligible text.</aside>
<h2 id="profile">Local probability profile</h2><figure><div class="scroll">{chart(loc)}</div>
<figcaption>Sentence number along the horizontal axis. The teal line shows the highest probability among covering windows.
Shading marks flagged spans. Dotted lines show sections and the purple line marks the hybrid switch estimate.</figcaption></figure>
<h2 id="segments">Ranked high-AI segments</h2><div class="scroll"><table><thead><tr><th>Sentences</th><th>Sections</th><th>Peak</th><th>Mean peak</th><th>Tier</th></tr></thead>
<tbody>{''.join(segment_rows) or '<tr><td colspan="5">No flagged segment.</td></tr>'}</tbody></table></div>
<h2>Independent section scores</h2><table><tr><th>Section</th><th>Sentences</th><th>Probability</th><th>Tier</th></tr>{sec_html}</table>
<details><summary>Three switch estimates and their context</summary>{contexts}</details>
<details><summary>Five strongest sentence attributions · 32-step integrated gradients</summary><p>Absolute channel contributions to the wild structural logit, using the ordered manuscript sequence.</p><ol>{ig}</ol></details>
<h2 id="reader">Manuscript reader</h2><div class="legend"><span class="tag hi">Above 1% cutoff</span><span class="tag el">Above 5% cutoff</span>
<button type="button" aria-pressed="true" onclick="let a=document.querySelector('article');this.setAttribute('aria-pressed',String(!a.classList.toggle('plain')))">Toggle highlighting</button></div>
<article>{''.join(reader) or '<p>No eligible narrative sentences.</p>'}</article></main></html>"""

