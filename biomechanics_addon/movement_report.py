"""Movement report: the pose-pair analyses of movement_math as one self-contained HTML page (bpy-free).

build_html(result) takes the dictionary of movement_math.analyse (after movement_math.plain) and
returns the page. No scripts are loaded from anywhere; it opens from disk in any browser.
"""

import html
import json

from . import movement_math as mm  # noqa: F401  (kept importable both as a package module and by tools)

SPINE_TOP_DOWN = list(reversed(mm.SPINE))

CSS = """
/* layout: one reading column, each analysis a section with a short lead and one table or chart */
:root{
  --bg:#f5f6f8; --surface:#ffffff; --ink:#1a1f26; --muted:#5d6672; --line:#dfe3e9; --soft:#eef1f5;
  --accent:#0f6e8c; --pos:#d8492f; --neg:#2573d6; --base:#8b94a1; --ok:#0a7a25; --warn:#a15c00; --mark:#1a1f26;
  --display:"Space Grotesk","Segoe UI",system-ui,sans-serif; --text:"Inter","Segoe UI",system-ui,sans-serif;
  --mono:ui-monospace,"SF Mono",Menlo,Consolas,monospace;
}
@media (prefers-color-scheme: dark){ :root:not([data-theme="light"]){
  --bg:#14171b; --surface:#1c2026; --ink:#e9edf2; --muted:#9aa4b1; --line:#2e343d; --soft:#232830;
  --accent:#4fb3d1; --pos:#ee6a4f; --neg:#4a94ee; --base:#7d8794; --ok:#35c456; --warn:#f0a63a; --mark:#e9edf2; color-scheme:dark } }
:root[data-theme="dark"]{
  --bg:#14171b; --surface:#1c2026; --ink:#e9edf2; --muted:#9aa4b1; --line:#2e343d; --soft:#232830;
  --accent:#4fb3d1; --pos:#ee6a4f; --neg:#4a94ee; --base:#7d8794; --ok:#35c456; --warn:#f0a63a; --mark:#e9edf2; color-scheme:dark }
body{background:var(--bg);color:var(--ink);font-family:var(--text);font-size:15px;line-height:1.5;margin:0}
.wrap{max-width:1040px;margin:0 auto;padding-block:28px 64px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px));display:flex;flex-direction:column;gap:36px}
h1,h2,h3{font-family:var(--display);text-wrap:balance;margin:0;font-weight:600;letter-spacing:-0.01em}
h1{font-size:30px;line-height:1.15} h2{font-size:21px} h3{font-size:15px}
.eyebrow{font-size:12px;letter-spacing:.08em;text-transform:uppercase;color:var(--muted)}
.lead{color:var(--muted);max-width:68ch;margin:0}
header.top{display:flex;flex-direction:column;gap:8px}
.poses{display:flex;flex-wrap:wrap;align-items:baseline;gap:10px}
.poses .to{color:var(--accent)}
.arrow{color:var(--muted);font-family:var(--display)}
.facts{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}
.fact{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:14px 16px;display:flex;flex-direction:column;gap:2px;min-width:0}
.fact b{font-family:var(--display);font-size:22px;font-weight:600;font-variant-numeric:tabular-nums}
.fact span{color:var(--muted);font-size:13px}
section{display:flex;flex-direction:column;gap:12px;min-width:0}
.scroll{overflow-x:auto;background:var(--surface);border:1px solid var(--line);border-radius:10px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;font-size:13.5px}
th,td{padding:6px 10px;text-align:left;border-bottom:1px solid var(--line);white-space:nowrap;vertical-align:middle}
tr:last-child td{border-bottom:0}
th{font-size:12px;letter-spacing:.05em;text-transform:uppercase;color:var(--muted);font-weight:600;background:var(--soft);position:sticky;top:0}
td.num{text-align:right} td.name{font-weight:600}
.muted{color:var(--muted)} .members{font-weight:400;font-size:12.5px;white-space:normal;max-width:46ch;margin-top:2px}
tr.group td{background:var(--soft);font-size:12px;letter-spacing:.06em;text-transform:uppercase;color:var(--muted);font-weight:600}
.cell{display:grid;grid-template-columns:minmax(90px,1fr) 132px;gap:8px;align-items:center}
.dv{position:relative;height:16px;min-width:90px}
.dv::before{content:"";position:absolute;left:50%;top:0;bottom:0;width:1px;background:var(--base)}
.dv i{position:absolute;top:3px;bottom:3px;border-radius:0 3px 3px 0;background:var(--pos);left:50%}
.dv i.n{background:var(--neg);left:auto;right:50%;border-radius:3px 0 0 3px}
.dv u{position:absolute;top:0;bottom:0;width:0;border-left:1px dashed var(--mark);opacity:.55}
.val{font-size:12.5px;color:var(--ink)} .val small{color:var(--muted);font-size:11.5px}
.zero{color:var(--muted)}
.pill{display:inline-block;font-size:11px;border:1px solid var(--line);border-radius:999px;padding:0 6px;margin-left:4px;color:var(--muted)}
.pill.over{border-color:var(--warn);color:var(--warn);font-weight:600}
.legend{display:flex;flex-wrap:wrap;gap:14px;font-size:12.5px;color:var(--muted);align-items:center}
.sw{display:inline-block;width:12px;height:12px;border-radius:3px;vertical-align:-1px;margin-right:5px;background:var(--pos)}
.sw.n{background:var(--neg)} .sw.g{background:var(--base)} .sw.a{background:var(--accent)}
.tick{display:inline-block;height:12px;border-left:1px dashed var(--mark);opacity:.6;vertical-align:-1px;margin-right:6px}
.cum{position:relative;height:14px;background:var(--soft);border-radius:3px;min-width:140px}
.cum i{position:absolute;left:0;top:0;bottom:0;background:var(--accent);border-radius:3px}
.cum i.step{background:var(--ink);opacity:.28}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(225px,1fr));gap:12px}
.card{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:14px 16px;min-width:0}
.note{font-size:12.5px;color:var(--muted);max-width:76ch;margin:0}
svg text{font-family:var(--text);fill:var(--muted);font-size:11px}
svg .axis{stroke:var(--line);stroke-width:1} svg .zeroline{stroke:var(--base);stroke-width:1}
svg .a{stroke:var(--base);fill:none;stroke-width:2} svg .b{stroke:var(--accent);fill:none;stroke-width:2}
svg circle.a{fill:var(--base);stroke:var(--surface);stroke-width:1.5} svg circle.b{fill:var(--accent);stroke:var(--surface);stroke-width:1.5}
svg .ttl{fill:var(--ink);font-size:12px;font-weight:600}
.range{position:relative;height:14px;min-width:120px}
.range::before{content:"";position:absolute;left:50%;top:0;bottom:0;width:1px;background:var(--base)}
.range i{position:absolute;top:5px;height:4px;border-radius:2px;background:var(--base)}
.range b{position:absolute;top:1px;bottom:1px;width:3px;border-radius:2px;background:var(--accent);margin-left:-1px}
details summary{cursor:pointer;color:var(--accent);font-weight:600;padding:4px 0}
details summary:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
#tip{position:fixed;pointer-events:none;background:var(--ink);color:var(--bg);font-size:12px;padding:5px 8px;border-radius:6px;max-width:280px;z-index:20;white-space:normal}
footer{color:var(--muted);font-size:12.5px;border-top:1px solid var(--line);padding-top:14px}
"""

JS = """
(function(){var t=document.getElementById('tip');if(!t)return;
function show(e){var el=e.target.closest('[data-tip]');if(!el){t.hidden=true;return}
 t.textContent=el.getAttribute('data-tip');t.hidden=false;
 var x=Math.min(e.clientX+14,window.innerWidth-t.offsetWidth-8),y=e.clientY+16;
 if(y+t.offsetHeight>window.innerHeight-8)y=e.clientY-t.offsetHeight-10;t.style.left=Math.max(8,x)+'px';t.style.top=y+'px'}
document.addEventListener('mousemove',show);document.addEventListener('mouseleave',function(){t.hidden=true});
document.addEventListener('focusin',function(e){var el=e.target.closest('[data-tip]');if(el){var r=el.getBoundingClientRect();t.textContent=el.getAttribute('data-tip');t.hidden=false;t.style.left=r.left+'px';t.style.top=(r.bottom+6)+'px'}});
document.addEventListener('focusout',function(){t.hidden=true});})();
"""


def esc(text):
    return html.escape(str(text), quote=True)


def num(value, digits=1, unit=""):
    if value is None:
        return "–"
    return f"{value:.{digits}f}{unit}"


def signed(value, digits=1, unit=""):
    if value is None:
        return "–"
    return f"{value:+.{digits}f}{unit}"


def diverging(value, scale, tip, limit=None):
    """A bar from a centre line: right for positive, left for negative; dashed ticks at +-limit."""
    if value is None:
        return '<div class="dv"></div>'
    width = min(abs(value) / scale, 1.0) * 50.0 if scale > 0 else 0.0
    ticks = ""
    if limit is not None and scale > 0 and limit <= scale:
        off = limit / scale * 50.0
        ticks = f'<u style="left:{50 - off:.2f}%"></u><u style="left:{50 + off:.2f}%"></u>'
    cls = ' class="n"' if value < 0 else ""
    return f'<div class="dv" tabindex="0" data-tip="{esc(tip)}">{ticks}<i{cls} style="width:{width:.2f}%"></i></div>'


def part_cell(part, value, word, share, limit, scale, label):
    title = mm.PART_TITLES.get(part, part)
    if abs(value) < 0.05:
        text = '<span class="val zero">0</span>'
    else:
        pill = ""
        if share is not None and share >= 0.5:
            over = " over" if share >= 1.0 else ""
            pill = f'<span class="pill{over}">{share * 100:.0f}%</span>'
        text = f'<span class="val">{abs(value):.1f}° <small>{esc(word)}</small>{pill}</span>'
    tip = f"{label}: {title} {abs(value):.1f}° {word}" + (f", normal one-way range about {limit:g}°" if limit else "")
    return f'<td><div class="cell">{diverging(value, scale, tip, limit)}{text}</div></td>'


def slide_text(row):
    total = row["slide_total_mm"]
    if total < 0.3:
        return '<span class="zero">–</span>'
    part, value, word = max(row["slide_mm"], key=lambda item: abs(item[1]))
    return f'{total:.1f} mm <small style="color:var(--muted)">mostly {esc(word)}</small>'


def breakdown_section(result):
    rows = {row["bone"]: row for row in result["breakdown"]}
    spine = [rows[n] for n in SPINE_TOP_DOWN if n in rows]
    ribs = [r for r in result["breakdown"] if r["kind"] == "rib"]
    others = [r for r in result["breakdown"] if r["kind"] == "other"]
    scale = max([abs(v) for r in spine for _p, v, _w in r["parts"]] + [5.0])
    out = ['<section id="breakdown"><div class="eyebrow">1 · Joint breakdown</div><h2>What each joint has to do, in body directions</h2>',
           '<p class="lead">Every joint’s turn split into its three parts, measured against the bone it sits on. '
           'The dashed ticks mark a typical one-way range for that joint, so a bar that reaches past them asks for more than the joint usually gives.</p>',
           '<div class="legend"><span><span class="sw"></span>forward · to the left · up</span><span><span class="sw n"></span>back · to the right · down</span>'
           '<span><span class="tick"></span>typical range</span><span><span class="pill">60%</span> share of the typical range, shown from 50% up</span></div>',
           '<h3>Spine, top to bottom</h3><div class="scroll"><table><thead><tr><th>Joint</th><th>Bend</th><th>Side-bend</th><th>Twist</th><th>Slide</th><th class="num">Whole turn</th></tr></thead><tbody>']
    for row in spine:
        cells = "".join(part_cell(p, v, w, s, lim, scale, row["label"]) for (p, v, w), s, lim in zip(row["parts"], row["share"], row["range"]))
        out.append(f'<tr><td class="name">{esc(row["label"])}</td>{cells}<td>{slide_text(row)}</td><td class="num">{row["degrees"]:.1f}°</td></tr>')
    out.append("</tbody></table></div>")
    if ribs:
        rib_scale = max([abs(v) for r in ribs for _p, v, _w in r["parts"]] + [5.0])
        by = {r["bone"]: r for r in ribs}
        out.append('<h3>Ribs, each against its own vertebra</h3>'
                   '<p class="note">Pump handle lifts the front end, bucket handle lifts the side, flare opens the rib outward. '
                   '“On its hinge” is how much of the turn is about the rib’s own neck (the swing a rib makes when you breathe); the rest is a turn the joint does not normally make.</p>'
                   '<div class="scroll"><table><thead><tr><th>Rib</th><th>Pump handle</th><th>Bucket handle</th><th>Flare</th><th class="num">On its hinge</th><th class="num">Along its length</th><th>Head slides</th><th class="num">Whole turn</th></tr></thead><tbody>')
        for level in range(1, 13):
            for side in ("left", "right"):
                row = by.get(f"rib_{side}_{level}")
                if row is None:
                    continue
                cells = "".join(part_cell(p, v, w, s, lim, rib_scale, row["label"]) for (p, v, w), s, lim in zip(row["parts"], row["share"], row["range"]))
                hinge = row.get("hinge_deg")
                out.append(f'<tr><td class="name">{level} {side}</td>{cells}<td class="num">{num(None if hinge is None else abs(hinge), 1, "°")}</td>'
                           f'<td class="num">{num(abs(row.get("along_deg") or 0.0), 1, "°")}</td><td>{slide_text(row)}</td><td class="num">{row["degrees"]:.1f}°</td></tr>')
        out.append("</tbody></table></div>")
    if others:
        other_scale = max([abs(v) for r in others for _p, v, _w in r["parts"]] + [5.0])
        out.append('<details><summary>Pelvis, shoulder girdle, limbs and head</summary><div class="scroll"><table><thead><tr><th>Joint</th><th>Nod</th><th>Tilt</th><th>Turn</th><th>Slide</th><th class="num">Whole turn</th></tr></thead><tbody>')
        for row in sorted(others, key=lambda r: -r["degrees"]):
            cells = "".join(part_cell(p, v, w, s, lim, other_scale, row["label"]) for (p, v, w), s, lim in zip(row["parts"], row["share"], row["range"]))
            out.append(f'<tr><td class="name">{esc(row["label"])}</td>{cells}<td>{slide_text(row)}</td><td class="num">{row["degrees"]:.1f}°</td></tr>')
        out.append('</tbody></table></div><p class="note">Nod, tilt and turn describe the bone as if it were a head: nod forward tips its top forward, tilt left tips its top to the left, turn left swings its front to the left.</p></details>')
    turn, shift = result["pelvis"]["turn_deg"], result["pelvis"]["shift_mm"]
    out.append(f'<p class="note">The pelvis itself moves {sum(c * c for c in shift) ** 0.5:.0f} mm and turns {sum(c * c for c in turn) ** 0.5:.1f}° in space between the two poses; that is taken out of everything above.</p></section>')
    return "".join(out)


def key_section(result):
    key = result["key"]
    rows = key["rows"]
    if not rows:
        return ""
    start = key["start_mm"]
    count, share = mm.key_summary(rows)
    block = rows[-1] if rows[-1].get("members") else None
    single = [row for row in rows if not row.get("members")]
    lead = (f'Starting from {esc(result["from"])}, one joint at a time is given its full change, always the one that brings the trunk closest to {esc(result["to"])}. '
            f'Everything above a joint rides along. The first <b>{count}</b> joints cover {share * 100:.0f}% of the distance (average {start:.1f} mm per bone at the start).')
    if block and single:
        lead += (f' One joint at a time gets no further than {single[-1]["explained"] * 100:.0f}%: the rest only comes when {len(block["members"])} joints move together, '
                 'because their turns cancel each other out and each one alone would carry the bones above it away from the target.')
    out = ['<section id="key"><div class="eyebrow">3 · Key joints</div><h2>The few joints that do most of the work</h2>', f'<p class="lead">{lead}</p>',
           '<div class="scroll"><table><thead><tr><th class="num">#</th><th>Joint</th><th>Covered so far</th><th class="num">Covered</th><th class="num">Still off</th><th class="num">Its turn</th><th class="num">Alone it removes</th></tr></thead><tbody>']
    previous = 0.0
    shown = single if len(single) <= 24 else single[:20]
    for i, row in enumerate(shown + ([block] if block else [])):
        if row is block and len(single) > len(shown):
            previous = max(0.0, min(1.0, single[-1]["explained"]))
            out.append(f'<tr><td class="num"></td><td class="muted" colspan="6">{len(single) - len(shown)} more steps add {(previous - shown[-1]["explained"]) * 100:.0f} points between them</td></tr>')
        e = max(0.0, min(1.0, row["explained"]))
        bar = f'<div class="cum" tabindex="0" data-tip="{esc(row["label"])} adds {(e - previous) * 100:.0f} points; {row["left_mm"]:.1f} mm still off"><i style="width:{e * 100:.1f}%"></i><i class="step" style="width:{previous * 100:.1f}%"></i></div>'
        if row is block:
            out.append(f'<tr><td class="num"></td><td class="name">{esc(row["label"])}<div class="muted members">{esc(", ".join(row["members"]))}</div></td><td>{bar}</td><td class="num">{e * 100:.0f}%</td>'
                       f'<td class="num">{row["left_mm"]:.1f} mm</td><td class="num">up to {row["degrees"]:.1f}°</td><td class="num">–</td></tr>')
        else:
            out.append(f'<tr><td class="num">{i + 1}</td><td class="name">{esc(row["label"])}</td><td>{bar}</td><td class="num">{e * 100:.0f}%</td><td class="num">{row["left_mm"]:.1f} mm</td>'
                       f'<td class="num">{row["degrees"]:.1f}°</td><td class="num">{key["solo"].get(row["bone"], 0.0):.1f} mm</td></tr>')
        previous = e
    out.append('</tbody></table></div><p class="note">The dark part of each bar is what the joints above it in the list had already covered. '
               'A joint low in the spine scores high because it carries everything above it; a big turn of a single rib moves only that rib.</p></section>')
    return "".join(out)


def profile_svg(levels_a, levels_b, key, title, name_a, name_b, unit="°"):
    names = [lv["bone"] for lv in levels_a][::-1]  # top first
    a = {lv["bone"]: lv[key] for lv in levels_a}
    b = {lv["bone"]: lv[key] for lv in levels_b}
    values = [v for v in list(a.values()) + list(b.values())]
    span = max(max(abs(v) for v in values), 1.0) * 1.1
    row, top, left, width = 15, 34, 44, 250
    height = top + row * len(names) + 26
    def x(v):
        return left + (v + span) / (2 * span) * (width - left - 12)
    parts = [f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" aria-label="{esc(title)} per vertebra"><text class="ttl" x="{left}" y="14">{esc(title)}</text>',
             f'<line class="zeroline" x1="{x(0):.1f}" y1="{top - 6}" x2="{x(0):.1f}" y2="{height - 22}"/>']
    for value in (-span / 1.1, span / 1.1):
        parts.append(f'<line class="axis" x1="{x(value):.1f}" y1="{top - 6}" x2="{x(value):.1f}" y2="{height - 22}"/>'
                     f'<text x="{x(value):.1f}" y="{height - 8}" text-anchor="middle">{value:+.0f}{unit}</text>')
    parts.append(f'<text x="{x(0):.1f}" y="{height - 8}" text-anchor="middle">0</text>')
    for series, cls in ((a, "a"), (b, "b")):
        pts = " ".join(f"{x(series[n]):.1f},{top + i * row:.1f}" for i, n in enumerate(names) if n in series)
        parts.append(f'<polyline class="{cls}" points="{pts}"/>')
    for i, n in enumerate(names):
        y = top + i * row
        parts.append(f'<text x="{left - 8}" y="{y + 3.5}" text-anchor="end">{esc(mm.short(n))}</text>')
        for series, cls, label in ((a, "a", name_a), (b, "b", name_b)):
            if n in series:
                parts.append(f'<circle class="{cls}" cx="{x(series[n]):.1f}" cy="{y}" r="3.5" tabindex="0" data-tip="{esc(mm.short(n))}, {esc(label)}: {series[n]:+.1f}{unit}"/>')
    parts.append("</svg>")
    return "".join(parts)


POSTURE_ROWS = (
    ("kyphosis_T4_T12", "Upper-back curve (kyphosis) T4 to T12", "°", 1),
    ("kyphosis_T1_T12", "Upper-back curve T1 to T12", "°", 1),
    ("lordosis_L1_S1", "Low-back curve (lordosis) L1 to the sacrum", "°", 1),
    ("lordosis_L1_L5", "Low-back curve L1 to L5", "°", 1),
    ("c7_left_mm", "C7 over the sacrum, sideways (+ left)", " mm", 0),
    ("c7_forward_mm", "C7 over the sacrum, forward", " mm", 0),
    ("height_mm", "Height of C7 above the sacrum", " mm", 0),
    ("length_mm", "Length along the spine, L5 to the top", " mm", 0),
)


def curve_text(curves):
    if not curves:
        return "none of 5° or more"
    return "; ".join(f'{c["cobb"]:.0f}° {mm.short(c["bottom"])}–{mm.short(c["top"])}, bulging {c["convex"]}, apex {mm.short(c["apex"])}' for c in curves)


def posture_section(result):
    pa, pb = result["posture"]["from"], result["posture"]["to"]
    name_a, name_b = result["from"], result["to"]
    out = ['<section id="posture"><div class="eyebrow">6 · Posture numbers</div><h2>The shape of the spine, before and after</h2>',
           '<p class="lead">The usual clinical measures, all taken relative to the pelvis so that lying down or standing does not change them.</p>',
           f'<div class="scroll"><table><thead><tr><th>Measure</th><th class="num">{esc(name_a)}</th><th class="num">{esc(name_b)}</th><th class="num">Change</th></tr></thead><tbody>']
    out.append(f'<tr><td class="name">Sideways curves</td><td colspan="3" style="white-space:normal">{esc(name_a)}: {esc(curve_text(pa["curves"]))}<br>{esc(name_b)}: {esc(curve_text(pb["curves"]))}</td></tr>')
    for key, label, unit, digits in POSTURE_ROWS:
        va, vb = pa.get(key), pb.get(key)
        if va is None or vb is None:
            continue
        out.append(f'<tr><td class="name">{label}</td><td class="num">{va:.{digits}f}{unit}</td><td class="num">{vb:.{digits}f}{unit}</td><td class="num">{vb - va:+.{digits}f}{unit}</td></tr>')
    for key, label in (("max_turn", "Most turned vertebra (+ left)"), ("rib_hump_max", "Largest rib hump (+ left ribs further back)")):
        if pa.get(key) and pb.get(key):
            def show(item):
                where = mm.short(item[0]) if isinstance(item[0], str) else f"ribs {item[0]}"
                return f"{item[1]:+.1f}° at {where}"
            out.append(f'<tr><td class="name">{label}</td><td class="num">{esc(show(pa[key]))}</td><td class="num">{esc(show(pb[key]))}</td><td class="num"></td></tr>')
    out.append("</tbody></table></div>")
    out.append(f'<div class="legend"><span><span class="sw g"></span>{esc(name_a)}</span><span><span class="sw a"></span>{esc(name_b)}</span></div><div class="grid2">')
    for key, title in (("lean_side", "Leans sideways (+ left)"), ("lean_forward", "Leans forward (+)"), ("turned", "Turned (+ left)")):
        out.append(f'<div class="card">{profile_svg(pa["levels"], pb["levels"], key, title, name_a, name_b)}</div>')
    out.append(f'<div class="card">{profile_svg(pa["levels"], pb["levels"], "left_mm", "Sits off-centre (+ left)", name_a, name_b, " mm")}</div>')
    out.append("</div>")
    if pa.get("rib_hump") and pb.get("rib_hump"):
        hb = {h["level"]: h for h in pb["rib_hump"]}
        scale = max([abs(h["deg"]) for h in pa["rib_hump"] + pb["rib_hump"]] + [3.0])
        out.append(f'<details><summary>Rib hump per rib pair</summary><div class="scroll"><table><thead><tr><th>Ribs</th><th>{esc(name_a)}</th><th>{esc(name_b)}</th><th class="num">Change</th></tr></thead><tbody>')
        for h in pa["rib_hump"]:
            other = hb.get(h["level"])
            if other is None:
                continue
            def cell(v, who, level=h["level"]):
                side = "left" if v >= 0 else "right"
                tip = f"ribs {level}, {who}: {abs(v):.1f}° {side} further back"
                return f'<td><div class="cell">{diverging(v, scale, tip)}<span class="val">{abs(v):.1f}° <small>{side}</small></span></div></td>'
            out.append(f'<tr><td class="name">{h["level"]}</td>{cell(h["deg"], name_a)}{cell(other["deg"], name_b)}<td class="num">{other["deg"] - h["deg"]:+.1f}°</td></tr>')
        out.append('</tbody></table></div><p class="note">The angle, seen from above, of the line through the rearmost point of the left and right rib of a pair. Zero means both sides sit equally far back.</p></details>')
    others = result.get("posture_all") or {}
    if len(others) > 1:
        out.append('<details><summary>The same numbers for every saved target</summary><div class="scroll"><table><thead><tr><th>Measure</th>' + f'<th class="num">{esc(name_a)}</th>' +
                   "".join(f'<th class="num">{esc(n)}</th>' for n in others) + "</tr></thead><tbody>")
        out.append('<tr><td class="name">Largest sideways curve</td>' + "".join(f'<td class="num">{max([c["cobb"] for c in p["curves"]] or [0.0]):.0f}°</td>' for p in [pa] + list(others.values())) + "</tr>")
        for key, label, unit, digits in POSTURE_ROWS:
            if pa.get(key) is None:
                continue
            out.append(f'<tr><td class="name">{label}</td>' + "".join("<td class=\"num\">" + (f"{p[key]:.{digits}f}{unit}" if p.get(key) is not None else "–") + "</td>" for p in [pa] + list(others.values())) + "</tr>")
        out.append("</tbody></table></div></details>")
    how = "taken from the discs, so they compare with X-ray angles" if result.get("measured_ups") else "taken along the line of the vertebra centres, so they read lower than angles measured on end plates in an X-ray"
    out.append(f'<p class="note">Curve angles here are {how}. The change between the poses is exact either way, because each vertebra carries its own axes with it.</p></section>')
    return "".join(out)


def agreement_section(result):
    rows = result.get("agreement") or []
    if not rows:
        return ""
    names = result["targets"]
    shared = sorted((r for r in rows if r["verdict"] == "all"), key=lambda r: -abs(r["mean"]))
    split = sorted((r for r in rows if r["verdict"] == "depends"), key=lambda r: -r["spread"])
    scale = max([max(abs(r["low"]), abs(r["high"])) for r in rows] + [5.0])

    def table(items, limit):
        out = ['<div class="scroll"><table><thead><tr><th>Joint</th><th>Part</th><th>Across the targets</th><th class="num">Average</th><th class="num">Lowest</th><th class="num">Highest</th></tr></thead><tbody>']
        for r in items[:limit]:
            lo, hi, mean = (50 + r["low"] / scale * 50), (50 + r["high"] / scale * 50), (50 + r["mean"] / scale * 50)
            tip = f'{r["label"]}, {mm.PART_TITLES.get(r["part"], r["part"])}: ' + ", ".join(f"{n} {v:+.1f}°" for n, v in r["values"].items())
            bar = f'<div class="range" tabindex="0" data-tip="{esc(tip)}"><i style="left:{lo:.1f}%;width:{max(hi - lo, 0.6):.1f}%"></i><b style="left:{mean:.1f}%"></b></div>'
            out.append(f'<tr><td class="name">{esc(r["label"])}</td><td>{esc(mm.PART_TITLES.get(r["part"], r["part"]))} <small style="color:var(--muted)">{esc(r["word"])}</small></td><td>{bar}</td>'
                       f'<td class="num">{abs(r["mean"]):.1f}°</td><td class="num">{r["low"]:+.1f}°</td><td class="num">{r["high"]:+.1f}°</td></tr>')
        out.append("</tbody></table></div>")
        return "".join(out)

    out = ['<section id="agreement"><div class="eyebrow">7 · Across the targets</div><h2>What every target asks for, and where they differ</h2>',
           f'<p class="lead">The breakdown repeated for {len(names)} saved targets ({esc(", ".join(names))}). '
           f'<b>{len(shared)}</b> joint movements are needed whichever target you choose; <b>{len(split)}</b> depend on the choice.</p>']
    if shared:
        out.append("<h3>Needed for every target</h3>" + table(shared, 30))
    if split:
        out.append("<h3>Depends on the target</h3>" + table(split, 30))
    out.append('<p class="note">The grey bar runs from the lowest to the highest target, the mark is the average. Signs follow the breakdown: + is forward, to the left, or up.</p></section>')
    return "".join(out)


def muscle_section(result):
    table = [e for e in (result.get("muscles") or []) if e["size"] >= 0.005]
    if not table and not result.get("ligaments"):
        return ""
    scale = min(max([e["size"] for e in table] + [0.05]), 0.4)
    out = ['<section id="muscles"><div class="eyebrow">5 · Muscles</div><h2>Which muscles must shorten, and which must let go</h2>',
           f'<p class="lead">The length of every muscle string in {esc(result["from"])} and in {esc(result["to"])}. A muscle that ends up shorter can help pull the body there; one that ends up longer has to give way.</p>',
           '<div class="legend"><span><span class="sw"></span>shorter (can pull)</span><span><span class="sw n"></span>longer (must let go)</span></div>']
    if table:
        out.append('<div class="scroll"><table><thead><tr><th>Muscle</th><th>Left</th><th>Right</th><th class="num">Left minus right</th></tr></thead><tbody>')

        def cell(entry, side, name):
            if entry is None:
                return "<td></td>"
            v = entry["change"]
            word = "shorter" if v < 0 else "longer"
            tip = f'{name} {side}: {abs(v) * 100:.1f}% {word} ({entry["change_mm"]:+.1f} mm of {entry["length_mm"]:.0f} mm), {entry["strings"]} strings, the most changed {entry["most"] * 100:+.0f}%'
            return f'<td><div class="cell">{diverging(-v, scale, tip)}<span class="val">{abs(v) * 100:.1f}% <small>{word}, {entry["change_mm"]:+.1f} mm</small></span></div></td>'

        for e in table[:60]:
            name = e["muscle"].replace("_", " ")
            left, right = e.get("left"), e.get("right")
            if left is None and right is None and e.get("middle") is not None:
                left = e["middle"]
            gap = f'{e["gap"] * 100:+.1f} pts' if "gap" in e else ""
            out.append(f'<tr><td class="name">{esc(name)}</td>{cell(left, "left", name)}{cell(right, "right", name)}<td class="num">{gap}</td></tr>')
        out.append("</tbody></table></div>")
    ligaments = [r for r in (result.get("ligaments") or []) if abs(r["change"]) >= 0.03][:20]
    if ligaments:
        out.append('<details><summary>Ligaments and disc fibres that change most</summary><div class="scroll"><table><thead><tr><th>String</th><th class="num">Change</th><th class="num">mm</th><th class="num">Length</th></tr></thead><tbody>')
        for r in ligaments:
            out.append(f'<tr><td class="name">{esc(r["name"])}</td><td class="num">{r["change"] * 100:+.0f}%</td><td class="num">{r["change_mm"]:+.1f}</td><td class="num">{r["a_mm"]:.0f} mm</td></tr>')
        out.append('</tbody></table></div><p class="note">A ligament that gets much longer resists the move; one that gets shorter goes slack.</p></details>')
    out.append('<p class="note">Lengths follow the strings drawn in the rig, so a muscle whose tendon end was guessed is only as good as that guess. This is geometry only: it says which muscles are placed to help, not how hard they would have to work.</p></section>')
    return "".join(out)


def gaps_section(result):
    rows = result.get("gaps") or []
    if not rows:
        return ""
    spine = [r for r in rows if r["bone"] in mm.SPINE and r["other"] in mm.SPINE]
    spine.sort(key=lambda r: -mm.SPINE.index(r["bone"]))
    others = [r for r in rows if r not in spine][:24]
    scale = max([abs(r[k]) for r in spine for k in ("left", "right", "front", "back") if r.get(k) is not None] + [1.5])

    def cell(value, where, label):
        if value is None:
            return "<td></td>"
        word = "opens" if value >= 0 else "closes"
        return f'<td><div class="cell">{diverging(-value, scale, f"{label}, {where}: {word} {abs(value):.1f} mm")}<span class="val">{abs(value):.1f} mm <small>{word}</small></span></div></td>'

    out = ['<section id="gaps"><div class="eyebrow">8 · Joint gaps</div><h2>Where the joints open and close</h2>',
           '<p class="lead">How much the space between facing bone surfaces changes. For the disc spaces the four sides are shown apart, so a wedge reads directly: left closes, right opens.</p>',
           '<div class="legend"><span><span class="sw"></span>closes</span><span><span class="sw n"></span>opens</span></div>']
    if spine:
        out.append('<h3>Disc spaces and facets, top to bottom</h3><div class="scroll"><table><thead><tr><th>Between</th><th>Left side</th><th>Right side</th><th>Front</th><th>Back</th><th class="num">Overall</th></tr></thead><tbody>')
        for r in spine:
            out.append(f'<tr><td class="name">{esc(r["label"])}</td>' + "".join(cell(r.get(k), k, r["label"]) for k in ("left", "right", "front", "back")) + f'<td class="num">{r["all"]:+.1f} mm</td></tr>')
        out.append("</tbody></table></div>")
    if others:
        out.append('<h3>Other joints and rib spaces that change most</h3><div class="scroll"><table><thead><tr><th>Between</th><th class="num">Closes most</th><th class="num">Opens most</th><th class="num">Overall</th></tr></thead><tbody>')
        for r in others:
            out.append(f'<tr><td class="name">{esc(r["label"])}</td><td class="num">{min(r["most_closed"], 0.0):.1f} mm</td><td class="num">{max(r["most_open"], 0.0):+.1f} mm</td><td class="num">{r["all"]:+.1f} mm</td></tr>')
        out.append("</tbody></table></div>")
    out.append('<p class="note">Measured between the bone surfaces of the two poses, wherever a neighbouring bone lies within reach in the first pose. A negative gap means the surfaces would overlap. Turn on Joint Gap Map in Blender to see it on the bones.</p></section>')
    return "".join(out)


def followers_section(result):
    followers = result.get("followers")
    if not followers:
        return ""
    out = ['<section id="followers"><div class="eyebrow">4 · Leaders and followers</div><h2>What comes along for free</h2>'
           '<p class="lead">In each test only one group of bones was walked onto the target and held there; the solver then let everything else settle through discs, ligaments and joint stops, '
           'with no muscle pulling. “Arrived” is how much of a group’s needed travel happened by itself. Being carried along by the held bones counts as arriving, '
           'so the last column asks the stricter question: how many degrees the group’s own joints still have to turn.</p>'
           '<p class="note">In the rig a bone that nothing pulls stays where it is (no gravity, no muscle tone), so this shows what the passive tissue drags along, not what the living body would do.</p>']
    for test in followers:
        out.append(f'<h3>Held on the target: {esc(test["title"])}</h3><div class="scroll"><table><thead><tr><th>Group that was left free</th><th>Arrived by itself</th>'
                   '<th class="num">Arrived</th><th class="num">Needed</th><th class="num">Still off</th><th class="num">Own joint turns: needed, then left</th></tr></thead><tbody>')
        for g in test["groups"]:
            e = max(0.0, min(1.0, g["arrived"]))
            turns = f'{g["turn_needed_deg"]:.0f}°, then {g["turn_left_deg"]:.0f}°' if "turn_needed_deg" in g else ""
            out.append(f'<tr><td class="name">{esc(g["group"])}</td><td><div class="cum" tabindex="0" data-tip="{esc(g["group"])}: {g["arrived"] * 100:.0f}% arrived"><i style="width:{e * 100:.1f}%"></i></div></td>'
                       f'<td class="num">{g["arrived"] * 100:.0f}%</td><td class="num">{g["needed_mm"]:.1f} mm</td><td class="num">{g["left_mm"]:.1f} mm</td><td class="num">{turns}</td></tr>')
        out.append("</tbody></table></div>")
        if test.get("note"):
            out.append(f'<p class="note">{esc(test["note"])}</p>')
    out.append("</section>")
    return "".join(out)


def fit_section(result):
    fit = result.get("fit")
    if not fit:
        return ""
    out = ['<section id="fit"><div class="eyebrow">5b · Muscle recipe</div><h2>The contractions that get closest</h2>'
           f'<p class="lead">{esc(fit.get("lead", ""))}</p>'
           '<div class="scroll"><table><thead><tr><th>Muscle</th><th>Contraction</th><th class="num">Level</th></tr></thead><tbody>']
    for row in fit["muscles"]:
        out.append(f'<tr><td class="name">{esc(row["muscle"].replace("_", " "))}</td><td><div class="cum" tabindex="0" data-tip="{esc(row["muscle"].replace("_", " "))}: {row["level"] * 100:.0f}% contracted"><i style="width:{row["level"] * 100:.1f}%"></i></div></td><td class="num">{row["level"] * 100:.0f}%</td></tr>')
    out.append("</tbody></table></div>")
    if fit.get("groups"):
        out.append('<h3>How close each region gets</h3><div class="scroll"><table><thead><tr><th>Region</th><th>Arrived</th><th class="num">Needed</th><th class="num">Still off</th></tr></thead><tbody>')
        for row in fit["groups"]:
            e = max(0.0, min(1.0, 1.0 - row["left_mm"] / row["needed_mm"])) if row["needed_mm"] > 1e-9 else 0.0
            out.append(f'<tr><td class="name">{esc(row["group"])}</td><td><div class="cum" tabindex="0" data-tip="{esc(row["group"])}: {e * 100:.0f}% arrived"><i style="width:{e * 100:.1f}%"></i></div></td>'
                       f'<td class="num">{row["needed_mm"]:.1f} mm</td><td class="num">{row["left_mm"]:.1f} mm</td></tr>')
        out.append("</tbody></table></div>")
    if fit.get("left"):
        out.append('<h3>What the muscles cannot do</h3><p class="note">The bones that are still furthest from the target with the recipe held.</p>'
                   '<div class="scroll"><table><thead><tr><th>Bone</th><th class="num">Needed</th><th class="num">Still off</th></tr></thead><tbody>')
        for row in fit["left"]:
            out.append(f'<tr><td class="name">{esc(mm.short(row["bone"]))}</td><td class="num">{row["needed_mm"]:.1f} mm</td><td class="num">{row["left_mm"]:.1f} mm</td></tr>')
        out.append("</tbody></table></div>")
    if fit.get("note"):
        out.append(f'<p class="note">{esc(fit["note"])}</p>')
    out.append("</section>")
    return "".join(out)


def facts(result):
    rows = result["breakdown"]
    items = []
    spine = [r for r in rows if r["kind"] == "spine"]
    if spine:
        top = max(spine, key=lambda r: r["degrees"])
        part = max(top["parts"], key=lambda p: abs(p[1]))
        items.append((f'{top["degrees"]:.1f}°', f'largest spine joint turn: {top["label"]}, mostly {mm.PART_TITLES[part[0]]} {part[2]}'))
    over = [(r, s) for r in rows for s in r["share"] if s is not None and s >= 1.0]
    items.append((str(len({r["bone"] for r, _s in over})), "joints asked to go past their typical range"))
    key = result["key"]["rows"]
    if key:
        count, share = mm.key_summary(key)
        items.append((str(count), f'joints cover {share * 100:.0f}% of the change, led by {key[0]["label"]}'))
    ca, cb = result["posture"]["from"]["curves"], result["posture"]["to"]["curves"]
    if ca:
        items.append((f'{max(c["cobb"] for c in ca):.0f}° → {max([c["cobb"] for c in cb] or [0.0]):.0f}°', "largest sideways curve"))
    muscles = result.get("muscles") or []
    if muscles:
        m = muscles[0]
        side = max((k for k in ("left", "right", "middle") if k in m), key=lambda k: abs(m[k]["change"]))
        v = m[side]["change"]
        items.append((f'{abs(v) * 100:.0f}%', f'{m["muscle"].replace("_", " ")} {side if side != "middle" else ""} gets {"shorter" if v < 0 else "longer"}, the most of any muscle'))
    return '<div class="facts">' + "".join(f'<div class="fact"><b>{esc(big)}</b><span>{esc(small)}</span></div>' for big, small in items) + "</div>"


def build_html(result, standalone=True):
    """The whole page. standalone=False leaves out the document shell (for hosts that add their own)."""
    body = ['<title>Movement Report</title><meta name="claude:viewport-fit-sides" content="cover">',
            '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;600&family=Space+Grotesk:wght@500;600&display=swap">',
            f"<style>{CSS}</style>", '<div class="wrap">',
            '<header class="top"><div class="eyebrow">Movement report · CT spine and rib rig</div>'
            f'<h1 class="poses"><span>{esc(result["from"])}</span><span class="arrow">to</span><span class="to">{esc(result["to"])}</span></h1>'
            '<p class="lead">What has to move, where, in which direction and by how much to get from the first pose to the second. '
            'Bones are measured joint by joint against the bone they sit on, with the pelvis as the fixed base.</p></header>',
            facts(result), breakdown_section(result), key_section(result), followers_section(result), muscle_section(result), fit_section(result), posture_section(result), agreement_section(result), gaps_section(result),
            f'<footer>{esc(result.get("source") or "")} {("· exported " + esc(result["saved"])) if result.get("saved") else ""}<br>'
            'Typical ranges are representative values after White and Panjabi (spine) and a full breath’s swing of about 12° (ribs). They are a yardstick, not a limit of this body. '
            'The mixer, the gap map and the key-joint slider live in Blender, in the Movement box of the Play tab.</footer>',
            '</div><div id="tip" hidden></div>', f"<script>{JS}</script>"]
    page = "".join(body)
    if standalone:
        return '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"></head><body>' + page + "</body></html>"
    return page


def build_from_json(text, standalone=True):
    return build_html(json.loads(text), standalone)
