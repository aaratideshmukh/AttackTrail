"""A single self-contained HTML dashboard for a run folder: no server, no internet.

It reads what `gnn` and `story` wrote (report.txt, history.json, top_alerts.csv,
<name>.json, <name>_judged.csv) and embeds it in one page that opens in any browser.
Every label from the logs is inserted as text (never as HTML), because file names and
command lines in audit logs are attacker-controlled.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd


def _metrics(report: str) -> dict:
    m = {}
    for key, pat in [("auc", r"ROC AUC\s+([\d.]+)"), ("ap", r"Average precision\s+([\d.]+)"),
                     ("random_ap", r"random-ranking AP would be ([\d.]+)"),
                     ("n_nodes", r"ranked ([\d,]+) nodes"), ("n_attack", r", (\d+) of them attack")]:
        hit = re.search(pat, report)
        if hit:
            m[key] = float(hit.group(1).replace(",", ""))
    m["recall"] = {k.replace(",", ""): float(v) for k, v in
                   re.findall(r"recall@([\d,]+)\s+([\d.]+)%", report)}
    per = []
    for line in report.splitlines():
        hit = re.match(r"\s*(.+?)\s{2,}(\d+)\s+([\d.]+)\s+([\d.]+)\s*$", line)
        if hit:
            per.append({"attack": hit.group(1).strip(), "nodes": int(hit.group(2)),
                        "best": float(hit.group(3)), "median": float(hit.group(4))})
    m["per_attack"] = per
    return m


def collect(run: Path, name: str = "stories", top: int = 25) -> dict:
    run = Path(run)
    data: dict = {"run": run.name}
    if (run / "report.txt").exists():
        data["metrics"] = _metrics((run / "report.txt").read_text(encoding="utf-8"))
    if (run / "history.json").exists():
        data["history"] = json.loads((run / "history.json").read_text())["history"]
    if (run / "top_alerts.csv").exists():
        t = pd.read_csv(run / "top_alerts.csv", keep_default_na=False).head(top)
        data["alerts"] = t.to_dict("records")
    if (run / f"{name}.json").exists():
        data["incidents"] = json.loads((run / f"{name}.json").read_text(encoding="utf-8"))
    if (run / f"{name}_judged.csv").exists():
        j = pd.read_csv(run / f"{name}_judged.csv", keep_default_na=False)
        data["judged"] = {int(r["rank"]): {"attack_nodes": int(r["attack_nodes"]),
                                           "purity": float(r["purity"])}
                          for r in j.to_dict("records")}
    return data


def build_html(run: Path, name: str = "stories") -> str:
    blob = json.dumps(collect(run, name)).replace("</", "<\\/")
    return _TEMPLATE.replace("/*DATA*/null", blob)


_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy"
      content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>AttackTrail dashboard</title>
<style>
.viz-root {
  color-scheme: light;
  --surface-0: #f6f6f4; --surface-1: #ffffff;
  --text-primary: #191919; --text-secondary: #666666;
  --grid: #e7e7e7; --border: rgba(11,11,11,0.10);
  --series-1: #257de0; --series-2: #f47230; --series-3: #00b894;
  --critical: #dc3c3d;
}
@media (prefers-color-scheme: dark) {
  .viz-root {
    color-scheme: dark;
    --surface-0: #111111; --surface-1: #191919;
    --text-primary: #efefef; --text-secondary: #9c9c9c;
    --grid: #303030; --border: rgba(255,255,255,0.10);
    --series-1: #338ced; --series-2: #e76624; --series-3: #00a888;
    --critical: #eb5555;
  }
}
* { box-sizing: border-box; }
body { margin: 0; }
.viz-root { background: var(--surface-0); color: var(--text-primary); min-height: 100vh;
  font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; padding: 24px 28px 48px; }
h1 { font-size: 22px; margin: 0 0 2px; }
h2 { font-size: 15px; margin: 0 0 10px; }
.sub, .muted { color: var(--text-secondary); }
.card { background: var(--surface-1); border: 1px solid var(--border); border-radius: 10px;
  padding: 16px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap: 12px;
  margin: 18px 0; }
.tile .v { font-size: 28px; font-weight: 650; font-variant-numeric: tabular-nums; }
.tile .k { color: var(--text-secondary); font-size: 12.5px; }
.bar { display: flex; gap: 12px; align-items: center; margin-bottom: 12px; flex-wrap: wrap; }
.main { display: grid; grid-template-columns: 300px 1fr; gap: 12px; }
@media (max-width: 900px) { .main { grid-template-columns: 1fr; } }
.list { max-height: 640px; overflow: auto; padding: 6px; }
.inc { display: block; width: 100%; text-align: left; background: none; color: inherit;
  border: 1px solid transparent; border-radius: 8px; padding: 8px 10px; cursor: pointer;
  font: inherit; }
.inc:hover { background: var(--surface-0); }
.inc[aria-selected="true"] { border-color: var(--series-1); background: var(--surface-0); }
.inc .t { font-weight: 600; }
.inc .m { color: var(--text-secondary); font-size: 12.5px; }
.badge { display: inline-block; font-size: 11.5px; padding: 0 6px; border-radius: 9px;
  border: 1px solid var(--border); color: var(--text-secondary); margin-left: 4px; }
.badge.hit { border-color: var(--critical); color: var(--text-primary); }
.badge.hit::before { content: "\25B2 "; color: var(--critical); }
svg text { fill: var(--text-primary); font-size: 11px; }
.graph { width: 100%; height: 420px; display: block; }
.legend { display: flex; gap: 16px; flex-wrap: wrap; font-size: 12.5px;
  color: var(--text-secondary); margin: 6px 0 10px; }
.legend span { display: inline-flex; gap: 6px; align-items: center; }
table { border-collapse: collapse; width: 100%; font-size: 12.5px; }
th { text-align: left; color: var(--text-secondary); font-weight: 500;
  border-bottom: 1px solid var(--grid); padding: 4px 8px; }
td { border-bottom: 1px solid var(--grid); padding: 4px 8px; vertical-align: top; }
td.mono, .mono { font-family: ui-monospace, Consolas, monospace; }
td.num { text-align: right; font-variant-numeric: tabular-nums; }
.scroll { max-height: 360px; overflow: auto; }
.two { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-top: 12px; }
@media (max-width: 900px) { .two { grid-template-columns: 1fr; } }
#tip { position: fixed; pointer-events: none; background: var(--surface-1);
  border: 1px solid var(--border); border-radius: 8px; padding: 6px 9px; font-size: 12.5px;
  box-shadow: 0 4px 14px rgba(0,0,0,.15); display: none; max-width: 360px; z-index: 9; }
label.toggle { display: inline-flex; gap: 6px; align-items: center; cursor: pointer; }
.sr-only { position: absolute; width: 1px; height: 1px; overflow: hidden; clip: rect(0 0 0 0); }
.viz-root:not(.show-key) .key-only { display: none !important; }
</style>
</head>
<body>
<div class="viz-root" id="root">
  <h1>AttackTrail</h1>
  <div class="sub">Graph-neural-network attack detection on DARPA Transparent Computing E3
    (CADETS FreeBSD host). Trained on clean days, scored on the attack days.
    <span class="mono" id="runname"></span></div>
  <div class="tiles" id="tiles"></div>

  <div class="bar">
    <label class="toggle"><input type="checkbox" id="key"> Show answer key
      <span class="muted">(DARPA ground truth: used only to judge, never to detect)</span></label>
  </div>

  <div class="main">
    <div class="card list" id="list" role="listbox" aria-label="Incidents"></div>
    <div class="card">
      <h2 id="inc-title">Incident</h2>
      <div class="legend" id="legend"></div>
      <svg class="graph" id="graph" role="img" aria-label="Incident graph"></svg>
      <h2 style="margin-top:12px">Timeline</h2>
      <div class="scroll"><table id="timeline"></table></div>
    </div>
  </div>

  <div class="two">
    <div class="card"><h2>Top alerts</h2><div class="scroll"><table id="alerts"></table></div></div>
    <div class="card"><h2>Training loss</h2><svg id="loss" class="graph" style="height:260px"
         role="img" aria-label="Training and validation loss by epoch"></svg>
      <table id="losstable" class="sr-only" aria-label="Loss by epoch (table view)"></table>
      <h2 style="margin-top:12px">Per attack: rank of its first node</h2>
      <table id="perattack"></table></div>
  </div>
  <div id="tip"></div>
</div>
<script id="data" type="application/json">/*DATA*/null</script>
<script>
"use strict";
const D = JSON.parse(document.getElementById("data").textContent) || {};
const NS = "http://www.w3.org/2000/svg";
const root = document.getElementById("root");
const tip = document.getElementById("tip");
const KIND = { process: "--series-1", file: "--series-2", netflow: "--series-3" };
const css = v => getComputedStyle(root).getPropertyValue(v).trim();

function el(tag, attrs = {}, text) {
  const e = tag.startsWith("svg:") ? document.createElementNS(NS, tag.slice(4))
                                   : document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (text !== undefined) e.textContent = text;   // text only: labels are attacker-controlled
  return e;
}
function showTip(ev, lines) {
  tip.replaceChildren(...lines.map((l, i) => el("div", i ? {} : { style: "font-weight:600" }, l)));
  tip.style.display = "block";
  const x = Math.min(ev.clientX + 14, innerWidth - tip.offsetWidth - 8);
  tip.style.left = x + "px"; tip.style.top = (ev.clientY + 14) + "px";
}
function hideTip() { tip.style.display = "none"; }
const fmt = (x, d = 0) => Number(x).toLocaleString("en-US",
  { minimumFractionDigits: d, maximumFractionDigits: d });

document.getElementById("runname").textContent = D.run ? "Run: " + D.run : "";

// ---- tiles
(function tiles() {
  const m = D.metrics || {}, t = document.getElementById("tiles"), r = m.recall || {};
  const per = m.per_attack || [];
  const items = [
    [m.n_nodes ? fmt(m.n_nodes) : "-", "nodes ranked, " + (m.n_attack || "?") + " of them attack"],
    [m.auc ? fmt(m.auc, 3) : "-", "ROC AUC"],
    [m.ap ? fmt(m.ap, 3) : "-", "average precision" +
      (m.random_ap ? " (" + fmt(m.ap / m.random_ap) + "× random)" : "")],
    [r["1000"] !== undefined ? r["1000"] + "%" : "-", "of attack nodes in the top 1,000"],
    [per.length ? per.filter(p => p.best <= 200).length + " / " + per.length : "-",
     "attacks with a node in the top 200 alerts"],
  ];
  for (const [v, k] of items) {
    const c = el("div", { class: "card tile" });
    c.append(el("div", { class: "v" }, v), el("div", { class: "k" }, k));
    t.append(c);
  }
})();

// ---- legend for the incident graph (shape + colour, so identity is never colour alone)
(function legend() {
  const L = document.getElementById("legend");
  for (const [kind, shape] of [["process", "circle"], ["file", "square"], ["netflow", "diamond"]]) {
    const s = el("svg:svg", { width: 14, height: 14, "aria-hidden": "true" });
    s.append(mark(kind, 7, 7, 5));
    const sp = el("span"); sp.append(s, document.createTextNode(kind)); L.append(sp);
  }
  const s = el("svg:svg", { width: 14, height: 14, "aria-hidden": "true" });
  s.append(el("svg:circle", { cx: 7, cy: 7, r: 5, fill: "none", stroke: css("--text-primary"),
    "stroke-width": 2 }));
  const sp = el("span"); sp.append(s, document.createTextNode("top alert (seed)")); L.append(sp);
  const s2 = el("svg:svg", { width: 14, height: 14, "aria-hidden": "true", class: "key-only" });
  s2.append(el("svg:circle", { cx: 7, cy: 7, r: 5, fill: "none", stroke: css("--critical"),
    "stroke-width": 2, "stroke-dasharray": "2 2" }));
  const sp2 = el("span", { class: "key-only" });
  sp2.append(s2, document.createTextNode("attack node (answer key)")); L.append(sp2);
})();

function mark(kind, x, y, r) {
  const fill = css(KIND[kind] || "--text-secondary");
  if (kind === "file")
    return el("svg:rect", { x: x - r, y: y - r, width: 2 * r, height: 2 * r, rx: 2, fill });
  if (kind === "netflow")
    return el("svg:path", { d: `M${x} ${y - r * 1.25}L${x + r * 1.25} ${y}L${x} ${y + r * 1.25}` +
      `L${x - r * 1.25} ${y}Z`, fill });
  return el("svg:circle", { cx: x, cy: y, r, fill });
}

// ---- incident list
const incs = D.incidents || [], judged = D.judged || {};
const list = document.getElementById("list");
incs.forEach((inc, i) => {
  const b = el("button", { class: "inc", role: "option", "aria-selected": "false" });
  const seeds = inc.nodes.filter(n => n.seed).map(n => n.label || "<" + n.kind + ">");
  const t = el("div", { class: "t" }, "#" + inc.rank + "  " + seeds.slice(0, 2).join(", "));
  const j = judged[inc.rank];
  if (j) {
    const bd = el("span", { class: "badge key-only" + (j.attack_nodes ? " hit" : "") },
      j.attack_nodes ? j.attack_nodes + " attack" : "benign");
    t.append(bd);
  }
  b.append(t, el("div", { class: "m" },
    inc.nodes.filter(n => n.member).length + " nodes · " + inc.start + " → " + inc.end));
  b.addEventListener("click", () => select(i));
  list.append(b);
});
if (!incs.length) list.append(el("div", { class: "muted" }, "No stories found: run `attacktrail story` first."));

function select(i) {
  [...list.children].forEach((c, k) => c.setAttribute && c.setAttribute("aria-selected", k === i));
  const inc = incs[i];
  document.getElementById("inc-title").textContent =
    "Incident #" + inc.rank + " · score " + fmt(inc.score, 1) + " · " + inc.start +
    " → " + inc.end + " UTC";
  drawGraph(inc); drawTimeline(inc);
}

// ---- force layout (small graphs: run to rest synchronously, deterministic start)
function layout(nodes, links, W, H) {
  const P = nodes.map((n, i) => ({ x: W / 2 + Math.cos(i * 2.4) * (40 + 6 * i) * 0.8,
                                   y: H / 2 + Math.sin(i * 2.4) * (40 + 6 * i) * 0.5, vx: 0, vy: 0 }));
  const idx = new Map(nodes.map((n, i) => [n.id, i]));
  const L = links.map(l => [idx.get(l.src), idx.get(l.dst)]).filter(([a, b]) => a !== undefined && b !== undefined);
  for (let it = 0; it < 400; it++) {
    const a = 1 - it / 400;
    for (let i = 0; i < P.length; i++) for (let j = i + 1; j < P.length; j++) {
      let dx = P[j].x - P[i].x, dy = P[j].y - P[i].y, d2 = dx * dx + dy * dy + 0.01;
      const f = Math.min(2400 / d2, 8) * a;
      const d = Math.sqrt(d2); dx /= d; dy /= d;
      P[i].vx -= dx * f; P[i].vy -= dy * f; P[j].vx += dx * f; P[j].vy += dy * f;
    }
    for (const [s, t] of L) {
      const dx = P[t].x - P[s].x, dy = P[t].y - P[s].y, d = Math.hypot(dx, dy) + 0.01;
      const f = (d - 70) * 0.04 * a;
      P[s].vx += dx / d * f; P[s].vy += dy / d * f; P[t].vx -= dx / d * f; P[t].vy -= dy / d * f;
    }
    for (const p of P) {
      p.vx += (W / 2 - p.x) * 0.004 * a; p.vy += (H / 2 - p.y) * 0.006 * a;
      p.x += p.vx; p.y += p.vy; p.vx *= 0.6; p.vy *= 0.6;
    }
  }
  // fit to the box
  const xs = P.map(p => p.x), ys = P.map(p => p.y), pad = 40;
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const s = Math.min((W - 2 * pad) / Math.max(x1 - x0, 1), (H - 2 * pad) / Math.max(y1 - y0, 1), 1.6);
  const cx = (x0 + x1) / 2, cy = (y0 + y1) / 2;
  return P.map(p => ({ x: W / 2 + (p.x - cx) * s, y: H / 2 + (p.y - cy) * s }));
}

function short(s, n = 22) { return s.length > n ? "…" + s.slice(-(n - 1)) : s; }

function drawGraph(inc) {
  const svg = document.getElementById("graph");
  svg.replaceChildren();
  const W = svg.clientWidth || 700, H = svg.clientHeight || 420;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const nodes = inc.nodes, pos = layout(nodes, inc.links, W, H);
  const at = new Map(nodes.map((n, i) => [n.id, i]));
  const defs = el("svg:defs");
  const mk = el("svg:marker", { id: "arr", viewBox: "0 0 10 10", refX: 16, refY: 5,
    markerWidth: 6, markerHeight: 6, orient: "auto-start-reverse" });
  mk.append(el("svg:path", { d: "M0 0L10 5L0 10z", fill: css("--text-secondary") }));
  defs.append(mk); svg.append(defs);
  const maxS = Math.max(...inc.links.map(l => l.score), 1);
  for (const l of inc.links) {
    const a = pos[at.get(l.src)], b = pos[at.get(l.dst)];
    if (!a || !b) continue;
    const g = el("svg:g");
    g.append(el("svg:line", { x1: a.x, y1: a.y, x2: b.x, y2: b.y, stroke: css("--text-secondary"),
      "stroke-opacity": 0.25 + 0.6 * l.score / maxS, "stroke-width": 1.5, "marker-end": "url(#arr)" }));
    // fat invisible hit target
    const hit = el("svg:line", { x1: a.x, y1: a.y, x2: b.x, y2: b.y, stroke: "transparent",
      "stroke-width": 12 });
    const ns = nodes[at.get(l.src)], nd = nodes[at.get(l.dst)];
    hit.addEventListener("mousemove", ev => showTip(ev, [l.event,
      (ns.label || "<" + ns.kind + ">") + " → " + (nd.label || "<" + nd.kind + ">"),
      "surprise " + fmt(l.score, 2) + " (information flows along the arrow)"]));
    hit.addEventListener("mouseleave", hideTip);
    g.append(hit); svg.append(g);
  }
  nodes.forEach((n, i) => {
    const p = pos[i], r = n.seed ? 8 : 6, g = el("svg:g", { tabindex: 0 });
    if (n.attack) g.append(el("svg:circle", { class: "key-only", cx: p.x, cy: p.y, r: r + 6,
      fill: "none", stroke: css("--critical"), "stroke-width": 2, "stroke-dasharray": "3 2" }));
    const m = mark(n.kind, p.x, p.y, r);
    m.setAttribute("stroke", css("--surface-1")); m.setAttribute("stroke-width", 2);
    if (n.seed) { g.append(el("svg:circle", { cx: p.x, cy: p.y, r: r + 3, fill: "none",
      stroke: css("--text-primary"), "stroke-width": 2 })); }
    if (!n.member) m.setAttribute("opacity", 0.45);
    g.append(m);
    if (n.seed || nodes.length <= 14)
      g.append(el("svg:text", { x: p.x + r + 5, y: p.y + 4 }, short(n.label || "<" + n.kind + ">")));
    const lines = [n.label || "<unnamed " + n.kind + ">", n.kind + (n.seed ? " · top alert" : "") +
      (n.member ? "" : " · busy hub, shown as context")];
    g.addEventListener("mousemove", ev => showTip(ev, root.classList.contains("show-key") && n.attack
      ? [...lines, "answer key: " + n.attack] : lines));
    g.addEventListener("mouseleave", hideTip);
    svg.append(g);
  });
}

function drawTimeline(inc) {
  const t = document.getElementById("timeline");
  t.replaceChildren();
  const h = el("tr");
  for (const c of ["time (UTC)", "process", "action", "object", "×"]) h.append(el("th", {}, c));
  t.append(h);
  for (const r of inc.timeline) {
    const tr = el("tr");
    tr.append(el("td", { class: "mono", style: "white-space:nowrap" }, r.time),
      el("td", { class: "mono" }, r.actor),
      el("td", {}, r.action), el("td", { class: "mono" }, r.object),
      el("td", { class: "num" }, r.count > 1 ? fmt(r.count) : ""));
    t.append(tr);
  }
  if (inc.more) { const tr = el("tr"); tr.append(el("td", { colspan: 5, class: "muted" },
    "… " + inc.more + " more actions")); t.append(tr); }
}

// ---- top alerts table
(function alerts() {
  const t = document.getElementById("alerts"), a = D.alerts || [];
  const h = el("tr");
  for (const c of ["#", "node", "kind", "score"]) h.append(el("th", {}, c));
  h.append(el("th", { class: "key-only" }, "attack?"));
  t.append(h);
  a.forEach((r, i) => {
    const tr = el("tr");
    tr.append(el("td", { class: "num" }, i + 1), el("td", { class: "mono" }, r.label || "<unnamed>"),
      el("td", {}, r.kind), el("td", { class: "num" }, fmt(r.score, 2)));
    const atk = r.is_attack === true || r.is_attack === "True";
    tr.append(el("td", { class: "key-only" }, atk ? "▲ yes" : "no"));
    t.append(tr);
  });
})();

// ---- per-attack table
(function perAttack() {
  const t = document.getElementById("perattack"), p = (D.metrics || {}).per_attack || [];
  const h = el("tr");
  for (const c of ["attack", "nodes", "first alert rank", "median rank"]) h.append(el("th", {}, c));
  t.append(h);
  for (const r of p) {
    const tr = el("tr");
    tr.append(el("td", {}, r.attack), el("td", { class: "num" }, r.nodes),
      el("td", { class: "num" }, fmt(r.best, r.best % 1 ? 1 : 0)),
      el("td", { class: "num" }, fmt(r.median, r.median % 1 ? 1 : 0)));
    t.append(tr);
  }
})();

// ---- loss chart: 2 series, legend by direct end labels, crosshair + tooltip
function drawLoss() {
  const svg = document.getElementById("loss"), h = D.history || [];
  svg.replaceChildren();
  if (!h.length) return;
  const W = svg.clientWidth || 500, H = svg.clientHeight || 260;
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const m = { l: 44, r: 92, t: 12, b: 30 };
  const ys = h.flatMap(d => [d.train_loss, d.val_loss]);
  const y0 = 0, y1 = Math.ceil(Math.max(...ys) * 5) / 5;
  const X = e => m.l + (e - 1) / Math.max(h.length - 1, 1) * (W - m.l - m.r);
  const Y = v => H - m.b - (v - y0) / (y1 - y0) * (H - m.t - m.b);
  for (let v = 0; v <= y1 + 1e-9; v += 0.2) {
    svg.append(el("svg:line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), stroke: css("--grid") }));
    svg.append(el("svg:text", { x: m.l - 8, y: Y(v) + 4, "text-anchor": "end",
      style: "fill:var(--text-secondary)" }, v.toFixed(1)));
  }
  h.forEach(d => svg.append(el("svg:text", { x: X(d.epoch), y: H - 10, "text-anchor": "middle",
    style: "fill:var(--text-secondary)" }, "epoch " + d.epoch)));
  const series = [["train_loss", "training", "--series-1"], ["val_loss", "validation", "--series-2"]];
  const last = h[h.length - 1];
  // end labels, pushed at least 14px apart so they never collide
  const ends = series.map(([k]) => Y(last[k]) + 4);
  const lo = ends.indexOf(Math.max(...ends)), hi = 1 - lo;
  if (ends[lo] - ends[hi] < 14) { const mid = (ends[lo] + ends[hi]) / 2;
    ends[lo] = mid + 7; ends[hi] = mid - 7; }
  series.forEach(([k, name, col], i) => {
    svg.append(el("svg:path", { d: h.map((d, j) => (j ? "L" : "M") + X(d.epoch) + " " + Y(d[k])).join(""),
      fill: "none", stroke: css(col), "stroke-width": 2, "stroke-linejoin": "round" }));
    svg.append(el("svg:text", { x: X(last.epoch) + 8, y: ends[i] }, name));
  });
  const cross = el("svg:line", { y1: m.t, y2: H - m.b, stroke: css("--text-secondary"),
    "stroke-dasharray": "3 3", visibility: "hidden" });
  const dots = series.map(([, , col]) => el("svg:circle", { r: 4, fill: css(col),
    stroke: css("--surface-1"), "stroke-width": 2, visibility: "hidden" }));
  svg.append(cross, ...dots);
  const hit = el("svg:rect", { x: m.l, y: m.t, width: W - m.l - m.r, height: H - m.t - m.b,
    fill: "transparent" });
  hit.addEventListener("mousemove", ev => {
    const b = svg.getBoundingClientRect(), x = (ev.clientX - b.left) * W / b.width;
    let best = h[0];
    for (const d of h) if (Math.abs(X(d.epoch) - x) < Math.abs(X(best.epoch) - x)) best = d;
    cross.setAttribute("x1", X(best.epoch)); cross.setAttribute("x2", X(best.epoch));
    cross.setAttribute("visibility", "visible");
    series.forEach(([k], i) => { dots[i].setAttribute("cx", X(best.epoch));
      dots[i].setAttribute("cy", Y(best[k])); dots[i].setAttribute("visibility", "visible"); });
    showTip(ev, ["epoch " + best.epoch, "training " + fmt(best.train_loss, 3),
      "validation " + fmt(best.val_loss, 3), fmt(best.seconds, 0) + " s"]);
  });
  hit.addEventListener("mouseleave", () => { hideTip(); cross.setAttribute("visibility", "hidden");
    dots.forEach(d => d.setAttribute("visibility", "hidden")); });
  svg.append(hit);
  // table view of the same numbers, for screen readers
  const t = document.getElementById("losstable"); t.replaceChildren();
  for (const d of h) { const tr = el("tr");
    tr.append(el("td", {}, d.epoch), el("td", {}, d.train_loss), el("td", {}, d.val_loss)); t.append(tr); }
}

document.getElementById("key").addEventListener("change", e =>
  root.classList.toggle("show-key", e.target.checked));
// deep link: dashboard.html#incident=2&key=1
const hash = new URLSearchParams(location.hash.slice(1));
let current = Math.max(0, incs.findIndex(i => String(i.rank) === hash.get("incident")));
if (hash.get("key") === "1") { document.getElementById("key").checked = true;
  root.classList.add("show-key"); }
function redraw() { drawLoss(); if (incs.length) select(current); }
list.addEventListener("click", () => {
  current = [...list.children].findIndex(c => c.getAttribute("aria-selected") === "true"); });
addEventListener("resize", redraw);
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", redraw);
redraw();
</script>
</body>
</html>
"""
