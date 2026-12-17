"use strict";
const $ = (selector) => document.querySelector(selector);
const main = $("#main");
const esc = (x) =>
  String(x ?? "").replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c],
  );
const fmt = (x) => (x == null ? "—" : x.toLocaleString("ko-KR", { maximumFractionDigits: 4 }));
const pct = (x) => (x > 0 ? "+" : "") + x.toFixed(2) + "%";
const green = "#42e4b1",
  red = "#fa8598",
  amber = "#ffba64",
  blue = "#70aaff",
  purple = "#b09aff";
const colors = { Ticker: green, Sector: blue, ETF: purple, FilingEvent: amber, Reaction: "#66d8ec" };
const paths = {
  graph: "M6 6l12 4M6 6l4 13m8-9-8 9 M6 3a3 3 0 1 0 .01 0 M18 7a3 3 0 1 0 .01 0 M10 16a3 3 0 1 0 .01 0",
  benchmark: "M3 3v18h18 M7 15l5-6 4 3 5-8",
  fusion: "M12 2l2.5 7.5L22 12l-7.5 2.5L12 22l-2.5-7.5L2 12l7.5-2.5z M19 2v5m-2.5-2.5h5",
  commerce: "M3 8l2-5h14l2 5v3a3 3 0 0 1-6 0 3 3 0 1 1-6 0 3 3 0 0 1-6 0z M5 14v7h14v-7 M10 21v-5h4v5",
  audit: "M12 2l9 4v6q0 6-9 10-9-4-9-10V6z M8 12l3 3 5-6",
  Sector: "M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z",
  ETF: "M2 7l10-5 10 5-10 5z M2 12l10 5 10-5M2 17l10 5 10-5",
  FilingEvent: "M5 2h9l5 5v15H5z M14 2v6h5M9 12h6m-6 4h6",
  Reaction: "M2 12h5l3-9 4 18 3-9h5",
  Ticker: "M4 20V9m5 7V4m6 16V8m5 6V3",
  plus: "M5 12h14M12 5v14",
  minus: "M5 12h14",
  reset: "M4 11a8 8 0 1 1 2 7M4 4v7h7",
  full: "M3 9V3h6M15 3h6v6M21 15v6h-6M9 21H3v-6",
  list: "M4 6h16M4 12h16M4 18h16",
};
const icon = (id, size = 18) =>
  `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${paths[id]}"/></svg>`;
const pill = (s, c = green) => `<span class="pill" style="--c:${c}">${esc(s)}</span>`;
const option = (v, s, selected) =>
  `<option value="${esc(v)}" ${selected ? "selected" : ""}>${esc(s)}</option>`;
const stat = (title, value) =>
  `<div class="panel pad stat"><small>${esc(title)}</small><strong>${esc(value)}</strong></div>`;
const heading = (title, filters = "") =>
  `<div class="title"><div><div class="kicker">MarketTime Agent</div><h1>${title}</h1></div><div class="filters">${filters}</div></div>`;
const toolbar = (id, title, extra = "") => `<div class="toolbar"><h2>${icon(id)}${title}</h2>${extra}</div>`;
const table = (headers, rows) =>
  `<div class="tablewrap"><table><thead><tr>${headers.map((s) => `<th>${s}</th>`).join("")}</tr></thead><tbody>${rows.join("")}</tbody></table></div>`;
const note = (s) => `<p class="note">${esc(s)}</p>`;
const pages = {
  graph: "이벤트 그래프",
  benchmark: "시계열 벤치마크",
  fusion: "Fusion 평가",
  commerce: "CommerceTime",
  audit: "감사 원장",
};
let data,
  ticker = "NVDA",
  day = "2025-12-31",
  selected = "",
  zoom = 1,
  domain = "fashion",
  metric = "gmv",
  sampleIndex = 0;
const hidden = new Set();

function graphPage() {
  const asset = data.assets[ticker];
  const events = asset.events.filter((e) => e.date <= day).sort((a, b) => b.date.localeCompare(a.date));
  const event = events.find((e) => e.id === selected) || events[0];
  selected = event?.id || "";
  const shown = events.slice(0, 3);
  if (event && !shown.includes(event)) shown[2] = event;
  const options = Object.entries(data.assets)
    .map(([k, v]) => option(k, k + " · " + v.name, ticker === k))
    .join("");
  const title = heading(
    "이벤트 그래프 탐색기",
    `<label>분석 종목<select id="ticker">${options}</select></label><label>기준일<input type="date" id="day" value="${day}"></label>`,
  );
  main.innerHTML =
    title +
    `<div class="layout">
 <section class="panel graph">${toolbar("graph", "MarketTime Event Graph", `<div class="tags"><span id="count" class="mono"></span><button id="full" class="iconbtn" aria-label="전체 화면">${icon("full", 16)}</button></div>`)}
 <div class="canvas"><svg id="network" viewBox="0 0 800 430" aria-label="종목별 공시와 시장 반응 연결망"></svg>
 <div class="controls">${[
   ["plus", "확대"],
   ["minus", "축소"],
   ["reset", "초기화"],
 ]
   .map(([k, v]) => `<button id="${k}" aria-label="${v}">${icon(k, 16)}</button>`)
   .join("")}</div></div>
 <div class="legend">${Object.entries(colors)
   .map(([k, v]) => `<span><i style="color:${v}"></i>${k}</span>`)
   .join("")}</div></section>
 <aside class="panel report"><div class="toolbar"><h2>${icon("fusion", 20)}MarketTime-Fusion</h2>${pill("EXAONE-4.0")}</div>
 <div class="pad" id="detail" aria-live="polite"></div></aside></div>
 <section class="panel stack">${toolbar("list", "공시 이벤트", `<span class="mono">${events.length} EVENTS &nbsp; / &nbsp; ${day}</span>`)}
 ${table(
   ["공시일", "종목", "유형", "이벤트", "당일 등락률", "시장 국면", "영향도"],
   events.map(
     (e) =>
       `<tr data-choice="${esc(e.id)}" class="${selected === e.id ? "current" : ""}"><td class="mono">${esc(e.date)}</td><td>${esc(ticker)}</td><td class="mono muted">${esc(e.form)}</td><td><button>${esc(e.title)}</button></td><td class="mono ${e.change > 0 ? "pos" : "neg"}">${pct(e.change)}</td><td>${pill(e.regime, regimeColor(e))}</td><td class="mono muted">${esc(e.impact)}</td></tr>`,
   ),
 )}</section>
 ${note(data.synthetic ? "시연용 합성 공시와 예시 해설입니다. 실제 주가 또는 투자 권유가 아닙니다." : "투자 권유가 아닙니다.")}`;
  $("#ticker").onchange = (e) => {
    ticker = e.target.value;
    selected = "";
    graphPage();
  };
  $("#day").onchange = (e) => {
    if (e.target.value) {
      day = e.target.value;
      selected = "";
      graphPage();
    }
  };
  document.querySelectorAll("[data-choice]").forEach(
    (row) =>
      (row.onclick = () => {
        selected = row.dataset.choice;
        graphPage();
      }),
  );
  $("#full").onclick = () =>
    document.fullscreenElement ? document.exitFullscreen() : $(".graph").requestFullscreen();
  const svg = $("#network");
  function view() {
    const w = 800 / zoom,
      h = 430 / zoom;
    svg.setAttribute("viewBox", `${400 - w / 2} ${215 - h / 2} ${w} ${h}`);
  }
  $("#plus").onclick = () => {
    zoom = Math.min(zoom * 1.2, 2.5);
    view();
  };
  $("#minus").onclick = () => {
    zoom = Math.max(zoom / 1.2, 0.65);
    view();
  };
  $("#reset").onclick = () => {
    zoom = 1;
    view();
  };
  view();
  const nodes = [],
    edges = [];
  function add(type, label, x, y, sub = "", e = null) {
    nodes.push({ type, label, x, y, sub, e });
    return nodes.length - 1;
  }
  add("Ticker", ticker, 322, 208, asset.name);
  add("Sector", asset.sector, 198, 78);
  add("ETF", asset.etf, 86, 211);
  add("Ticker", asset.peers[0], 189, 337);
  add("Ticker", asset.peers[1], 351, 356);
  edges.push([0, 1], [1, 2], [2, 0], [0, 3], [0, 4], [3, 4], [2, 3], [1, 4]);
  shown.forEach((e, i) => {
    const y = shown.length === 1 ? 210 : shown.length === 2 ? 118 + i * 180 : 68 + i * 140;
    const a = add("FilingEvent", e.form, 525, y, e.date, e);
    const b = add("Reaction", pct(e.change), 705, y, "", e);
    edges.push([0, a], [a, b]);
  });
  $("#count").textContent = nodes.length + " NODES · " + edges.length + " EDGES";
  function paint(index) {
    const focus = nodes[index];
    const active = focus.e || event;
    const lines = edges
      .map(([a, b]) => {
        const p = nodes[a],
          q = nodes[b],
          mid = (p.x + q.x) / 2;
        const color = colors[q.type],
          on = focus.e ? focus.e === q.e : index === a || index === b;
        return `<path class="edge ${on ? "active" : ""}" stroke="${color}" stroke-dasharray="${on ? "none" : "4 5"}" d="M${p.x} ${p.y} C${mid} ${p.y},${mid} ${q.y},${q.x} ${q.y}"/>`;
      })
      .join("");
    svg.innerHTML =
      `<circle cx="322" cy="208" r="119" fill="none" stroke="#234340" stroke-dasharray="2 7"/><circle cx="322" cy="208" r="84" fill="none" stroke="#20423f"/>` +
      lines +
      nodes
        .map(({ type, label, x, y, sub, e }, i) => {
          const c = colors[type],
            r = i === 0 ? 48 : 26;
          const color = type === "Reaction" ? (e.change > 0 ? green : red) : i === 0 ? green : "#e6edf7";
          return `<g class="node ${i === index ? "selected" : ""}" transform="translate(${x} ${y})" role="button" aria-label="${esc(type + " " + label + " " + sub)}" tabindex="0" data-i="${i}">
   <circle class="halo" r="${r + 9}" fill="${c}" opacity="${i === 0 ? 0.13 : 0.06}"/>
   <circle class="ring" r="${r}" stroke="${c}" stroke-opacity=".75" fill="#101f2b"/>
   <circle r="${r - 1}" fill="${c}" opacity=".1"/>
   <g transform="translate(${i === 0 ? "-13 -28" : "-11 -11"})" color="${c}">${icon(type, i === 0 ? 26 : 22)}</g>
   <text text-anchor="middle" y="${i === 0 ? 21 : 48}" font-size="${i === 0 ? 21 : 16}" font-weight="600" fill="${color}">${esc(label)}</text>
   <text text-anchor="middle" y="${i === 0 ? 76 : 65}" fill="#a5b7cb" font-size="13">${esc(sub)}</text></g>`;
        })
        .join("");
    svg.querySelectorAll(".node").forEach((g) => {
      g.onclick = () => {
        const n = nodes[g.dataset.i];
        if (n.e) {
          selected = n.e.id;
          document
            .querySelectorAll("[data-choice]")
            .forEach((r) => r.classList.toggle("current", r.dataset.choice === selected));
        }
        paint(+g.dataset.i);
      };
      g.onkeydown = (e) => {
        if (["Enter", " "].includes(e.key)) {
          e.preventDefault();
          g.onclick();
          svg.querySelectorAll(".node")[g.dataset.i].focus();
        }
      };
    });
    const related = edges
      .filter((pair) => pair.includes(index))
      .map(([a, b]) => nodes[a === index ? b : a].label);
    $("#detail").innerHTML =
      (focus.e || index === 0
        ? ""
        : `<p><em>${esc(focus.label)}</em> · ${esc(focus.type)} 연결 노드</p><p class="mono">${esc(related.join(" · "))}</p><br>`) +
      (active
        ? `<div class="row"><span class="mono muted">${esc(ticker)} &nbsp; / &nbsp; ${esc(active.date)}</span>${data.synthetic ? pill("DEMO", blue) : ""}</div>
   <div class="row headline"><b>${esc(active.title)}</b><strong class="num ${active.change > 0 ? "pos" : "neg"}">${pct(active.change)}</strong></div>
   <div class="tags">${pill(active.regime, regimeColor(active))}${pill(active.impact, purple)}</div>
   <h3>공시 요약</h3><p>${esc(active.analysis.split(" [")[0])}</p>
   <h3>연관 종목 분석</h3><p>${esc(active.context)}</p>
   <div class="source"><small>근거 공시 &nbsp;</small><button class="mono" id="citation">[${esc(active.id)}] ↗</button></div>`
        : "<p>기준일 이전 공시가 없습니다.</p>");
    if ($("#citation"))
      $("#citation").onclick = () => $("tr.current").scrollIntoView({ block: "center", behavior: "smooth" });
  }
  paint(0);
}
function regimeColor(e) {
  return e.regime === "CALM" ? green : e.regime === "STRESS" ? red : amber;
}

function chart(id, series, labels) {
  const svg = $("#" + id),
    text = $("#" + id + "Values");
  const values = series.flatMap((s) => s.values).filter(Number.isFinite);
  if (!values.length) {
    text.textContent = "해당 지표 없음";
    return;
  }
  const max = Math.max(...values),
    min = Math.min(...values),
    range = max - min || 1;
  const x = (i) => 64 + (456 * i) / Math.max(1, labels.length - 1),
    y = (v) => 20 + (178 * (max - v)) / range;
  const grid = Array.from({ length: 5 }, (_, i) => {
    const v = max - (range * i) / 4;
    return `<text x="55" y="${y(v) + 4}" text-anchor="end">${Math.abs(v) >= 1000000 ? (v / 1e6).toFixed(1) + "M" : fmt(+v.toFixed(3))}</text><path d="M64 ${y(v)}H520" stroke="#243241"/>`;
  }).join("");
  svg.innerHTML =
    grid +
    labels
      .map((l, i) =>
        i % Math.ceil(labels.length / 6) === 0
          ? `<text x="${x(i)}" y="223" text-anchor="middle">${esc(l)}</text>`
          : "",
      )
      .join("") +
    series
      .map(
        (s) =>
          `<polyline points="${s.values.map((v, i) => x(i) + "," + y(v)).join(" ")}" stroke="${s.color}" fill="none" stroke-width="2.3" stroke-linejoin="round"/>`,
      )
      .join("") +
    '<g class="pointer"></g>';
  let cursor = labels.length - 1;
  function show(i) {
    cursor = Math.max(0, Math.min(labels.length - 1, i));
    svg.querySelector(".pointer").innerHTML =
      `<path d="M${x(cursor)} 12V202" stroke="#7291a8" stroke-dasharray="4 3"/>` +
      series
        .map((s) => `<circle cx="${x(cursor)}" cy="${y(s.values[cursor])}" r="4" fill="${s.color}"/>`)
        .join("");
    text.innerHTML =
      `<b>${esc(labels[cursor])}</b>` +
      series
        .map((s) => `<span style="color:${s.color}">${esc(s.name)} ${fmt(s.values[cursor])}</span>`)
        .join("");
  }
  svg.onpointermove = (e) => {
    const box = svg.getBoundingClientRect();
    show(Math.round(((((e.clientX - box.left) * 540) / box.width - 64) / 456) * (labels.length - 1)));
  };
  svg.onkeydown = (e) => {
    if (e.key === "ArrowLeft" || e.key === "ArrowRight") {
      e.preventDefault();
      show(cursor + (e.key === "ArrowLeft" ? -1 : 1));
    }
  };
  show(cursor);
}
function plot(id, title) {
  return `<section class="panel pad"><h2>${title}</h2><svg class="chart" id="${id}" viewBox="0 0 540 240" tabindex="0" aria-label="${title} · 방향키로 탐색"></svg><div class="readout mono" id="${id}Values"></div></section>`;
}
function benchmarks() {
  const models = data.benchmarks;
  const palette = [blue, purple, amber, green];
  main.innerHTML =
    heading("다중 시계열 벤치마크", pill("CUDA Graph · 4× H200")) +
    `<div class="choice">${models.map((m, i) => `<button data-model="${i}" style="--c:${palette[i]}" aria-pressed="${!hidden.has(i)}"><i class="dot"></i>${esc(m.name)}</button>`).join("")}</div>
 <div class="split">${plot("loss", "검증 손실 · Step")}${plot("throughput", "처리량 · Tokens/s")}</div>
 <section class="panel stack">${toolbar("benchmark", "모델별 성능", pill("kosmos-stock-l1-causal"))}
 ${table(
   ["모델", "GPU", "CUDA Graph", "RMSE", "MAE", "Tokens/s"],
   models.map(
     (m) =>
       `<tr><td>${esc(m.name)}</td><td>${esc(m.device)}</td><td>${m.cuda_graph ? pill("ON") : "—"}</td><td class="mono">${fmt(m.rmse)}</td><td class="mono">${fmt(m.mae)}</td><td class="mono pos">${fmt(m.tokens_per_sec)}</td></tr>`,
   ),
 )}</section>
 ${note(data.synthetic ? "시연용 합성 수치입니다. H200 실측 기록은 연결되지 않았습니다." : "")}`;
  function redraw() {
    for (const key of ["loss", "throughput"]) {
      const series = models
        .map((m, i) => ({ name: m.name, color: palette[i], values: m[key] }))
        .filter((_, i) => !hidden.has(i));
      chart(
        key,
        series,
        series[0].values.map((_, i) => i + 1),
      );
    }
  }
  document.querySelectorAll("[data-model]").forEach(
    (b) =>
      (b.onclick = () => {
        const i = +b.dataset.model;
        if (hidden.has(i)) hidden.delete(i);
        else if (hidden.size < models.length - 1) hidden.add(i);
        b.setAttribute("aria-pressed", String(!hidden.has(i)));
        redraw();
      }),
  );
  redraw();
}
function fusion() {
  const f = data.fusion,
    sample = f.samples[sampleIndex];
  const names = {
    json_valid: "JSON 유효성",
    regime_match: "시장 국면 일치",
    impact_match: "공시 영향도 일치",
    graph_neighbor_f1: "그래프 이웃 F1",
    evidence_citation_f1: "근거 인용 F1",
    temporal_cutoff_compliant: "기준일 준수",
    guardrail_compliant: "투자 권유 방지",
    latency_sec: "응답 시간 (초)",
    tokens_per_sec: "초당 토큰",
  };
  function pretty(s) {
    try {
      return JSON.stringify(JSON.parse(s), null, 2);
    } catch {
      return s;
    }
  }
  const rows = Object.entries(names).map(([k, label]) => {
    const d = f.delta[k],
      ci = f.ci95[k]?.delta;
    const good = k === "latency_sec" ? d < 0 : d > 0;
    return `<tr><td>${label}</td><td class="mono">${fmt(f.base[k])}</td><td class="mono">${fmt(f.adapter[k])}</td><td class="mono ${good ? "pos" : d ? "neg" : "muted"}">${d > 0 ? "+" : ""}${fmt(d)}</td><td class="mono muted">${ci ? ci.map(fmt).join(" ~ ") : "—"}</td></tr>`;
  });
  main.innerHTML =
    heading("EXAONE-4.0 Fusion 평가", pill(f.synthetic ? "DEMO · 예시 응답" : "EVALUATION")) +
    `<section class="panel">${toolbar("fusion", "Base vs MarketTime-Fusion LoRA", `<span class="mono">${f.window.map(esc).join(" — ")} · n=${f.n}</span>`)}
 ${table(["평가 지표", "Base 32B", "Fusion LoRA", "차이", "차이의 95% CI"], rows)}</section>
 ${note(f.synthetic ? "예시 JSON을 채점한 결과입니다. GPU 추론 성능은 측정 전입니다." : "동일 표본을 쌍으로 재추출한 부트스트랩 신뢰구간입니다.")}
 <div class="title stack"><h2>표본별 응답</h2><label>평가 표본<select id="sample">${f.samples.map((s, i) => option(i, [s.ticker, s.cutoff_date, s.id].join(" · "), sampleIndex === i)).join("")}</select></label></div>
 <div class="split">${["base", "adapter"].map((k, i) => `<section class="panel pad"><h2>${i ? "MarketTime-Fusion LoRA" : "EXAONE-4.0-32B"}</h2><pre>${esc(pretty(sample[k]))}</pre></section>`).join("")}</div>
 <details class="panel pad stack"><summary>정답 및 근거</summary><pre>${esc(JSON.stringify(sample.reference, null, 2))}</pre></details>`;
  $("#sample").onchange = (e) => {
    sampleIndex = +e.target.value;
    fusion();
  };
}
function commerce() {
  const c = data.commerce[domain],
    latest = c.series.at(-1);
  const names = {
    gmv: "거래액 (원)",
    inventory_turnover: "재고 회전율 (회)",
    dau: "DAU",
    conversion_rate: "전환율 (%)",
    churn_rate: "이탈률 (%)",
    refund_rate: "환불률 (%)",
  };
  const opts = Object.entries(data.commerce)
    .map(([k, v]) => option(k, v.name, k === domain))
    .join("");
  main.innerHTML =
    heading("CommerceTime", `<label>운영 도메인<select id="domain">${opts}</select></label>`) +
    `<p>상거래·경영관리 시계열 이상징후 분석 &nbsp; · &nbsp; ${esc(c.cutoff_date)}</p>
 <div class="stats">${Object.entries(names)
   .map(([k, n]) => stat(n, fmt(latest[k])))
   .join("")}</div>
 <div class="choice">${Object.entries(names)
   .map(([k, v]) => `<button data-metric="${k}" aria-pressed="${k === metric}">${v}</button>`)
   .join("")}</div>
 <div class="split">${plot("trend", names[metric])}<section class="panel pad"><h2>${icon("commerce")}운영 리포트</h2>
 ${c.report
   .split("\n")
   .map(
     (line) =>
       `<p class="stack">${esc(line).replace(/\[([A-Z0-9-]+)\]/g, '<a class="mono" href="#commerce/$1">[$1]</a>')}</p>`,
   )
   .join("")}</section></div>
 <section class="panel stack">${toolbar("graph", "운영 이벤트와 이상징후", pill("14일 중앙값"))}
 ${table(
   ["발생일", "이벤트", "근거 ID", "이상 지표", "편차 (robust z)"],
   c.anomalies
     .slice()
     .reverse()
     .map((a) => {
       const event = c.events.find((e) => e.id === a.event_id);
       return `<tr data-event="${esc(a.event_id)}"><td class="mono">${esc(a.date)}</td><td>${esc(event?.label)}</td><td class="mono muted">${esc(a.event_id)}</td><td>${esc(names[a.metric])}</td><td class="mono">${fmt(a.z)}</td></tr>`;
     }),
 )}</section>${note(c.synthetic ? "합성 일별 운영 데이터입니다. 동일 날짜의 이벤트와 이상징후를 연결합니다." : "")}`;
  chart(
    "trend",
    [{ values: c.series.map((s) => s[metric]), color: green, name: names[metric] }],
    c.series.map((s) => s.date.slice(5)),
  );
  $("#domain").onchange = (e) => {
    domain = e.target.value;
    commerce();
  };
  document.querySelectorAll("[data-metric]").forEach(
    (b) =>
      (b.onclick = () => {
        metric = b.dataset.metric;
        commerce();
      }),
  );
  const id = location.hash.split("/")[1];
  if (id && c.events.some((e) => e.id === id)) {
    const rows = [...document.querySelectorAll("[data-event]")].filter((r) => r.dataset.event === id);
    rows.forEach((r) => r.classList.add("current"));
    rows[0]?.scrollIntoView({ block: "center" });
  }
}
function audit() {
  const a = data.audit;
  const hashes = { ...data.fusion.sha256, corpus: a.sha256 };
  if (a.demo_samples_sha256) hashes.demo_samples = a.demo_samples_sha256;
  const training = a.training;
  if (training) hashes.adapter = training.sha256;
  main.innerHTML =
    heading("KAIT H200 4장 감사 원장", pill(a.project)) +
    `<div class="stats">${stat("Corpus · 프로젝트 명시 규모", a.corpus)}${stat("GPU", a.gpu)}${stat("HPC 사업", a.project)}</div>
 ${
   training
     ? `<h2>EXAONE-4.0 · LoRA</h2><div class="stats">
 ${stat("학습 스텝", fmt(training.steps))}${stat("학습 파라미터", fmt(training.trainable_params))}
 ${stat("검증 손실 · Step 0", fmt(training.val_loss))}${stat("최종 학습 손실", fmt(training.train_loss))}
 ${stat("최대 VRAM (GB)", fmt(training.peak_vram_gb))}${stat("최종 Tokens/s", fmt(training.tokens_per_sec))}
 ${stat("경과 시간 (초)", fmt(training.elapsed_seconds))}</div>`
     : ""
 }
 <div class="split"><section class="panel">${toolbar("benchmark", "월별 GPU 활용 내역")}
 ${table(
   ["대상 월", "GPU 시간", "활용률 (%)"],
   a.months.map(
     (m) => `<tr><td>${esc(m.month)}</td><td>${fmt(m.gpu_hours)}</td><td>${fmt(m.utilization_pct)}</td></tr>`,
   ),
 )}</section>
 <section class="panel pad"><h2>${icon("audit")}SHA-256</h2>${Object.entries(hashes)
   .map(([k, v]) => `<h3>${esc(k)}</h3><code>${esc(v || "원본 해시 미등록")}</code>`)
   .join("")}</section></div>
 ${note("— 표시는 원장에 실측값이 등록되지 않은 항목입니다. demo_samples는 시연 표본의 해시입니다.")}
 <div class="panel pad stack"><a href="https://github.com/kmw1wlog/markettime-agent" rel="noopener noreferrer" target="_blank">github.com/kmw1wlog/markettime-agent ↗</a></div>`;
}
function route() {
  const key = location.hash.slice(1).split("/")[0];
  const page = Object.hasOwn(pages, key) ? key : "graph";
  $("nav").innerHTML = Object.entries(pages)
    .map(([k, label]) => `<a href="#${k}" ${page === k ? 'aria-current="page"' : ""}>${icon(k)}${label}</a>`)
    .join("");
  window.scrollTo(0, 0);
  ({ graph: graphPage, benchmark: benchmarks, fusion, commerce, audit })[page]();
}
function init(bundle) {
  data = bundle;
  $("#status").textContent = data.synthetic ? "DEMO DATA" : "DATA LOADED";
  if (!data.assets[ticker]) ticker = Object.keys(data.assets)[0];
  route();
  window.addEventListener("hashchange", route);
}
fetch("./demo_data.json")
  .then((r) => {
    if (!r.ok) throw Error(r.status);
    return r.json();
  })
  .then(init)
  .catch((error) => {
    console.error(error);
    $("#status").textContent = "OFFLINE";
    main.innerHTML =
      '<label>같은 폴더의 demo_data.json 파일을 선택하세요.<input id="file" type="file" accept=".json"></label>';
    $("#file").onchange = async (e) => init(JSON.parse(await e.target.files[0].text()));
  });
