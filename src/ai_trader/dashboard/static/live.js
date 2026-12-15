// AI Trader live training viewer. Read-only: it only GETs JSON from this local server.
// Everything shown is SIMULATED (backtest on past data). No orders, no trading actions.
"use strict";

const POLL_MS = 3000;
const STALE_S = 180;
const PASS_MARK = 0.7;
const C = {
  text: "#e9ebef", text2: "#9aa3b2", text3: "#6c7584", grid: "#232833", border: "#272d38",
  accent: "#338ced", long: "#338ced", short: "#e76624", win: "#0aac23", loss: "#eb6263",
  warn: "#d28e05", up: "#a5afbe", down: "#566072", flat: "#6c7584", surface: "#161a21",
  support: "#2bb3a3", resistance: "#a970ff", sl: "#eb6263", tp: "#0aac23",
};
const MAX_SLTP_TRADES = 60; // draw stop loss / take profit lines when this few are visible
const MAX_LEVEL_BARS = 2500; // draw support / resistance when this few bars are visible

const S = {
  runs: [], runId: null, run: null, prices: null, pricesKey: null,
  check: null, checkKey: null, which: "latest", view: null, hover: null,
  lastOk: null, error: null, follow: true, search: null, searchAt: 0,
};
const SEARCH_POLL_MS = 15000;

// ---------- small helpers ---------------------------------------------------------------
const $ = (id) => document.getElementById(id);
function el(tag, attrs, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === "class") e.className = v; else e.setAttribute(k, v);
  }
  for (const k of kids) if (k !== null && k !== undefined) e.append(k instanceof Node ? k : String(k));
  return e;
}
const isNum = (v) => typeof v === "number" && Number.isFinite(v);
function fmt(v, d = 2) { return isNum(v) ? v.toLocaleString("en-US", { minimumFractionDigits: d, maximumFractionDigits: d }) : "n/a"; }
function fmtInt(v) { return isNum(v) ? Math.round(v).toLocaleString("en-US") : "n/a"; }
function fmtUsd(v) { return isNum(v) ? (v < 0 ? "−$" : "+$") + Math.abs(v).toLocaleString("en-US", { maximumFractionDigits: 0 }) : "n/a"; }
function fmtPct(v, d = 1) { return isNum(v) ? (v * 100).toFixed(d) + "%" : "n/a"; }
function fmtSteps(v) {
  if (!isNum(v)) return "n/a";
  if (v >= 1e6) return (v / 1e6).toFixed(v % 1e6 ? 2 : 0) + "M";
  if (v >= 1e3) return Math.round(v / 1e3) + "k";
  return String(v);
}
function fmtDur(s) {
  if (!isNum(s) || s < 0) return "n/a";
  if (s < 90) return Math.round(s) + " s";
  if (s < 5400) return Math.round(s / 60) + " min";
  return (s / 3600).toFixed(1) + " h";
}
function fmtTime(sec, withYear = true) {
  const d = new Date(sec * 1000);
  const p = (n) => String(n).padStart(2, "0");
  const date = `${withYear ? d.getUTCFullYear() + "-" : ""}${p(d.getUTCMonth() + 1)}-${p(d.getUTCDate())}`;
  return `${date} ${p(d.getUTCHours())}:${p(d.getUTCMinutes())}`;
}
function ageSeconds(iso) { const t = Date.parse(iso || ""); return Number.isFinite(t) ? (Date.now() - t) / 1000 : null; }
function setText(id, text) { $(id).textContent = text; }
function setNote(id, text, cls) {
  const n = $(id); n.textContent = "";
  if (cls) n.append(el("span", { class: "st " + cls }, text)); else n.append(text);
}
async function getJson(url) {
  const r = await fetch(url, { cache: "no-store" });
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || r.statusText);
  return data;
}

// ---------- canvas helpers --------------------------------------------------------------
function setupCanvas(cv) {
  const r = cv.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  const w = Math.max(10, Math.round(r.width)), h = Math.max(10, Math.round(r.height));
  if (cv.width !== w * dpr || cv.height !== h * dpr) { cv.width = w * dpr; cv.height = h * dpr; }
  const ctx = cv.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.font = "11px system-ui, sans-serif";
  return { ctx, w, h };
}
function niceTicks(lo, hi, n) {
  if (!(hi > lo)) { hi = lo + 1; }
  const raw = (hi - lo) / n, mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) || raw;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}
function showTip(tip, x, y, lines, wrapW) {
  tip.textContent = "";
  lines.forEach((ln, i) => { if (i) tip.append(el("br")); if (Array.isArray(ln)) tip.append(el("b", {}, ln[0]), " " + ln[1]); else tip.append(ln); });
  tip.hidden = false;
  const tw = tip.offsetWidth;
  tip.style.left = (x + 14 + tw > wrapW ? x - tw - 14 : x + 14) + "px";
  tip.style.top = Math.max(0, y - 10) + "px";
}

// Line / dot / bar chart for the small learning charts. One y-axis only.
function smallChart(cv, cfg) {
  const { ctx, w, h } = setupCanvas(cv);
  const L = 48, R = 10, T = 10, B = 22;
  const xs = cfg.points.map((p) => p.x), ys = cfg.points.map((p) => p.y).filter(isNum);
  if (!xs.length || !ys.length) {
    ctx.fillStyle = C.text3; ctx.fillText(cfg.empty || "Waiting for data…", L, h / 2);
    cv._hit = null; return;
  }
  let lo = Math.min(...ys), hi = Math.max(...ys);
  for (const ref of cfg.refs || []) { lo = Math.min(lo, ref.y); hi = Math.max(hi, ref.y); }
  if (cfg.bars) { lo = Math.min(lo, 0); hi = Math.max(hi, 0); }
  const pad = (hi - lo || Math.abs(hi) || 1) * 0.1; lo -= pad; hi += pad;
  let x0 = Math.min(...xs), x1 = Math.max(...xs);
  if (x1 === x0) { x0 -= 1; x1 += 1; }
  const px = (x) => L + (x - x0) / (x1 - x0) * (w - L - R - (cfg.bars ? 12 : 0)) + (cfg.bars ? 6 : 0);
  const py = (y) => T + (hi - y) / (hi - lo) * (h - T - B);
  ctx.strokeStyle = C.grid; ctx.fillStyle = C.text3; ctx.lineWidth = 1; ctx.textAlign = "right"; ctx.textBaseline = "middle";
  for (const t of niceTicks(lo, hi, 4)) {
    const y = Math.round(py(t)) + 0.5;
    ctx.beginPath(); ctx.moveTo(L, y); ctx.lineTo(w - R, y); ctx.stroke();
    ctx.fillText(cfg.yFmt ? cfg.yFmt(t) : fmt(t, 2), L - 6, y);
  }
  ctx.textAlign = "center"; ctx.textBaseline = "top";
  for (const t of niceTicks(x0, x1, 4)) if (t >= x0 && t <= x1) ctx.fillText(fmtSteps(t), px(t), h - B + 6);
  for (const ref of cfg.refs || []) {
    const y = Math.round(py(ref.y)) + 0.5;
    ctx.save(); ctx.setLineDash([4, 4]); ctx.strokeStyle = C.text2; ctx.beginPath(); ctx.moveTo(L, y); ctx.lineTo(w - R, y); ctx.stroke(); ctx.restore();
    ctx.fillStyle = C.text2; ctx.textAlign = "left"; ctx.textBaseline = "bottom"; ctx.fillText(ref.label, L + 4, y - 2);
  }
  const pts = cfg.points.filter((p) => isNum(p.y));
  if (cfg.bars) {
    const bw = Math.max(2, Math.min(18, (w - L - R) / pts.length * 0.6));
    for (const p of pts) {
      const y0 = py(0), y1 = py(p.y);
      ctx.fillStyle = p.y >= 0 ? C.win : C.loss;
      ctx.fillRect(px(p.x) - bw / 2, Math.min(y0, y1), bw, Math.max(1, Math.abs(y1 - y0)));
    }
  } else {
    ctx.strokeStyle = cfg.color || C.accent; ctx.lineWidth = 2; ctx.beginPath();
    pts.forEach((p, i) => (i ? ctx.lineTo(px(p.x), py(p.y)) : ctx.moveTo(px(p.x), py(p.y))));
    ctx.stroke();
    if (cfg.dots) for (const p of pts) {
      ctx.beginPath(); ctx.arc(px(p.x), py(p.y), p.mark ? 5 : 3.5, 0, Math.PI * 2);
      ctx.fillStyle = p.mark ? "#d9a400" : (cfg.color || C.accent); ctx.fill();
      ctx.lineWidth = 2; ctx.strokeStyle = C.surface; ctx.stroke();
    }
  }
  cv._hit = { pts, px, py, L, R, T, B, w, h, tip: cfg.tip };
}
function bindSmallHover(cv) {
  const tip = cv.parentElement.querySelector(".tip");
  cv.addEventListener("mousemove", (ev) => {
    const hit = cv._hit; if (!hit) return;
    const r = cv.getBoundingClientRect(), mx = ev.clientX - r.left;
    let best = null, bd = Infinity;
    for (const p of hit.pts) { const d = Math.abs(hit.px(p.x) - mx); if (d < bd) { bd = d; best = p; } }
    if (!best || bd > 40) { tip.hidden = true; return; }
    showTip(tip, hit.px(best.x), hit.py(best.y), hit.tip(best), r.width);
  });
  cv.addEventListener("mouseleave", () => { tip.hidden = true; });
}

// ---------- the price chart -------------------------------------------------------------
const PR = { L: 8, R: 64, T: 10, B: 24 };

function priceView() {
  const n = S.prices ? S.prices.t.length : 0;
  if (!S.view) S.view = { i0: 0, i1: n };
  S.view.i0 = Math.max(0, Math.min(S.view.i0, n - 5));
  S.view.i1 = Math.min(n, Math.max(S.view.i1, S.view.i0 + 5));
  return S.view;
}
function drawPrice() {
  const cv = $("price");
  const { ctx, w, h } = setupCanvas(cv);
  const P = S.prices;
  if (!P || !P.t.length) { ctx.fillStyle = C.text3; ctx.fillText("Waiting for price data…", 20, h / 2); drawEquity(); return; }
  const { i0, i1 } = priceView();
  const nv = i1 - i0, plotW = w - PR.L - PR.R, plotH = h - PR.T - PR.B;
  const bw = plotW / nv;
  let lo = Infinity, hi = -Infinity;
  for (let i = i0; i < i1; i++) { if (P.l[i] < lo) lo = P.l[i]; if (P.h[i] > hi) hi = P.h[i]; }
  const trades = (S.check && S.check.trades) || [];
  const vis = trades.filter((t) => t.exit_bar >= i0 && t.entry_bar < i1);
  const sltp = vis.length <= MAX_SLTP_TRADES;
  for (const t of vis) {
    lo = Math.min(lo, t.entry_price, t.exit_price); hi = Math.max(hi, t.entry_price, t.exit_price);
    if (sltp) for (const v of [t.initial_stop, t.take_profit]) if (isNum(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
  }
  const pad = (hi - lo) * 0.06 || 1; lo -= pad; hi += pad;
  const x = (i) => PR.L + (i - i0 + 0.5) * bw;
  const y = (p) => PR.T + (hi - p) / (hi - lo) * plotH;
  // grid + price axis on the right
  ctx.strokeStyle = C.grid; ctx.lineWidth = 1; ctx.fillStyle = C.text3; ctx.textAlign = "left"; ctx.textBaseline = "middle";
  for (const t of niceTicks(lo, hi, 6)) {
    const yy = Math.round(y(t)) + 0.5;
    ctx.beginPath(); ctx.moveTo(PR.L, yy); ctx.lineTo(w - PR.R, yy); ctx.stroke();
    ctx.fillText(fmt(t, t >= 1000 ? 0 : 2), w - PR.R + 6, yy);
  }
  // time axis
  ctx.textAlign = "center"; ctx.textBaseline = "top";
  const nlab = Math.max(2, Math.floor(plotW / 130));
  for (let k = 0; k <= nlab; k++) {
    const i = Math.min(i1 - 1, Math.round(i0 + (nv - 1) * k / nlab));
    const xx = Math.round(x(i)) + 0.5;
    ctx.strokeStyle = C.grid; ctx.beginPath(); ctx.moveTo(xx, PR.T); ctx.lineTo(xx, h - PR.B); ctx.stroke();
    ctx.fillText(fmtTime(P.t[i], nv > 1500).slice(0, nv > 200 ? 10 : 16), Math.min(Math.max(xx, 40), w - PR.R - 40), h - PR.B + 6);
  }
  // prices: candles when there is room, else a close line
  ctx.save(); ctx.beginPath(); ctx.rect(PR.L, PR.T, plotW, plotH); ctx.clip();
  if (bw >= 3) {
    for (let i = i0; i < i1; i++) {
      const up = P.c[i] >= P.o[i], xx = x(i);
      ctx.strokeStyle = up ? C.up : C.down; ctx.fillStyle = up ? C.up : C.down; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(Math.round(xx) + 0.5, y(P.h[i])); ctx.lineTo(Math.round(xx) + 0.5, y(P.l[i])); ctx.stroke();
      const top = y(Math.max(P.o[i], P.c[i])), bot = y(Math.min(P.o[i], P.c[i]));
      const cw = Math.max(1, bw * 0.7);
      ctx.fillRect(xx - cw / 2, top, cw, Math.max(1, bot - top));
    }
  } else {
    ctx.strokeStyle = C.up; ctx.lineWidth = 1.2; ctx.beginPath();
    const stride = Math.max(1, Math.floor(nv / plotW));
    for (let i = i0; i < i1; i += stride) (i === i0 ? ctx.moveTo(x(i), y(P.c[i])) : ctx.lineTo(x(i), y(P.c[i])));
    ctx.stroke();
  }
  // support / resistance (M5e replays): price levels known at each bar's close
  if (P.levels && nv <= MAX_LEVEL_BARS) {
    for (const [key, col] of [["support", C.support], ["resistance", C.resistance]]) {
      const lv = P.levels[key] || [];
      ctx.strokeStyle = col; ctx.globalAlpha = 0.65; ctx.lineWidth = 1.2; ctx.beginPath();
      let open = false;
      for (let i = i0; i < i1; i++) {
        const v = lv[i];
        if (!isNum(v)) { open = false; continue; }
        const xl = x(i) - bw / 2, xr = x(i) + bw / 2, yy = y(v);
        if (open) ctx.lineTo(xl, yy); else ctx.moveTo(xl, yy);
        ctx.lineTo(xr, yy); open = true;
      }
      ctx.stroke(); ctx.globalAlpha = 1;
    }
  }
  // stop loss path and take profit of each trade (M5e trade management)
  const hovT = S.hover && S.hover.trade;
  for (const t of vis) {
    if (!(sltp || t === hovT) || !t.stop_path) continue;
    ctx.lineWidth = t === hovT ? 2 : 1.2; ctx.setLineDash([4, 3]);
    ctx.strokeStyle = C.sl; ctx.beginPath();
    t.stop_path.forEach(([bar, stop], k) => {
      const end = k + 1 < t.stop_path.length ? t.stop_path[k + 1][0] + 1 : t.exit_bar + 1;
      const xa = x(k === 0 ? bar : bar + 1) - bw / 2, xb = x(end) - bw / 2;
      if (k === 0) ctx.moveTo(xa, y(stop)); else ctx.lineTo(xa, y(stop));
      ctx.lineTo(xb, y(stop));
    });
    ctx.stroke();
    if (isNum(t.take_profit)) {
      ctx.strokeStyle = C.tp; ctx.beginPath();
      ctx.moveTo(x(t.entry_bar) - bw / 2, y(t.take_profit)); ctx.lineTo(x(t.exit_bar) + bw / 2, y(t.take_profit)); ctx.stroke();
    }
    ctx.setLineDash([]);
  }
  // trades
  const few = vis.length <= 400;
  const hov = S.hover && S.hover.trade;
  for (const t of vis) {
    const xa = x(t.entry_bar), xb = x(t.exit_bar), ya = y(t.entry_price), yb = y(t.exit_price);
    const col = t.net_pnl >= 0 ? C.win : C.loss;
    ctx.strokeStyle = col; ctx.lineWidth = t === hov ? 3 : 1.5;
    if (few) ctx.setLineDash([]); else ctx.setLineDash([2, 2]);
    ctx.beginPath(); ctx.moveTo(xa, ya); ctx.lineTo(xb, yb); ctx.stroke();
    ctx.setLineDash([]);
    if (few || t === hov) {
      ctx.beginPath(); ctx.arc(xb, yb, 3, 0, Math.PI * 2); ctx.fillStyle = col; ctx.fill();
    }
    const s = t === hov ? 8 : (few ? 6 : 4), long = t.side === "long";
    ctx.beginPath();
    if (long) { ctx.moveTo(xa, ya + 2); ctx.lineTo(xa - s, ya + 2 + s * 1.5); ctx.lineTo(xa + s, ya + 2 + s * 1.5); }
    else { ctx.moveTo(xa, ya - 2); ctx.lineTo(xa - s, ya - 2 - s * 1.5); ctx.lineTo(xa + s, ya - 2 - s * 1.5); }
    ctx.closePath(); ctx.fillStyle = long ? C.long : C.short; ctx.fill();
    ctx.lineWidth = 1; ctx.strokeStyle = C.surface; ctx.stroke();
  }
  // crosshair
  if (S.hover && S.hover.i !== undefined && S.hover.i >= i0 && S.hover.i < i1) {
    const xx = Math.round(x(S.hover.i)) + 0.5;
    ctx.strokeStyle = C.text3; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(xx, PR.T); ctx.lineTo(xx, h - PR.B); ctx.stroke(); ctx.setLineDash([]);
  }
  ctx.restore();
  if (!S.check) { ctx.fillStyle = C.text2; ctx.textAlign = "left"; ctx.textBaseline = "top"; ctx.fillText("No test yet: trades appear after the first validation check.", PR.L + 8, PR.T + 6); }
  if (P.levels || vis.some((t) => t.stop_path)) {
    const items = [["support", C.support, false], ["resistance", C.resistance, false], ["stop loss", C.sl, true], ["take profit", C.tp, true]];
    let lx = PR.L + 8; const ly = PR.T + (S.check ? 8 : 24);
    ctx.textAlign = "left"; ctx.textBaseline = "middle"; ctx.lineWidth = 2;
    for (const [lab, col, dash] of items) {
      ctx.strokeStyle = col; ctx.setLineDash(dash ? [4, 3] : []);
      ctx.beginPath(); ctx.moveTo(lx, ly); ctx.lineTo(lx + 16, ly); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = C.text2; ctx.fillText(lab, lx + 20, ly); lx += 28 + ctx.measureText(lab).width;
    }
  }
  cv._map = { x, y, i0, i1, bw, vis };
  drawEquity();
}
function barAtTime(sec) {
  const t = S.prices.t; let lo = 0, hi = t.length - 1;
  while (lo < hi) { const m = (lo + hi + 1) >> 1; if (t[m] <= sec) lo = m; else hi = m - 1; }
  return lo;
}
function drawEquity() {
  const cv = $("equity");
  const { ctx, w, h } = setupCanvas(cv);
  const eq = S.check && S.check.equity;
  if (!S.prices || !eq || !eq.t.length) { ctx.fillStyle = C.text3; ctx.fillText("Waiting for the first test…", 20, h / 2); cv._map = null; return; }
  const { i0, i1 } = priceView();
  const bw = (w - PR.L - PR.R) / (i1 - i0);
  const x = (i) => PR.L + (i - i0 + 0.5) * bw;
  const pts = eq.t.map((t, k) => ({ i: barAtTime(t), v: eq.v[k], dd: eq.dd[k] })).filter((p) => p.i >= i0 - 1 && p.i <= i1);
  const base = S.check.initial_balance;
  const vals = pts.map((p) => p.v).concat([base]);
  let lo = Math.min(...vals), hi = Math.max(...vals);
  const pad = (hi - lo) * 0.1 || 10; lo -= pad; hi += pad;
  const y = (v) => 6 + (hi - v) / (hi - lo) * (h - 12);
  ctx.strokeStyle = C.grid; ctx.fillStyle = C.text3; ctx.textAlign = "left"; ctx.textBaseline = "middle";
  for (const t of niceTicks(lo, hi, 3)) { const yy = Math.round(y(t)) + 0.5; ctx.beginPath(); ctx.moveTo(PR.L, yy); ctx.lineTo(w - PR.R, yy); ctx.stroke(); ctx.fillText(fmtInt(t), w - PR.R + 6, yy); }
  ctx.save(); ctx.beginPath(); ctx.rect(PR.L, 0, w - PR.L - PR.R, h); ctx.clip();
  const yb = Math.round(y(base)) + 0.5;
  ctx.setLineDash([4, 4]); ctx.strokeStyle = C.text2; ctx.beginPath(); ctx.moveTo(PR.L, yb); ctx.lineTo(w - PR.R, yb); ctx.stroke(); ctx.setLineDash([]);
  ctx.strokeStyle = C.accent; ctx.lineWidth = 2; ctx.beginPath();
  pts.forEach((p, k) => (k ? ctx.lineTo(x(p.i), y(p.v)) : ctx.moveTo(x(p.i), y(p.v))));
  ctx.stroke();
  const lab = "start balance " + fmtInt(base), lw = ctx.measureText(lab).width + 8;
  ctx.fillStyle = C.surface; ctx.fillRect(w - PR.R - lw - 4, yb - 8, lw, 16);
  ctx.fillStyle = C.text2; ctx.textBaseline = "middle"; ctx.fillText(lab, w - PR.R - lw, yb);
  if (S.hover && S.hover.i !== undefined) {
    const xx = Math.round(x(S.hover.i)) + 0.5;
    ctx.strokeStyle = C.text3; ctx.setLineDash([3, 3]); ctx.beginPath(); ctx.moveTo(xx, 0); ctx.lineTo(xx, h); ctx.stroke(); ctx.setLineDash([]);
  }
  ctx.restore();
  cv._map = { x, y, pts };
}
function tradeTip(t) {
  return [
    [t.side === "long" ? "▲ Long (buy)" : "▼ Short (sell)", `${fmt(t.lots, 2)} lots`],
    ["Open", `${t.entry_time.slice(0, 16).replace("T", " ")} at ${fmt(t.entry_price)}`],
    ["Close", `${t.exit_time.slice(0, 16).replace("T", " ")} at ${fmt(t.exit_price)} (${t.exit_reason})`],
    ["Result", `${fmtUsd(t.net_pnl)} after costs (costs ${fmt(t.costs)}, swap ${fmt(t.swap)})`],
  ].concat(isNum(t.initial_stop) ? [
    ["Stop loss", `start ${fmt(t.initial_stop)} → last ${fmt(t.final_stop)} (moved ${fmtInt(t.stop_moves)}×)`],
    ["Take profit", isNum(t.take_profit) ? fmt(t.take_profit) : "none"],
    ["Result in R", isNum(t.r_multiple) ? (t.r_multiple >= 0 ? "+" : "") + fmt(t.r_multiple) + " R" : "n/a"],
  ] : []);
}
function bindPrice() {
  const cv = $("price"), tip = $("price-tip");
  let drag = null;
  cv.addEventListener("mousemove", (ev) => {
    const m = cv._map; if (!m) return;
    const r = cv.getBoundingClientRect(), mx = ev.clientX - r.left, my = ev.clientY - r.top;
    if (drag) {
      const shift = Math.round((drag.x - mx) / m.bw);
      const span = drag.i1 - drag.i0, n = S.prices.t.length;
      let i0 = Math.max(0, Math.min(n - span, drag.i0 + shift));
      S.view = { i0, i1: i0 + span }; $("range").value = "custom-none";
      drawPrice(); return;
    }
    const i = Math.max(m.i0, Math.min(m.i1 - 1, Math.round(m.i0 + (mx - PR.L) / m.bw - 0.5)));
    let trade = null, bd = 10;
    for (const t of m.vis) {
      const d = Math.min(Math.hypot(m.x(t.entry_bar) - mx, m.y(t.entry_price) - my), Math.hypot(m.x(t.exit_bar) - mx, m.y(t.exit_price) - my));
      if (d < bd) { bd = d; trade = t; }
    }
    if (!trade) trade = m.vis.find((t) => i >= t.entry_bar && i <= t.exit_bar && Math.abs(my - m.y(S.prices.c[i])) < 60) || null;
    S.hover = { i, trade };
    drawPrice();
    const P = S.prices;
    const lines = [[fmtTime(P.t[i]) + " UTC", ""], ["O", `${fmt(P.o[i])}  H ${fmt(P.h[i])}  L ${fmt(P.l[i])}  C ${fmt(P.c[i])}`]];
    if (trade) { lines.push(""); lines.push(...tradeTip(trade)); }
    showTip(tip, mx, my, lines, r.width);
  });
  cv.addEventListener("mouseleave", () => { S.hover = null; tip.hidden = true; drag = null; drawPrice(); });
  cv.addEventListener("mousedown", (ev) => { const r = cv.getBoundingClientRect(); drag = { x: ev.clientX - r.left, ...priceView() }; tip.hidden = true; });
  window.addEventListener("mouseup", () => { drag = null; });
  cv.addEventListener("wheel", (ev) => {
    const m = cv._map; if (!m || !S.prices) return;
    ev.preventDefault();
    const r = cv.getBoundingClientRect(), mx = ev.clientX - r.left;
    const n = S.prices.t.length, { i0, i1 } = priceView(), span = i1 - i0;
    const f = ev.deltaY > 0 ? 1.25 : 0.8;
    const ns = Math.max(20, Math.min(n, Math.round(span * f)));
    const anchor = i0 + (mx - PR.L) / m.bw, frac = (anchor - i0) / span;
    let a = Math.round(anchor - frac * ns); a = Math.max(0, Math.min(n - ns, a));
    S.view = { i0: a, i1: a + ns }; $("range").value = "custom-none";
    drawPrice();
  }, { passive: false });
  cv.addEventListener("dblclick", () => { S.view = null; $("range").value = "all"; drawPrice(); });
  const ecv = $("equity"), etip = $("equity-tip");
  ecv.addEventListener("mousemove", (ev) => {
    const m = ecv._map; if (!m || !m.pts.length) return;
    const r = ecv.getBoundingClientRect(), mx = ev.clientX - r.left;
    let best = m.pts[0], bd = Infinity;
    for (const p of m.pts) { const d = Math.abs(m.x(p.i) - mx); if (d < bd) { bd = d; best = p; } }
    S.hover = { i: best.i }; drawPrice();
    showTip(etip, m.x(best.i), m.y(best.v), [[fmtTime(S.prices.t[best.i]) + " UTC", ""], ["Account", fmt(best.v) + " USD"], ["Below peak", fmtPct(best.dd)]], r.width);
  });
  ecv.addEventListener("mouseleave", () => { S.hover = null; etip.hidden = true; drawPrice(); });
  $("range").addEventListener("change", () => {
    const v = $("range").value, n = S.prices ? S.prices.t.length : 0;
    S.view = v === "all" || !n ? null : { i0: Math.max(0, n - Number(v)), i1: n };
    drawPrice();
  });
  $("which").addEventListener("change", () => { S.which = $("which").value; S.checkKey = null; refresh(); });
}

// ---------- page sections ---------------------------------------------------------------
function phaseInfo(st) {
  const age = ageSeconds(st.updated_utc);
  if (st.phase === "failed") return { cls: "pill-fail", text: "Stopped with an error" };
  if (st.phase === "finished") return { cls: "pill-done", text: "Training finished" };
  if (st.phase === "unreadable") return { cls: "pill-fail", text: "Status file unreadable" };
  if (age !== null && age > STALE_S) return { cls: "pill-stale", text: `No update for ${fmtDur(age)}` };
  if (st.phase === "starting") return { cls: "pill-wait", text: "Starting" };
  return { cls: "pill-live", text: "Training live" };
}
function renderRuns() {
  const sel = $("run-select");
  const label = (r) => {
    const st = r.status || {};
    const phase = st.phase === "training" && (ageSeconds(st.updated_utc) ?? 0) > STALE_S ? "no update" : (st.phase || "?");
    return `${st.experiment || "run"} · seed ${st.seed ?? "?"} · ${phase} · ${r.id}`;
  };
  const names = S.runs.map((r) => r.id + "=" + label(r)).join("|");
  if (sel.dataset.names !== names) {
    sel.textContent = "";
    for (const r of S.runs) sel.append(el("option", { value: r.id }, label(r)));
    sel.dataset.names = names;
  }
  if (S.runId) sel.value = S.runId;
}
function renderConn() {
  const pill = $("conn");
  if (S.error) { pill.className = "pill pill-fail"; setText("conn-text", "Viewer cannot read: " + S.error); return; }
  if (!S.run) { pill.className = "pill pill-wait"; setText("conn-text", "Waiting for a run"); return; }
  const p = phaseInfo(S.run.status);
  pill.className = "pill " + p.cls; setText("conn-text", p.text);
}
function sharpeState(s) {
  if (!isNum(s)) return ["no score", ""];
  if (s >= PASS_MARK) return ["✓ at or above pass mark 0.70", "st-good"];
  if (s >= 0) return ["below pass mark 0.70", "st-warn"];
  return ["✗ losing (below 0)", "st-bad"];
}
function renderKpis() {
  const st = S.run.status, last = st.last, best = st.best;
  const total = st.total_steps || 0, steps = st.steps || 0;
  const frac = total ? Math.min(1, steps / total) : 0;
  setText("k-progress", st.phase === "finished" ? "Done" : fmtPct(frac, 0));
  $("k-progress-bar").style.width = (st.phase === "finished" ? 100 : frac * 100).toFixed(1) + "%";
  let note = `${fmtInt(steps)} of ${fmtInt(total)} steps`;
  if (st.phase === "training" && isNum(st.fps) && st.fps > 0) note += ` · ${fmtInt(st.fps)} steps/s · at most ${fmtDur((total - steps) / st.fps)} left`;
  if (st.phase === "finished") note += st.early_stopped ? " · stopped early (no more progress)" : " · full length";
  setText("k-progress-note", note);
  if (last) {
    setText("k-sharpe", fmt(last.sharpe));
    const [t, c] = sharpeState(last.sharpe); setNote("k-sharpe-note", t, c);
    setText("k-net", fmtUsd(last.net_profit));
    setNote("k-net-note", isNum(last.net_profit) ? (last.net_profit >= 0 ? "▲ profit after costs" : "▼ loss after costs") : "after costs", isNum(last.net_profit) ? (last.net_profit >= 0 ? "st-good" : "st-bad") : "");
    setText("k-dd", fmtPct(last.max_drawdown));
    setNote("k-dd-note", isNum(last.max_drawdown) && last.max_drawdown > 0.2 ? "⚠ large fall" : "largest fall from a high", isNum(last.max_drawdown) && last.max_drawdown > 0.2 ? "st-bad" : "");
    setText("k-trades", fmtInt(last.trades));
    setText("k-trades-note", `in the market ${fmtPct(last.exposure, 0)} of the time`);
  } else {
    for (const id of ["k-sharpe", "k-net", "k-dd", "k-trades"]) setText(id, "–");
    setNote("k-sharpe-note", `first test at step ${fmtInt(st.eval_every)}`);
    setText("k-trades-note", "–");
  }
  if (best) {
    setText("k-best", fmt(best.sharpe));
    setText("k-best-note", `at step ${fmtSteps(best.step)} · ${fmtUsd(best.net_profit)}`);
  } else { setText("k-best", "–"); setText("k-best-note", "no test yet"); }
}
function mixBar(id, mix) {
  const box = $(id); box.textContent = "";
  if (!mix) { box.append(el("div", { class: "mix-empty" }, "no data yet")); return; }
  for (const [k, col] of [["flat", C.flat], ["long", C.long], ["short", C.short]]) {
    const v = mix[k] || 0; if (v <= 0) continue;
    const d = el("div", { title: `${k}: ${fmtPct(v, 0)}` }, v >= 0.08 ? fmtPct(v, 0) : "");
    d.style.width = (v * 100).toFixed(1) + "%"; d.style.background = col;
    box.append(d);
  }
}
function mostly(mix) {
  if (!mix) return null;
  const [k, v] = Object.entries(mix).sort((a, b) => b[1] - a[1])[0];
  const word = { flat: "staying out of the market", long: "betting that gold goes up (long)", short: "betting that gold goes down (short)" }[k];
  return `${word} (${fmtPct(v, 0)} of its choices)`;
}
function renderStory() {
  const st = S.run.status, last = st.last, best = st.best, v = st.validation || {};
  const box = $("story"); box.textContent = "";
  const P = (text, cls) => box.append(el("p", cls ? { class: cls } : {}, text));
  const cfg = st.config || {};
  if (String(st.experiment || "").startsWith("M5e") && last) {
    // a fixed rule (M5e), not a trained agent: no practice steps
    const won = isNum(last.net_profit) && last.net_profit >= 0;
    P(`Fixed rule, no training: entry "${cfg.entry || "?"}", trade management "${cfg.management || "?"}". The rule only decides when to enter; the stop loss, take profit and stop moves close the trade.`, "lead");
    P(`On ${v.first_day || "?"} to ${v.last_day || "?"} (validation) it would have ${won ? "made" : "lost"} ${fmtUsd(Math.abs(last.net_profit)).slice(1)} after costs with ${fmtInt(last.trades)} trades, Sharpe ${fmt(last.sharpe)}. Red dashed line: the stop loss, moved up step by step. Green dashed: the take profit. Teal and purple: support and resistance.`);
    P("Remember: a good score in one test can be luck. The M5e report decides with the full checks (walk-forward, luck check).", "muted");
    mixBar("mix-train", null); mixBar("mix-val", null);
    $("seeds").hidden = true;
    return;
  }
  if (st.phase === "failed") P(`Training stopped with an error: ${st.error || "unknown"}. Nothing was traded.`, "lead");
  else if (st.phase === "starting") P("Getting ready: loading prices and building the AI.", "lead");
  else if (st.phase === "finished") P(`Training finished after ${fmtInt(st.steps)} steps. The best test (step ${fmtSteps(best && best.step)}) is the version that is kept.`, "lead");
  else P(`The AI is practicing on older gold prices (TRAIN). It has done ${fmtInt(st.steps)} of up to ${fmtInt(st.total_steps)} practice steps.`, "lead");
  if (last) {
    const won = isNum(last.net_profit) && last.net_profit >= 0;
    P(`Latest test (step ${fmtSteps(last.step)}), on ${v.first_day || "?"} to ${v.last_day || "?"}, data it never practiced on: it would have ${won ? "made" : "lost"} ${fmtUsd(Math.abs(last.net_profit)).slice(1)} after costs with ${fmtInt(last.trades)} trades. Its score (Sharpe ${fmt(last.sharpe)}) is ${isNum(last.sharpe) && last.sharpe >= PASS_MARK ? "at or above" : "below"} the pass mark 0.70.`);
  } else if (st.phase === "training") {
    P(`The first test on unseen data comes at step ${fmtInt(st.eval_every)}. After that, a new test every ${fmtInt(st.eval_every)} steps.`);
  }
  if (best && last && best.step !== last.step) P(`Best test so far: Sharpe ${fmt(best.sharpe)} at step ${fmtSteps(best.step)}.`);
  if (st.phase === "training" && last) {
    const left = Math.max(0, (st.patience || 0) - (st.no_improve || 0));
    const minNote = st.min_steps && st.steps < st.min_steps ? ` (not before step ${fmtInt(st.min_steps)})` : "";
    P(st.no_improve ? `The last ${st.no_improve} test(s) did not beat the best. If ${left} more do not, training stops early${minNote}.` : "The latest test is the best so far.");
  }
  const m = mostly(st.train_actions);
  if (m && st.phase === "training") P(`While practicing it is mostly ${m}.`);
  P("Remember: a good score in one test can be luck. A real edge must hold across seeds and in walk-forward tests.", "muted");
  mixBar("mix-train", st.train_actions);
  mixBar("mix-val", last && last.actions);
  // seeds of the same experiment
  const plan = S.run.plan, seeds = $("seeds");
  seeds.textContent = "";
  seeds.hidden = !plan;
  if (plan) {
    seeds.append(el("span", { class: "muted" }, `Experiment "${plan.experiment}":`));
    for (const sd of plan.seeds) {
      const done = plan.done && plan.done[String(sd)];
      const cur = sd === st.seed;
      const txt = done ? `Sharpe ${fmt(done.sharpe)} · ${fmtUsd(done.net_profit)}` : (cur ? (st.phase === "finished" ? "checking results" : "training now") : "waiting");
      seeds.append(el("span", { class: "seed" + (cur ? " cur" : "") }, el("b", {}, `Seed ${sd}`), " " + (done ? "✓ " : "") + txt));
    }
  }
}
function renderLearning() {
  const prog = S.run.progress || [];
  const bestStep = S.run.status.best && S.run.status.best.step;
  smallChart($("c-sharpe"), {
    points: prog.map((p) => ({ x: p.step, y: p.sharpe, mark: p.step === bestStep, raw: p })), dots: true,
    refs: [{ y: PASS_MARK, label: "pass mark 0.70" }, { y: 0, label: "" }], empty: "Waiting for the first test…",
    tip: (p) => [[`Step ${fmtInt(p.x)}`, p.mark ? "★ best" : ""], ["Sharpe", fmt(p.y)], ["Profit", fmtUsd(p.raw.net_profit)], ["Trades", fmtInt(p.raw.trades)]],
  });
  smallChart($("c-net"), {
    points: prog.map((p) => ({ x: p.step, y: p.net_profit, raw: p })), bars: true, yFmt: (v) => fmtInt(v),
    empty: "Waiting for the first test…",
    tip: (p) => [[`Step ${fmtInt(p.x)}`, ""], ["Profit", fmtUsd(p.y) + " after costs"], ["Max drawdown", fmtPct(p.raw.max_drawdown)]],
  });
  const ro = S.run.rollouts || [];
  smallChart($("c-reward"), {
    points: ro.map((r) => ({ x: r.step, y: r.reward_mean, raw: r })), yFmt: (v) => v.toExponential(1), color: "#00a888",
    empty: "Waiting for the first practice round…",
    tip: (p) => [[`Step ${fmtInt(p.x)}`, ""], ["Avg reward", isNum(p.y) ? p.y.toExponential(3) : "n/a"], ["Long / short / flat", p.raw.actions ? `${fmtPct(p.raw.actions.long, 0)} / ${fmtPct(p.raw.actions.short, 0)} / ${fmtPct(p.raw.actions.flat, 0)}` : "n/a"]],
  });
}
function table(head, rows, numeric) {
  const t = el("table");
  t.append(el("tr", {}, ...head.map((h, i) => el("th", numeric.has(i) ? { class: "n" } : {}, h))));
  for (const r of rows) t.append(el("tr", {}, ...r.map((c, i) => el("td", numeric.has(i) ? { class: "n" } : {}, c))));
  return el("div", { class: "scroll" }, t);
}
function renderAdvanced() {
  const ro = S.run.rollouts || [], lastRo = ro[ro.length - 1];
  const stats = $("adv-stats"); stats.textContent = "";
  if (lastRo && lastRo.stats && Object.keys(lastRo.stats).length) {
    const rows = Object.entries(lastRo.stats).map(([k, v]) => [k, isNum(v) ? (Math.abs(v) < 0.01 && v !== 0 ? v.toExponential(3) : fmt(v, 4)) : "n/a"]);
    rows.push(["steps per second", fmtInt(lastRo.fps)]);
    stats.append(table(["Value", "Latest"], rows, new Set([1])));
  } else stats.append(el("p", { class: "muted" }, "No PPO update yet."));
  const prog = S.run.progress || [];
  const checks = $("adv-checks"); checks.textContent = "";
  checks.append(prog.length ? table(["Step", "Best?", "Sharpe", "Profit (USD)", "Max DD", "Trades", "In market", "Long share", "Profit factor"],
    prog.slice().reverse().map((p) => [fmtInt(p.step), p.best ? "★" : "", fmt(p.sharpe), fmt(p.net_profit), fmtPct(p.max_drawdown), fmtInt(p.trades), fmtPct(p.exposure, 0), fmtPct(p.long_share, 0), fmt(p.profit_factor)]),
    new Set([0, 2, 3, 4, 5, 6, 7, 8])) : el("p", { class: "muted" }, "No test yet."));
  const tr = $("adv-trades"); tr.textContent = "";
  const trades = (S.check && S.check.trades) || [];
  const managed = trades.some((t) => isNum(t.initial_stop));
  const head = ["Side", "Lots", "Open (UTC)", "Open price", "Close (UTC)", "Close price", "Why closed", "Result (USD)"].concat(managed ? ["First SL", "Last SL", "TP", "R"] : []);
  tr.append(trades.length ? table(head,
    trades.slice(-200).reverse().map((t) => [t.side === "long" ? "▲ long" : "▼ short", fmt(t.lots), t.entry_time.slice(0, 16).replace("T", " "), fmt(t.entry_price), t.exit_time.slice(0, 16).replace("T", " "), fmt(t.exit_price), t.exit_reason, fmt(t.net_pnl)].concat(managed ? [fmt(t.initial_stop), fmt(t.final_stop), isNum(t.take_profit) ? fmt(t.take_profit) : "–", isNum(t.r_multiple) ? fmt(t.r_multiple) : "–"] : [])),
    new Set(managed ? [1, 3, 5, 7, 8, 9, 10, 11] : [1, 3, 5, 7])) : el("p", { class: "muted" }, "No trades in the shown test."));
  const cfgBox = $("adv-config"); cfgBox.textContent = "";
  const cfg = S.run.status.config || {};
  const rows = Object.entries(cfg).map(([k, v]) => [k, typeof v === "object" ? JSON.stringify(v) : String(v)]);
  rows.push(["patience (tests without progress)", String(S.run.status.patience)], ["validation period", `${(S.run.status.validation || {}).first_day} to ${(S.run.status.validation || {}).last_day}`]);
  cfgBox.append(table(["Setting", "Value"], rows, new Set()));
  setText("foot-run", `run: ${S.run.id} · last update ${S.run.status.updated_utc || "n/a"}`);
  const sub = S.check ? `Validation period ${(S.run.status.validation || {}).first_day} to ${(S.run.status.validation || {}).last_day} (never used for practice) · showing ${S.which === "best" ? "the best" : "the latest"} test, step ${fmtInt(S.check.step)} · ${fmtInt(trades.length)} trades · prices are bid, times UTC`
    : "Validation period (data the AI never trained on)";
  setText("chart-sub", sub);
}

// ---------- automatic search overview (D-122) -------------------------------------------
function resultText(r) {
  if (r.status === "failed") return ["stopped with an error", "st-bad"];
  if (r.status !== "done") {
    const a = r.agent || {};
    if (r.status === "walk_forward") return ["passed! walk-forward test running", "st-good"];
    return [a.agent_now ? `training now: agent ${a.agent_now} of ${a.of}` : (a.phase || "starting"), "st-warn"];
  }
  if (r.result === "FINALIST") return ["★ FINALIST (passed everything)", "st-good"];
  if (r.result === "walk-forward fail") return ["passed validation, failed walk-forward", "st-warn"];
  return ["did not pass", "st-bad"];
}
function seedButtons(r) {
  const box = el("span");
  for (const sd of r.seeds || []) {
    const b = el("button", { class: "seed-btn" + (sd.run_id && sd.run_id === S.runId ? " on" : ""), type: "button",
      title: sd.run_id ? `Show agent ${sd.seed} of this setup in the chart below` : "No chart for this agent yet" }, String(sd.seed));
    if (sd.run_id) b.addEventListener("click", () => pickRun(sd.run_id)); else b.disabled = true;
    box.append(b);
  }
  return box;
}
function renderSearch() {
  const box = $("search");
  const all = (S.search && S.search.searches) || [];
  if (!all.length) { box.hidden = true; return; }
  box.hidden = false;
  const s = all[0];
  setText("search-sub", `${s.symbol} · plan of ${fmtInt(s.plan_size)} setups · ${fmtInt(s.finished)} finished · about ${fmtInt(s.setups_fit_in_budget)} fit in the trial budget · trials used ${fmtInt(s.trials_logged)} of ${fmtInt(s.trial_budget)} · updated ${(s.updated_utc || "").slice(0, 16).replace("T", " ")} UTC`);
  const now = $("search-now"); now.textContent = "";
  const passed = (s.setups || []).filter((r) => r.result === "FINALIST" || r.result === "walk-forward fail").length;
  const cur = s.current;
  if (cur) {
    const a = cur.agent || {};
    const what = cur.status === "walk_forward" ? "it passed validation; the walk-forward test is running"
      : a.agent_now ? `agent ${a.agent_now} of ${a.of} is training` : (a.phase || "starting");
    now.append(el("div", { class: "big" }, `Now: setup ${cur.index} of about ${fmtInt(s.setups_fit_in_budget)} · ${what}`),
      el("div", { class: "muted" }, cur.label || cur.name));
  } else {
    const stop = s.last_stop || {};
    const why = { plan_done: "every setup has run", budget: "the trial budget is full (your decision needed)", finalist: "a finalist was found",
      stop_file: "paused with the STOP file", time_limit: "paused (time limit)", setup_limit: "paused (setup limit)", error: "stopped with an error" }[stop.reason] || "not running";
    now.append(el("div", { class: "big" }, `Search not running: ${why}`));
  }
  const verdict = s.finalist ? ["★ A finalist passed validation and walk-forward. The sealed test stays closed until you decide.", "st-good"]
    : passed ? [`${passed} setup(s) passed validation but failed the walk-forward test. No winner yet.`, "st-warn"]
    : [`No setup has passed yet (${fmtInt(s.finished)} finished).`, "st-bad"];
  now.append(el("div", {}, el("span", { class: "st " + verdict[1] }, verdict[0])));
  const rows = (s.setups || []).slice().reverse().map((r) => {
    const t = r.team || {};
    const seeds = (r.seeds || []).filter((x) => isNum(x.net_profit));
    const prof = seeds.filter((x) => x.net_profit > 0).length;
    const best = seeds.length ? Math.max(...seeds.map((x) => x.net_profit)) : null;
    const [txt, cls] = resultText(r);
    return { now: r.status !== "done" && r.status !== "failed", cells: [String(r.index), r.label || r.name,
      el("span", { class: "st " + cls }, txt), isNum(t.net_profit) ? fmtUsd(t.net_profit) : "–",
      isNum(t.sharpe) ? fmt(t.sharpe) : "–", isNum(t.trades) ? fmtInt(t.trades) : "–",
      seeds.length ? `${prof} of ${seeds.length}` : "–", isNum(best) ? fmtUsd(best) : "–",
      isNum(r.dsr) ? fmt(r.dsr, 3) : "–", seedButtons(r)] };
  });
  const head = ["#", "Setup", "Result", "Team profit", "Team Sharpe", "Team trades", "Agents in profit", "Best agent profit", "DSR (needs 0.95)", "Agents' charts"];
  const numeric = new Set([0, 3, 4, 5, 6, 7, 8]);
  const tbl = el("table");
  tbl.append(el("tr", {}, ...head.map((h, i) => el("th", numeric.has(i) ? { class: "n" } : {}, h))));
  for (const r of rows) tbl.append(el("tr", r.now ? { class: "now" } : {}, ...r.cells.map((c, i) => el("td", numeric.has(i) ? { class: "n" } : {}, c))));
  const tb = $("search-table"); tb.textContent = "";
  tb.append(rows.length ? el("div", { class: "scroll" }, tbl) : el("p", { class: "muted" }, "No setup has started yet."));
}
function renderAgentCard() {
  const box = $("agent-card");
  const all = (S.search && S.search.searches) || [];
  let hit = null;
  for (const srch of all) for (const r of srch.setups || []) for (const sd of r.seeds || []) {
    if (sd.run_id && sd.run_id === S.runId && sd.card) hit = { r, sd };
  }
  box.textContent = "";
  if (!hit) { box.hidden = true; return; }
  box.hidden = false;
  const c = hit.sd.card;
  const list = (items) => items.length ? el("ul", {}, ...items.map((x) => el("li", {}, x))) : el("p", { class: "muted" }, "n/a");
  const vcls = c.verdict.startsWith("good") ? "st-good" : c.verdict.startsWith("weak") ? "st-bad" : "st-warn";
  box.append(el("h3", {}, `What agent ${c.seed} of setup ${hit.r.index} learned (${hit.r.label || hit.r.name})`),
    el("div", { class: "sentence" }, c.sentence),
    el("div", {}, "Verdict: ", el("span", { class: "st " + vcls }, c.verdict),
      ` · validation profit ${fmtUsd(hit.sd.net_profit)}, Sharpe ${fmt(hit.sd.sharpe)}, ${fmtInt(hit.sd.trades)} trades`));
  const looks = (c.looks_at || []).map((x) => `${x.words}: Sharpe drops ${fmt(x.sharpe_drop)} without it`);
  box.append(el("div", { class: "cols" },
    el("div", {}, el("div", { class: "k" }, "Its habits"), list(c.habits || [])),
    el("div", {}, el("div", { class: "k" }, "Where it makes and loses money"), list(c.where || [])),
    el("div", {}, el("div", { class: "k" }, "What it looks at (most important first)"),
      looks.length ? list(looks) : el("p", { class: "muted" }, c.importance_note || "n/a"))));
  if ((c.warnings || []).length) box.append(el("div", {}, el("span", { class: "st st-bad" }, "Warnings: " + c.warnings.join("; "))));
  box.append(el("p", { class: "muted" }, "The agent is a small neural network and cannot explain itself; this card describes it from the outside, on validation data. A clear story can still be luck."));
}
function pickRun(id) {
  S.runId = id; S.follow = S.runs.length > 0 && id === S.runs[0].id;
  S.pricesKey = null; S.checkKey = null;
  refresh().then(() => { const c = $("content"); if (c && !c.hidden) c.scrollIntoView({ behavior: "smooth" }); });
}
function render() {
  renderRuns(); renderConn(); renderSearch(); renderAgentCard();
  const has = !!S.run;
  $("empty").hidden = has || !!S.error;
  $("content").hidden = !has;
  if (!has) return;
  renderKpis(); renderStory(); renderLearning(); renderAdvanced(); drawPrice();
}

// ---------- data loading ----------------------------------------------------------------
async function refresh() {
  if (Date.now() - S.searchAt > SEARCH_POLL_MS) {
    S.searchAt = Date.now();
    try { S.search = await getJson("/api/search"); } catch (e) { console.error("search overview:", e); S.search = null; }
  }
  try {
    const runs = await getJson("/api/runs");
    S.runs = runs.runs || [];
    if (!S.runs.length) { S.run = null; S.runId = null; S.error = null; render(); return; }
    // Follow the newest run (the seed training now) unless the user picked another one.
    if (S.follow || !S.runs.some((r) => r.id === S.runId)) {
      if (S.runId !== S.runs[0].id) { S.runId = S.runs[0].id; S.pricesKey = null; S.checkKey = null; }
    }
    S.run = await getJson("/api/run?id=" + encodeURIComponent(S.runId));
    const st = S.run.status;
    const pk = S.runId + "|" + st.started_utc;
    if (S.pricesKey !== pk) {
      const pr = await getJson("/api/prices?id=" + encodeURIComponent(S.runId));
      S.prices = pr.empty ? null : pr; S.pricesKey = pr.empty ? null : pk; S.view = null;
    }
    const which = S.which === "best" && !S.run.has_best ? "latest" : S.which;
    const ck = pk + "|" + which + "|" + st.checks;
    if (S.checkKey !== ck) {
      const c = await getJson(`/api/check?id=${encodeURIComponent(S.runId)}&which=${which}`);
      S.check = c.empty ? null : c; S.checkKey = ck;
    }
    S.error = null; S.lastOk = Date.now();
  } catch (e) {
    S.error = e.message || String(e);
  }
  render();
}
function start() {
  $("run-select").addEventListener("change", () => {
    S.runId = $("run-select").value; S.follow = S.runs.length > 0 && S.runId === S.runs[0].id;
    S.pricesKey = null; S.checkKey = null; S.searchAt = 0; refresh();
  });
  bindPrice();
  for (const id of ["c-sharpe", "c-net", "c-reward"]) bindSmallHover($(id));
  let rt = null;
  window.addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(render, 120); });
  refresh();
  setInterval(refresh, POLL_MS);
}
document.addEventListener("DOMContentLoaded", start);
