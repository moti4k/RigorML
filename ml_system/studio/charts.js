"use strict";
const $ = (id) => document.getElementById(id);
function pref(key, value) {
  try {
    if (value != null) localStorage.setItem(key, value);
    return localStorage.getItem(key);
  } catch {
    return null;
  }
}
let ru = pref("rigorLang") ? pref("rigorLang") === "ru" : navigator.language.startsWith("ru");
const t = (a, b) => (ru ? b : a);
const esc = (v) =>
  String(v ?? "").replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c],
  );
const f = (v, n = 4) => (Number.isFinite(v) ? v.toFixed(n) : "—");
const sign = (v, n = 4) => (Number.isFinite(v) ? (v > 0 ? "+" : "") + f(v, n) : "—");
const time = (v, seconds = false) =>
  v
    ? new Date(v * 1000).toLocaleTimeString(ru ? "ru-RU" : "en-GB", {
        hour12: false,
        hour: "2-digit",
        minute: "2-digit",
        ...(seconds ? { second: "2-digit" } : {}),
      })
    : "—";
const duration = (v) =>
  !Number.isFinite(v)
    ? "—"
    : v < 60
      ? f(v, 1) + t(" s", " с")
      : v >= 3600
        ? Math.floor(v / 3600) + t("h ", "ч ") + Math.floor((v % 3600) / 60) + t("m", "м")
        : Math.floor(v / 60) + t("m ", "м ") + Math.floor(v % 60) + t("s", "с");
const gb = (v, n = 1) => (Number.isFinite(v) ? f(v, n) + t(" GiB", " ГиБ") : "—");
const icon = (k) => `<svg class="ic" aria-hidden="true"><use href="#i-${k}"/></svg>`;
const paintColors = ["teal", "violet", "sky", "orange"];
const line = (a, b) => `<div class="between">${a}${b}</div>`;
const stat = (k, v, good = false) =>
  `<div class="stat ${good ? "good" : ""}"><small>${esc(k)}</small><b>${esc(v)}</b></div>`;
const table = (heads, rows) =>
  `<div class="scroll"><table><thead><tr>${heads.map((k) => `<th>${esc(k)}</th>`).join("")}</tr></thead><tbody>${rows.map((r) => "<tr>" + r.map((x) => `<td>${esc(x)}</td>`).join("") + "</tr>").join("")}</tbody></table></div>`;
function html(id, txt) {
  const el = $(id);
  if (el._content === txt) return;
  const kept = [...el.querySelectorAll("details[open]")].map((e) => e.id);
  const key = el.contains(document.activeElement) ? document.activeElement.dataset.focus : null;
  const scroll = Array.from(el.querySelectorAll(".scroll"), (x) => x.scrollLeft);
  el.innerHTML = txt;
  el._content = txt;
  for (const d of kept) if ($(d)) $(d).open = true;
  el.querySelectorAll(".scroll").forEach((e, i) => {
    if (scroll[i]) e.scrollLeft = scroll[i];
  });
  if (key) el.querySelector('[data-focus="' + CSS.escape(key) + '"]')?.focus({ preventScroll: true });
}
function options(id, rows) {
  const el = $(id),
    v = el.value;
  html(id, rows.map(([k, a]) => `<option value="${esc(k)}">${esc(a)}</option>`).join(""));
  if (rows.some((r) => r[0] === v)) el.value = v;
}
function spark(arr, cls, key) {
  const nums = arr.filter(Number.isFinite);
  if (nums.length < 2) return "";
  const lo = Math.min(...nums),
    hi = Math.max(...nums);
  const step = 100 / (arr.length - 1);
  let path = "",
    on = false;
  arr.forEach((v, i) => {
    if (!Number.isFinite(v)) {
      on = false;
      return;
    }
    path +=
      (on ? "L" : "M") + f(i * step, 2) + " " + f(hi === lo ? 21 : 34 - (29 * (v - lo)) / (hi - lo), 2);
    on = true;
  });
  return `<svg class="spark ${cls}" aria-hidden="true" viewBox="0 0 100 40" preserveAspectRatio="none">
 <defs><linearGradient id="sp-${key}" x1="0%" y1="0%" x2="0%" y2="100%"><stop stop-color="currentColor" stop-opacity=".18"/><stop offset="1" stop-color="currentColor" stop-opacity=".01"/></linearGradient></defs>
 ${nums.length === arr.length ? `<path d="${path}L100 40H0Z" fill="url(#sp-${key})"/>` : ""}
 <path d="${path}" stroke="currentColor" fill="none" stroke-width="1.75" stroke-linejoin="round" vector-effect="non-scaling-stroke"/></svg>`;
}
const graphs = new Map();
function plot(
  key,
  series,
  { clock = false, axis = "", fixed = false, precision = 4, units = "", compact = false } = {},
) {
  const xs = [...new Set(series.flatMap((s) => s.points.map((p) => p[0])))].sort((a, b) => a - b);
  const nums = series.flatMap((s) => s.points.map((p) => p[1])).filter(Number.isFinite);
  if (!nums.length) return `<p class="empty">${t("Waiting for observations", "Ожидание данных")}</p>`;
  const W = innerWidth < 560 ? 350 : innerWidth < 1150 ? 510 : 690,
    H = compact ? 186 : 232,
    L = 53,
    B = H - 28,
    R = W - 20,
    U = 14;
  const lo = Math.min(...nums),
    hi = Math.max(...nums),
    pad = Math.max((hi - lo) * 0.1, Math.abs(hi) * 0.003, 1e-6);
  const min = fixed ? 0 : lo - pad,
    max = fixed ? 100 : hi + pad;
  const x = (v) => (xs.length === 1 ? (L + R) / 2 : L + ((R - L) * (v - xs[0])) / (xs.at(-1) - xs[0]));
  const y = (v) => B - ((B - U) * (v - min)) / (max - min);
  const tick = (v) => (clock ? time(v, xs.at(-1) - xs[0] < 180) : String(v));
  let grid = "",
    marks = "",
    legend = "",
    description = "";
  for (let i = 0; i < 5; i++) {
    const v = min + ((max - min) * i) / 4;
    const txt = fixed
      ? f(v, 0) + "%"
      : Math.abs(v) > 9999
        ? v.toExponential(1)
        : String(Number(v.toPrecision(3)));
    grid += `<path d="M${L} ${y(v)}H${R}"/><text x="${L - 10}" y="${y(v) + 4}" text-anchor="end">${txt}</text>`;
  }
  const steps = Math.min(xs.length, W < 410 ? 4 : clock ? 5 : 7);
  for (let i = 0; i < steps; i++) {
    const v = xs[steps === 1 ? 0 : Math.round(((xs.length - 1) * i) / (steps - 1))];
    grid += `<text x="${x(v)}" y="${B + 21}" text-anchor="${i === steps - 1 ? "end" : i === 0 ? "start" : "middle"}">${esc(tick(v))}</text>`;
  }
  const rows = xs.map((val) => [val]);
  series.forEach(({ label, points, color }, index) => {
    const cls = color || paintColors[index % 4],
      mapping = new Map(points);
    let d = "",
      dots = "",
      on = false,
      last = null;
    rows.forEach((row) => {
      const a = row[0],
        b = mapping.get(a);
      row.push(b);
      if (!Number.isFinite(b)) {
        // Preserve gaps in telemetry. Stages reported at different steps can still form a curve.
        if (mapping.has(a)) on = false;
        return;
      }
      d += (on ? "L" : "M") + f(x(a), 2) + " " + f(y(b), 2);
      on = true;
      last = [a, b];
      if (xs.length < 16) dots += `<circle cx="${x(a)}" cy="${y(b)}" r="3.5"/>`;
    });
    if (!last) return;
    const id = "fill-" + key + "-" + index;
    const area =
      !d.slice(1).includes("M") &&
      xs.length > 1 &&
      xs.every((v) => Number.isFinite(mapping.get(v))) &&
      index === 0;
    marks += `<g class="${cls}">${area ? `<defs><linearGradient id="${id}" x1="0%" y1="0%" x2="0%" y2="100%"><stop stop-color="currentColor" stop-opacity=".15"/><stop offset="1" stop-color="currentColor" stop-opacity="0"/></linearGradient></defs><path fill="url(#${id})" d="${d} L${R} ${B}H${L}Z"/>` : ""}
 <path class="seriesLine" d="${d}" fill="none" stroke="currentColor" stroke-width="2.4" vector-effect="non-scaling-stroke" stroke-linejoin="round" stroke-linecap="round"/>
 ${dots}<circle cx="${x(last[0])}" cy="${y(last[1])}" r="4.3"/></g>`;
    legend += `<span class="key"><i class="${cls}"></i>${esc(label)} <b>${f(last[1], precision)}${units}</b></span>`;
    description += label + " " + f(last[1], precision) + units + " ";
  });
  graphs.set(key, { rows, x, series, W, axis, tick, precision, units });
  return `<div class="figure" data-plot="${key}" data-focus="${key}" tabindex="0" role="group" aria-label="${esc(axis + " · " + description + t("Use arrow keys to inspect", "Для просмотра используйте стрелки"))}">
 <svg role="img" aria-label="${esc(description)}" viewBox="0 0 ${W} ${H}" class="plot">
 <g class="grid">${grid}</g>${marks}<path class="cursor" visibility="hidden" d="M0 ${U} V${B}"/></svg><div class="tip" aria-live="polite"></div></div><div class="legend">${legend}<small>${esc(axis)}</small></div>`;
}
function highlight(e) {
  const el = e.target.closest("[data-plot]");
  if (!el || el.id === "lensFrame") return;
  const g = graphs.get(el.dataset.plot);
  if (!g) return;
  const rect = el.querySelector("svg").getBoundingClientRect();
  let k = Number(el.dataset.index ?? g.rows.length - 1);
  if (e.type === "keydown") {
    if (!["ArrowLeft", "ArrowRight", "Escape"].includes(e.key)) return;
    e.preventDefault();
    k += e.key === "ArrowRight" ? 1 : -1;
  } else if (e.type === "pointermove") {
    const target = ((e.clientX - rect.left) * g.W) / rect.width;
    k = g.rows.reduce(
      (best, row, i) =>
        Math.abs(g.x(row[0]) - target) < Math.abs(g.x(g.rows[best][0]) - target) ? i : best,
      0,
    );
  }
  k = Math.min(g.rows.length - 1, Math.max(0, k));
  el.dataset.index = k;
  const row = g.rows[k],
    tip = el.querySelector(".tip"),
    cursor = el.querySelector(".cursor");
  if (["pointerleave", "focusout"].includes(e.type) || e.key === "Escape") {
    tip.hidden = true;
    cursor.setAttribute("visibility", "hidden");
    return;
  }
  const px = g.x(row[0]);
  cursor.setAttribute("transform", "translate(" + px + " 0)");
  cursor.setAttribute("visibility", "visible");
  tip.innerHTML = `<b>${esc(g.axis)} · ${esc(g.tick(row[0]))}</b>${g.series.map((s, i) => `<div>${esc(s.label)} &nbsp; ${f(row[i + 1], g.precision)}${g.units}</div>`).join("")}`;
  tip.hidden = false;
  tip.classList.toggle("left", px > g.W * 0.56);
}
for (const ev of ["pointermove", "focusin", "focusout", "keydown"])
  document.addEventListener(ev, highlight);
document.addEventListener(
  "pointerleave",
  (e) => {
    if (e.target instanceof Element && e.target.matches("[data-plot]")) highlight(e);
  },
  true,
);
