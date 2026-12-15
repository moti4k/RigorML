"use strict";
const $ = (id) => document.getElementById(id);
let ru = localStorage.rigorLang ? localStorage.rigorLang === "ru" : navigator.language.startsWith("ru");
const t = (en, rs) => (ru ? rs : en);
const esc = (v) =>
  String(v ?? "").replace(
    /[&<>"']/g,
    (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c],
  );
const f = (x, n = 4) => (Number.isFinite(x) ? x.toFixed(n) : "—");
function options(id, rows) {
  const el = $(id),
    v = el.value;
  const txt = rows.map(([k, label]) => `<option value="${esc(k)}">${esc(label)}</option>`).join("");
  if (el.innerHTML !== txt) {
    el.innerHTML = txt;
    if (rows.some((r) => r[0] === v)) el.value = v;
  }
}
function html(id, txt) {
  const e = $(id);
  if (e._content === txt) return;
  const kept = [...e.querySelectorAll("details[open]")].map((d) => d.id);
  const old = e.contains(document.activeElement) ? document.activeElement?.dataset.job : null;
  e.innerHTML = txt;
  e._content = txt;
  kept.forEach((id) => {
    if ($(id)) $(id).open = true;
  });
  if (old) e.querySelector('[data-job="' + CSS.escape(old) + '"]')?.focus({ preventScroll: true });
}
const nameStatus = (s) =>
  ru
    ? {
        running: "В работе",
        done: "Готово",
        failed: "Ошибка",
        interrupted: "Прервано",
        queued: "В очереди",
        expired: "Таймаут",
      }[s] || s
    : s.charAt(0).toUpperCase() + s.slice(1);
const badge = (s) => `<span class="status ${esc(s)}">${esc(nameStatus(s))}</span>`;
const line = (a, b) => `<div class="between">${a}${b}</div>`;
const stat = (k, v, good = false) =>
  `<div class="stat ${good ? "good" : ""}"><small>${esc(k)}</small><b>${esc(v)}</b></div>`;
const table = (heads, rows) =>
  `<div class="scroll"><table><thead><tr>${heads.map((k) => `<th>${esc(k)}</th>`).join("")}</tr></thead><tbody>${rows.map((r) => "<tr>" + r.map((x) => `<td>${esc(x)}</td>`).join("") + "</tr>").join("")}</tbody></table></div>`;
const duration = (x) =>
  x == null ? "—" : x < 60 ? f(x, 1) + " s" : Math.floor(x / 60) + "m " + Math.floor(x % 60) + "s";
const help = () =>
  `<p>${t("Queue a small local training run from a second terminal.", "Поставьте учебный запуск в очередь из второго терминала.")}</p><code>python -m rigorml studio demo</code><p>${t("Start a worker if the dashboard is read-only.", "В режиме просмотра запустите обработчик очереди отдельно.")}</p><code>python -m rigorml studio worker</code>`;
let state = null,
  current = "",
  view = "experiments",
  records = null,
  online = false;
function labels() {
  document.documentElement.lang = ru ? "ru" : "en";
  $("lang").textContent = ru ? "EN" : "RU";
  const nav = {
    experiments: t("Experiments", "Запуски"),
    resources: t("Resources", "Ресурсы"),
    library: t("Methods", "Методы"),
    studies: t("Studies", "Опыты"),
  };
  html(
    "tabs",
    Object.entries(nav)
      .map(
        ([k, v]) =>
          `<button data-view="${k}" class="${k === view ? "active" : ""}" aria-pressed="${k === view}">${v}</button>`,
      )
      .join(""),
  );
  for (const k in nav) $(k).hidden = k !== view;
  $("machines").hidden = ["library", "studies"].includes(view);
  $("host").hidden = ["library", "studies"].includes(view);
  $("search").placeholder = t("Search by task, mechanism or source", "Задача, метод или источник");
  $("kicker").textContent = t("Research workspace", "Исследования");
  document.querySelector("h1").textContent = {
    experiments: t("Experiment monitor", "Мониторинг запусков"),
    resources: t("Compute & memory", "Нагрузка и память"),
    library: t("Method library", "Библиотека методов"),
    studies: t("Study results", "Результаты опытов"),
  }[view];
  options("filter", [
    ["", t("All states", "Все статусы")],
    ...["running", "queued", "done", "failed", "interrupted", "expired"].map((s) => [s, nameStatus(s)]),
  ]);
}
function plot(raw, mini = false, accent = "#00846f") {
  const nums = raw.filter(Number.isFinite);
  if (!nums.length || (mini && nums.length < 2)) return "";
  const w = mini ? 120 : 460,
    h = mini ? 36 : 158,
    l = mini ? 1 : 64,
    r = w - (mini ? 1 : 10),
    b = h - (mini ? 2 : 24);
  let min = Math.min(...nums),
    max = Math.max(...nums);
  const pad = mini
    ? Math.max((max - min) * 0.3, 1)
    : Math.max((max - min) * 0.15, Math.abs(min) * 0.01, 1e-5);
  min -= pad;
  max += pad;
  const x = (i) => l + (r - l) * (raw.length === 1 ? 0.5 : i / (raw.length - 1)),
    y = (v) => b - ((v - min) / (max - min)) * (b - 9);
  let s = "",
    path = "",
    pts = "",
    pen = false;
  if (!mini)
    for (let k = 0; k < 4; k++) {
      const v = min + ((max - min) * k) / 3;
      s += `<path d="M${l} ${y(v)}H${r}" stroke="#e1e9ed"/><text x="${l - 8}" y="${y(v) + 4}" text-anchor="end">${Number(v.toPrecision(4))}</text>`;
    }
  raw.forEach((v, i) => {
    if (!Number.isFinite(v)) {
      pen = false;
      return;
    }
    path += (pen ? "L" : "M") + x(i) + " " + y(v) + " ";
    pen = true;
    if (!mini)
      pts +=
        `<circle cx="${x(i)}" cy="${y(v)}" r="3.7" fill="${accent}" stroke="white" stroke-width="1.5"><title>${i + 1} · ${f(v, 6)}</title></circle>` +
        (i % Math.ceil(raw.length / 10) === 0
          ? `<text x="${x(i)}" y="${b + 18}" text-anchor="middle">${i + 1}</text>`
          : "");
  });
  return `<svg class="${mini ? "spark" : "chart"}" viewBox="0 0 ${w} ${h}" preserveAspectRatio="${mini ? "none" : "xMidYMid meet"}" aria-hidden="true">${s}<path d="${path}" fill="none" stroke="${accent}" stroke-width="2.25" stroke-linejoin="round"/>${pts}</svg>`;
}
function meters() {
  const stream = state.hosts[$("host").value] || [],
    last = stream.at(-1),
    policy = state.settings;
  if (!last || last.offline) {
    html("machines", `<p class="note">${t("Waiting for a host sample", "Ожидание данных с машины")}</p>`);
    html("resources", "");
    return;
  }
  const mem = (x) => x.ram - x.available,
    card = last.gpus[0],
    local = $("host").value === "Local";
  function meter(title, value, hint, fn, color, warn = false) {
    return `<div class="meter"><h3>${esc(title)}</h3><b class="${warn ? "warn" : ""}">${esc(value)}</b>${plot(
      stream.map((x) => (x.offline ? null : fn(x))),
      true,
      color,
    )}<small>${esc(hint)}</small></div>`;
  }
  html(
    "machines",
    `<div class="meters">` +
      meter(
        "CPU",
        f(last.cpu, 1) + "%",
        last.cores + t(" logical CPUs", " логич. ядер"),
        (x) => x.cpu,
        "#1774ce",
      ) +
      meter(
        t("Memory", "Память"),
        f(mem(last), 1) + " GiB",
        f(last.available, 1) + t(" GiB available", " ГиБ доступно"),
        mem,
        "#00846f",
      ) +
      meter(
        card ? "GPU · NVIDIA" : "GPU",
        card && card.busy != null ? f(card.busy, 0) + "%" : "—",
        card
          ? f(card.used, 1) + " / " + f(card.total, 1) + " GiB VRAM"
          : last.arch === "arm64" && last.os === "Darwin"
            ? t("Unified memory", "Общая память")
            : t("No NVIDIA telemetry", "Нет данных NVIDIA"),
        (x) => x.gpus[0]?.busy,
        "#7060c0",
      ) +
      meter(
        t("Free disk", "Место на диске"),
        f(last.free, 1) + " GiB",
        local
          ? t("Reserve ", "Резерв ") + policy.reserve + " GiB"
          : f(last.disk, 0) + " GiB " + t("total", "всего"),
        (x) => x.free,
        "#be722a",
        local && last.free < policy.reserve,
      ) +
      "</div>",
  );
  const active = state.jobs.filter((j) => j.status === "running");
  const childRows = active.flatMap((j) =>
    (j.processes || []).map((p) => [j.label, p.pid, f(p.rss * 1024, 0), f(p.cpu_seconds, 1)]),
  );
  const stats = [
    [t("Physical RAM", "ОЗУ"), f(last.ram, 1) + " GiB"],
    [t("Swap used", "Использование swap"), f(last.swap, 1) + " GiB"],
    [t("Disk read / write", "Диск, чтение / запись"), last.disk_io_mbps?.join(" / ") + " MB/s"],
    [t("Network in / out", "Сеть, вход / выход"), last.net_mbps?.join(" / ") + " MB/s"],
  ].filter((r) => !r[1].includes("undefined"));
  for (const gpu of last.gpus)
    stats.push([gpu.name, f(gpu.temp, 0) + " °C · " + f(gpu.watts, 0) + " W · " + f(gpu.used, 2) + " GiB"]);
  html(
    "resources",
    `<div class="columns"><article class="pad"><h2>${esc(last.os + " · " + last.arch)}</h2>${table([t("Resource", "Ресурс"), t("Current", "Сейчас")], stats)}
 <p class="fine">${t("Sample", "Замер")} ${new Date(last.ts * 1000).toLocaleTimeString()} · ${t("Host totals include other apps.", "Здесь учтены все приложения.")}</p></article>
 <article class="pad"><h2>${t("Local training processes", "Процессы локальных запусков")}</h2>${childRows.length ? table([t("Run", "Запуск"), "PID", "RSS MiB", "CPU s"], childRows) : `<p>${t("No managed training processes running.", "Нет активных процессов под управлением Studio.")}</p>`}
 <p class="fine">${t("RSS can count shared pages more than once. Reservations govern new starts.", "Общие страницы могут учитываться в RSS несколько раз. Резерв влияет на новые запуски.")}</p></article></div>`,
  );
}
function experiment(j) {
  if (!j) return `<div class="pad"><h2>${t("Start a run", "Запустить обучение")}</h2>${help()}</div>`;
  const d = j.data,
    seconds = j.started ? (j.ended || state.now) - j.started : null;
  const stage = {
    Preparing: t("Preparing", "Подготовка"),
    Screening: t("Screening", "Проверка"),
    Frozen: t("Frozen", "Выбор зафиксирован"),
    Audited: t("Audited", "Проверено"),
  }[d.stage];
  let h = `<div class="pad">${line(`<h2>${esc(j.label)}</h2>`, badge(j.status))}
   <div class="meta">${esc([d.domain, d.split, d.metric, stage].filter(Boolean).join(" · ") || j.id)}</div>`;
  if (j.note) h += `<div class="note warn">${esc(j.note)}</div>`;
  if (d.audit) {
    const improve =
      (d.audit.strong - d.audit.selected) * (["accuracy", "ndcg10"].includes(d.metric) ? -1 : 1);
    h += `<hr class="divider"><div class="cap">${t("Held-out audit", "Отложенная проверка")} · ${esc(d.metric)} · ${d.layout.audit.units} ${t("units", "групп")}</div>
   <div class="trio">${stat(t("Starter", "Контроль"), f(d.audit.strong))}${stat(t("Selected", "Выбрано"), f(d.audit.selected), improve > 0)}${stat(t("Gain", "Выигрыш"), (improve > 0 ? "+" : "") + f(improve), improve > 0)}</div>`;
  }
  if (d.tests?.length) {
    h +=
      `<h3>${t("Development trials", "Подбор модели")}</h3>
   <small>${esc(d.metric)} · ${["accuracy", "ndcg10"].includes(d.metric) ? t("higher is better", "выше лучше") : t("lower is better", "ниже лучше")} · ${t("trial order", "по порядку")}</small>` +
      plot(d.tests.map((a) => a.value)) +
      table(
        ["#", t("Candidate", "Кандидат"), t("Score", "Метрика"), "s"],
        d.tests.map((a, i) => [i + 1, a.id, f(a.value), f(a.seconds, 3)]),
      );
    h += `<div class="note">${t("Locked choice", "Зафиксирован выбор")} · <b>${esc(d.choice)}</b><br>${t("Development", "Подбор")} ${f(d.selected)} · ${esc(d.policy)}</div>`;
  }
  if (d.points?.length) {
    const point = d.points.at(-1),
      all = d.points.filter((p) => p[1] === point[1] && p[3] === point[3]);
    h +=
      `<h3>${esc(point[3])} · ${esc(point[1])} ${f(point[2])}</h3><small>${t("Trainer-reported · observation order", "Данные тренера · по порядку")}</small>` +
      plot(all.map((p) => p[2])) +
      table(
        [t("Step", "Шаг"), t("Value", "Значение")],
        all.slice(-4).map((p) => [p[0], f(p[2], 6)]),
      );
  }
  h += `<div class="trio">${stat(t("Wall time", "Время"), duration(seconds))}${stat(t("Peak RSS", "Пик RSS"), j.peak ? f(j.peak * 1024, 0) + " MiB" : "—")}${stat(t("CPU time", "Время CPU"), j.cpu ? duration(j.cpu) : "—")}</div>`;
  if (j.estimate)
    h += `<p class="fine">${t("Previous typical runtime", "Обычная длительность")} · ${duration(j.estimate)}</p>`;
  if (d.budget)
    h += `<div class="fine">${t("Search budget", "Бюджет поиска")} ${d.budget} s · ${t("Used", "Затрачено")} ${duration(d.elapsed)} · ${d.trials} ${t("trials max", "проб макс.")}</div>`;
  h += `<div class="fine">${t("Requested", "Запрошено")} · ${j.ask.threads} CPU · ${j.ask.ram} GiB RAM · ${j.ask.vram} GiB VRAM</div>`;
  if (Object.keys(d.folds || {}).length)
    h +=
      `<details id="folds"><summary>${t("Search folds", "Фолды поиска")} · ${d.search_rows}</summary>` +
      table(
        [t("Model", "Модель"), t("Fold scores", "По фолдам")],
        Object.entries(d.folds).map(([k, v]) => [k, v.map((x) => f(x, 3)).join(" / ")]),
      ) +
      "</details>";
  if (d.menu && Object.keys(d.menu).length)
    h +=
      `<details id="hyp"><summary>${t("Hypotheses", "Гипотезы")} · ${Object.keys(d.menu).length}</summary>` +
      Object.entries(d.menu)
        .map(([k, v]) => `<p><b>${esc(k)}</b> · ${esc(v)}</p>`)
        .join("") +
      "</details>";
  if (d.receipt)
    h += `<details id="seal"><summary>SHA256 · decision.json</summary><code>${esc(d.receipt)}</code></details>`;
  return h + `<p class="fine">${esc(j.id)} · ${new Date(j.created * 1000).toLocaleString()}</p></div>`;
}
function runs() {
  const jobs = state.jobs.filter((j) => !$("filter").value || j.status === $("filter").value);
  if (jobs.length && !jobs.some((j) => j.id === current)) current = jobs[0].id;
  $("listTitle").textContent = t("Local runs", "Локальные запуски") + " · " + jobs.length;
  html(
    "runs",
    jobs
      .map(
        (
          j,
        ) => `<button class="job ${j.id === current ? "chosen" : ""}" data-job="${esc(j.id)}" aria-pressed="${j.id === current}">${line("<b>" + esc(j.label) + "</b>", badge(j.status))}
  <div class="meta"><span>${new Date(j.created * 1000).toLocaleTimeString()}</span><span>${esc(j.data.metric || j.kind)}</span>${j.data.audit ? `<span>${t("Audit", "Проверка")} ${f(j.data.audit.selected)}</span>` : ""}<span>${j.ask.ram} GiB RAM</span></div>${j.note ? `<small class="warn">${esc(j.note)}</small>` : ""}</button>`,
      )
      .join("") ||
      `<div class="pad">${t("No runs in this view.", "В этом разделе пока нет запусков.")}</div>`,
  );
  html("detail", experiment(jobs.find((j) => j.id === current)));
}
function library() {
  if (!records) return;
  options("domain", [
    ["", t("All domains", "Все направления")],
    ...[...new Set(records.map((x) => x.domain))].sort().map((x) => [x, x]),
  ]);
  const words = $("search").value.toLowerCase().split(/\s+/);
  const rows = records.filter(
    (x) =>
      (!$("domain").value || $("domain").value === x.domain) &&
      words.every((w) => JSON.stringify(x).toLowerCase().includes(w)),
  );
  html(
    "cards",
    rows
      .map(
        (c) =>
          `<article class="pad"><div class="eyebrow">${esc(c.domain)}</div><h2>${esc(c.title)}</h2><p>${esc(c.mechanism)}</p><p><b>${t("Compare", "Сравнить")}</b> · ${esc(c.control)}</p><p><b>${t("Reject if", "Отвергнуть, если")}</b> · ${esc(c.reject)}</p><a target="_blank" rel="noopener noreferrer" href="${esc(c.url)}">${esc(c.repo || c.id)} ↗</a><p class="fine">${esc(c.evidence)}</p></article>`,
      )
      .join("") || t("No matches", "Ничего не найдено"),
  );
}
function paint() {
  if (!state) return;
  $("live").className = online ? "on" : "";
  $("live").textContent = state.recorded ? t("Recorded", "Запись") : online ? t("Live", "Онлайн") : t("Stale", "Нет связи");
  options(
    "host",
    Object.keys(state.hosts).map((k) => [k, k === "Local" ? t("This computer", "Этот компьютер") : k]),
  );
  $("pause").hidden = !state.control || ["library", "studies"].includes(view);
  $("pause").disabled = !online;
  $("pause").textContent = state.settings.paused
    ? t("Resume queue", "Продолжить очередь")
    : t("Pause queue", "Пауза очереди");
  $("foot").textContent =
    view === "library"
      ? t(
          "Source inspection does not establish profitability.",
          "Проверка исходника не подтверждает прибыльность.",
        )
      : [
          state.settings.mode,
          state.settings.paused
            ? t("Queue paused", "Очередь на паузе")
            : state.control
              ? t("Worker enabled", "Обработчик включён")
              : t("Read only", "Только просмотр"),
          t("Up to 100 local runs", "До 100 локальных запусков"),
          new Date(state.now * 1000).toLocaleTimeString(),
        ].join(" · ");
  if (view === "studies")
    $("foot").textContent = t(
      "Published replays · separate from your local run history",
      "Опубликованные проверки · хранятся отдельно от ваших запусков",
    );
  if (!["library", "studies"].includes(view)) meters();
  if (view === "experiments") runs();
}
async function refresh() {
  try {
    const res = await fetch("/api/state", { signal: AbortSignal.timeout(6000) });
    if (!res.ok) throw Error();
    state = await res.json();
    online = true;
  } catch {
    online = false;
    $("live").textContent = t("Disconnected", "Нет связи");
  }
  paint();
}
$("pause").onclick = async () => {
  if (!online || !state.control) return;
  await fetch(state.settings.paused ? "/api/resume" : "/api/pause", {
    method: "POST",
    headers: { "X-Studio-Token": state.control },
  });
  await refresh();
};
$("lang").onclick = () => {
  ru = !ru;
  localStorage.rigorLang = ru ? "ru" : "en";
  labels();
  library();
  studies();
  paint();
};
$("tabs").onclick = async (e) => {
  if (!e.target.dataset.view) return;
  view = e.target.dataset.view;
  labels();
  paint();
  if (view === "studies") {
    if (!results) {
      try {
        results = await (await fetch("/api/studies")).json();
      } catch {
        html("studies", t("Results unavailable", "Результаты недоступны"));
        return;
      }
    }
    studies();
  }
  if (view === "library") {
    if (!records) {
      try {
        records = await (await fetch("/api/library")).json();
      } catch {
        html("cards", t("Library unavailable", "Библиотека недоступна"));
        return;
      }
    }
    library();
  }
};
$("runs").onclick = (e) => {
  const el = e.target.closest("[data-job]");
  if (el) {
    current = el.dataset.job;
    runs();
  }
};
$("filter").onchange = runs;
$("host").onchange = meters;
$("domain").onchange = library;
$("search").oninput = library;
let results = null;
labels();
if ($("recording")) {
  const saved = JSON.parse($("recording").textContent);
  state = saved.state;
  results = saved.results;
  records = saved.methods;
  current = state.jobs.find(j=>j.data.tests?.length)?.id;
  paint();
} else {
  (async function loop() {
    if (!document.hidden) await refresh();
    setTimeout(loop, 3000);
  })();
}

function studies() {
  if (!results) return;
  const { panel, weeks: w } = results;
  const labels = {
    adaptive_vs_single: t("Four trials vs one", "4 пробы против одной"),
    transfer_vs_adaptive: t("History vs no history", "С памятью и без"),
    adaptive_vs_starter: t("Four trials vs starter", "4 пробы против базовой модели"),
  };
  const v = panel.contrasts;
  const stats = Object.keys(labels).map((k) => [
    labels[k],
    v[k].count.win || 0,
    v[k].count.tie || 0,
    v[k].count.loss || 0,
  ]);
  const rows = Object.keys(v.adaptive_vs_single.points).map((name) => [
    name,
    ...Object.keys(labels).map((k) => f(v[k].points[name], 2)),
  ]);
  const models = Object.keys(w.audit).sort(
    (a, b) => w.choice.development[a].log_loss - w.choice.development[b].log_loss,
  );
  const chosen = w.choice.selected;
  const intro = t(
    "Decisions were locked before audit. One vote per dataset. All three arms used the same splits.",
    "Решения зафиксированы до итоговой проверки. У каждой задачи один голос. Все варианты получили одинаковые разбиения.",
  );
  html(
    "studies",
    `<div class="columns"><article class="pad"><div class="eyebrow">01 · ${t("Public datasets", "Открытые датасеты")}</div>
 <h2>${t("Did more trials help?", "Помогли ли дополнительные пробы?")}</h2><p>${intro}</p>
 <div class="trio">${stat(t("Tasks", "Задач"), rows.length)}${stat(t("Splits", "Разбиений"), panel.splits)}${stat(t("Runs", "Запусков"), panel.records)}</div>
 ${table([t("Comparison", "Сравнение"), t("Wins", "Победы"), t("Ties", "Ничьи"), t("Losses", "Поражения")], stats)}
 <div class="note">${t("History changed trial order on ", "Память изменила порядок проб в ")}${panel.reordered} / ${panel.splits} ${t("splits. All final losses stayed the same.", "разбиениях. Все итоговые ошибки совпали.")}</div>
 <details id="tasks"><summary>${t("Results by task", "Результаты по задачам")}</summary><p class="fine">${t("Symmetric gain in points. Changes within ±0.5 count as ties. Columns follow comparison order.", "Симметричный выигрыш в пунктах. Изменения в пределах ±0,5 считаются ничьей. Столбцы идут в порядке сравнений.")}</p>${table([t("Task", "Задача"), "1", "2", "3"], rows)}</details>
 </article><article class="pad"><div class="eyebrow">02 · Polymarket</div><h2>${t("Direction of the next trade", "Сторона следующей сделки")}</h2>
 <p>${t("Conditional on an observed trade within 15 minutes. A probability forecast cannot establish profitability.", "При условии сделки в ближайшие 15 минут. По прогнозу вероятности нельзя судить о доходности.")}</p>
 <div class="trio">${stat(t("Fit + check", "Подбор"), w.choice.rows)}${stat(t("Later week", "Проверка"), w.held_rows)}${stat(t("Selected", "Выбрано"), chosen)}</div>
 ${table(
   [t("Model", "Модель"), t("Check", "Подбор"), t("Audit", "Проверка"), "Brier"],
   models.map((k) => [
     k,
     f(w.choice.development[k].log_loss, 5),
     f(w.audit[k].log_loss, 5),
     f(w.audit[k].brier, 5),
   ]),
 )}
 <p class="fine">${t("Log loss on both periods. Brier on the later period. Lower is better for both.", "Log loss на двух периодах. Brier на втором. Обе метрики нужно минимизировать.")}</p>
 <details id="days"><summary>${t("Daily log loss", "Log loss по дням")}</summary>${table(
   [t("Day", "День"), ...models],
   w.held_days.map((day, i) => [day, ...models.map((k) => f(w.audit[k].by_day[i], 5))]),
 )}</details></article></div>`,
  );
}
