"use strict";
const params = new URLSearchParams(location.search);
const embedded = $("session");
let demo = !!embedded || params.has("demo");
let page = ["plan", "plot", "reports"].includes(location.hash.slice(1)) ? location.hash.slice(1) : "plot";
if (params.has("lang")) ru = params.get("lang") === "ru";
const doc = document.documentElement;
doc.dataset.tone = pref("studioTone") === "warm" ? "warm" : "ice";
const reduced = matchMedia("(prefers-reduced-motion: reduce)");
let quiet = pref("studioQuiet") === "1";
const still = () => quiet || reduced.matches;
const tabKeys = document.querySelectorAll("nav button");
const dialog = document.querySelector("dialog");
let state = null,
  selectedID = "",
  metric = "",
  model = null,
  cursor = null,
  step = null,
  pinned = false,
  stale = false;
let poll,
  requestID = 0,
  controller,
  visibleChart;
const join = membrane($("surface"), [$("primary"), $("secondary")], still);
const number = (n, k = 4) => (Number.isFinite(n) ? n.toFixed(k).replace(".", ru ? "," : ".") : "—");
const text = (id, value) => ($(id).textContent = value);
const setHtml = (id, value) => {
  const e = $(id);
  if (e._model === value) return false;
  const scroll = e.querySelector(".scroll")?.scrollTop || 0;
  e.innerHTML = value;
  e._model = value;
  if (scroll && e.querySelector(".scroll")) e.querySelector(".scroll").scrollTop = scroll;
  return true;
};
function fadeEdge(e) {
  e.classList.toggle("more", e.scrollHeight - e.scrollTop - e.clientHeight > 2);
}
const scrollEdges = new ResizeObserver((items) => items.forEach((item) => fadeEdge(item.target)));
function updateEdges() {
  scrollEdges.disconnect();
  document.querySelectorAll("section .scroll").forEach((e) => {
    e.onscroll = () => fadeEdge(e);
    scrollEdges.observe(e);
    fadeEdge(e);
  });
}
function moveGlass() {
  const a = document.querySelector("nav [aria-current=page]");
  if (!a) return;
  $("glass").style.width = a.offsetWidth + "px";
  $("glass").style.height = a.offsetHeight + "px";
  castGlass($("glass"), a.offsetWidth, a.offsetHeight, false);
  $("glass").style.transform = "translateX(" + a.offsetLeft + "px)";
}
const jobs = () => state.jobs || [];
const current = () => jobs().filter((j) => j.status === "running");
const done = () =>
  jobs()
    .filter((j) => j.status === "done")
    .sort((a, b) => b.ended - a.ended);
const curves = () => jobs().filter((j) => j.data?.points?.length);
function modal(title, content) {
  text("modalHeading", title);
  $("details").innerHTML = content;
  if (!dialog.open) dialog.showModal();
  dialog.scrollTop = 0;
}
function setAction(label, action) {
  $("action").innerHTML = esc(label) + icon("arrow-up-right");
  $("action").onclick = action;
}
function navigate(name) {
  if (!state) return;
  if (name !== page) {
    page = name;
    history.replaceState(null, "", "#" + page);
    join();
  }
  render();
}
function resetPlot() {
  selectedID = "";
  metric = "";
  step = null;
  visibleChart = null;
}
function selectCurve(id) {
  selectedID = id;
  metric = "";
  step = null;
  dialog.close();
  navigate("plot");
}
$("brand").innerHTML = icon("flask-conical");
$("close").innerHTML = icon("x");
$("close").onclick = () => dialog.close();
dialog.addEventListener("click", (e) => {
  if (e.target !== dialog) return;
  const r = dialog.getBoundingClientRect();
  if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) dialog.close();
});
tabKeys.forEach((b) => (b.onclick = () => navigate(b.dataset.tab)));
new ResizeObserver(moveGlass).observe(document.querySelector("nav"));
function controls() {
  doc.lang = ru ? "ru" : "en";
  doc.toggleAttribute("data-still", still());
  text("language", ru ? "EN" : "RU");
  $("motion").title = still()
    ? t("Enable motion", "Включить анимацию")
    : t("Reduce motion", "Отключить анимацию");
  text("classicText", t("Full Studio", "Все инструменты"));
  $("classicText").hidden = !!embedded;
  if (embedded) $("classic").removeAttribute("href");
  else $("classic").href = $("classicText").href = "/?lang=" + (ru ? "ru" : "en") + (demo ? "&demo=1" : "");
  $("palette").textContent =
    doc.dataset.tone === "warm" ? t("Cool palette", "Холодная палитра") : t("Warm palette", "Тёплая палитра");
  text("motion", still() ? t("Motion off", "Без движения") : t("Motion on", "С движением"));
  $("motion").disabled = reduced.matches;
  $("close").ariaLabel = t("Close", "Закрыть");
  text(
    "source",
    stale
      ? t("Offline", "Нет связи")
      : demo
        ? t("Recorded session", "Запись сессии")
        : t("Live", "Мониторинг"),
  );
  $("source").toggleAttribute("data-down", stale);
  const names = {
    plan: t("Overview", "Обзор"),
    plot: t("Experiments", "Эксперименты"),
    reports: t("Reports", "Отчёты"),
  };
  tabKeys.forEach((b) => {
    b.textContent = names[b.dataset.tab];
    b.setAttribute("aria-current", page === b.dataset.tab ? "page" : "false");
  });
  moveGlass();
  document.querySelector("h1").textContent = names[page];
}
$("palette").onclick = () => {
  doc.dataset.tone = doc.dataset.tone === "warm" ? "ice" : "warm";
  pref("studioTone", doc.dataset.tone);
  controls();
  cursor?.resize();
};
$("language").onclick = () => {
  ru = !ru;
  pref("rigorLang", ru ? "ru" : "en");
  if (!embedded) {
    const url = new URL(location.href);
    url.searchParams.set("lang", ru ? "ru" : "en");
    history.replaceState(null, "", url);
  }
  render();
};
$("motion").onclick = () => {
  quiet = !quiet;
  pref("studioQuiet", quiet ? "1" : "0");
  controls();
  join();
};
reduced.addEventListener("change", controls);

function jobRows(list, queue = false) {
  return (
    list
      .map(
        (j, i) =>
          `<button class="row" data-id="${esc(j.id)}">${queue ? '<span class="num">' + String(i + 1).padStart(2, "0") + "</span>" : ""}<span>${esc(queue && demo ? j.label.split(" · ")[0] : j.label)}</span>${queue ? (j.held ? icon("pause") : "") : `<small>${esc(statusLabel(j.status))}</small>`}</button>`,
      )
      .join("") || `<p class="quiet">${t("No runs here yet.", "Здесь пока нет запусков.")}</p>`
  );
}
const detailLine = (name, value) =>
  `<div class="spread"><span>${esc(name)}</span><strong>${esc(value)}</strong></div>`;
function resources() {
  const local = state.hosts?.Local?.at(-1);
  return !local || local.offline
    ? `<p>${t("No telemetry", "Нет замера ресурсов")}</p>`
    : detailLine("CPU", number(local.cpu, 1) + " %") +
        detailLine(t("Free RAM", "Доступно ОЗУ"), gb(local.available)) +
        detailLine(t("Free disk", "Место на диске"), gb(local.free)) +
        (local.gpus || [])
          .map((gpu, i) =>
            detailLine("GPU " + (i + 1), Number.isFinite(gpu.busy) ? number(gpu.busy, 1) + " %" : "—"),
          )
          .join("");
}
function runDetails(j) {
  const group = state.groups?.find((g) => g.rows.some((row) => row.id === j.id));
  const scores = group
    ? `<h3>${esc(group.metric)} · ${esc(group.split)}</h3>${group.rows.map((r) => detailLine(job(r.id)?.label ?? r.id, number(r.value, 6))).join("")}`
    : "";
  modal(
    j.label,
    `<div class="long">${detailLine(t("Status", "Статус"), statusLabel(j.status))}
 ${j.status === "queued" ? `<p>${esc(reason(j))}</p>` : detailLine(t("Elapsed", "Время"), duration(elapsed(j)))}
 ${detailLine(t("Threads", "Потоки"), j.ask?.threads ?? "—")}${detailLine(t("Requested RAM", "Запрошено ОЗУ"), gb(j.ask?.ram))}
 ${scores}${j.data?.points?.length ? `<button data-curve="${esc(j.id)}">${t("Show curve", "Открыть график")}</button>` : ""}
 <h3>${t("Session resources", "Ресурсы сессии")}</h3>${resources()}</div>`,
  );
}
function jobList(status) {
  const list = status === "queued" ? waiting() : jobs().filter((j) => !status || status === j.status);
  modal(status ? statusLabel(status) : t("All runs", "Все запуски"), jobRows(list));
}
function compareSteps() {
  if (!model) return;
  const m = model;
  const main = m.series.at(-1),
    values = m.values;
  let selected = values.find((p) => p[0] === step);
  const rows = [...new Set([m.best, selected, m.last].filter(Boolean))].sort((a, b) => a[0] - b[0]);
  const tHead = `<thead><tr><th>${t("Step", "Шаг")}</th>${m.series.map((s) => `<th>${esc(stageName(s.stage))}</th>`).join("")}</tr></thead>`;
  const tRow = ([x]) =>
    `<tr><td>${x}${m.best?.[0] === x ? " *" : ""}</td>${m.series.map((s) => `<td>${number(s.values.find((p) => p[0] === x)?.[1], 6)}</td>`).join("")}</tr>`;
  const delta = m.best ? m.last[1] - m.best[1] : null;
  modal(
    t("Step comparison", "Сравнение шагов"),
    `<p>${esc(job(selectedID)?.label)} · ${esc(m.metric)} · ${demo ? t("Recorded", "Запись") : time(state.now, true)}</p>
 <table>${tHead}<tbody>${rows.map(tRow).join("")}</tbody></table>
 ${m.best ? `<p>* ${t("Best observed", "Лучшее значение")} · ${esc(stageName(main.stage))}. ${t("Last minus best", "Последний минус лучший")} ${delta > 0 ? "+" : ""}${number(delta, 6)}.</p>` : ""}
 <button data-print>${t("Print / PDF", "Печать / PDF")}</button>`,
  );
}
function experiments() {
  const list = curves();
  const j = list.find((j) => j.id === selectedID) || list[0];
  setHtml(
    "secondary",
    `<h2>${t("Queue", "Очередь")}</h2><div class="scroll" id="queueRows">${jobRows(waiting(), true)}</div>`,
  );
  if ((j?.id || "") !== selectedID) {
    resetPlot();
    selectedID = j?.id || "";
  }
  const metrics = [...new Set(j?.data.points.map((p) => p[1]) || [])];
  if (!metrics.includes(metric)) metric = metrics.at(-1);
  const signature = JSON.stringify([
    ru,
    selectedID,
    list.map((j) => [j.id, j.label, j.status]),
    metric,
    j?.data.points ?? jobs().map((j) => [j.id, j.label, j.status]),
  ]);
  if (signature !== visibleChart) {
    model = j ? curveModel(j.data.points, metric) : null;
    visibleChart = signature;
    const updating=!!cursor;
    cursor?.stop();
    cursor = null;
    if (model) {
      const pick = (id, arr, choice, name) =>
        `<select aria-label="${name}" id="${id}">${arr.map(([k, label]) => `<option value="${esc(k)}" ${choice === k ? "selected" : ""}>${esc(label)}</option>`).join("")}</select>`;
      const title = /^(log_loss|loss|rmse|mse|mae|brier)$/i.test(metric)
        ? t("Model error", "Ошибка модели")
        : t("Model metric", "Метрика модели");
      setHtml(
        "primary",
        `<h2>${title}</h2><div id="selector">${
          metrics.length > 1
            ? pick(
                "metricChoice",
                metrics.map((k) => [k, k]),
                metric,
                t("Metric", "Метрика"),
              )
            : esc(metric.replaceAll("_", " "))
        }
       ${
         list.length > 1
           ? pick(
               "runChoice",
               list.map((v) => [v.id, v.label]),
               selectedID,
               t("Run", "Запуск"),
             )
           : `<span class="run-label">${esc(j.label)} · ${esc(statusLabel(j.status))}</span>`
       }</div>
       <div class="graphBox"><canvas id="graph" tabindex="0" role="slider" aria-valuemin="1" aria-label="${esc(stageName(model.main))} · ${esc(metric)}" aria-description="${t("Click to pin a step or use arrow keys. Escape resets the selection.", "Нажмите, чтобы закрепить шаг, или используйте стрелки. Esc сбросит выбор.")}"></canvas></div>
       <div class="legend">${model.series.map((s) => `<span>${esc(stageName(s.stage))} <b>${number(s.values.at(-1)[1])}</b></span>`).join("")}</div>`,
      );
      if ($("runChoice")) $("runChoice").onchange = (e) => selectCurve(e.target.value);
      if ($("metricChoice"))
        $("metricChoice").onchange = (e) => {
          metric = e.target.value;
          step = null;
          render();
        };
      const legends = [...document.querySelectorAll(".legend b")];
      const byStep = model.series.map((s) => new Map(s.values));
      cursor = chartCursor($("graph"), model, number, still, pinned ? step : null, (x,fixed) => {
        pinned=fixed;
        step=x;
        legends.forEach((b, i) => {
          b.textContent = number(byStep[i].get(x));
        });
      }, pinned && step!=null, !updating || step==null);
    } else {
      setHtml(
        "primary",
        `<h2>${t("Runs", "Запуски")}</h2><div class="scroll long"><p>${t("Learning curves appear when a run logs metrics by step.", "График появится, когда запуск передаст метрики по шагам.")}</p>${jobRows([...current(), ...done()])}</div>`,
      );
    }
  }
  text("caption", t("Finding", "Вывод"));
  if (model) {
    const validation = /^valid(ation)?$/i.test(model.main);
    text(
      "takeaway",
      model.best
        ? (validation
            ? t("Best result at step ", "Лучший результат на шаге ")
            : stageName(model.main) + t(" · best step ", " · лучший шаг ")) + model.best[0]
        : t("Latest step ", "Последний шаг ") + model.last[0],
    );
    setAction(t("Compare steps", "Сравнить шаги"), compareSteps);
  } else {
    text("takeaway", current()[0]?.label || t("No training in progress", "Сейчас нет активного обучения"));
    setAction(
      demo ? t("Show all", "Все запуски") : t("View example", "Открыть пример"),
      demo ? () => jobList() : () => setMode(true),
    );
  }
}

const taskStatus = (s) =>
  ({
    passed: t("Passed", "Проверено"),
    active: t("Started", "Начато"),
    open: t("Open", "Открыто"),
    blocked: t("Blocked", "Заблокировано"),
  })[s] || s;
function showChecks(title, items) {
  modal(
    title,
    items
      .map(
        (q) =>
          `<p><b>${esc(q.id)} · ${esc(taskStatus(q.status))}</b><br>${esc(q.check)}${q.needs?.length ? `<br><small>${t("Depends on", "Зависит от")} ${esc(q.needs.join(", "))}</small>` : ""}</p>`,
      )
      .join(""),
  );
}
function overview() {
  const p = state.plan;
  const { tasks, passed: closed, remaining, areas, byCount } = planSummary(p);
  if (tasks.length) {
    const checked = areas.length - byCount.length;
    setHtml(
      "counts",
      `<span>${t("Areas completed", "Направления")} · ${checked} / ${areas.length}</span><button data-history>${t("Events", "События")} · ${esc(p.events)}</button>`,
    );
  }
  const row = ([name, items], i) =>
    `<button class="row" data-area="${i}"><strong>${esc(name)}</strong>
 <progress aria-label="${esc(name)}" value="${items.filter((x) => x.status === "passed").length}" max="${items.length}"></progress><small>${items.filter((x) => x.status === "passed").length}/${items.length}</small></button>`;
  const title = tasks.length ? t("Project plan", "План проекта") : t("Session", "Сессия");
  setHtml(
    "primary",
    `<h2>${title}</h2><div class="scroll long">${tasks.length ? areas.map(row).join("") : jobRows([...current(), ...waiting(), ...done()])}</div>`,
  );
  const focus = tasks.find((x) => x.id === p?.focus);
  const next = p?.error
    ? t("Plan could not be verified.", "Не удалось прочитать план.")
    : focus?.check || p?.test || current()[0]?.label || t("No current step", "Нет текущего шага");
  setHtml(
    "secondary",
    `<h2>${focus ? t("Next check", "По плану") : t("Activity", "Активность")}</h2><div class="scroll long"><p>${esc(next)}</p>
 ${p?.test && p.test !== next ? `<p class="quiet">${esc(p.test)}</p>` : ""}${current().length ? jobRows(current()) : ""}
 <h3>${t("Resources", "Ресурсы")}</h3>${resources()}</div>`,
  );
  text("caption", t("Status", "Состояние"));
  text(
    "takeaway",
    tasks.length
      ? t(
          `${closed.length} checks passed, ${remaining.length} remaining`,
          `Проверено ${closed.length} из ${tasks.length} · осталось ${remaining.length}`,
        )
      : t("No plan connected", "План не подключён"),
  );
  $("primary").onclick = (e) => {
    const b = e.target.closest("[data-area]");
    if (b) showChecks(...areas[b.dataset.area]);
  };
  if (remaining.length)
    setAction(t("Remaining checks", "Что осталось"), () =>
      showChecks(t("Remaining checks", "Что осталось"), remaining),
    );
  else setAction(t("View reports", "К отчётам"), () => navigate("reports"));
}
function reports() {
  const completed = done(),
    latest = completed[0],
    runs = curves();
  const { tasks, passed, remaining, recent: checks, byCount } = planSummary(state.plan);
  const planOnly = !jobs().length && tasks.length;
  const shown = planOnly ? [...new Set([...checks, ...passed])] : checks;
  if (planOnly) {
    setHtml(
      "counts",
      `<span>${t("Checks passed", "Проверено")} · ${passed.length} / ${tasks.length}</span><button data-history>${t("Events", "События")} · ${esc(state.plan.events)}</button>`,
    );
  }
  const finished = completed.length ? jobRows(completed) : "";
  setHtml(
    "primary",
    `<h2>${planOnly ? t("Passed checks", "Пройденные проверки") : t("Completed", "Готово")}</h2><div class="scroll long">
 ${finished}${shown.map((v) => `<p><b>${esc(v.id)} · ${esc(v.area)}</b><br>${esc(v.check)}</p>`).join("")}
 ${!finished && !shown.length ? t("Nothing completed yet.", "Пока нет результатов.") : ""}</div>`,
  );
  if (planOnly) {
    const bars = byCount
      .map(
        ([name, items], i) =>
          `<button class="row pending" data-pending="${i}"><span>${esc(name)}</span><b>${items.length}</b><progress aria-hidden="true" value="${items.length}" max="${byCount[0][1].length}"></progress></button>`,
      )
      .join("");
    setHtml(
      "secondary",
      `<h2>${t("Remaining", "Осталось")} · ${remaining.length}</h2><div class="scroll long">${bars || t("Every check has passed.", "Все проверки пройдены.")}</div>`,
    );
    $("secondary").onclick = (e) => {
      const row = e.target.closest("[data-pending]");
      if (row) showChecks(...byCount[row.dataset.pending]);
    };
  } else
    setHtml(
      "secondary",
      `<h2>${t("Summary", "Сводка")}</h2><div class="scroll long">
 ${detailLine(t("Runs", "Запуски"), jobs().length)}${detailLine(t("With curves", "С графиками"), runs.length)}
 ${detailLine(t("Comparable groups", "Группы сравнения"), state.groups?.length || 0)}
 ${detailLine(t("CPU time", "Время CPU"), duration(state.summary?.cpu_seconds))}
 ${runs.map((v) => `<button class="row" data-curve="${esc(v.id)}">${esc(v.label)} ${icon("arrow-up-right")}</button>`).join("")}
 </div>`,
    );
  text("caption", t("Last completed", "Последнее завершение"));
  text("takeaway", latest?.label || checks[0]?.area || "—");
  setAction(t("Print / PDF", "Печать / PDF"), () => window.print());
}
function render() {
  controls();
  if (!state) return;
  if (!(state.plan?.tasks?.length && (page === "plan" || (page === "reports" && !jobs().length))))
    setHtml(
      "counts",
      ["running", "queued", "done", "failed", "expired", "interrupted"]
        .filter((k, i) => i < 3 || state.counts[k])
        .map((k) => {
          const n = state.counts[k] || 0;
          let label = ru ? { running: "в работе", queued: "в очереди", done: "завершено" }[k] : null;
          return `<button data-status="${k}">${n} ${label || esc(statusLabel(k).toLowerCase())}</button>`;
        })
        .join(""),
    );
  $("secondary").onclick = null;
  if (page !== "plan") $("primary").onclick = null;
  if (page !== "plot") {
    cursor?.stop();
    cursor = null;
    visibleChart = null;
  }
  ({ plot: experiments, plan: overview, reports })[page]();
  updateEdges();
  text(
    "origin",
    [
      page === "plot" ? job(selectedID)?.label : null,
      demo ? t("Recorded example", "Пример сессии") : t("Updated ", "Обновлено ") + time(state.now, true),
    ]
      .filter(Boolean)
      .join(" · "),
  );
}
document.addEventListener("click", (e) => {
  const b = e.target.closest("button");
  if (!b) return;
  const d = b.dataset;
  if (d.id && job(d.id)) runDetails(job(d.id));
  if (d.curve) selectCurve(d.curve);
  if (d.status) jobList(d.status);
  if (d.history !== undefined) {
    const plan = state.plan;
    modal(
      t("Recent events", "Последние события"),
      (plan?.recent || [])
        .map((r) => {
          const check = plan.tasks.find((q) => q.id === r.id);
          const outcome =
            {
              progress: t("In progress", "Начато"),
              passed: t("Passed", "Проверено"),
              blocked: t("Blocked", "Заблокировано"),
            }[r.outcome] || r.outcome;
          return `<p><b>${esc(r.event)} · ${esc(outcome)}</b><br>${esc(check?.check || r.id)}</p>`;
        })
        .join("") || t("No events", "Событий пока нет"),
    );
  }
  if (d.print !== undefined) window.print();
  if (d.switch !== undefined) setMode(!demo);
  if (d.reload !== undefined) {
    dialog.close();
    loadSession();
  }
});
$("source").onclick = () =>
  modal(
    $("source").textContent,
    `<p>${demo ? t("Saved example. Runs and resource readings are from a recording.", "Это сохранённый пример. Очередь и загрузка компьютера показаны на момент записи.") : t("Local Studio. This view cannot start or stop jobs.", "Локальная Studio. Здесь можно наблюдать за работой без запуска и остановки задач.")}</p>
 ${state ? resources() : ""}
 ${stale ? `<button data-reload>${t("Retry", "Повторить")}</button><br>` : ""}
 ${embedded ? "" : `<button data-switch>${demo ? t("Open live project", "К текущему проекту") : t("Open recording", "Открыть запись")}</button>`}`,
  );
function setMode(mode) {
  dialog.close();
  demo = mode;
  resetPlot();
  state = null;
  const url = new URL(location.href);
  if (mode) url.searchParams.set("demo", "1");
  else url.searchParams.delete("demo");
  page = mode ? "plot" : "plan";
  url.hash = page;
  history.replaceState(null, "", url);
  cursor?.stop();
  cursor = null;
  for (const id of ["primary", "secondary", "counts", "caption", "takeaway", "origin"]) setHtml(id, " ");
  $("action").hidden = true;
  text("primary", t("Loading…", "Загрузка…"));
  controls();
  loadSession();
}
async function loadSession() {
  const n = ++requestID;
  clearTimeout(poll);
  controller?.abort();
  controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 9000);
  try {
    let fresh;
    if (embedded) fresh = JSON.parse(embedded.textContent);
    else {
      const response = await fetch(demo ? "/api/example" : "/api/state", {
        signal: controller.signal,
        cache: "no-store",
      });
      if (!response.ok) throw Error(response.status);
      fresh = await response.json();
    }
    if (n !== requestID) return;
    if (Boolean(fresh.recorded) !== demo || !Array.isArray(fresh.jobs) || !fresh.counts)
      throw Error("Session mismatch");
    state = fresh;
    stale = false;
    $("failure").hidden = true;
    $("action").hidden = false;
  } catch (error) {
    if (n !== requestID) return;
    stale = true;
    $("failure").hidden = false;
    text(
      "failure",
      state
        ? t("Connection lost. Showing last known data.", "Нет связи. Показаны последние доступные данные.")
        : t("Could not load this session.", "Не удалось загрузить сессию."),
    );
  } finally {
    clearTimeout(timeout);
  }
  if (!demo && !document.hidden) poll = setTimeout(loadSession, 5000);
  render();
}
document.addEventListener("visibilitychange", () => {
  if (document.hidden) clearTimeout(poll);
  else if (!demo) loadSession();
});
controls();
loadSession();
