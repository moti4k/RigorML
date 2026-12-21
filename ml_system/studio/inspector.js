"use strict";
const statusLabel = (s) =>
  ({
    running: t("Running", "В работе"),
    queued: t("Queued", "В очереди"),
    done: t("Completed", "Готово"),
    failed: t("Failed", "Ошибка"),
    interrupted: t("Interrupted", "Прервано"),
    expired: t("Timed out", "Таймаут"),
    held: t("On hold", "Отложено"),
  })[s] || s;
function badge(j) {
  const s = j.held && j.status === "queued" ? "held" : j.status;
  return `<span class="badge ${esc(s)}">${statusLabel(s)}</span>`;
}
const stageName = (k) =>
  ({
    Predicting: t("Predicting", "Прогнозы"),
    Replaying: t("Refitting and verifying", "Повторное обучение"),
    Grading: t("Scoring held-out data", "Оценка на отложенных данных"),
    Reporting: t("Writing report", "Подготовка отчёта"),
    Preparing: t("Preparing", "Подготовка"),
    Screening: t("Search folds", "Поиск по фолдам"),
    Frozen: t("Verifying", "Проверка"),
    Audited: t("Audited", "Проверено"),
    Train: t("Training", "Обучение"),
    Training: t("Training", "Обучение"),
    Validation: t("Validation", "Валидация"),
  })[k] || k;
const job = (id) => state.jobs.find((j) => j.id === id);
const elapsed = (j) => (j.started ? Math.max(0, (j.ended || state.now) - j.started) : null);
const waiting = () =>
  state.jobs
    .filter((j) => j.status === "queued")
    .sort(
      (a, b) =>
        (a.dispatch ?? Infinity) - (b.dispatch ?? Infinity) ||
        Number(a.held) - Number(b.held) ||
        (a.position || Infinity) - (b.position || Infinity),
    );
function reason(j) {
  if (j.placement === "parked") return t("Assigned to another worker", "Назначено другому узлу");
  if (j.placement === "pending") return t("Waiting for placement confirmation", "Ожидается подтверждение от второго узла");
  if (j.kind === "command" && j.status === "queued")
    return t("Foreground job · separate admission", "Свой скрипт · отдельный запуск");
  const k = j.reason || j.note;
  if (k === "Free disk reserve" && j.shortfall)
    return t("Disk short by ", "На диске не хватает ") + gb(j.shortfall, 2);
  if (k === "Ready" && j.dispatch === 1) return t("Next eligible", "Следующая к запуску");
  if (j.wait > 0) return t("Estimated start in ", "Ориентировочно через ") + duration(j.wait);
  return (
    {
      Hold: t("Held by user", "Отложено вручную"),
      Ready: t("Fits now", "Ресурсов хватает"),
      Paused: t("Queue paused", "Очередь на паузе"),
      "No worker": t("Waiting for a worker", "Обработчик не запущен"),
      "No sample": t("Waiting for telemetry", "Ожидание замера"),
      "Available RAM": t("Not enough RAM", "Мало памяти"),
      "CPU thread budget": t("Thread limit", "Лимит потоков"),
      "Host CPU busy": t("CPU busy", "Процессор занят"),
      "Free disk reserve": t("Disk reserve", "Резерв диска"),
      "Worker slots occupied": t("Waiting for a slot", "Ждёт свободное место"),
      "No idle NVIDIA GPU with enough VRAM": t("Waiting for GPU", "Требуется свободная GPU"),
      "Supervisor exited": t("Supervisor stopped", "Обработчик остановлен"),
      "Incomplete report": t("Incomplete report", "Неполный отчёт"),
      "Check input fingerprint": t("Check input data", "Проверьте входные данные"),
    }[k] ||
    k ||
    ""
  );
}
function actions(j) {
  if (j.placement || !state.control || !online || j.kind !== "arena" || j.status !== "queued") return "";
  const button = (act, ic, txt) =>
    `<button class="sm" data-action="${act}" data-id="${j.id}" data-focus="${j.id}-${act}" title="${txt}" aria-label="${esc(txt + " · " + j.label)}">${icon(ic)}</button>`;
  return `<div class="tools">${j.held ? button("release", "play", t("Release", "Вернуть в очередь")) : button("first", "arrow-up-to-line", t("Move to front", "В начало очереди")) + button("hold", "pause", t("Hold", "Отложить"))}</div>`;
}
const linkRun = (j) =>
  `<button class="text" data-job="${j.id}" data-focus="open-${j.id}">${esc(j.label)}</button>`;
const tiny = (k, v) => `<span class="minor">${esc(k)} <b>${esc(v)}</b></span>`;
function trainer(j, key, chosen) {
  const points = j.data.points || [];
  const names = [...new Set(points.map((p) => p[1]))];
  const metric = names.includes(chosen) ? chosen : names.at(-1);
  if (!metric) return "";
  const all = new Map();
  for (const [x, k, y, s] of points) {
    if (k !== metric) continue;
    if (!all.has(s)) all.set(s, new Map());
    all.get(s).set(x, y);
  }
  const series = Array.from(all, ([stage, v]) => ({
    points: [...v].sort((a, b) => a[0] - b[0]),
    label: stageName(stage),
  }));
  const known = /^(log_loss|loss|rmse|mse|mae|brier|accuracy|ndcg10|f1|auc)$/i.test(metric);
  const high = /^(accuracy|ndcg10|f1|auc)$/i.test(metric);
  const focus = series.find((s) => s.label === stageName("Validation")) || series.at(-1);
  const best = focus.points.reduce((a, b) => ((a[1] - b[1]) * (high ? 1 : -1) >= 0 ? a : b));
  const last = focus.points.at(-1);
  const pick =
    names.length < 2
      ? `<span class="tag">${esc(metric)}</span>`
      : `<select aria-label="${t("Metric", "Метрика")}" data-focus="${key}-pick" data-metric="${j.id}">${names.map((n) => `<option ${n === metric ? "selected" : ""}>${esc(n)}</option>`).join("")}</select>`;
  // The cursor compares two stages. Preserve every series for multi-stage trainers.
  if (key === "hero" && series.length <= 2) {
    const curve = curveModel(points, metric);
    if (curve) {
      const legend = curve.series
        .map((s) => `<span class="key">${esc(stageName(s.stage))} <b></b></span>`)
        .join("");
      const label = t("Learning curves", "Кривые обучения");
      const display = (v) => f(v, 5).replace(".", ru ? "," : ".");
      const bestRow = curve.best
        ? `<span>${t("Best step", "Лучший шаг")} ${curve.best[0]} · <b>${display(curve.best[1])}</b></span>`
        : "";
      return `<div class="chartHead"><div><h2>${label}</h2><small>${esc(j.label)} · ${esc(statusLabel(j.status))}</small></div>${pick}</div>
      <div id="curveFrame" data-plot="hero" tabindex="0" role="slider" data-focus="curve" aria-description="${t("Click to pin a step. Use arrows to move, Esc to reset.", "Нажмите, чтобы закрепить шаг. Стрелки меняют шаг, Esc сбрасывает выбор.")}" aria-label="${label}" aria-valuemin="1" aria-valuemax="${curve.values.length}">
        <canvas id="focusCurve" data-run="${esc(j.id)}" data-metric="${esc(metric)}"></canvas><div class="tip" id="curveReading" hidden></div></div>
      <div class="focusLegend">${legend}</div><div class="insight">${bestRow}<span>${t("Latest step", "Последний шаг")} ${curve.last[0]} · <b>${display(curve.last[1])}</b></span></div>`;
    }
  }
  return `<div class="chartHead"><div><h2>${t("Learning curves", "Кривые обучения")}</h2><small>${esc(j.label)} · ${esc(statusLabel(j.status))} · ${t("Step", "Шаг")} ${last[0]}${j.data.steps ? " / " + j.data.steps : ""}</small></div>${pick}</div>
 ${plot(key, series, { axis: t("Step", "Шаг") })}
 ${known ? `<div class="insight">${icon("activity")}<span>${esc(focus.label)} · ${t("Best", "Лучшее")} <b>${f(best[1])}</b> ${t("at step", "на шаге")} ${best[0]}</span><span>${t("Last", "Последнее")} <b>${f(last[1])}</b></span></div>` : ""}`;
}
function trials(j, key) {
  const d = j.data;
  const scores = d.tests.map((a, i) => [i + 1, a.value]);
  return `<div class="chartHead"><div><h2>${t("Development trials", "Подбор модели")}</h2><small>${esc(j.label)} · ${esc(statusLabel(j.status))}</small></div><span class="tag">${esc(d.metric)}</span></div>
 ${plot(
   key,
   [
     { label: t("Candidate", "Кандидат"), points: scores },
     { label: t("Matched parent", "Родитель"), points: d.tests.map((a, i) => [i + 1, a.control]) },
   ],
   { axis: t("Trial", "Проба") },
 )}
 <div class="insight">${icon("circle-check")}<span>${t("Locked choice", "Зафиксирован выбор")} <b>${esc(d.choice)}</b></span><b>${f(d.selected)}</b></div>`;
}
function headline() {
  const list = state.jobs;
  const options = list.filter((j) => j.data.points?.length || j.data.tests?.length);
  const selected =
    options.find((j) => j.id === tracked) ||
    options.find((j) => j.status === "running") ||
    options.find((j) => j.data.points?.length) ||
    options[0];
  if (!selected) return loadChart("hero");
  const select = `<select id="trackSelect" aria-label="${t("Chart run", "Запуск на графике")}" data-focus="track">${options.map((j) => `<option value="${j.id}" ${selected.id === j.id ? "selected" : ""}>${esc(j.label)}</option>`).join("")}</select>`;
  return `<div class="chartBlock">${selected.data.points ? trainer(selected, "hero", metrics[selected.id]) : trials(selected, "hero")}<div class="bottom">${select}<button class="text" data-job="${selected.id}">${t("Details", "Подробнее")} ${icon("arrow-right")}</button></div></div>`;
}
function capacity(j) {
  const h = state.hosts.Local?.at(-1);
  if (!h || h.offline) return "";
  const arr = [
    [t("Threads", "Потоки"), j.ask.threads, h.cores],
    ["RAM", j.ask.ram, h.available],
    [t("Scratch", "Для записи"), j.ask.scratch, Math.max(0, h.free - state.settings.reserve)],
  ];
  return `<div class="capacity"><small>${t("Requested / available before reservations", "Запрошено / доступно до резервов задач")}</small>${arr.map(([k, a, b], i) => `<div>${line(esc(k), `<b>${i ? gb(a, 2) : a} / ${i ? gb(b, 2) : b}</b>`)}<progress class="${a > b ? "low" : ""}" value="${a}" max="${Math.max(a, b, 0.001)}"></progress></div>`).join("")}</div>`;
}
function depthName(mode) {
  return { fast: t("Fast", "Быстро"), card: t("Card", "По карточке"), quality: t("Quality", "Качество") }[mode] || "";
}
function depthDetails(j, controls = false) {
  const d = j.effort;
  if (!d) return "";
  const market = j.policy === "fixed";
  const label = t("Search depth", "Глубина поиска");
  const help = {
    fast: t("Starters and one trial", "Базовые модели и одна проба"),
    card: market ? t("Full history", "Вся история") : t("Standard search", "Обычный поиск"),
    quality: market
      ? t("Average up to three training windows", "Усреднение до трёх окон обучения")
      : t(`${d.ordinary} standard + 2 models and a blend`, `Обычных проб — ${d.ordinary}, ещё 2 модели и ансамбль`),
  };
  const enabled = controls && state.control && online && j.status === "queued" && j.modes?.length > 1;
  const toggle = enabled
    ? `<div class="depthToggle" role="group" aria-label="${esc(label + " · " + j.label)}">${j.modes
        .map((key) => `<button type="button" aria-pressed="${key === d.mode}" data-action="${esc(key)}" data-id="${j.id}" data-focus="${j.id}-${esc(key)}">${depthName(key)}</button>`)
        .join("")}</div>`
    : `<strong>${depthName(d.mode)}</strong>`;
  const workers = d.quality_trials ? t(`Up to ${d.workers} fold workers`, `Процессов на фолдах до ${d.workers}`) : "";
  const info = [help[d.mode], workers, t(`${d.proposals} trial limit`, `Лимит проб — ${d.proposals}`), duration(d.seconds)];
  const done = j.data?.quality;
  if (done) {
    info.push(t(`${done.fold_fits} fold fits`, `Обучений на фолдах — ${done.fold_fits}`), duration(done.extra_seconds));
    info.push(done.accepted ? t("Blend selected", "Ансамбль выбран")
      : done.status === "kept-incumbent" ? t("Kept prior choice", "Сохранён исходный выбор") : t("Time reserved for replay", "Оставлено время на проверку"));
  }
  return `<div class="runDepth"><div><span>${label}</span>${toggle}</div><small>${esc(info.filter(Boolean).join(" · "))}</small></div>`;
}
function queueList(short = false) {
  const all = waiting(),
    items = short ? all.slice(0, 4) : all;
  const head = `<div class="bar"><h2>${short ? t("Queue", "Очередь") : t("Up next", "Далее в очереди")} <em>${state.counts.queued || 0}</em></h2>${short ? `<button class="text" data-view="queue">${t("View all", "Открыть")} ${icon("arrow-right")}</button>` : `<small>${t("First eligible by priority", "Первая подходящая задача")}</small>`}</div>`;
  const rows = items
    .map(
      (
        j,
        i,
      ) => `<div class="queueItem ${j.held ? "muted" : ""}"><span class="order ${j.dispatch === 1 ? "next" : ""}">${j.held ? icon("pause") : j.kind === "command" ? icon("zap") : String(j.position).padStart(2, "0")}</span>
 <div>${linkRun(j)}<small class="${j.shortfall ? "warn" : ""}">${esc(reason(j))}</small>${short ? "" : `<small>${j.ask.threads} CPU · ${gb(j.ask.ram)} RAM · ${t("Queued for", "В очереди")} ${duration(state.now - j.created)}</small>`}</div>
 <div class="eta" title="${t("Estimated duration", "Примерное время выполнения")}">${j.estimate ? `<b>≈ ${duration(j.estimate)}</b>` : "—"}${short ? "" : `<small>${t("Duration", "Длительность")}</small>`}</div>${short ? "" : actions(j)}${short ? "" : depthDetails(j, true)}</div>`,
    )
    .join("");
  return (
    head +
    (rows ||
      `<div class="empty">${icon("circle-check")}<h3>${t("Queue empty", "Очередь пуста")}</h3>${t("Registered jobs will appear here.", "Здесь появятся добавленные задачи.")}</div>`) +
    (short && items.length === 1 ? capacity(items[0]) : "") +
    `<div class="queueNote">${icon("info")}${t("Priority applies when enough resources are free.", "Если ресурсов мало, первой стартует подходящая задача.")}</div>`
  );
}
function chronology() {
  const jobs = state.jobs.filter((j) => j.started).slice(0, 12);
  if (!jobs.length) return "";
  const end = Math.max(...jobs.map((j) => j.ended || state.now)),
    start = Math.min(...jobs.map((j) => j.started)),
    span = Math.max(1, end - start);
  const pos = (v) => (100 * (v - start)) / span;
  return `<article class="pad"><div class="chartHead"><h2>${t("Execution timeline", "Время выполнения")}</h2><small>${time(start, true)} – ${time(end, true)}</small></div>
 ${jobs.map((j) => `<div class="range">${linkRun(j)}<svg width="100%" height="12" aria-hidden="true"><rect class="${j.status === "running" ? "violet" : j.status === "done" ? "teal" : "orange"}" x="${Math.min(99, pos(j.started))}%" width="${Math.max(1, (100 * elapsed(j)) / span)}%" height="12" rx="3" fill="currentColor"/></svg><span>${duration(elapsed(j))}</span></div>`).join("")}</article>`;
}
function queueView() {
  const active = state.jobs.filter((j) => j.status === "running");
  return `<div class="columns"><article>${queueList()}</article><div class="stack"><article class="pad"><h2>${t("In progress", "Сейчас в работе")} <em>${active.length}</em></h2>
 ${active.map((j) => `<div class="activeRow">${line(linkRun(j), badge(j))}<small>${duration(elapsed(j))} · ${j.ask.threads} CPU · ${gb(j.ask.ram)} RAM</small></div>`).join("") || `<p>${t("No active runs.", "Нет активных запусков.")}</p>`}
 <hr><h3>${t("Local scheduling", "Планировщик")}</h3><p>${esc(mode())} · ${workerState()} · ${t("Reserved", "Резерв")} ${gb(state.settings.reserve)}</p>
 <small>${t("Start estimates use past matching runs and current capacity. Unknown runtimes stay blank.", "Прогноз учитывает прошлые повторы и текущую нагрузку. Без истории время не прогнозируется.")}</small></article>
 ${!state.recorded && !state.worker ? help() : ""}</div></div>${chronology()}`;
}
function verdict(d) {
  return (
    {
      positive: t("Gain above zero", "Прирост выше нуля"),
      negative: t("Loss confirmed by interval", "Интервал ниже нуля"),
      unchanged: t("Same predictions", "Прогнозы совпали"),
      uncertain: t("Uncertain difference", "Разница неубедительна"),
    }[d.verdict] || "—"
  );
}
function comparison() {
  const groups = state.groups || [];
  options(
    "cohort",
    groups.map((g) => [
      g.group,
      job(g.rows[0].id).label.split(" · ")[0] + " · " + g.metric + " · " + g.group.slice(0, 6),
    ]),
  );
  $("cohort").hidden = !groups.length;
  const g = groups.find((g) => g.group === $("cohort").value) || groups[0];
  if (!g)
    return html(
      "comparison",
      `<article class="empty"><h2>${t("No completed audits", "Пока нет завершённых проверок")}</h2><p>${t("Repeat an Arena task with another policy using the same inputs and split.", "Запустите Arena с теми же данными и разбиением и другой стратегией.")}</p></article>`,
    );
  const rows = g.rows.map((r) => ({ ...r, j: job(r.id) }));
  const best = rows[0],
    quick = rows.filter((r) => r.elapsed != null).sort((a, b) => a.elapsed - b.elapsed)[0];
  const fast = quick || best;
  const lower = g.direction < 0;
  const c = rows.filter((r) => r.gap === 0).length;
  const graph = rows
    .map(
      ({ j, value }, i) =>
        `<div class="range">${linkRun(j)}<svg width="100%" height="12" aria-hidden="true"><rect class="${value === best.value ? "teal" : "violet"}" width="${(100 * Math.max(0, value)) / Math.max(1e-10, ...rows.map((x) => x.value))}%" height="12" rx="3" fill="currentColor"/></svg><span>${f(value, 5)}</span></div>`,
    )
    .join("");
  html(
    "comparison",
    `<div class="columns"><article class="pad"><h2>${esc(g.metric)} · ${lower ? t("lower is better", "меньше лучше") : t("higher is better", "больше лучше")}</h2><p>${t("Matched audits", "Сопоставимые проверки")} · ${esc(g.split)} · ${g.rows.length}</p>${graph}</article>
 <article class="pad"><h2>${t("Quality and cost", "Качество и затраты")}</h2><div class="trio">${stat(t("Best score", "Лучшее"), f(best.value, 5), true)}${stat(t("At best", "С этим результатом"), c)}${stat(t("Fastest", "Самый быстрый"), duration(fast.elapsed))}</div>
 <p>${linkRun(fast.j)} · ${t("gap to best", "отставание")} ${f(fast.gap, 5)}</p>
 <small>${t("Only identical data, metric contract, split and evaluator version. Audit results describe completed decisions. Do not tune against this ranking.", "Совпадают данные, условия метрики, разбиение и версия расчёта. Рейтинг описывает завершённые запуски. Подбор по нему исказит оценку.")}</small></article></div>
 <article class="pad"><h2>${t("Matched runs", "Сравнение запусков")}</h2>
 <div class="scroll"><table><thead><tr>${[t("Run", "Запуск"), t("Model", "Выбор"), t("Validation", "Подбор"), t("Audit", "Проверка"), t("Gain vs starter", "К контролю"), t("95% interval", "95% интервал"), t("Time", "Время"), t("Cost frontier", "Парето")].map((x) => `<th>${x}</th>`).join("")}</tr></thead><tbody>
 ${rows
   .map(({ j, value, elapsed, efficient }) => {
     const d = j.data;
     return `<tr><td>${linkRun(j)}</td><td>${esc(d.choice)}</td><td>${f(d.selected, 5)}</td><td><b>${f(value, 5)}</b></td><td class="${d.gain > 0 ? "good" : ""}">${sign(d.gain, 5)}</td><td>${d.interval?.map((x) => sign(x, 4)).join(" … ") || "—"}</td><td>${duration(elapsed)}</td><td>${efficient ? icon("circle-check") + " " + t("Yes", "Да") : "—"}</td></tr>`;
   })
   .join("")}</tbody></table></div>
 <p class="fine">${t("Positive gain favors the selected model over its own starter. A frontier run has no faster, equally good alternative or better one at the same time. Times include process startup.", "Прирост считается к контролю каждого запуска. На границе Парето нет более быстрого варианта с тем же качеством или лучшего за то же время. Длительность включает запуск процесса.")}</p></article>`,
  );
}
function projectDetails(d) {
  const p = d.project;
  if (!p) return "";
  if (d.stage !== "Audited")
    return `<div class="notice">${esc(stageName(d.stage))}${p.session ? " · " + t("Session", "Сессия") + " " + p.session : ""}</div>`;
  let content = "";
  if (p.rows) {
    const selected = p.rows.find((row) => row.rule === d.choice);
    content = `<h3>${t("Locked decision", "Зафиксированное решение")} · ${esc(d.choice)}</h3>
   <div class="trio">${stat(t("Net bp", "Итог, б. п."), f(p.score, 5))}${stat(t("Actions", "Действия"), selected?.actions)}${stat(t("Matched", "Учтено"), p.matched)}</div>
   <p class="fine">${t("Scheduled", "По сетке")} ${p.scheduled} · ${t("No history", "Нет истории")} ${p.absent} · ${t("Unresolved", "Без оценки")} ${p.unknown}</p>
   <div class="note">${t("Quote simulation per matched clock. A rule with zero actions gives no evidence of an executable edge.", "Модель по котировкам на сопоставимый момент. Если действий нет, преимущество при исполнении оценить нельзя.")}</div>
   ${table(
     [
       t("Rule", "Правило"),
       t("Check", "Подбор"),
       t("Audit", "Проверка"),
       t("Actions", "Действия"),
       t("Unknown", "Без оценки"),
     ],
     p.rows.map((r) => [r.rule, sign(r.check, 5), sign(r.net, 5), r.actions, r.unknown]),
   )}
   <details id="stress"><summary>${t("Delay and fee sensitivity", "Влияние задержки и комиссии")}</summary>${table(
     [
       t("Rule", "Правило"),
       t("Check actions", "Действий на подборе"),
       t("Later", "Позже"),
       t("Higher fee", "Выше комиссия"),
     ],
     p.rows.map((r) => [r.rule, r.check_actions, sign(r.late, 5), sign(r.stress, 5)]),
   )}</details>`;
  }
  return content;
}
function readingList(d) {
  return d.project?.sources?.length
    ? `<details id="review"><summary>${t("Methods for the next run", "Методы для следующей проверки")} · ${d.project.sources.length}</summary><p class="fine">${t("Retrieved locally after selection.", "Найдены в локальном каталоге после выбора.")}</p>${d.project.sources.map((s) => `<p><button class="text" data-method="${esc(s.id)}">${esc(s.title)} ${icon("arrow-right")}</button></p>`).join("")}</details>`
    : "";
}
