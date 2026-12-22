"use strict";
const initialURL = new URL(location.href);
if (initialURL.searchParams.has("lang")) ru = initialURL.searchParams.get("lang") === "ru";
const motionPref = matchMedia("(prefers-reduced-motion: reduce)");
let minimalMotion = pref("studioQuiet") === "1";
const noMovement = () => minimalMotion || motionPref.matches;
const archive = !!$("recording");
let state = null,
  liveState = null,
  sampleState = null,
  view = "overview",
  online = false,
  focusID = "",
  tracked = "",
  records = null,
  results = null,
  requestNo = 0;
let metrics = {},
  period = 0,
  expanded = false,
  artifacts = null,
  err = "",
  working = false;
const hosts = () => state.hosts[$("host").value] || [];
const mode = () =>
  typeof state.settings.mode === "object"
    ? t("Custom", "Свой режим") +
      " · " +
      state.settings.mode.threads +
      " CPU · " +
      gb(state.settings.mode.ram) +
      " · " +
      state.settings.mode.slots +
      t(" slots", " сл.")
    : {
        background: t("Background", "Фоновый"),
        balanced: t("Balanced", "Сбалансированный"),
        maximum: t("Maximum", "Максимальный"),
      }[state.settings.mode];
const workerState = () =>
  state.settings.paused
    ? t("Paused", "Пауза")
    : state.worker
      ? t("Worker online", "Обработчик активен")
      : t("No worker", "Обработчик выключен");
const help = () =>
  `<article class="pad"><h2>${t("Run a first experiment", "Первый эксперимент")}</h2><p>${t("In another terminal using the same queue directory", "В другом терминале с тем же каталогом очереди")}</p><code>python -m rigorml studio demo</code><code>python -m rigorml studio worker</code></article>`;
const tabDefs = () => ({
  overview: ["layout-dashboard", t("Overview", "Обзор")],
  experiments: ["layers", t("Runs", "Запуски")],
  queue: ["list-ordered", t("Queue", "Очередь")],
  compare: ["git-compare-arrows", t("Compare", "Сравнение")],
  resources: ["activity", t("Resources", "Ресурсы")],
  study: ["chart-no-axes-combined", t("My study", "Задача")],
  plan: ["circle-check", t("Project plan", "План")],
  reports: ["history", t("Reports", "Отчёты")],
  library: ["book-open", t("Methods", "Методы")],
  studies: ["flask-conical", t("Studies", "Исследования")],
});
const label = (id, desc, ic) => {
  const a = $(id);
  a.setAttribute("aria-label", desc);
  a.title = desc;
  if (ic) html(id, icon(ic));
};
function labels() {
  document.documentElement.lang = ru ? "ru" : "en";
  $("lang").textContent = ru ? "EN" : "RU";
  const tabs = tabDefs();
  $("tabs").setAttribute("aria-label", t("Workspace", "Разделы"));
  html(
    "tabs",
    Object.entries(tabs)
      .map(
        ([k, [ic, v]]) =>
          `<button data-focus="${k}" data-view="${k}" aria-current="${view === k ? "page" : "false"}">${icon(ic)}${v}</button>`,
      )
      .join(""),
  );
  document.body.dataset.view = view;
  document.documentElement.toggleAttribute("data-still", noMovement());
  $("quiet").textContent = noMovement() ? t("Motion off", "Без движения") : t("Motion on", "С движением");
  $("quiet").disabled = motionPref.matches;
  $("quiet").setAttribute("aria-pressed", String(!noMovement()));
  if (state) alignGlass();
  document.querySelector("h1").textContent = tabs[view][1];
  for (const k in tabs)
    $(k).hidden = k !== view && !(k === "experiments" && view === "overview" && state?.jobs.length);
  $("sub").hidden = ["studies", "library", "plan", "study", "reports"].includes(view);
  $("machines").hidden = !["overview", "resources"].includes(view);
  $("host").hidden = view !== "resources" || Object.keys(state?.hosts || {}).length < 2;
  for (const a of document.querySelectorAll(".find span:empty")) a.innerHTML = icon("search");
  label("mobile", t("Navigation", "Навигация"), "menu");
  label("close", t("Close details", "Закрыть"), "x");
  label("export", t("Export filtered runs as CSV", "Скачать выборку в CSV"), "download");
  label(
    "theme",
    t("Switch theme", "Сменить тему"),
    document.documentElement.dataset.theme === "dark" ? "sun" : "moon",
  );
  label("query", t("Search runs", "Поиск запусков"));
  label("filter", t("Status", "Статус"));
  label("source", t("Source type", "Тип источника"));
  label("cohort", t("Matching group", "Группа сравнения"));
  label("domain", t("Domain", "Направление"));
  $("query").placeholder = t("Search runs", "Найти запуск");
  $("search").placeholder = t("Search methods and sources", "Метод, задача или источник");
  $("compareTitle").textContent = t("Matched results", "Сопоставимые результаты");
  options("filter", [
    ["", t("All states", "Все статусы")],
    ...["running", "queued", "done", "failed", "expired", "interrupted"].map((k) => [k, statusLabel(k)]),
  ]);
}
function hostHistory() {
  const arr = hosts();
  return period ? arr.filter((s) => s.ts >= arr.at(-1).ts - period) : arr;
}
function meters() {
  const arr = hostHistory(),
    h = arr.at(-1),
    local = $("host").value === "Local";
  if (!h || h.offline) {
    html("machines", `<div class="notice">${state.session?.needs_psutil ? t("Install psutil in the RigorML environment for host metrics, then reopen Studio.", "Для замеров ресурсов установите psutil в окружение RigorML и перезапустите Studio.") : t("No recent host sample", "Нет свежего замера")}</div>`);
    return;
  }
  const a = h.gpus?.[0];
  const card = (
    ic,
    name,
    value,
    hint,
    fn,
    cls,
    warn = false,
  ) => `<button class="meter" data-view="resources" data-focus="meter-${ic}"><span class="meterTitle">${icon(ic)}${name}</span><b class="${warn ? "warn" : ""}">${esc(value)}</b><small>${esc(hint)}</small>
 ${spark(
   arr.map((r) => (r.offline ? null : fn(r))),
   cls,
 )}</button>`;
  html(
    "machines",
    `<div class="meters">${card("cpu", t("CPU usage", "Процессор"), f(h.cpu, 1) + "%", h.cores + t(" logical cores", " логич. ядер"), (x) => x.cpu, "sky")}${card("memory-stick", t("Memory", "Память"), gb(h.ram - h.available), gb(h.available) + t(" available", " доступно"), (x) => x.ram - x.available, "violet")}${a ? card("monitor", t("GPU usage", "Видеокарта"), a.busy == null ? "—" : f(a.busy, 0) + "%", gb(a.used) + " / " + gb(a.total), (x) => x.gpus[0]?.busy, "teal") : card("network", t("Network in", "Приём данных"), h.net_mbps ? f(h.net_mbps[0], 2) + " MB/s" : "—", t("All interfaces", "Все интерфейсы"), (x) => x.net_mbps?.[0], "teal")}${card("hard-drive", t("Free disk", "Свободно на диске"), gb(h.free), local ? t("Reserve ", "Резерв ") + gb(state.settings.reserve) : t("Capacity ", "Ёмкость ") + gb(h.disk), (x) => x.free, "orange", local && h.free < state.settings.reserve)}</div>`,
  );
}
function loadChart(key) {
  const arr = hostHistory(),
    h = arr.at(-1);
  if (!h || h.offline) return `<div class="empty">${t("Waiting for telemetry", "Ожидание данных")}</div>`;
  const series = [
    ["CPU", (s) => s.cpu, "sky"],
    ["RAM", (s) => (100 * (s.ram - s.available)) / s.ram, "violet"],
  ];
  if (h.gpus.length) series.push(["GPU", (s) => s.gpus[0]?.busy, "teal"]);
  return `<div class="chartBlock"><div class="chartHead"><div><h2>${t("Host activity", "Загрузка системы")}</h2><small>${esc(h.os)} · ${esc(h.arch)}</small></div>${windowButtons()}</div>${plot(
    key,
    series.map(([label, fn, color]) => ({
      label,
      color,
      points: arr.map((s) => [s.ts, s.offline ? null : fn(s)]),
    })),
    { clock: true, units: "%", axis: t("Time", "Время"), fixed: true, precision: 1 },
  )}<div class="bottom"><small>${t("All applications", "Все приложения")}</small><small>${time(h.ts, true)}</small></div></div>`;
}
const windowButtons = () =>
  `<div class="segments">${[60, 300, 0].map((v) => `<button data-interval="${v}" data-focus="win${v}" aria-pressed="${v === period}">${v ? v / 60 + t("m", "м") : t("All", "Всё")}</button>`).join("")}</div>`;
function resources() {
  const arr = hostHistory(),
    last = arr.at(-1);
  if (!last || last.offline) {
    html("resources", "");
    return;
  }
  const proc = state.jobs
    .filter((j) => j.status === "running")
    .flatMap((j) =>
      (j.processes || []).map((p) => [j.label, p.pid, f(p.rss * 1024, 0), f(p.cpu_seconds, 1)]),
    );
  const stats = [
    [t("Physical RAM", "ОЗУ"), gb(last.ram)],
    [t("Swap used", "Занято swap"), gb(last.swap)],
    [t("Disk capacity", "Объём диска"), gb(last.disk)],
  ];
  const sensors = last.cpu_sensors || {};
  for (const [sensor, label] of [
    ["package", t("CPU package", "Корпус CPU")],
    ["core", t("Hottest CPU core", "Самое горячее ядро")],
    ["die", t("CPU die", "Кристалл CPU")],
    ["ccd", t("Hottest CPU chiplet", "Самый горячий чиплет")],
    ["control", t("Cooling control (Tctl)", "Управление охлаждением (Tctl)")],
    ["package_watts", t("CPU package power", "Мощность пакета CPU")],
  ]) {
    if (Number.isFinite(sensors[sensor]))
      stats.push([label, f(sensors[sensor], 1) + (sensor === "package_watts" ? " W" : " °C")]);
  }
  const transfer = last.exchange;
  if (transfer) {
    stats.push(
      [t("Probe sent", "Отправлено на узел"), f(transfer.sent_bytes, 0) + t(" B", " Б")],
      [t("Reply received", "Получен ответ"), f(transfer.received_bytes, 0) + t(" B", " Б")],
      [t("SSH request", "Запрос SSH"), f(transfer.elapsed_ms, 0) + t(" ms", " мс")],
    );
  }
  for (const g of last.gpus)
    stats.push([
      g.name,
      gb(g.used) + " / " + gb(g.total) + " · " + f(g.temp, 0) + " °C · " + f(g.watts, 0) + " W",
    ]);
  const io = (k, title, names) =>
    last[k]
      ? `<article class="pad"><h2>${title}</h2>${plot(
          k,
          names.map((name, i) => ({ label: name, points: arr.map((r) => [r.ts, r[k]?.[i]]) })),
          { clock: true, precision: 2, compact: true, axis: "MB/s" },
        )}</article>`
      : "";
  html(
    "resources",
    `<div class="lead"><article>${loadChart("hostLoad")}</article><article class="pad"><h2>${t("This host", "Оборудование")}</h2><dl class="hardware">${stats.map(([label, value]) => `<div><dt>${esc(label)}</dt><dd>${esc(value)}</dd></div>`).join("")}</dl><p class="fine">${t("The charts include all applications on this host.", "На графиках учтены все приложения на выбранной машине.")} ${transfer ? t("Probe bytes exclude SSH overhead. Timing includes sampling.", "Байты запроса и ответа указаны без накладных расходов SSH. Время включает сбор данных.") : ""}</p></article></div>
 ${
   last.per_cpu?.length
     ? `<article class="pad"><div class="between"><h2>${t("Logical CPU load", "Загрузка логических ядер")}</h2><small>${time(last.ts, true)}</small></div>
 <div class="cores">${last.per_cpu.map((v, i) => `<div><small>CPU ${i}</small><b>${f(v, 0)}%</b><meter min="0" max="100" aria-label="CPU ${i}" value="${Number.isFinite(v) ? v : 0}"></meter></div>`).join("")}</div></article>`
     : ""
 }
 <div class="columns">${io("disk_io_mbps", t("Disk throughput", "Диск"), [t("Read", "Чтение"), t("Write", "Запись")])}${io("net_mbps", t("Network throughput", "Сеть"), [t("Inbound", "Вход"), t("Outbound", "Выход")])}</div>
 ${$("host").value === "Local" ? `<article class="pad"><h2>${t("Local training processes", "Процессы обучения")}</h2>${proc.length ? table([t("Run", "Запуск"), "PID", "RSS MiB", "CPU s"], proc) : `<p>${state.recorded ? t("Process IDs omitted from the example.", "В записи идентификаторы процессов скрыты.") : t("No active process samples.", "Нет активных процессов под управлением Studio.")}</p>`}<small>${t("Shared pages can appear in more than one RSS.", "Общие страницы могут учитываться в RSS несколько раз.")}</small></article>` : ""}`,
  );
}
function reported(j) {
  const series = j.data.series || [];
  const name = metrics[j.id] || series.at(-1)?.metric;
  const matching = series.filter((s) => s.metric === name);
  return matching.find((s) => s.stage === "Validation") || matching.at(-1) || series.at(-1);
}
function filtered() {
  const q = $("query").value.toLowerCase().trim();
  return state.jobs.filter(
    (j) =>
      (!$("filter").value || $("filter").value === j.status) &&
      [
        j.label,
        j.id,
        j.data.metric,
        j.data.choice,
        j.policy,
        j.effort?.mode,
        ...(j.data.series || []).map((s) => s.metric),
      ].some((v) =>
        String(v || "")
          .toLowerCase()
          .includes(q),
      ),
  );
}
function rowsView() {
  const all = filtered(),
    list = view === "overview" && !expanded ? all.slice(0, 7) : all;
  $("listTitle").textContent =
    (view === "overview" ? t("Recent runs", "Последние запуски") : t("Run history", "История запусков")) +
    " · " +
    all.length;
  const heads = [
    t("Run", "Запуск"),
    t("Status", "Статус"),
    t("Stage", "Этап"),
    t("Metric", "Метрика"),
    t("Value", "Значение"),
    t("Duration", "Длительность"),
    t("Peak RAM", "Пик памяти"),
    "",
  ];
  const rows = list
    .map((j) => {
      const d = j.data,
        p = reported(j);
      const stage =
        j.status === "queued"
          ? reason(j)
          : p
            ? stageName(p.stage) + " · " + p.step + (d.steps ? "/" + d.steps : "")
            : stageName(d.stage) || reason(j);
      return `<tr data-row="${j.id}"><td>${linkRun(j)}<small>${time(j.started || j.created, true)} · ${esc(j.policy || t("Script", "Скрипт"))}${j.effort ? " · " + depthName(j.effort.mode) : ""}</small></td><td>${badge(j)}</td><td>${esc(stage || "—")}</td><td>${esc(d.metric || p?.metric || "—")}</td><td>${f(d.audit?.selected ?? d.project?.score ?? p?.value ?? d.selected, 5)}</td><td>${duration(elapsed(j))}</td><td>${j.peak ? f(j.peak * 1024, 0) + " MiB" : "—"}</td><td>${icon("chevron-right")}</td></tr>`;
    })
    .join("");
  html(
    "runs",
    !list.length
      ? `<div class="empty">${t("No runs in this view.", "В этом разделе пока нет запусков.")}</div>`
      : `<div class="scroll"><table class="jobtable"><thead><tr>${heads.map((h) => `<th>${h}</th>`).join("")}</tr></thead><tbody>${rows}</tbody></table></div>${list.length < all.length ? `<button data-view="experiments" class="more text">${t("See all runs", "Все запуски")} ${icon("arrow-right")}</button>` : ""}`,
  );
}
function inspection(j) {
  if (!j) {
    $("drawer").close();
    return;
  }
  const d = j.data;
  const title = `<div class="pad">${line(`<h2 id="jobTitle">${esc(j.label)}</h2>`, badge(j))}<small>${esc([d.domain, d.split, d.metric, j.policy, stageName(d.stage)].filter(Boolean).join(" · ") || j.id)}</small></div>`;
  let body = "";
  if (reason(j)) body += `<div class="notice">${icon("info")}${esc(reason(j))}${actions(j)}</div>`;
  body += depthDetails(j);
  body += projectDetails(d);
  if (d.audit) {
    body += `<h3>${t("Held-out audit", "Отложенная проверка")} · ${d.layout.audit.units} ${t("units", "групп")}</h3>
 <div class="trio">${stat(t("Starter", "Контроль"), f(d.audit.strong))}${stat(t("Selected", "Выбрано"), f(d.audit.selected), d.gain > 0)}${stat(t("Gain", "Прирост"), sign(d.gain), d.gain > 0)}</div>
 <div class="note"><b>${verdict(d)}</b> · ${d.interval ? "95% [" + d.interval.map((x) => sign(x, 5)).join(", ") + "]" : t("No paired interval", "Нет парного интервала")}</div>
 ${
   d.slices?.length
     ? `<details id="parts"><summary>${t("Stability by part of audit", "Прирост по частям проверки")}</summary>${table(
         ["#", t("Units", "Группы"), t("Gain", "Прирост")],
         d.slices.map((s, i) => [i + 1, s.units, sign(s.gain, 5)]),
       )}</details>`
     : ""
 }
 <button class="text" data-group="${d.group}">${t("Compare matched runs", "Сравнить запуски")} ${icon("arrow-right")}</button>`;
  }
  if (d.suggestions?.length) {
    const advice = {
      skforecast: t(
        "Time split. Compare sliding and expanding histories at the same forecast dates.",
        "Временной сплит. Сравните скользящее и расширяющееся окна на одинаковых датах прогноза.",
      ),
      "temperature-calibration": t(
        "Log loss. If logits are available, fit a temperature inside each training fold and compare with unscaled logits.",
        "Log loss. Если доступны логиты, подберите температуру внутри каждого обучающего фолда и сравните с исходными логитами.",
      ),
      "nested-eval": t(
        "The leading model varies by fold. Repeat selection inside each training split against one fixed control.",
        "На фолдах разные лидеры. Повторите выбор модели внутри каждой обучающей части и сравните с фиксированным контролем.",
      ),
      "learning-curves": t(
        "No consistent gain over parents. Vary fit size while keeping the model and validation rows fixed.",
        "Нет устойчивого прироста относительно родительских моделей. Меняйте объём обучения при фиксированной модели и валидации.",
      ),
    };
    body += `<details id="suggestions"><summary>${t("Next checks", "Что проверить дальше")}</summary><small>${t("Based on development only. No jobs will be scheduled.", "Только по данным разработки. Автозапуска нет.")}</small>${d.suggestions.map((id) => `<p>${esc(advice[id])}</p><button class="text" data-method="${esc(id)}">${t("Open method", "Открыть методику")} ${icon("arrow-right")}</button>`).join("")}</details>`;
  }
  if (d.tests?.length)
    body += `<div class="block">${trials(j, "details")}${table(
      ["#", t("Candidate", "Кандидат"), t("Score", "Метрика"), t("Parent", "База"), t("Time", "Время")],
      d.tests.map((a, i) => [i + 1, a.id, f(a.value), f(a.control), f(a.seconds, 3)]),
    )}</div>`;
  if (d.points?.length)
    body += `<div class="block">${trainer(j, "training", metrics[j.id])}${table(
      [
        t("Stage", "Этап"),
        t("Metric", "Метрика"),
        t("Last", "Последнее"),
        t("Min", "Мин."),
        t("Max", "Макс."),
      ],
      d.series.map((p) => [stageName(p.stage), p.metric, f(p.value, 5), f(p.minimum, 5), f(p.maximum, 5)]),
    )}<small>${t("Trainer-reported · last 200 observations", "Данные скрипта · последние 200 наблюдений")}</small></div>`;
  if (Object.keys(d.folds || {}).length)
    body += `<details id="folds"><summary>${t("Search folds", "Фолды поиска")} · ${d.search_rows}</summary>${table(
      [t("Model", "Модель"), t("Fold scores", "По фолдам"), t("Range", "Размах")],
      Object.entries(d.folds).map(([k, v]) => [
        k,
        v.map((x) => f(x, 4)).join(" / "),
        f(Math.max(...v) - Math.min(...v), 4),
      ]),
    )}</details>`;
  if (Object.keys(d.menu || {}).length)
    body += `<details id="hyp"><summary>${t("Hypotheses", "Гипотезы")} · ${Object.keys(d.menu).length}</summary>${Object.entries(
      d.menu,
    )
      .map(([k, v]) => `<p><b>${esc(k)}</b> · ${esc(v)}</p>`)
      .join("")}</details>`;
  body += readingList(d);
  if (d.receipt)
    body += `<details id="seal"><summary>SHA256 · ${d.project ? "choice.json" : "decision.json"}</summary><code>${esc(d.receipt)}</code></details>`;
  const when = (k) => (k ? new Date(k * 1000).toLocaleString(ru ? "ru-RU" : "en-GB") : "—");
  body += `<h3>${t("Runtime", "Выполнение")}</h3>${table(
    [t("Measurement", "Показатель"), t("Value", "Значение")],
    [
      [t("Created", "Создан"), when(j.created)],
      [t("Started", "Начало"), when(j.started)],
      [t("Finished", "Конец"), when(j.ended)],
      [t("Wall time", "Длительность"), duration(elapsed(j))],
      ...(j.batch_plan
        ? [
            [t("Selected batch size", "Размер пакета"), j.batch_plan.batch],
            [t("Time spent on probes", "Время проб"), f(j.batch_plan.pilot_seconds, 2) + " s"],
            [t("Predicted fit time", "Прогноз обучения"), f(j.batch_plan.seconds, 2) + " s"],
            [t("Expected RAM with headroom", "Прогноз RAM с запасом"), gb(j.batch_plan.ram_gib, 3)],
            ...(Number.isFinite(j.batch_plan.vram_gib)
              ? [[t("Estimated VRAM with headroom", "Прогноз VRAM с запасом"), gb(j.batch_plan.vram_gib, 3)]]
              : []),
            ...(Number.isFinite(j.batch_plan.actual_vram_gib)
              ? [[t("PyTorch peak reserved", "Пик резервов PyTorch"), gb(j.batch_plan.actual_vram_gib, 3)]]
              : []),
            ...(Number.isFinite(j.batch_plan.actual_seconds)
              ? [
                  [t("Actual fit time", "Фактическое обучение"), f(j.batch_plan.actual_seconds, 2) + " s"],
                  [t("Fit peak RSS", "Пик RSS при обучении"), gb(j.batch_plan.actual_gib, 3)],
                ]
              : []),
          ]
        : [[t("Previous typical runtime", "По предыдущим запускам"), duration(j.estimate)]]),
      ["CPU", duration(j.cpu)],
      ...[
        ["Input file", "Файл данных", j.input_bytes],
        ["Run files", "Файлы запуска", j.output_bytes],
      ]
        .filter((r) => Number.isFinite(r[2]))
        .map(([en, ru, v]) => [t(en, ru), f(v / 1048576, 3) + " MiB"]),
      ...(Number.isFinite(j.cost_usd)
        ? [
            [
              t("Estimated cost", "Расчётная стоимость"),
              "$" + f(j.cost_usd, 5) + " · $" + f(j.hourly_usd, 2) + t(" per job hour", " за час задачи"),
            ],
          ]
        : []),
      [t("Peak RSS", "Пик RSS"), gb(j.peak, 3)],
      [
        t("Requested", "Запрошено"),
        j.ask.threads + " CPU · " + gb(j.ask.ram) + " RAM · " + gb(j.ask.vram) + " VRAM",
      ],
      ...(d.budget
        ? [
            [t("Search budget", "Бюджет поиска"), duration(d.budget)],
            ...(Number.isFinite(d.elapsed)
              ? [[t("Search used", "Затрачено на поиск"), duration(d.elapsed)]]
              : j.status === "running" && ["Screening", "Train", "Validation", "Predicting"].includes(d.stage)
                ? [
                    [
                      t("Approx. search time left", "Примерно осталось на поиск"),
                      duration(Math.max(0, d.budget - elapsed(j))),
                    ],
                  ]
                : []),
            [
              t("Trials", "Пробы"),
              (d.project?.rows ? d.project.rows.length - 1 : (d.tests?.length ?? 0)) + " / " + d.trials,
            ],
          ]
        : []),
    ],
  )}`;
  if (j.memory?.points?.length > 1) {
    const n = j.memory.seconds;
    body += `<div class="block"><h3>${t("Memory over time", "Память во время запуска")}</h3>
    <small>${t("Peak RSS per interval, including subprocesses", "Пики RSS с учётом дочерних процессов")} · ${n} ${t("s", "с")}</small>
    ${plot("rss", [{ label: "RSS", points: j.memory.points }], { axis: t("Elapsed seconds", "Секунд с начала"), units: t(" GiB", " ГиБ"), compact: true, precision: 3 })}</div>`;
  }
  $("drawerTag").textContent = t("Run details", "Детали запуска") + " · " + j.id;
  html("detail", title + `<div class="pad">${body}</div>`);
}
function activeProgress(j) {
  const series = reported(j),
    steps = j.data.steps,
    value = series?.step;
  if (!steps || value == null) return "";
  return `<span class="step"><progress aria-label="${t("Training steps", "Шаги обучения")}" value="${value}" max="${steps}"></progress> ${value} / ${steps}</span>`;
}
function notices() {
  const q = waiting(),
    counts = state.counts;
  const active = state.jobs.filter((j) => j.status === "running");
  const disk = q.find((j) => j.shortfall);
  const reasons = [];
  if (state.settings.paused) reasons.push(t("Queue paused", "Очередь на паузе"));
  if (q.some((j) => j.kind === "arena" && !j.held) && !state.worker && !state.recorded)
    reasons.push(t("No active queue worker", "Обработчик очереди выключен"));
  if (disk) reasons.push(reason(disk));
  if (!reasons.length && q[0] && !q[0].dispatch && !active.length) reasons.push(reason(q[0]));
  let content = "";
  if (reasons.length)
    content = `<div class="notice">${icon("triangle-alert")}<span>${esc(reasons.join(" · "))}</span><button class="text" data-view="queue">${t("Inspect", "Подробнее")}${icon("chevron-right")}</button></div>`;
  if (active.length)
    content += `<div class="activeStrip">${icon("activity")}<b>${t("Running", "В работе")}</b>${active.map((j) => linkRun(j) + activeProgress(j) + `<small>${esc(stageName(j.data.stage) || stageName(reported(j)?.stage) || j.kind)} · ${duration(elapsed(j))}</small>`).join("")}</div>`;

  html("summary", content);
}
function notify(txt = "") {
  $("fail").hidden = !txt;
  $("fail").textContent = txt;
}
function planView(p) {
  const title = t("Project plan", "План проекта");
  if (!p || p.error)
    return `<article class="pad"><h2>${title}</h2><p>${p?.error ? t("Refresh the tracker and verify its receipt. This snapshot is unavailable.", "Обновите план и сверьте квитанцию. Сводка недоступна.") : t("Follow a local project alongside its runs. Attach the directory when starting Studio.", "Чтобы следить за проектом и запусками, укажите папку плана при запуске Studio.")}</p><code>python -m rigorml auto track next PLAN --expect RECEIPT</code><code>python -m rigorml studio serve --plan PLAN</code></article>`;
  p = localizePlan(p);
  return planDetails(p);
}
function localizePlan(p) {
  if (ru && state.recorded && p?.receipt === "example") {
    const cases = [
      ["План проверки", "Сгруппировать активы по неделям и исключить пересечения горизонтов"],
      ["План проверки", "Зафиксировать контрольную модель и метрику"],
      ["Гипотезы", "Сравнить недельный прогноз с моделью на нескольких горизонтах"],
      ["Гипотезы", "Измерить ошибки при экстремальном риске"],
      ["Повторная проверка", "Получить новый период с отметками времени поступления данных"],
      ["Повторная проверка", "Повторить проверку с задержкой поступления данных"],
      ["Итоговая проверка", "Проверить зафиксированную модель на новых неделях"],
    ];
    p = {
      ...p,
      test: "Проверить, улучшает ли доля падений прогноз волатильности на нескольких горизонтах",
      tasks: p.tasks.map((r, i) => ({ ...r, area: cases[i][0], check: cases[i][1] })),
    };
  }
  return p;
}
function planDetails(p) {
  const why = new Map([
    ["deepen", t("Follow the evidence", "Углубить проверку")],
    ["rotate", t("Next available check", "Следующая доступная проверка")],
    ["recheck", t("Verify changed evidence", "Перепроверить результат")],
    ["budget", t("Time budget spent", "Время исчерпано")],
    ["complete", t("All checks passed", "Все проверки пройдены")],
    ["blocked", t("Waiting for missing inputs", "Нужны дополнительные данные")],
    ["reframe", t("Try a different experiment", "Изменить эксперимент")],
  ]);
  const labels = new Map([
    ["passed", t("Passed", "Пройдено")],
    ["open", t("Open", "В плане")],
    ["active", t("In progress", "В работе")],
    ["blocked", t("Blocked", "Заблокировано")],
    ["stale", t("Recheck", "Перепроверить")],
    ["progress", t("New evidence", "Новые данные")],
    ["flat", t("No gain", "Без улучшения")],
    ["refuted", t("Refuted", "Опровергнуто")],
    ["revise", t("Plan updated", "План обновлён")],
  ]);
  labels.set("waiting", t("Waiting", "Ждут"));
  labels.set("reframe", t("Revisit", "Сменить подход"));
  const areas = new Map(),
    counts = new Map();
  // A paused check can also have prerequisites. Count it once and keep the dependencies on its row.
  function stage(r) {
    if (r.status === "passed" || r.status === "blocked") return r.status;
    if (r.needs.length) return "waiting";
    return r.reframe ? "reframe" : r.status;
  }
  for (const task of p.tasks) {
    if (!areas.has(task.area)) areas.set(task.area, []);
    areas.get(task.area).push(task);
    const key = stage(task);
    counts.set(key, (counts.get(key) || 0) + 1);
  }
  const summary = ["active", "open", "waiting", "blocked", "reframe", "stale"]
    .filter((key) => counts.has(key))
    .map((key) => `<span data-count="${key}">${labels.get(key)} · ${counts.get(key)}</span>`)
    .join("　");
  const done = (rows) => rows.filter((r) => r.status === "passed").length,
    main = p.tasks.find((r) => r.id === p.focus),
    n = done(p.tasks),
    dur = (n) => esc(n) + t(" min", " мин"),
    when = p.verified_at
      ? new Date(p.verified_at * 1000).toLocaleString(ru ? "ru-RU" : "en-GB")
      : t("Illustrative plan", "Демонстрационный план"),
    bar = (rows) =>
      `<progress aria-label="${t("Checks passed", "Пройдено проверок")}" max="${rows.length}" value="${done(rows)}"></progress>`;
  const groups = [...areas]
    .map(([area, rows], i) => {
      const selected = rows.includes(main);
      const list = rows
        .map((r) => {
          const state = stage(r);
          const hint = state === "waiting" ? t("Needs ", "Ждёт ") + r.needs.join(", ") : labels.get(state);
          const extra =
            state === "blocked" && r.needs.length
              ? `<small>${t("Needs ", "Ждёт ")}${esc(r.needs.join(", "))}</small>`
              : "";
          return `<li data-stage="${esc(state)}"><b>${esc(r.id)}</b><div>${esc(r.check)}${r.attempts ? `<small>${t("Attempts", "Попытки")} · ${esc(r.attempts)} · ${dur(r.minutes)}</small>` : ""}${extra}</div><span>${esc(hint)}</span></li>`;
        })
        .join("");
      return `<details id="area-${i}" ${selected || areas.size < 4 ? "open" : ""}><summary data-focus="area-${i}"><span>${esc(area)}</span>${bar(rows)}<b>${done(rows)} / ${rows.length}</b></summary><ul>${list}</ul></details>`;
    })
    .join("");
  const recent = p.recent
    .map(
      (r) =>
        `<li><b>#${esc(r.event)}</b><div>${r.id ? esc(r.id) + " · " : ""}${esc(labels.get(r.outcome))}</div><small>${r.minutes ? dur(r.minutes) : "v" + esc(r.revision)}</small></li>`,
    )
    .join("");
  return `<article class="decision pad">
    <div><small>${esc(why.get(p.reason))}${main ? " · " + esc(main.id) : ""}</small>
    <h2>${esc(p.test || why.get(p.reason))}</h2>
    <p>${main && p.test !== main.check ? esc(main.check) : t("The plan recommends a check. You choose the method.", "План предлагает проверку. Метод выбираете вы.")}</p></div>
    <div><b>${n} / ${p.tasks.length}</b> ${t("passed", "пройдено")}${bar(p.tasks)}
    <small>${dur(p.minutes)} ${t("logged", "учтено")}${p.remaining_minutes != null ? " · " + dur(p.remaining_minutes) + t(" left", " осталось") : ""}</small></div>
  </article>
  <div class="lead">
   <article class="pad milestones"><h2>${t("Checks by area", "Проверки по направлениям")} <em>v${esc(p.revision)}</em></h2>
   ${summary ? `<p>${summary}</p>` : ""}${groups}</article>
   <article class="pad ledger"><h2>${t("Recent trials and revisions", "Опыты и версии")}</h2>
    <ul>${recent || `<li>${t("No trials recorded yet", "Опытов пока нет")}</li>`}</ul>
    <small>${t("Events", "События")} · ${esc(p.events)}　${esc(p.receipt)}</small>
    <small>${esc(when)}</small>
   </article>
  </div>`;
}

function render() {
  if (!state) return;
  labels();
  const research = ["library", "studies"].includes(view),
    c = state.counts;
  const local = view !== "resources";
  const log = state.recorded;
  document.body.classList.toggle("recorded", Boolean(log));
  const reconnecting = !online && err !== "offline";
  $("live").className = log ? "demo" : online ? "live" : reconnecting ? "pending" : "down";
  $("live").textContent = log
    ? t("Recorded", "Запись")
    : online
      ? t("Live", "Онлайн")
      : reconnecting
        ? t("Syncing", "Обновление")
        : t("Stale", "Нет связи");
  $("tick").textContent = time(state.now, true);
  $("demo").hidden = archive;
  if (!archive) {
    const link = $("reliefLink");
    link.hidden = false;
    link.href = "/relief?lang=" + (ru ? "ru" : "en") + (log ? "&demo" : "");
    link.textContent = t("Focus view", "Режим фокуса");
  }
  const swap = log ? t("Back to live", "К мониторингу") : t("View example", "Пример");
  label("demo", swap);
  $("demo").className = $("live").className;
  html("demo", esc($("live").textContent) + icon(log ? "radio" : "play"));
  $("live").hidden = !archive;
  html(
    "agent",
    state.session && !state.jobs.length
      ? `<div>${icon("server")}<b>${t("Project connected", "Проект подключён")}</b></div><small>${t("Read only", "Только просмотр")}</small>`
      : `<div>${icon("server")}<b>${log ? t("Sample session", "Пример сессии") : t("Local queue", "Своя очередь")}</b></div><small>${esc(workerState())} · ${esc(mode())}</small>`,
  );
  const broken = (c.failed || 0) + (c.expired || 0) + (c.interrupted || 0);
  html(
    "counter",
    ["running", "queued", "done", ...(broken ? ["failed", "interrupted", "expired"].filter((k) => c[k]) : [])]
      .map(
        (k) =>
          `<button data-status="${k}" class="count ${k}" aria-label="${statusLabel(k)} ${c[k] || 0}"><b>${c[k] || 0}</b> ${ru && k === "done" ? "завершено" : statusLabel(k).toLowerCase()}</button>`,
      )
      .join(""),
  );
  options(
    "host",
    Object.keys(state.hosts).map((k) => [k, k === "Local" ? t("This computer", "Этот компьютер") : k]),
  );
  if (local) $("host").value = "Local";
  $("pause").hidden =
    log || !state.control || research || !["overview", "queue", "experiments"].includes(view);
  $("pause").disabled = !online || working;
  html(
    "pause",
    icon(state.settings.paused ? "play" : "pause") +
      (state.settings.paused ? t("Resume queue", "Продолжить очередь") : t("Pause queue", "Пауза очереди")),
  );
  const s = state.summary;
  $("foot").textContent = research
    ? view === "studies"
      ? t(
          "Published experiments · separate from your local runs",
          "Опубликованные опыты · отдельно от ваших запусков",
        )
      : t("Source mentions do not prove a gain.", "Упоминание метода не доказывает прирост.")
    : [
        log
          ? t("Recorded example", "Запись примера")
          : state.control
            ? t("Queue controls on", "Управление включено")
            : t("Read only", "Только просмотр"),
        t("Shown", "Показано") +
          " " +
          state.jobs.length +
          " / " +
          Object.values(c).reduce((a, b) => a + b, 0),
        s?.median_seconds ? t("Median duration ", "Медиана времени ") + duration(s.median_seconds) : "",
        s?.cpu_seconds ? "CPU " + duration(s.cpu_seconds) : "",
      ]
        .filter(Boolean)
        .join("   ·   ");
  overviewContext();
  if (view === "overview" || view === "resources") meters();
  if (view === "overview") {
    const studyOnly = !!(state.study || state.history) && !state.jobs.length;
    const planOnly = !state.jobs.length && state.plan?.tasks?.length && !studyOnly;
    const sessionOnly = !!state.session && !state.jobs.length;
    $("sub").hidden = sessionOnly || studyOnly || !!planOnly;
    $("deck").hidden = studyOnly || (sessionOnly && !planOnly);
    $("sessionFeed").hidden = !state.session;
    html("sessionFeed", sessionView(state.session));
    $("deck").classList.toggle("project", !!planOnly);
    html("studySummary", studySummary(state.study) + historyView(state.history));
    notices();
    if (planOnly) projectOverview(localizePlan(state.plan));
    else {
      html("track", headline());
      html("later", state.jobs.length ? queueList(true) : help());
    }
  }
  if (view === "reports") renderReports();
  syncOptics();
  if (view === "overview" || view === "experiments") rowsView();
  if (view === "study")
    html("study", state.session && !state.study && !state.history ? sessionView(state.session,true) : studyView(state.study));
  if (view === "study" || (view === "overview" && (state.study || state.history) && !state.jobs.length)) {
    $("foot").textContent = t(
      "Study records · read only · separate from the Studio queue",
      "Записи исследования · только чтение · отдельно от очереди Studio",
    );
  }
  if (
    state.plan?.tasks?.length &&
    !state.jobs.length &&
    ["reports", "overview"].includes(view) &&
    !$("context").hidden
  )
    $("foot").textContent = t("Project plan · read only", "План проекта · только просмотр");
  if (view === "plan") {
    html("plan", planView(state.plan));
    $("foot").textContent = t(
      "Last tracker snapshot · read only",
      "Последняя проверка плана · только чтение",
    );
  }
  if (view === "queue") html("queue", queueView());
  if (view === "resources") resources();
  if (view === "compare") comparison();
  if ($("drawer").open) inspection(job(focusID));
}
async function get(path, ms = 7000) {
  const res = await fetch(path, { signal: AbortSignal.timeout(ms) });
  if (!res.ok) throw Error(res.status);
  return res.json();
}
async function refresh() {
  if (archive || state?.recorded) return;
  const token = ++requestNo;
  try {
    const result = await get("/api/state");
    if (token !== requestNo || state?.recorded) return;
    liveState = result;
    state = result;
    online = true;
    if (err === "offline") {
      notify();
      err = "";
    }
  } catch {
    if (token !== requestNo || state?.recorded) return;
    online = false;
    err = "offline";
    notify(
      t(
        "Connection lost. Showing the last snapshot.",
        "Связь потеряна. На экране последний доступный снимок.",
      ),
    );
  }
  render();
}
async function control(path) {
  if (!state.control || state.recorded || !online || working) return;
  working = true;
  notify();
  try {
    const r = await fetch("/api/" + path, {
      method: "POST",
      headers: { "X-Studio-Token": state.control },
      signal: AbortSignal.timeout(6000),
    });
    if (!r.ok) throw Error();
  } catch {
    notify(
      t(
        "The queue changed or could not be updated. Check the latest state.",
        "Очередь изменилась или недоступна. Проверьте текущее состояние.",
      ),
    );
  } finally {
    working = false;
    await refresh();
  }
}
function menu(on) {
  document.body.classList.toggle("open", on);
  $("mobile").setAttribute("aria-expanded", String(on));
  if (on) {
    alignGlass();
    $("tabs").querySelector('[aria-current="page"]')?.focus({ preventScroll: true });
  }
}
async function go(k, keep = false) {
  menu(false);
  if ($("drawer").open) $("drawer").close();
  if (!keep) {
    $("query").value = "";
    $("filter").value = "";
  }
  if (!Object.hasOwn(tabDefs(), k)) return;
  const changed = view !== k;
  if (changed) $(view)._entry?.cancel();
  view = k;
  if (!archive && state) {
    const url = new URL(location.href);
    if (state.recorded) url.searchParams.set("demo", "1");
    else url.searchParams.delete("demo");
    url.hash = k === "overview" ? "" : k;
    if (url.href !== location.href) history.replaceState(null, "", url);
  }
  render();
  if (changed) {
    if (k === "overview" && !$("deck").hidden) flexPanels();
    if (!noMovement()) {
      // Only the incoming view moves. Rapid navigation must cancel its prior entry.
      const scene = $(k);
      scene._entry = scene.animate(
        [
          { opacity: 0.54, transform: "translateY(9px)" },
          { opacity: 1, transform: "translateY(0)" },
        ],
        { duration: 295, easing: "cubic-bezier(.16,.82,.22,1)" },
      );
    }
  }
  window.scrollTo(0, 0);
  try {
    if (k === "studies") {
      if (!results)
        html(
          "studies",
          `<article class="empty">${t("Loading study results…", "Загружаю результаты…")}</article>`,
        );
      results ??= await get("/api/studies", 25000);
      studies();
    }
    if (k === "library") {
      records ??= await get("/api/library");
      library();
    }
  } catch {
    notify(
      t(
        "Research data unavailable. Check your installation.",
        "Данные исследований недоступны. Проверьте установку.",
      ),
    );
  }
}
$("demo").onclick = async () => {
  if (archive || !state) return;
  if (state.recorded) {
    state = liveState;
    online = false;
    err = "";
    tracked = "";
    await go("overview");
    await refresh();
    return;
  }
  try {
    sampleState ??= await get("/api/example");
    requestNo++;
    notify();
    state = sampleState;
    tracked = "";
    await go("overview");
  } catch {
    notify(t("Example unavailable", "Пример недоступен"));
  }
};
$("lang").onclick = () => {
  ru = !ru;
  pref("rigorLang", ru ? "ru" : "en");
  if (!archive && initialURL.searchParams.has("lang")) {
    const url = new URL(location.href);
    url.searchParams.set("lang", ru ? "ru" : "en");
    history.replaceState(null, "", url);
  }
  render();
  library();
  studies();
};
$("theme").onclick = () => {
  const v = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = v;
  pref("rigorTheme", v);
  labels();
  if (view === "overview") flexPanels();
  opticsHandle?.refresh?.();
  opticsHandle?.resize?.();
};
$("mobile").onclick = () => menu(!document.body.classList.contains("open"));
$("pause").onclick = () => control(state.settings.paused ? "resume" : "pause");
$("filter").onchange = rowsView;
$("query").oninput = rowsView;
$("cohort").onchange = comparison;
$("host").onchange = render;
for (const id of ["search", "source", "domain"])
  $(id).oninput = () => {
    limit = 24;
    library();
  };
$("drawer").addEventListener("click", (e) => {
  if (e.target === $("drawer") && e.clientX < $("drawer").getBoundingClientRect().left) $("drawer").close();
});
$("close").onclick = () => $("drawer").close();
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && document.body.classList.contains("open")) {
    menu(false);
    $("mobile").focus();
  }
});
document.addEventListener("click", (e) => {
  if (document.body.classList.contains("open") && !e.target.closest("#mobile,#rail")) {
    menu(false);
    return;
  }
  const a = e.target.closest("button,[data-row]");
  if (!a) return;
  const m = a.dataset;
  if (m.print !== undefined) return window.print();
  if (m.events !== undefined) {
    go("reports");
    const el = $("reportEvents");
    if (el) {
      el.tabIndex = -1;
      el.focus({ preventScroll: true });
      el.scrollIntoView({ block: "start" });
    }
    return;
  }
  if (m.check !== undefined) {
    const id = m.check;
    go("plan");
    const q = localizePlan(state.plan)?.tasks?.find((item) => item.id === id);
    if (!q) return;
    const target = [...$("plan").querySelectorAll(".milestones li")].find(
      (el) => el.querySelector("b")?.textContent === id,
    );
    if (target) {
      target.closest("details").open = true;
      target.tabIndex = -1;
      target.focus({ preventScroll: true });
      target.scrollIntoView({ block: "center", behavior: noMovement() ? "instant" : "smooth" });
    }
    return;
  }
  if (m.sheet) {
    studyPage = m.sheet;
    if (view !== "study") return go("study");
    render();
    return;
  }
  if (m.methodId) {
    $("search").value = m.methodId;
    $("domain").value = "";
    $("source").value = "";
    return go("library");
  }
  if (m.view) return go(m.view, m.view === "experiments" && view === "overview");
  if (m.interval != null) {
    period = Number(m.interval);
    render();
  }
  if (m.status) {
    $("filter").value = m.status;
    $("query").value = "";
    go("experiments", true);
  }
  if (m.job || m.row) {
    focusID = m.job || m.row;
    inspection(job(focusID));
    $("drawer").showModal();
    $("drawer").scrollTop = 0;
  }
  if (m.method) {
    $("search").value = m.method;
    $("domain").value = $("source").value = "";
    limit = 24;
    wide = false;
    return go("library");
  }
  if (m.group) {
    go("compare");
    $("cohort").value = m.group;
    comparison();
  }
  if (m.index != null) toggleIndex();
  if (m.more != null) {
    limit += 24;
    library();
  }
  if (m.action) {
    $("drawer").close();
    control("queue/" + m.id + "/" + m.action);
  }
});
document.addEventListener("change", (e) => {
  if (e.target.id === "trackSelect") {
    tracked = e.target.value;
    render();
  }
  if (e.target.dataset.metric) {
    metrics[e.target.dataset.metric] = e.target.value;
    render();
  }
});
$("export").onclick = () => {
  const rows = filtered().map((j) => [
    j.id,
    j.label,
    j.status,
    j.data.metric || reported(j)?.metric,
    j.data.selected,
    j.data.audit?.selected ?? j.data.project?.score,
    j.data.gain,
    j.data.group,
    j.policy,
    elapsed(j),
    j.peak,
    j.position,
    j.reason,
    reported(j)?.stage,
    reported(j)?.step,
    reported(j)?.value,
    j.effort?.mode,
    j.effort?.workers,
  ]);
  const quote = (x) =>
    '"' +
    (typeof x === "string" && /^[\s]*[-=+@]/.test(x) ? "'" : "") +
    String(x ?? "").replaceAll('"', '""') +
    '"';
  const csv = [
    "id,label,status,metric,development,audit,gain,comparison_group,policy,seconds,peak_gib,queue_priority,reason,trainer_stage,trainer_step,trainer_value,effort,fold_workers",
    ...rows.map((r) => r.map(quote).join(",")),
  ].join("\r\n");
  const url = URL.createObjectURL(new Blob(["\ufeff", csv], { type: "text/csv;charset=utf-8" }));
  const a = document.createElement("a");
  a.href = url;
  a.download = state.recorded ? "rigorml-example.csv" : "rigorml-runs.csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
};
// The local plan, recording and run queue are separate data sources.
let firstView = false,
  opticsHandle,
  opticKey,
  chartStep,
  lastJob;
const flexPanels = membrane($("reliefField"), [$("track"), $("later")], noMovement);
function alignGlass() {
  const target = $("tabs").querySelector('[aria-current="page"]');
  const plate = $("prism");
  if (!target || !target.offsetWidth) return;
  plate.style.width = target.offsetWidth + "px";
  plate.style.height = target.offsetHeight + "px";
  plate.style.transform = `translate(${target.offsetLeft}px,${target.offsetTop}px)`;
  castGlass(
    plate,
    target.offsetWidth,
    target.offsetHeight,
    document.documentElement.dataset.theme === "dark",
  );
}
new ResizeObserver(alignGlass).observe($("tabs"));
$("quiet").onclick = () => {
  minimalMotion = !minimalMotion;
  pref("studioQuiet", minimalMotion ? "1" : "0");
  labels();
};
motionPref.addEventListener("change", labels);

function overviewContext() {
  const p = state.plan;
  const planned =
    p?.tasks?.length &&
    (view === "plan" ||
      view === "reports" ||
      (view === "overview" && !state.jobs.length && !state.study && !state.history));
  const n = state.jobs.length;
  const context = $("context");
  context.hidden = false;
  if (planned) {
    const { areas, byCount } = planSummary(p);
    html(
      "context",
      `<button class="text" data-view="plan">${t("Completed areas", "Закрыто направлений")}　${areas.length - byCount.length} / ${areas.length}</button>
      <button class="text" data-events>${t("Events", "События")}　${esc(p.events)}</button>`,
    );
  } else if (view === "reports" && (!state.session || n)) {
    html("context", `<span>${n} ${t("runs shown", "запусков в отчёте")}</span>`);
  } else context.hidden = true;
}

function projectOverview(p) {
  const { tasks, passed } = planSummary(p);
  const title = t("Project progress", "Прогресс проекта");
  const count = passed.length;
  html(
    "track",
    `<div class="sculpture"><div class="dial">
    <canvas id="dial" tabindex="0" role="slider" aria-label="${t("Choose a check", "Выбрать проверку")}" aria-valuemin="1" aria-valuemax="${tasks.length}"></canvas>
    <div><b>${Math.round((100 * count) / tasks.length)}<span>%</span></b><small>${count} / ${tasks.length}</small></div>
    </div><div class="dialKey"><h2>${title}</h2>
    <p>${t("Each bar is one check. Select it to see the result. Longer bars mean more attempts.", "Выберите проверку на кольце. Чем длиннее деление, тем больше было попыток.")}</p>
    <div id="selectedCheck"></div></div></div>`,
  );
  html(
    "later",
    `<div class="nextStep"><div class="eyebrow">${t("Next step", "Следующий шаг")} ${esc(p.focus)}</div>
   <h2>${esc(
     p.test ||
       tasks.find((x) => x.id === p.focus)?.check ||
       (count === tasks.length
         ? t("All checks passed", "Все проверки пройдены")
         : t("Check the plan", "Откройте план")),
   )}</h2>
   <p>${t("Logged", "Учтено")} ${duration(p.minutes * 60)} · ${t("Remaining checks", "Осталось проверок")} ${tasks.length - count}</p>
   <button class="raisedAction" data-view="plan">${t("Open plan", "Открыть план")} ${icon("arrow-up-right")}</button></div>`,
  );
}
function displayCheck(q) {
  const word =
    {
      passed: t("Passed", "Проверено"),
      active: t("In progress", "В работе"),
      blocked: t("Blocked", "Заблокировано"),
      open: t("Open", "В плане"),
      stale: t("Recheck", "Перепроверить"),
    }[q.status] || q.status;
  html(
    "selectedCheck",
    `<small>${esc(q.id)} · ${esc(word)} · ${t("Attempts", "Попытки")} ${esc(q.attempts)}</small>
    <button class="text" data-check="${esc(q.id)}">${esc(q.check)} ${icon("arrow-up-right")}</button>`,
  );
}
function renderReports() {
  const p = localizePlan(state.plan);
  const { passed, remaining, recent, byCount } = planSummary(p);
  const completed = state.jobs.filter((j) => j.status === "done").sort((a, b) => b.ended - a.ended);
  const finished = [...new Set([...recent, ...passed])];
  const inner = (title, body) => `<article class="pad"><h2>${title}</h2>${body}</article>`;
  const jobs = completed
    .map(
      (
        j,
      ) => `<div class="reportRow"><div>${linkRun(j)}<small>${esc(j.data.metric || reported(j)?.metric || j.policy)} · ${duration(elapsed(j))}</small></div>
    <b>${f(j.data.audit?.selected ?? j.data.project?.score ?? reported(j)?.value ?? j.data.selected, 5)}</b></div>`,
    )
    .join("");
  const checks = finished
    .map(
      (q) =>
        `<button class="reportCheck" data-check="${esc(q.id)}"><small>${esc(q.id)} · ${esc(q.area)}</small>${esc(q.check)}</button>`,
    )
    .join("");
  const bars = byCount
    .map(
      ([name, items]) =>
        `<details id="outstanding-${encodeURIComponent(name)}"><summary>${esc(name)} <b>${items.length}</b><progress aria-label="${esc(name)}" value="${items.length}" max="${byCount[0][1].length}"></progress></summary>${items.map((q) => `<button class="reportCheck" data-check="${esc(q.id)}">${esc(q.id)} · ${esc(q.check)}</button>`).join("")}</details>`,
    )
    .join("");
  const log = (p?.recent || [])
    .map((r) => {
      const item = p.tasks.find((q) => q.id === r.id);
      const outcome =
        {
          progress: t("In progress", "Начато"),
          passed: t("Passed", "Проверено"),
          blocked: t("Blocked", "Заблокировано"),
        }[r.outcome] || r.outcome;
      return `<div class="event"><small>#${esc(r.event)} · ${esc(outcome)}</small>${esc(item?.check || r.id || "")}</div>`;
    })
    .join("");
  const blank = t("No completed runs or verified checks yet.", "Пока нет завершённых запусков и проверок.");
  const source = state.recorded
    ? t("Recorded session", "Запись сессии")
    : t("Local project", "Локальный проект");
  const failures = state.jobs.filter((j) => ["expired", "failed", "interrupted"].includes(j.status));
  const issues = failures
    .map((j) => `<div class="reportRow">${linkRun(j)}<small>${esc(statusLabel(j.status))}</small></div>`)
    .join("");
  html(
    "reports",
    `<div class="reportHead"><span>${source} · ${esc(new Date(state.now * 1000).toLocaleDateString(ru ? "ru" : "en-GB"))}</span>
    <button class="raisedAction" data-print>${t("Print / PDF", "Печать / PDF")} ${icon("arrow-up-right")}</button></div>
    ${state.study?.outcome ? studyBox(t("Held result","Итоговая проверка"),outcomeView(state.study,true)) : ""}
    ${sessionView(state.session,true)}
    <div class="lead" ${state.session && !state.jobs.length && !p?.tasks?.length ? "hidden" : ""}><div class="stack">
    ${jobs ? inner(t("Finished runs", "Завершённые запуски") + " · " + completed.length, jobs) : ""}
    ${checks ? inner(t("Passed checks", "Пройденные проверки") + " · " + passed.length, checks) : ""}
    ${!jobs && !checks ? inner(t("Results", "Результаты"), `<p>${blank}</p>`) : ""}</div>
    <div class="stack">${issues ? inner(t("Needs attention", "Требуют внимания"), issues) : ""}
    ${p?.tasks?.length ? inner(t("Remaining", "Осталось") + " · " + remaining.length, bars || `<p>${t("All checks passed", "Все проверки пройдены")}</p>`) : inner(t("Session", "Сессия"), `<p>CPU · ${duration(state.summary?.cpu_seconds)}</p><button data-view="compare">${t("Compare runs", "Сравнить запуски")}</button>`)}
    ${log ? `<div id="reportEvents">${inner(t("Recent events", "Последние события"), log)}</div>` : ""}</div></div>`,
  );
}
function syncOptics() {
  const root = view === "overview" ? $("deck") : null;
  const dial = root?.querySelector("#dial");
  const curve = root?.querySelector("#focusCurve");
  const key = dial || curve;
  const next =
    key &&
    (dial
      ? JSON.stringify([ru, state.plan.tasks, state.plan.focus])
      : JSON.stringify([curve.dataset.run, curve.dataset.metric, job(curve.dataset.run)?.data?.points]));
  if (opticsHandle && opticsHandle.target === key && opticKey === next) return;
  const updating = !!opticsHandle;
  opticsHandle?.stop();
  opticsHandle = null;
  opticKey = next;
  if (!key) return;
  if (dial) opticsHandle = checkDial(dial, localizePlan(state.plan), displayCheck, noMovement);
  else {
    const j = job(curve.dataset.run);
    const model = curveModel(j.data.points, curve.dataset.metric);
    if (!model) return;
    const jobKey = JSON.stringify([j.id, model.metric, !!state.recorded]);
    const newRun = jobKey !== lastJob;
    if (newRun) chartStep = null;
    lastJob = jobKey;
    const format = (y, d = 4) => f(y, d).replace(".", ru ? "," : ".");
    const cells = [...root.querySelectorAll(".focusLegend b")];
    const series = model.series.map((s) => new Map(s.values));
    const tip = $("curveReading");
    opticsHandle = chartCursor(
      curve,
      model,
      format,
      noMovement,
      chartStep,
      (x, pinned) => {
        chartStep = pinned ? x : null;
        $("curveFrame").setAttribute("aria-valuenow", curve.getAttribute("aria-valuenow"));
        $("curveFrame").setAttribute("aria-valuetext", curve.getAttribute("aria-valuetext"));
        cells.forEach((b, i) => {
          b.textContent = format(series[i].get(x));
        });
        tip.textContent = t("Step ", "Шаг ") + x;
      },
      chartStep != null,
      !updating || newRun,
    );
    const handle = $("curveFrame");

    handle.onfocus = () => {
      tip.hidden = false;
    };
    handle.onblur = () => {
      tip.hidden = true;
    };
    handle.onkeydown = (e) => {
      tip.hidden = e.key === "Escape";
      curve.onkeydown?.(e);
    };
  }
  opticsHandle.target = key;
}

document.documentElement.dataset.theme = pref("rigorTheme") || "light";
window.addEventListener("hashchange", () => {
  const section = location.hash.slice(1) || "overview";
  if (state && Object.hasOwn(tabDefs(), section) && section !== view) go(section);
});
let resizing;
window.addEventListener("resize", () => {
  clearTimeout(resizing);
  resizing = setTimeout(() => {
    render();
    studies();
  }, 150);
});
labels();
if (archive) {
  const saved = JSON.parse($("recording").textContent);
  state = saved.state;
  results = saved.results;
  records = saved.methods;
  artifacts = saved.catalogue;
  if (Object.hasOwn(tabDefs(), initialURL.hash.slice(1))) go(initialURL.hash.slice(1));
  else render();
} else {
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) refresh();
  });
  (async function loop() {
    if (!document.hidden || !state) await refresh();
    if (!firstView && state) {
      firstView = true;
      if (initialURL.searchParams.has("demo")) await $("demo").onclick();
      const k = initialURL.hash.slice(1);
      if (k && Object.hasOwn(tabDefs(), k)) await go(k);
    }
    setTimeout(loop, 3000);
  })();
}
