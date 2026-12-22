"use strict";
let studyPage = "runs";

const studySections = () => ({
  runs: t("Experiments", "Эксперименты"),
  hypotheses: t("Hypotheses", "Гипотезы"),
  models: t("Models", "Модели"),
  data: t("Data", "Данные"),
  research: t("Research", "Источники"),
  agents: t("Agents", "Агенты"),
  reports: t("Reports", "Отчёты"),
});
const studyWord = (key) =>
  ({
    control: t("Starter portfolio", "Контроль"),
    research: t("Local review", "База знаний"),
    web: t("Public search", "Внешний поиск"),
    search: t("Model search", "Поиск моделей"),
    review: t("Awaiting final choice", "Ожидает итогового выбора"),
    native: t("Original method", "Собственный метод"),
    audit: t("Final verification", "Проверка результата"),
    unknown: t("Worker unverified", "Процесс не проверен"),
    running: t("Running", "В работе"),
    starting: t("Starting", "Запуск"),
    launched: t("Launched", "Запущено"),
    stopped: t("Stopped", "Остановлено"),
    failed: t("Failed", "Ошибка"),
    ready: t("Ready", "К запуску"),
    complete: t("Complete", "Завершено"),
    done: t("Done", "Готово"),
    crashed: t("Process lost", "Сбой процесса"),
    interrupted: t("Interrupted", "Прервано"),
    timeout: t("Time limit", "Лимит времени"),
  })[key] || key;
const sheetButton = (id, name, active = false) =>
  `<button data-sheet="${id}" data-focus="sheet-${id}" aria-pressed="${active}">${name}</button>`;
const studyBox = (title, body) => `<article class="pad sheetBox"><h2>${title}</h2>${body}</article>`;
const sheetNote = (message) => `<p class="muted">${message}</p>`;
const sheetStats = (values) => `<div class="sheetStats">${values.map((row) => stat(...row)).join("")}</div>`;
const sheetProblem = () =>
  studyBox(
    t("Study unavailable", "Исследование недоступно"),
    sheetNote(
      t(
        "Check the attached directory, matching card and file receipts. Results are hidden until the records agree.",
        "Проверьте каталог, карточку и контрольные суммы. Результаты скрыты до устранения расхождений.",
      ),
    ),
  );

function studySummary(s, full = false) {
  if (!s) return "";
  if (s.error) return sheetProblem();
  if (!s.request) return full ? "" : sheetButton("agents", t("Inspect agent records", "Расходы агентов"));
  const chosen = s.candidates[s.pick],
    search = s.candidates.search || s.candidates.control;
  const live = ["running", "starting", "ready"].includes(s.status),
    current = s.attempts.at(-1);
  const elapsed = Math.max(0, (s.ended || state.now) - s.started);
  const direction = ["accuracy", "ndcg10", "net_bps"].includes(s.metric) ? 1 : -1;
  const gain = s.outcome?.gain ?? direction * (s.score - s.baseline);
  const problems = s.attempts.filter((x) => x.outcome !== "done" && x.end != null);
  const budget = Math.max(0, s.deadline - (s.ended || state.now));
  const stats = [
    [s.report ? (s.metric === "net_bps" ? t("Net · bp", "Итог · б.п.") : s.metric) : t("Development", "Разработка"), f(s.report ? s.score : search?.check, 6)],
    s.report
      ? [t("Gain over baseline", "Прирост к контролю"), sign(gain, 6), gain > 0]
      : [t("Next planned", "Далее по плану"), s.next ? studyWord(s.next) : "—"],
    [
      s.review_start ? t("Fit and review", "Обучение и анализ") : t("Fit time charged", "Обучение"),
      duration(
        s.spent +
          (s.review_start ? Math.max(0, (s.review_end ?? state.now) - s.review_start) : 0) +
          (live && !current?.end && ["control", "search"].includes(current?.stage)
            ? Math.max(0, state.now - current.start)
            : 0),
      ) + (s.cap ? " / " + duration(Math.min(s.cap, s.wall - s.reserve)) : ""),
    ],
    [
      s.ended ? t("Used / wall limit", "Прошло / лимит") : t("Deadline in", "До дедлайна"),
      s.ended ? duration(elapsed) + " / " + duration(s.wall) : duration(budget),
    ],
  ];
  const head =
    s.title ||
    (s.domain === "market" && t("Order book · historical simulation", "Стакан · историческая проверка")) ||
    [s.domain, s.split, s.metric].filter(Boolean).join(" · ") ||
    t("Unattended study", "Автономное исследование");
  const lead =
    live && current && !current.end
      ? esc(studyWord(current.stage)) + (chosen ? " · " + esc(chosen.name) : "")
      : chosen
        ? t("Frozen choice", "Выбор закреплён") + " · " +
          (s.domain === "market" && chosen.name === "flat" ? t("No action", "Без сделок") : esc(chosen.name))
        : t("No decision", "Выбора пока нет");
  const issue =
    problems.length || s.skipped.length
      ? `<p class="warn">${icon("triangle-alert")} ${t("Interrupted or unsuccessful attempts", "Прерванные и неудачные попытки")} ${problems.length} · ${t("Skipped stages", "Пропущенные этапы")} ${s.skipped.map((k) => esc(studyWord(k))).join(", ") || "—"}</p>`
      : "";
  const curve = search?.points?.length
    ? plot("study-line", [{ label: t("Development", "Разработка"), points: search.points }], {
        axis: t("Within fit · seconds", "С начала обучения · секунды"),
        precision: 5,
        compact: true,
      })
    : "";
  return `<article class="pad sheetHead">
   <div class="sheetHeading"><div><div class="eyebrow">${t("Attached study", "Подключённое исследование")} · ${esc(studyWord(s.status))}</div>
   <h2>${esc(head)}</h2><small>${lead}</small></div>
   ${full ? "" : sheetButton("runs", t("Open study", "Открыть исследование") + " " + icon("arrow-right"))}</div>
   ${sheetStats(stats)}${outcomeView(s)}${issue}
   ${curve && (!full || studyPage === "runs") ? `<div class="sheetPlot"><b>${t("Incumbent on development rows", "Текущий выбор на данных разработки")} · ${esc(s.metric)}</b>${curve}</div>` : ""}
  </article>`;
}

function studyView(s) {
  const review = state.history;
  if (review && (!s || s.error || !s.request)) return historyView(review,true) + (s ? studyViewFallback(s) : "");
  return studyViewFallback(s);
}

function studyViewFallback(s) {
  if (!s)
    return studyBox(
      t("Follow a local study", "Откройте своё исследование"),
      sheetNote(
        t(
          "Attach the folder created by auto unattended. The separate Studio queue keeps its own controls.",
          "Подключите каталог запуска auto unattended. Очередь Studio управляется отдельно.",
        ),
      ) + "<code>python -m rigorml studio serve --study STUDY</code>",
    );
  if (s.error) return sheetProblem();
  const sections = studySections();
  if (state.history && s.request) sections.history = t("Prior experiments", "Предыдущие эксперименты");
  if (!(studyPage in sections)) studyPage = "runs";
  if (!s.request) studyPage = "agents";
  const tabs = s.request
    ? `<div class="sheetTabs">${Object.entries(sections)
        .map(([k, v]) => sheetButton(k, v, k === studyPage))
        .join("")}</div>`
    : "";
  if (studyPage === "history") return tabs + historyView(state.history,true);
  const source = s.candidates?.[s.pick],
    search = s.candidates?.search;
  const recent = source || search || s.candidates?.control;
  const content = studyContent(studyPage, s, recent, search);
  return (
    studySummary(s, true) +
    tabs +
    studyBox(
      sections[studyPage],
      content || sheetNote(t("No measurement recorded yet.", "Измерений пока нет.")),
    )
  );
}

function studyContent(page, s, r, b) {
  const ms = (v) => f(v * 1000, 2) + " ms",
    pct = (v) => f(v * 100, 1) + "%";
  if (page === "runs") {
    const items = Object.entries(s.candidates).map(([k, row]) => [
      studyWord(k),
      row.name,
      row.effort,
      f(row.check, 6),
      k === s.pick ? t("Selected", "Выбран") : "—",
    ]);
    return (
      (items.length
        ? table(
            [
              t("Run", "Запуск"),
              t("Model", "Модель"),
              t("Depth", "Режим"),
              t("Development", "Разработка"),
              t("Decision", "Решение"),
            ],
            items,
          )
        : "") +
      (s.comparison
        ? table(
            [t("Finalists", "Финалисты"), t("Development", "Разработка"), t("Held", "Итог"), t("Choice", "Выбор")],
            s.comparison.map((x) => [
              x.name === "incumbent" ? t("Incumbent", "Текущий контроль") : x.name,
              f(x.check, 6), f(x.score, 6), x.chosen ? t("Selected", "Выбран") : "—",
            ]),
          )
        : "") +
      sheetNote(
        t(
          "Attempts in execution order. The fit limit and the time left before final verification both constrain search.",
          "Попытки в порядке исполнения. Поиск ограничен бюджетом обучения и временем до начала итоговой проверки.",
        ),
      ) +
      table(
        ["#", t("Stage", "Этап"), t("Start", "Старт"), t("Time", "Длительность"), t("Outcome", "Исход")],
        s.attempts.map((x, i) => [
          i + 1,
          studyWord(x.stage),
          time(x.start, true),
          duration((x.end || state.now) - x.start),
          studyWord(x.outcome),
        ]),
      )
    );
  }
  if (page === "hypotheses" && b) {
    if (b.rules) {
      const rule = t("Rule", "Правило");
      const cutoff = t(
        `Selection requires at least ${b.support} matched actions and positive net results in all ${b.periods} development sessions. Flat means no action.`,
        `Для выбора нужно хотя бы ${b.support} сопоставимых действий и положительный итог в каждой сессии разработки (всего ${b.periods}). Flat означает отказ от сделки.`,
      );
      return sheetNote(cutoff) + table(
        [rule, t("Dev · net bp", "Разработка · б.п."), t("Actions", "Действия"),
          t("Positive sessions", "В плюсе"), t("Decision", "Решение")],
        b.rules.map((row) => [row.id, f(row.score, 6), row.actions,
          row.id === "flat" ? "—" : row.positive + " / " + b.periods,
          row.id === b.name ? t("Selected", "Выбран") :
          row.id === "flat" ? t("Control", "Контроль") :
          row.actions < b.support ? t("Too few actions", "Мало действий") :
          row.positive < b.periods ? t("Unstable", "Нестабилен") : t("Eligible", "Прошёл")]),
      );
    }
    return (
      sheetNote(
        t("Ordinary proposals tested", "Проверено обычных гипотез") +
          " " +
          b.trials.length +
          " / " +
          b.planned +
          " · " +
          t("Ensemble", "Смесь") +
          " " +
          esc(b.extension),
      ) +
      table(
        [
          "#",
          t("Change", "Изменение"),
          t("Method", "Метод"),
          t("Branch", "Источник"),
          t("Parent", "База"),
          t("Before", "До"),
          t("After", "После"),
          t("Blend", "Смесь"),
          t("Stable", "Стабильно"),
          t("Time", "Время"),
        ],
        b.trials.map((x, i) => [
          i + 1,
          x.id,
          x.method,
          x.branch,
          x.parent,
          f(x.base, 6),
          f(x.score, 6),
          f(x.blend, 6),
          x.stable ? t("Yes", "Да") : t("No", "Нет"),
          ms(x.seconds),
        ]),
      ) +
      (b.unfitted.length
        ? sheetNote(t("Not fitted", "Остались без обучения") + " · " + esc(b.unfitted.join(", ")))
        : "") +
      sheetNote(
        t(
          "Each change has its own parent. Stability checks the two development halves. A favorable pair can still lose to the incumbent.",
          "Каждое изменение сравнивается со своей базой на двух половинах данных разработки. Локальный выигрыш ещё не гарантирует смену лидера.",
        ),
      )
    );
  }
  if (page === "models" && r) {
    if (r.effort === "original")
      return sheetNote(t(
        "External predictions were verified against the frozen batch. Training and deployment require the original code.",
        "Внешние прогнозы сверены с зафиксированной версией. Для обучения и внедрения нужен исходный код.",
      ));
    if (r.rules) {
      const intro = sheetNote(
        t("Historical policy", "Историческое правило") + " · " + esc(r.name) + " · " + esc(r.effort),
      );
      if (!r.rules.every((x) => x.audit)) return intro + sheetNote(t(
        "Held-out results appear after verification.", "Итоги на отложенных данных появятся после проверки.",
      ));
      return intro + sheetNote(t(
        "Quote simulation in basis points per matched opportunity. Delay and fee stresses change one assumption each. No fills observed.",
        "Моделирование по котировкам, б.п. на сопоставимый момент. Задержка и комиссия меняются по отдельности. Исполнение не наблюдалось.",
      )) + table(
        [t("Rule", "Правило"), t("Net", "Итог"), t("Actions", "Действия"), t("Unresolved", "Неизвестно"),
         t("Mid", "Середина"), t("After spread", "После спреда"),
         t("Longer delay", "Задержка"), t("Higher fee", "Комиссия")],
        r.rules.map(({id, audit: a}) => [id, f(a.net_bps, 6), a.actions, a.unresolved,
          ...[a.midpoint_bps, a.gross_bps, a.late_net_bps, a.stress_fee_bps].map((v) => f(v, 6))]),
      );
    }
    const a = s.profile;
    return (
      table(
        [t("Role", "Роль"), t("Estimator", "Модель"), t("Transform", "Признаки"), t("Weight", "Вес")],
        [
          ...r.models.map((x) => [r.name, x.model, x.operator, f(x.weight, 5)]),
          ...r.backup.map((x) => [t("Backup", "Резерв"), x.model, x.operator, f(x.weight, 5)]),
        ],
      ) +
      sheetNote(
        t(
          "These are recipe mixture weights. The batch predictor rebuilds estimators from the original training rows.",
          "Это веса компонентов смеси. Пакетный прогноз заново обучает модели на исходной обучающей части.",
        ),
      ) +
      (a && !a.error
        ? sheetStats([
            [t("Batch size", "Строк в пакете"), a.rows],
            [t("Refit + prediction", "Обучение + прогноз"), ms(a.seconds)],
            [t("Average per row", "В среднем на строку"), ms(a.seconds / a.rows)],
          ]) +
          sheetNote(
            t(
              "One timed batch with prediction parity checked. This includes refitting and excludes file loading. It does not estimate online latency.",
              "Один замер пакета с проверкой совпадения. Время включает обучение без чтения файлов. Задержка онлайн-сервиса не измерялась.",
            ),
          )
        : sheetNote(
            a?.error
              ? t("Profile mismatch. Remeasure this study.", "Профиль не совпадает. Повторите замер.")
              : t(
                  "Run studio measure for batch cost and fit distributions.",
                  "Запустите studio measure для оценки стоимости и распределений.",
                ),
          ))
    );
  }
  if (page === "data" && r) {
    if (r.rules)
      return sheetStats([
        [t("Fit labels", "Цели для обучения"), r.labels],
        [t("Feature rank", "Ранг признаков"), r.rank + " / " + r.featureCount],
        [t("Scheduled", "Запланировано"), s.scheduled ?? "—"],
        [t("Missing history", "Без истории"), s.history == null ? "—" : s.scheduled - s.history],
        [t("Unresolved", "Без результата"), s.history == null ? "—" : s.history - s.matched],
        [t("Matched", "Сопоставлено"), s.matched ?? "—"],
      ]);
    let out = table(
      [t("Split", "Часть"), t("Rows", "Строки"), t("Units", "Единицы")],
      Object.entries(r.layout).map(([k, v]) => [k, ...v]),
    );
    out += sheetStats([
      [t("Purged rows", "Строк в разрыве"), r.gap],
      [t("Quarantined fields", "Исключено полей"), r.quarantine],
      [t("Repeated", "Повторы"), pct(r.traits.repeated)],
      [t("Top decile loss share", "Доля потерь верхних 10%"), pct(r.traits.concentration)],
    ]);
    out += sheetNote(
      t(
        "Fit diagnostics flag potential leakage. They cannot establish availability at prediction time.",
        "Диагностика указывает на возможные утечки. Доступность признака на момент решения нужно проверять отдельно.",
      ),
    );
    const p = s.profile;
    if (p && !p.error) {
      out += sheetStats([
        [t("Input columns", "Столбцы"), p.columns],
        [t("Missing", "Пропуски"), pct(p.missing)],
        [t("Relative rank", "Относительный ранг"), pct(p.rank)],
      ]);
      out += sheetNote(
        p.classes
          ? t("Fit class counts · largest twelve", "Размеры классов обучения · до 12 крупнейших")
          : t("Training target · ten equal-width bins", "Цель на обучении · десять равных интервалов"),
      );
      out += `<div class="sheetBins">${p.distribution.map((v, i) => `<div><b>${v}</b><progress value="${v}" max="${Math.max(...p.distribution, 1)}"></progress><small>${i + 1}</small></div>`).join("")}</div>`;
    }
    return out;
  }
  if (page === "research") {
    const methods = (s.sources || [])
      .map((x) =>
        x.method
          ? `<button class="text" data-method-id="${esc(x.method)}">${esc(x.title)} ${icon("arrow-right")}</button>`
          : `<a href="https://arxiv.org/abs/${esc(x.paper)}" target="_blank" rel="noreferrer">${esc(x.title)} ${icon("arrow-up-right")}</a>`,
      )
      .join("");
    return (
      `<div class="sheetRefs">${methods}</div>` +
      sheetNote(
        t("Related records", "Смежных записей") +
          " " +
          (s.analogies ?? "—") +
          " · " +
          t("Other leads in the local file", "Других идей в локальном файле") +
          " " +
          (s.unlisted ?? "—"),
      ) +
      (s.web
        ? table(
            [t("Public source", "Источник"), t("Status", "Статус"), t("Records", "Записи")],
            Object.entries(s.web).map(([k, x]) => [k, x.status, x.count]),
          )
        : sheetNote(t("No public lookup results attached.", "Записей внешнего поиска нет."))) +
      sheetNote(
        t(
          "A retrieved source is a lead. It may never have been tested.",
          "Найденный источник может содержать непроверенную идею.",
        ),
      )
    );
  }
  if (page === "agents") {
    const explain = sheetNote(
      t(
        "Unattended stages run as local programs. The separately attached panel lists agent calls. Its costs never count against this study.",
        "Автономные этапы выполняют локальные программы. Отдельно подключённые вызовы агентов не входят в бюджет этого запуска.",
      ),
    );
    if (s.panel_error)
      return explain + sheetNote(t("Cannot verify agent records.", "Не удалось прочитать записи агентов."));
    if (!s.panel?.length)
      return explain + sheetNote(t("No agent receipts attached.", "Квитанции агентов не подключены."));
    const roles = {
      direct: t("Single proposal", "Одна гипотеза"),
      mathematician: t("Residual analysis", "Анализ ошибок"),
      researcher: t("Evidence transfer", "Перенос идей"),
      inventor: t("New representation", "Новое представление"),
      skeptic: t("Risk review", "Проверка рисков"),
      engineer: t("Order trials", "Порядок проверок"),
    };
    return (
      explain +
      table(
        [
          t("Agent", "Агент"),
          t("Task", "Задача"),
          t("Cases", "Примеров"),
          t("Proposals", "Предложения"),
          t("Time", "Время"),
          t("Input tokens", "Вход"),
          t("Output tokens", "Выход"),
        ],
        s.panel.map((x) => [
          x.role,
          roles[x.role],
          x.tasks,
          x.proposals.join(", ") || "—",
          duration(x.seconds),
          x.inputs ?? "—",
          x.outputs ?? "—",
        ]),
      )
    );
  }
  if (page === "reports" && s.request) {
    const held = s.report
      ? sheetStats([
          [t("Baseline", "Контроль"), f(s.baseline, 6)],
          [t("Held score", "Итог"), f(s.score, 6)],
          [
            t("95% interval for gain", "Интервал прироста 95%"),
            s.interval?.length ? s.interval.map((v) => f(v, 4)).join(" … ") : "—",
          ],
        ]) +
        sheetNote(t("Verified output inside the attached folder", "Проверенный файл в каталоге запуска")) +
        `<code>${esc(s.folder)}/report.md</code>`
      : sheetNote(t("No completed verification.", "Итоговая проверка ещё не завершена."));
    return (
      held +
      [
        [t("Request", "Запрос"), s.request],
        [t("Input", "Данные"), s.data],
        [t("Worker code", "Код процесса"), s.code],
        [t("Predictions", "Прогнозы"), r?.predictions],
        [t("Decision receipt", "Выбор"), s.receipt],
        [t("Report", "Отчёт"), s.report],
      ]
        .filter((x) => x[1])
        .map(([k, v]) => `<p class="sheetHash"><b>${k}</b><code>${esc(v)}</code></p>`)
        .join("")
    );
  }
  return "";
}

function historyView(h, full = false) {
  if (!h) return "";
  const title = t("Prior experiments", "Предыдущие эксперименты");
  if (h.error) return studyBox(title, sheetNote(t(
    "Review unavailable. Restore the original snapshot or reopen Studio with its new receipt.",
    "История недоступна. Восстановите исходный снимок или откройте Studio с новым отпечатком.",
  )));
  const o = h.oof;
  const pending = Object.values(h.pending).reduce((n, k) => n + k, 0);
  const studyLink = h.linked === true
    ? t("The open decision also appears in this snapshot.", "Решение открытого исследования есть в снимке.")
    : h.linked === false
      ? t("No verified match for the open decision. Treat these histories separately.", "Совпадение с открытым решением не подтверждено. Рассматривайте результаты отдельно.")
      : t("Saved development results", "Сохранённые результаты разработки");
  const audit = h.boundary;
  const unsafe = !!audit?.violations;
  const lead = unsafe
    ? t("Repair the split before comparing models.", "Исправьте разбиение перед сравнением моделей.")
    : h.inconsistent
    ? t("Resolve conflicting records before reusing a result.", "Сверьте противоречивые записи перед использованием результата.")
    : pending
      ? t("Check the flagged code and logs before comparing models.", "Проверьте отмеченные участки кода и журналы перед сравнением.")
      : h.failed
        ? t("Review failed runs before repeating the search.", "Изучите сбои перед повторным поиском.")
        : o?.negative || h.pairs.some((p) => p.losses && p.wins)
          ? t("Investigate where the alternative lost.", "Изучите случаи, где альтернатива проиграла.")
          : o
            ? o.se == null
              ? t("Check uncertainty by group or time block.", "Оцените неопределённость по группам или блокам времени.")
              : o.confirm
              ? t("Confirm the gain on fresh examples.", "Проверьте прирост на новых примерах.")
              : t("Keep the control and inspect the errors.", "Сохраните контроль и разберите ошибки.")
            : t("Verify the split and reproduce the strongest control.", "Проверьте разбиение и воспроизведите лучший контроль.");
  const stats = o && !h.trials && !pending ? (full ? [] : [
    [t("OOF examples","Примеров вне обучения"),o.n],
    [t("Accuracy change","Изменение точности"),sign(o.gain*100,2)+t(" pp"," п.п.")],
    [t("Losing folds","Проиграно фолдов"),o.negative+" / "+o.folds],
  ]) : [
    [t("Files inventoried", "Учтено файлов"), h.files],
    [t("Trial records", "Записей об опытах"), h.trials],
    [t("Failed or stopped", "Сбоев и остановок"), h.failed],
    [t("Sites to check", "Мест для проверки"), pending],
  ];
  const head = `<article class="pad sheetHead priorWork">
    <div class="sheetHeading"><div><div class="eyebrow">${title}</div>
    <h2>${lead}</h2><small>${studyLink}</small></div>
    ${full ? "" : sheetButton("history",t("Inspect history","Открыть историю")+" "+icon("arrow-right"))}</div>
    ${stats.length ? sheetStats(stats) : ""}</article>`;
  if (!full) return head;
  const control = h.control || t("Control", "Контроль");
  const changes = h.changes ? sheetNote(t("File changes", "Изменения файлов") + " · " +
    [t("added ", "добавлено ") + h.changes.added, t("modified ", "изменено ") + h.changes.changed,
     t("removed ", "удалено ") + h.changes.removed].join(" · ")) : "";
  const inventory = [
    [t("Distinct matching decisions", "Совпадений по хешам"), h.matched_runs],
    [t("Unconfirmed records", "Без подтверждения"), h.unchecked],
    [t("Conflicts", "Противоречий"), h.inconsistent],
    [t("Review notes", "Разборов"), h.reviewed],
  ];
  const summary = studyBox(t("Snapshot coverage", "Состав снимка"),
    changes + (inventory.some(([,n])=>n) ? sheetStats(inventory) : "") + (h.partial ? sheetNote(t("Partial scan. Check skipped files locally.", "Обзор неполный. Проверьте пропущенные файлы локально.")) : "") +
    (pending ? sheetNote(Object.entries(h.pending).map(([k,v])=>esc(k)+" × "+v).join(" · ")) : "") +
    sheetNote(t("Verify source data and the evaluator separately.",
      "Отдельно проверьте данные и оценщик.")) +
    `<div class="sheetHash"><small>SHA256</small><code>${esc(h.receipt)}</code></div>`);
  const pairs = h.total ? h.pairs.map((p,i) => {
    const name = p.method || t("Alternative ", "Вариант ") + (i+1);
    const split = t("Group ", "Группа ") + p.group + (p.metric ? " · " + esc(p.metric) : "");
    const labels = [t("Wins", "Победы"), t("Ties", "Ничьи"), t("Losses", "Поражения")];
    const counts = [p.wins,p.ties,p.losses];
    const score = counts.map((n,j) => labels[j]+" "+n).join(" · ");
    const bar = p.matched ? `<svg viewBox="0 0 ${p.matched} 1" preserveAspectRatio="none" aria-hidden="true">${counts.map((n,j) =>
      `<rect class="prior${j}" x="${[0,p.wins,p.wins+p.ties][j]}" width="${n}" height="1" />`).join("")}</svg>` : "";
    const avg = p.scores ? `<div class="priorMean">${t("Mean", "Среднее")} ${f(p.scores.before, 6)} → <b>${f(p.scores.after, 6)}</b></div>
      <span>${t("Worst gain", "Худший прирост")} ${sign(p.scores.worst, 6)}</span>` : "";
    return `<li><div><b>${esc(name)}</b> <small>${split} ${p.higher ? "↑" : "↓"}</small></div><div class="priorBar">${bar}</div>
      <span>${score}</span><small>${t("Matched", "Пар")} ${p.matched} · ${t("Unmatched", "Без пары")} ${p.unmatched}</small>${avg}</li>`;
  }).join("") : "";
  const tests = studyBox(h.control ? t("Compared with ", "Сравнение с моделью «") + esc(control) + t("","»") : t("Against the baseline", "Сравнение с контролем"),
    sheetNote(t("Equal weight per matched seed and fold. Positive gain means improvement. Check the combined score separately.",
      "Каждая пара с одинаковыми seed и фолдом имеет один вес. Плюс означает улучшение. Общую метрику проверьте отдельно.")) +
    (pairs ? `<ul class="priorPairs">${pairs}</ul>` : sheetNote(t("No comparable trials. Check method IDs and split metadata.", "Сопоставимых опытов нет. Сверьте методы и разбиения."))) +
    sheetNote(t("Excluded records", "Исключено записей") + " · " + h.excluded +
      (h.total>h.pairs.length ? t(" · Showing the first 50 comparisons", " · Первые 50 сравнений") : "")));
  const pct = (n) => f(n*100,2)+"%";
  const accuracy = o ? studyBox(t("Out-of-fold accuracy", "Точность вне обучения"),
    sheetStats([[control,pct(o.before)],[o.method || t("Alternative","Альтернатива"),pct(o.after)],
      [t("Change", "Изменение"),sign(o.gain*100,2)+t(" pp"," п.п.")],
      ...(o.se == null ? [] : [[t("Standard error", "Стандартная ошибка"),f(o.se*100,2)+t(" pp"," п.п.")]])]) +
    sheetStats([[t("Examples","Примеров"),o.n],[t("Losing folds","Проиграно фолдов"),o.negative+" / "+o.folds]]) +
    `<div class="priorBreakdown"><span>${t("Outcome per example","Результат по примерам")}</span>
      <svg viewBox="0 0 ${o.n} 1" preserveAspectRatio="none" aria-hidden="true">
        <rect class="prior0" width="${o.better}" height="1" />
        <rect class="prior1" x="${o.better}" width="${o.n-o.better-o.worse}" height="1" />
        <rect class="prior2" x="${o.n-o.worse}" width="${o.worse}" height="1" />
      </svg><div><span>${t("Improved","Лучше")} ${o.better}</span><span>${t("Tied","Так же")} ${o.n-o.better-o.worse}</span><span>${t("Worse","Хуже")} ${o.worse}</span></div></div>` +
    sheetNote(o.se == null ? t("Rows may be dependent. Estimate uncertainty by group or time block.", "Наблюдения могут быть зависимы. Оцените неопределённость по группам или блокам времени.") : t("One development comparison. Verify independent units before interpreting the change.", "Одна проверка на разработке. Убедитесь в независимости примеров."))) : "";
  const checks = audit ? studyBox(t("Development split", "Разбиение данных"),
    sheetStats([
      [t("Flagged folds","Фолдов с нарушениями"),audit.violations+" / "+audit.folds],
      [t("Reused rows","Общие строки"),audit.reused],
      ...(audit.groups == null ? [] : [[t("Rows from groups seen in training","Строк из знакомых групп"),audit.groups]]),
      ...(audit.late == null ? [] : [[t("Training labels arriving too late","Запоздавших ответов в обучении"),audit.late]]),
      ...(audit.features == null ? [] : [[t("Units with late features","Объекты с запоздавшими признаками"),audit.features]]),
      ...(audit.preprocessing == null ? [] : [[t("Validation rows used to fit transforms","Строки валидации при обучении преобразований"),audit.preprocessing]]),
    ]) + sheetNote(unsafe
      ? t("Scores withheld. Rerun both methods on the corrected split.", "Оценки скрыты. Повторите оба опыта на исправленном разбиении.")
      : t("Only the supplied assignments were checked. Verify the training code and feature availability.", "Проверен только состав переданных разбиений. Сверьте код обучения и доступность признаков."))) : "";
  return head + checks + accuracy + (h.trials && !unsafe ? tests : "") + summary;
}

// Work outside the queue shares a timeline, never a common score axis.
function sessionView(feed, full = false) {
  if (!feed) return "";
  const stages = {
    plan: t("Plan", "План"), review: t("Prior work", "История проекта"),
    eda: t("Data analysis", "Анализ данных"), research: t("Research", "Исследование"),
    experiment: t("Experiment", "Эксперимент"), training: t("Training", "Обучение"),
    validation: t("Validation", "Проверка"), delivery: t("Delivery", "Результат"),
  };
  const labels = {
    rows: t("Rows","Строк"), audit_rows: t("Audit rows","На проверке"),
    proposals: t("Proposals","Гипотез"), quarantined: t("Quarantined","Исключено"),
    sources: t("Sources","Источников"), routes: t("Routes","Направлений"),
    readings: t("Readings","Публикаций"), tests: t("Proposed tests","Предложено тестов"),
    blockers:t("Blockers","Препятствий"), records:t("Evidence records","Записей об источниках"),
    units:t("Independent units","Единиц сравнения"), fits:t("Fits","Обучений"),
    evaluated:t("Tests run","Выполнено тестов"), skipped:t("Skipped","Пропущено"),
    nodes: t("Nodes","Узлов"), links: t("Edges","Связей"),
  };
  const locale = ru ? "ru-RU" : "en-GB";
  const num = n=> n.toLocaleString(locale,{maximumSignificantDigits:7});
  const entries = full ? feed.events : feed.events.slice(0, state.study || state.plan ? 1 : 3);
  const items = entries.map(e => {
    const details = Object.entries(labels).filter(([k])=>Number.isFinite(e[k]))
      .map(([k, label])=>`${label} ${num(e[k])}`);
    if (e.interval?.length === 2 && e.interval.every(Number.isFinite))
      details.push(t("Gain · 95% interval ", "Прирост · 95% интервал ") + e.interval.map(num).join(" … "));
    const own = e.command === "note";
    const status = e.status === "blocked" ? t("Blocked","Заблокировано") : studyWord(e.status);
    const stamp = new Date(e.updated * 1000).toLocaleDateString(locale,{day:"2-digit",month:"short"});
    const metric = Number.isFinite(e.value) ? `<strong>${esc(e.metric)} ${e.direction==="min"?"↓":e.direction==="max"?"↑":""}
      ${Number.isFinite(e.baseline)? num(e.baseline)+" → ":""}${num(e.value)}</strong>`:"";
    return `<li class="projectEvent" data-outcome="${esc(e.status)}">
      <small>${esc(stamp)} · ${time(e.updated)}<span>${esc(status)}</span></small>
      <div><small>${esc(stages[e.stage])} · ${own?t("Agent note","Запись агента"):esc(e.command)}${e.synthetic ? t(" · Synthetic example"," · Синтетический пример") : ""}</small>
      ${e.label ? `<b>${esc(e.label)}</b>` : ""}${details.length ? `<span>${esc(details.join("  ·  "))}</span>`:""}
      ${e.next?`<span>${t("Next","Далее")} → ${esc(e.next)}</span>`:""}
      ${full && e.receipt? `<small>${t("Receipt","Отпечаток")} · ${esc(e.receipt)}</small>`:""}</div>${metric}</li>`;
  }).join("");
  const link = (k,label)=>`<button class="text" data-view="${k}" data-focus="timeline-${k}">${label} ${icon("arrow-up-right")}</button>`;
  const title = full ? t("Project history","История работы") : t("Latest activity","Сейчас в проекте");
  return `<article class="pad sessionLog"><div class="bar"><h2>${title}</h2><div class="tools">
  ${state.study||state.history ? link("study",t("Study","Исследование")):""}
  ${state.plan ? link("plan",t("Plan","План")):""}
  ${full ? "" : link("reports", t("All updates","Все записи")+" · "+feed.total)}</div></div>
  ${coverageView(feed.coverage, full)}
  ${items ? `<ol>${items}</ol>` : sheetNote(t("Studio is connected. Analysis results and project updates will appear here automatically.","Studio подключена. Здесь появятся результаты анализа и записи о ходе работы."))}
  ${full && feed.total>entries.length ? sheetNote(t("Showing the latest ","Последние ")+entries.length+t(" of "," из ")+feed.total):""}</article>`;
}

// Both the agent and the viewer use the held comparison assembled by outcomes.py.
function outcomeView(s, full = false) {
  const x = s?.outcome;
  if (!s?.report || !x) return "";
  const verdicts = {
    unchanged: t("The held predictions match the baseline. No gain was measured.", "На итоговой выборке прогнозы совпали с контролем. Прироста нет."),
    tie: t("The held scores are equal.", "Итоговые оценки равны."),
    positive: t("The selected model did better. The paired interval is above zero.", "Выбранная модель лучше на этой выборке. Парный интервал выше нуля."),
    negative: t("The selected model did worse. The paired interval is below zero.", "Выбранная модель хуже на этой выборке. Парный интервал ниже нуля."),
    uncertain: t("The difference is inconclusive. Keep the comparison open.", "Разница неубедительна. Устойчивое преимущество пока не установлено."),
    no_interval: t("No paired interval is available. The score gap alone is inconclusive.", "Парный интервал недоступен. Одной разницы оценок для вывода мало."),
    no_trade: t("The historical test selected no trades.", "Историческая проверка выбрала отказ от сделок."),
    incomplete: t("There are missing outcomes or no actions. Check coverage first.", "Не хватает наблюдений или действий. Сначала проверьте покрытие."),
    fragile: t("Net performance was nonpositive in at least one cost or delay scenario.", "Хотя бы в одном сценарии с затратами или задержкой результат не выше нуля."),
    simulation_only: t("The historical scenarios were positive. Live returns remain unknown.", "На этих исторических сценариях результат положительный. Доходность в реальной торговле неизвестна."),
  };
  const lower = x.direction === "min";
  const direction = lower ? t("lower is better", "чем меньше, тем лучше") : t("higher is better", "чем больше, тем лучше");
  const boundary = s.domain === "market" ? t("Check execution on unseen sessions without placing orders.", "Проверьте исполнение на новых сессиях без отправки заявок.")
    : s.split === "time" ? t("Repeat on a later period before claiming stability.", "Проверьте перенос на следующий период.")
    : s.split === "group" ? t("Repeat on independent groups.", "Повторите на независимых группах.")
    : t("This split checks new rows. Transfer to new groups or later periods needs its own test.", "Разбиение проверяет новые строки. Для новых групп или другого периода нужна отдельная проверка.");
  const ref = x.reference === "flat" && s.domain === "market" ? t("no trades","без сделок") : esc(x.reference);
  const stats = full ? sheetStats([
    [t("Development","При выборе модели"),f(s.candidates[s.pick].check,6)],
    [t("Held baseline","Контроль на проверке"),f(s.baseline,6)],
    [t("Held result","Итог на проверке"),f(s.score,6)],
    [t("Gain over baseline","Прирост к контролю"),sign(x.gain,6)],
  ]) : "";
  const interval = full && s.interval?.length ? `<p>${t("95% paired interval for absolute gain","Парный интервал 95% для абсолютного прироста")}　${s.interval.map(v=>sign(v,6)).join(" … ")}</p>` : "";
  return `<div class="studyOutcome"><small>${esc(s.metric)} · ${direction}　·　${t("Baseline","Контроль")} ${ref}　·　${t("Selected","Выбор")} ${esc(x.model)}</small>
    ${stats}<b>${verdicts[x.verdict] || ""}</b>${interval}<span>${boundary}</span></div>`;
}

function coverageView(c, full) {
  if (!c) return "";
  if (c.error) return `<p class="warn">${t("Coverage unavailable. Check the source file and the original schedule.", "Покрытие недоступно. Проверьте снимок и исходный план.")}</p>`;
  const locale = ru ? "ru-RU" : "en-GB";
  const count = v => v.toLocaleString(locale);
  const pct = v => v.toLocaleString(locale,{style:"percent",maximumFractionDigits:2});
  const stamp = new Date(c.at).toLocaleString(locale,{month:"short",day:"numeric",hour:"2-digit",minute:"2-digit"});
  const statuses = {
    met: t("Coverage threshold reached","Порог покрытия достигнут"),
    impossible: t("Coverage threshold out of reach","Порог покрытия уже недостижим"),
    at_risk: t("Too many gaps at this pace","При таком темпе пропусков цель под угрозой"),
    awaiting: t("Waiting for outcomes","Ждём фактические значения"),
    open: t("Collecting observations","Сбор наблюдений"),
  };
  const margin = c.slack < 0
    ? t("Shortfall even with perfect delivery", "Дефицит даже без новых потерь") + " " + count(-c.slack)
    : t("Further losses allowed","Допустимо ещё потерять") + " " + count(c.slack);
  const details = [
    t("Issued","Выдано") + " " + count(c.issued) + " / " + count(c.due),
    t("Missed","Пропущено") + " " + count(c.missed),
    t("Awaiting outcomes","Ждут оценки") + " " + count(c.pending),
    c.expired ? t("Expired","Истёк срок") + " " + count(c.expired) : "",
    margin,
  ].filter(Boolean);
  if (full) {
    details.push(t("Maximum possible","Верхняя граница") + " " + count(c.ceiling) + " / " + count(c.planned));
    if (c.slack >= 0 && c.needed && c.future)
      details.push(t("New pairs needed if all pending resolve","Нужно новых пар, если все ожидающие получат оценку") + " " + count(c.min_future) + " / " + count(c.future));
  }
  return `<section class="studyCoverage" aria-label="${t("Schedule coverage","Покрытие плана")}">
    <small>${esc(c.label)} · ${t("Snapshot","Срез")} ${esc(stamp)}${c.stale ? `<b class="warn"> · ${t("out of date","устарел")}</b>` : ""}</small>
    <div><b class="${["impossible","at_risk"].includes(c.state)?"risk":""}">${statuses[c.state]}</b>
    <strong>${t("Scored","Проверено")} ${count(c.paired)} / ${count(c.planned)}　·　${t("Target","Цель")} ${count(c.required)} (${pct(c.minimum)})</strong></div>
    <progress max="${c.planned}" value="${c.paired}" aria-label="${t("Scored forecasts","Проверенные прогнозы")}"></progress>
    <span>${details.map(d=>`<span>${esc(d)}</span>`).join("")}</span></section>`;
}
