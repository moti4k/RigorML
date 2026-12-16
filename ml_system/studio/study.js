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
  const gain = direction * (s.score - s.baseline);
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
   ${sheetStats(stats)}${issue}
   ${curve && (!full || studyPage === "runs") ? `<div class="sheetPlot"><b>${t("Incumbent on development rows", "Текущий выбор на данных разработки")} · ${esc(s.metric)}</b>${curve}</div>` : ""}
  </article>`;
}

function studyView(s) {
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
  if (!s.request) studyPage = "agents";
  const tabs = s.request
    ? `<div class="sheetTabs">${Object.entries(sections)
        .map(([k, v]) => sheetButton(k, v, k === studyPage))
        .join("")}</div>`
    : "";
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
            t("95% paired interval", "Парный интервал 95%"),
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
