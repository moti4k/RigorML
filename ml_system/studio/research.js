"use strict";
let wide = false,
  limit = 24,
  loading = false;
function sourceLabel(k) {
  return (
    {
      source: t("Code review", "Разбор кода"),
      stub: t("Incomplete", "Заглушка"),
      documentation: t("Documentation", "Документация"),
      paper: t("Paper", "Статья"),
      measurement: t("Measured result", "Измеренный результат"),
      reviewed: t("Reviewed", "Разбор"),
      notebook: t("Notebook", "Ноутбук"),
      organizer: t("Organizer", "Организатор"),
      "author-report": t("Author report", "Отчёт автора"),
      mention: t("Mention", "Упоминание"),
    }[k] || k
  );
}
function similarToken(a, b) {
  if (a === b || Math.abs(a.length - b.length) > 1 || !b || a[0] !== b[0]) return false;
  let i = 0;
  while (i < a.length && a[i] === b[i]) i++;
  if (a.length === b.length)
    return (
      a.slice(i + 1) === b.slice(i + 1) ||
      (a[i] === b[i + 1] && a[i + 1] === b[i] && a.slice(i + 2) === b.slice(i + 2))
    );
  if (a.length < b.length) return a.slice(i) === b.slice(i + 1);
  return a.slice(i + 1) === b.slice(i);
}
function library() {
  if (!records) return;
  const pool = wide && artifacts ? records.concat(artifacts) : records;
  const opts = (k, id, all, format) =>
    options(id, [["", all], ...[...new Set(pool.map((r) => r[k]))].sort().map((v) => [v, format(v)])]);
  opts("domain", "domain", t("All domains", "Все направления"), (v) => v);
  opts("kind", "source", t("All sources", "Все источники"), sourceLabel);
  const words = $("search")
    .value.toLowerCase()
    .split(/[\s,./]+/)
    .filter(Boolean);
  const aliases = {
    волатильность: ["volatility","weekly-risk"],
    дистилляция: ["distillation","teacher"],
    очередь: ["queue", "scheduling"],
    очереди: ["queue", "scheduling"],
    запаздывание: ["delay", "latency"],
    дрейф: ["drift", "shift"],
    дисбаланс: ["imbalance", "unbalanced"],
    редкие: ["rare", "minority"],
    классы: ["class", "labels"],
    ошибки: ["errors", "residual", "loss"],
    отбор: ["selection", "screen"],
    группы: ["groups", "grouped"],
    сделки: ["trades", "prints", "transactions"],
    fills: ["fill", "execution", "queue"],
    drift: ["shift", "drift"],
    robustness: ["stability", "stress", "robust"],
    probability: ["probability", "calibration"],
    стакан: ["order book", "microstructure"],
    время: ["temporal", "time series"],
    временные: ["forecast", "time series"],
    торговля: ["trading", "execution"],
    валидация: ["validation", "holdout"],
    утечка: ["leakage", "leak"],
    деревья: ["trees", "boosting"],
    калибровка: ["calibration"],
    ансамбль: ["ensemble", "blending"],
    признаки: ["feature"],
    исполнение: ["execution", "fill"],
    внимание: ["attention"],
    прогноз: ["forecast", "prediction"],
  };
  const terms = words.map((w) => [w, ...(Object.hasOwn(aliases, w) ? aliases[w] : [])]);
  const val = $("domain").value,
    kind = $("source").value;
  const list = [],
    near = [];
  for (const c of pool) {
    if ((val && val !== c.domain) || (kind && kind !== c.kind)) continue;
    if (!c._query)
      c._query = [c.id, c.title, c.tags, c.mechanism, c.domain, c.control, c.url].join(" ").toLowerCase();
    const hits = terms.map((group) => group.some((w) => c._query.includes(w)));
    if (hits.includes(false)) {
      if (!val && !kind) {
        const name = (c.title + " " + c.tags).toLowerCase();
        const titleHits = terms.filter((group) =>
          group.some((w) => w.length >= 4 && name.includes(w)),
        ).length;
        const strong = hits.filter(Boolean).length;
        const fuzzy = words.some(
          (w) =>
            w.length >= 5 && w.length <= 35 && name.split(/[^a-zа-я0-9]+/iu).some((v) => similarToken(w, v)),
        );
        if ((titleHits && strong >= terms.length / 2) || fuzzy)
          near.push([3 * titleHits + strong + Number(fuzzy), c]);
      }
      continue;
    }
    list.push(c);
  }
  const fallback = !list.length && near.length > 0;
  if (fallback) list.push(...near.sort((a, b) => b[0] - a[0]).map((r) => r[1]));
  const card = (
    c,
  ) => `<article class="pad method"><div class="between"><span class="tag">${esc(c.domain)}</span><small class="${c.caution || c.kind === "stub" ? "warn" : ""}">${esc(sourceLabel(c.kind))}</small></div>
 <h2>${esc(c.title)}</h2>${c.kind === "mention" || c.kind === "notebook" || c.kind === "author-report" ? `<small>${esc(c.tags)}</small>` : ""}
 <p>${esc(c.mechanism)}</p><details><summary>${t("How to test", "Как проверить")}</summary>
 <p>${esc(c.control)}</p>${c.reject ? `<p><b>${t("Reject if", "Отвергнуть, если")}</b> · ${esc(c.reject)}</p>` : ""}
 ${c.requires ? `<p class="fine">${esc(c.requires.join(" · "))}</p>` : ""}</details><p class="fine">${esc(c.evidence)}</p>
 ${c.url?.startsWith("https://") ? `<a href="${esc(c.url)}" rel="noopener noreferrer" target="_blank">${esc(c.repo || new URL(c.url).hostname)} ${icon("arrow-up-right")}</a>` : ""}</article>`;
  const btn =
    archive && !artifacts
      ? ""
      : `<button data-index ${loading ? "disabled" : ""}>${icon("database")}${loading ? t("Loading…", "Загрузка…") : wide ? t("Curated only", "Только карточки") : t("Open full index", "Открыть весь индекс")}</button>`;
  html(
    "cards",
    `<div class="bar"><span>${fallback ? t("Partial or spelling matches · ", "Близкие слова или опечатки · ") : ""}${list.length} / ${pool.length} · ${t("Evidence records", "Источники и методы")}</span>${btn}</div><div class="cards">${list.slice(0, limit).map(card).join("") || t("No matches", "Ничего не найдено")}</div>${list.length > limit ? `<button class="more" data-more>${t("Show more", "Показать ещё")}</button>` : ""}`,
  );
}
async function toggleIndex() {
  if (loading) return;
  if (!artifacts) {
    loading = true;
    library();
    try {
      artifacts = await get("/api/catalogue", 65000);
    } catch {
      notify(
        t(
          "Check core dependencies for the extended index.",
          "Для полного индекса проверьте зависимости RigorML.",
        ),
      );
      return;
    } finally {
      loading = false;
      library();
    }
  }
  wide = !wide;
  limit = 24;
  $("source").value = $("domain").value = "";
  library();
}
function depthStudy(d) {
  if (!d) return "";
  const count = (k) => d.rows.reduce((n, r) => n + r[k], 0);
  const total = count("scheduled"),
    known = count("matched"),
    history = count("history");
  return `<div class="columns"><article class="pad"><div class="eyebrow">05 · ${t("Order book", "Стакан")} · 5 s</div>
 <h2>${t("Where did the signal go?", "Куда исчез сигнал?")}</h2>
 <p>${t("Trade in the direction of queue imbalance above 60% in magnitude. Values are mean basis points per matched clock, with equal weight per file.", "Проверка направления при дисбалансе заявок от 60% по модулю. Значения в базисных пунктах на сопоставимый момент. Вес каждого файла одинаков.")}</p>
 ${table(
   [
     t("Asset", "Актив"),
     t("Mid", "Середина"),
     t("After spread", "Со спредом"),
     t("Net", "Итог"),
     t("Late", "Позже"),
   ],
   d.rows.map((r) => [r.symbol, ...r.values.map((v) => sign(v, 4))]),
 )}
 <p class="fine">${t("250 ms delay, 0.5 bp per side. Late entry uses 750 ms. Four sessions per asset. No live fills.", "Задержка 250 мс, комиссия 0,5 б. п. за сторону. Поздний вход через 750 мс. По четыре сессии на актив. Исполнение заявок не проверено.")}</p>
 <div class="note">${t("The midpoint signal was positive in every period. After costs all 16 results were negative. The frozen policy abstained for all four assets.", "Сигнал по средней цене положителен во всех периодах. С издержками все 16 результатов отрицательны. До проверки по всем четырём активам был выбран пропуск сделок.")}</div>
 <details id="depthCoverage"><summary>${t("Coverage by asset", "Покрытие по активам")}</summary>${table(
   [
     t("Asset", "Актив"),
     t("Scheduled", "Всего"),
     t("Matched", "Учтено"),
     t("Actions", "Действия"),
     t("Unknown actions", "Без оценки"),
   ],
   d.rows.map((r) => [r.symbol, r.scheduled, r.matched, r.actions, r.unresolved]),
 )}</details></article>
 <article class="pad"><div class="eyebrow">${t("Session detail", "По сессиям")}</div><h2>${t("After spread and fees", "После спреда и комиссий")}</h2>
 ${plot(
   "book",
   d.rows.map((r) => ({ label: r.symbol, points: r.daily.map((v, i) => [i + 1, v]) })),
   {
     axis: t("Held-out file · Mar 29, Apr 4, 5, 7", "Файл проверки · 29 марта, 4, 5, 7 апреля"),
     compact: true,
   },
 )}
 <div class="trio">${stat(t("Matched", "Учтено"), known)}${stat(t("No history", "Нет истории"), total - history)}${stat(t("Unresolved", "Без оценки"), history - known)}</div>
 <p class="fine">${t("Gaps and stale quotes remove clocks from the comparison. The four dates are shared across assets. Treat this as a descriptive result.", "Пробелы и устаревшие котировки исключают моменты из сравнения. Даты у активов общие. Это описательный результат.")}</p>
 </article></div>`;
}
function tradeStudy(r) {
  if (!r) return "";
  const base = t("Depth", "Стакан"),
    extra = t("Depth + trades", "Стакан и сделки");
  return `<div class="columns"><article class="pad"><div class="eyebrow">06 · ETH · ${t("Paired check", "Парная проверка")}</div>
 <h2>${t("Did trade direction help?", "Помогло ли направление сделок?")}</h2>
 <p>${t("Same tree settings and clocks. We added one feature, the past second of signed volume. The assumed feed delay was 250 ms.", "Тот же алгоритм, параметры и моменты решений. Добавили один признак — объём покупок за вычетом продаж за последнюю секунду. Задержка ленты принята равной 250 мс.")}</p>
 <div id="tradeCosts">${table(
   [t("Measure", "Условие"), base, t("+ Trades", "+ Сделки")],
   [
     [t("Actions", "Действия"), r.before.actions, r.after.actions],
     ...[
       ["net_bps", t("Net bp", "Итог, б. п.")],
       ["late_net_bps", "750 " + t("ms", "мс")],
       ["stress_fee_bps", t("Fee 2 bp", "Сбор 2 б. п.")],
     ].map(([key, title]) => [title, sign(r.before[key], 6), sign(r.after[key], 6)]),
   ],
 )}</div>
 <div class="note">${t("Loss fell on three of four files. The higher fee reversed the advantage. Both models lost on every file at the base fee, so the decision remains to abstain.", "Убыток снизился на трёх из четырёх файлов. При повышенной комиссии преимущество исчезло. С исходной комиссией обе модели убыточны на каждом файле. Система выбрала пропуск сделок.")}</div>
 </article><article class="pad"><div class="eyebrow">${t("Cost sensitivity", "Чувствительность к издержкам")}</div><h2>${t("Net bp per matched clock", "Итог на сопоставимый момент, б. п.")}</h2>
 ${plot(
   "signed",
   [base, extra].map((label, i) => ({ label, points: r.daily.map((v, k) => [k + 1, v[i]]) })),
   {
     axis: t("File · Mar 29, Apr 4, 5, 7", "Файл · 29 марта, 4, 5, 7 апреля"),
     precision: 6,
     compact: true,
   },
 )}
 <p class="fine">${t("Reused periods. Same spread and fees. Signed volume uses", "Повторная проверка на тех же периодах с прежними издержками. Для расчёта использовано")} ${r.joined.toLocaleString(ru ? "ru-RU" : "en-US")} ${t("aggregate trade records across all nine files.", "агрегированных записей о сделках из девяти файлов.")}</p>
 </article></div>`;
}
function studies() {
  if (!results) return;
  const { budget: b, participation: p } = results;
  const ordered = Object.keys(p.audit).sort(
    (a, b) => p.choice.development[a].loss - p.choice.development[b].loss,
  );
  const labels = {
    boost: t("Boosting", "Бустинг"),
    prior: t("Class prior", "Частоты классов"),
    persistence: t("3 features", "3 признака"),
    logit: t("Full logit", "Все признаки"),
  };
  const overview = `<div class="columns"><article class="pad"><div class="eyebrow">01 · Arena</div><h2>${t("What did extra trials buy?", "Что дали дополнительные пробы?")}</h2><p>${t("96 new searches on 18 familiar public tasks. Each cap is compared with one trial. A tie means a change within ±0.5 points.", "96 новых запусков на 18 знакомых открытых задачах. Каждый лимит сравнивается с одной пробой. Разница в пределах ±0,5 пункта считается ничьей.")}</p>
 <div class="trio">${stat(t("Tasks", "Задач"), 18)}${stat(t("Layouts", "Разбиений"), 32)}${stat(
   t("Actual trials", "Фактических проб"),
   b.reduce((n, x) => n + x.tested, 0),
 )}</div>
 ${table(
   [
     t("Cap", "Лимит"),
     t("Wins", "Победы"),
     t("Ties", "Ничьи"),
     t("Losses", "Поражения"),
     t("Median s", "Медиана, с"),
   ],
   b.map((a) => [a.cap, a.wins, a.ties, a.losses, f(a.seconds, 3)]),
 )}
 <div class="note">${t("Only calendarDOW improved beyond the threshold. Compare the development change with the audit for each task.", "Только calendarDOW превысила порог улучшения. Ниже можно сравнить прирост на подборе и проверке.")}</div>
 <details id="budgets"><summary>${t("Development vs audit", "Подбор и проверка")}</summary>
 ${table(
   [
     t("Task", "Задача"),
     t("4 dev", "4 подб."),
     t("4 audit", "4 пров."),
     t("8 dev", "8 подб."),
     t("8 audit", "8 пров."),
   ],
   Object.keys(b[0].tasks).map((k) => [
     k,
     ...b.slice(1).flatMap((a) => [sign(a.tasks[k].check, 2), sign(a.tasks[k].loss, 2)]),
   ]),
 )}</details></article>
 <article class="pad"><div class="eyebrow">02 · Polymarket</div><h2>${t("Include quiet intervals", "Интервалы без сделок")}</h2>
 <p>${t("11,520 time windows. Predict no clear event, sell or buy. The simple model beat the locked model on all four later days.", "11 520 интервалов. Прогноз трёх исходов — нет однозначной сделки, продажа, покупка. Простая модель обошла выбранную на всех четырёх днях проверки.")}</p>
 ${plot(
   "market",
   ["boost", "persistence", "logit"].map((k) => ({
     label: labels[k],
     points: p.audit[k].days.map((v, i) => [13 + i, v]),
   })),
   { axis: t("November 2025", "Ноябрь 2025"), compact: true },
 )}
 ${table(
   [t("Model", "Модель"), t("Validation", "Подбор"), t("Audit", "Проверка"), t("Activity", "Активность")],
   ordered.map((k) => [
     labels[k] + (k === p.choice.selected ? " *" : ""),
     f(p.choice.development[k].loss, 5),
     f(p.audit[k].loss, 5),
     f(p.audit[k].activity, 5),
   ]),
 )}
 <p class="fine">${t("* Fixed before audit. Log loss, lower is better. Activity collapses buys and sells into one class. No returns were measured.", "* Выбор до проверки. Меньший log loss лучше. Для активности покупки и продажи объединены. Доходность не измерялась.")}</p></article></div>`;
  priorStudies(overview);
}

function priorStudies(overview) {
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
    overview +
      `<div class="columns"><article class="pad"><div class="eyebrow">03 · ${t("Public datasets", "Открытые датасеты")}</div>
 <h2>${t("Did more trials help?", "Помогли ли дополнительные пробы?")}</h2><p>${intro}</p>
 <div class="trio">${stat(t("Tasks", "Задач"), rows.length)}${stat(t("Splits", "Разбиений"), panel.splits)}${stat(t("Runs", "Запусков"), panel.records)}</div>
 ${table([t("Comparison", "Сравнение"), t("Wins", "Победы"), t("Ties", "Ничьи"), t("Losses", "Поражения")], stats)}
 <div class="note">${t("History changed trial order on ", "Память изменила порядок проб в ")}${panel.reordered} / ${panel.splits} ${t("splits. All final losses stayed the same.", "разбиениях. Все итоговые ошибки совпали.")}</div>
 <details id="tasks"><summary>${t("Results by task", "Результаты по задачам")}</summary><p class="fine">${t("Symmetric gain in points. Changes within ±0.5 count as ties. Columns follow comparison order.", "Симметричный выигрыш в пунктах. Изменения в пределах ±0,5 считаются ничьей. Столбцы идут в порядке сравнений.")}</p>${table([t("Task", "Задача"), "1", "2", "3"], rows)}</details>
 </article><article class="pad"><div class="eyebrow">04 · Polymarket</div><h2>${t("Direction of the next trade", "Сторона следующей сделки")}</h2>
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
 )}</details></article></div>` +
      depthStudy(results.depth) +
      tradeStudy(results.depth?.prints) +
      selectorStudy(results.selectors) +
      evidenceStudy(results.evidence) +
      arrivalStudy(results.evidence?.tape),
  );
}

let against = "direct";
function selectorStudy(sets) {
  if (!sets) return "";
  const modes = [
    ["direct", t("Best check score", "Лучшая на проверке")],
    ["guarded", t("Conservative choice", "Осторожный выбор")],
    ["equal", t("Equal weights", "Равные веса")],
    ["control", t("Boosting", "Бустинг")],
  ];
  const rows = sets
    .map(({ name, metric, scores }) => {
      const ref = scores[against];
      const delta = Math.abs(ref - scores.vote) <= 1e-10 ? 0 : (100 * (ref - scores.vote)) / ref;
      return { name, metric, ref, delta, vote: scores.vote };
    })
    .sort((a, b) => b.delta - a.delta);
  const win = rows.filter((r) => r.delta > 0).length,
    loss = rows.filter((r) => r.delta < 0).length,
    max = Math.max(1, ...rows.map((r) => Math.abs(r.delta))),
    median = (rows[7].delta + rows[8].delta) / 2;
  const bars = rows
    .map(({ name, metric, ref, delta, vote }) => {
      const span = (Math.abs(delta) * 49) / max;
      return `<div class="change"><span>${esc(name)}</span><svg aria-hidden="true" viewBox="0 0 100 8" preserveAspectRatio="none">
       <path d="M50 0V8" stroke="var(--sub)" stroke-width=".5"/>
       <rect x="${delta < 0 ? 50 - span : 50}" y="1" width="${span}" height="6" rx=".7" fill="${delta < 0 ? "var(--bad)" : "var(--teal)"}"/></svg><b>${sign(delta, 1)}%</b></div>`;
    })
    .join("");
  return `<div class="columns" id="selectorPanel"><article class="pad">
    <div class="eyebrow">07 · PMLB · ${t("Model selection", "Выбор модели")}</div>
    <h2>${t("How much does the selection rule matter?", "Как влияет правило отбора?")}</h2>
    <p>${t("Seven forecasts per split. We resampled check data 512 times and weighted each forecast by its share of wins. Choose a comparison to see where this helped.", "Семь прогнозов на каждом разбиении. Мы 512 раз пересобрали проверочную выборку и дали каждой модели вес по доле побед. Выберите вариант для сравнения.")}</p>
    <label class="against">${t("Compare with", "Сравнить с")} <select id="contrastMode" data-focus="contrast">${modes.map(([k, label]) => `<option value="${k}" ${k === against ? "selected" : ""}>${label}</option>`).join("")}</select></label>
    <div id="mixCounts" class="trio">${stat(t("Wins", "Победы"), win, true)}${stat(t("Ties", "Ничьи"), rows.length - win - loss)}${stat(t("Losses", "Поражения"), loss)}</div>
    <div class="note">${t("Median relative loss reduction", "Медианное снижение ошибки")} <b>${sign(median, 2)}%</b> · ${t("16 tasks, three splits each", "16 задач по три разбиения")}</div>
    <p class="fine">${t("Each task counts once. We averaged its three audit scores before comparing losses. These public datasets do not measure an agent leaderboard rank.", "У каждой задачи один голос. Сначала усредняем три оценки на отложенных данных. По этой проверке нельзя определить место агента в соревновании.")}</p>
    <details id="mixResults"><summary>${t("Scores by dataset", "Оценки по наборам")}</summary>${table(
      [t("Dataset", "Набор"), t("Metric", "Метрика"), t("Reference", "Контроль"), t("Mixture", "Смесь")],
      rows.map((r) => [r.name, r.metric, f(r.ref, 5), f(r.vote, 5)]),
    )}</details>
    </article>
    <article class="pad" id="deltaPanel"><h2>${t("Change in held-out loss", "Изменение ошибки на новых строках")}</h2>
    <p class="fine">${t("Right means lower error. Left means higher error.", "Вправо — ошибка снизилась. Влево — выросла.")}</p>
    <div class="changes">${bars}</div></article></div>`;
}
document.addEventListener("change", (e) => {
  if (e.target.id !== "contrastMode") return;
  against = e.target.value;
  studies();
});

let archiveArm = "evidence";
function evidenceStudy(data) {
  if (!data) return "";
  const arms = {
    minimal: t("Short guide", "Краткая инструкция"),
    evidence: t("Guide + papers", "Инструкция и статьи"),
    analogy: t("Guide + analogy", "Инструкция и аналогия"),
  };
  const names = {
    independent: t("Independent", "Самостоятельно"), principles: t("First principles", "Из устройства задачи"),
    evidence: t("Evidence", "Источники"), contrarian: t("Opposing assumption", "Обратная гипотеза"),
    analogy: t("Analogy", "Аналогия"), mathematics: t("Mathematics", "Математика"),
    failure: t("Failure analysis", "Разбор ошибок"), reproduction: t("Reproduction", "Воспроизведение"),
    evolution: t("Combination", "Комбинация"), refine: t("Refinement", "Уточнение"),
    reframe: t("New premise", "Смена гипотезы"), weekly: t("One week", "Одна неделя"),
    multi: t("Four horizons", "Четыре горизонта"), asymmetric: t("+ Downside share", "+ Доля падений"),
  };
  const models = data.models, arm = models[archiveArm], base = models.plain;
  const rows = Object.entries(data.classification).map(([name,s]) => ({
    name, delta:100*(s[archiveArm]-s.plain), score:s[archiveArm], plain:s.plain,
  })).sort((a,b) => b.delta-a.delta);
  const win = rows.filter(r => r.delta>0).length, loss = rows.filter(r => r.delta<0).length;
  const gap = Math.max(1,...rows.map(r => Math.abs(r.delta)));
  const pct = x => f(100*x,2)+"%";
  const bars = rows.map(r => {
    const w=48*Math.abs(r.delta)/gap;
    return `<div class="change"><span>${esc(r.name)}</span><svg aria-hidden="true" viewBox="0 0 100 8" preserveAspectRatio="none">
      <path d="M50 0V8" stroke="var(--sub)" stroke-width=".5"/>
      <rect x="${r.delta<0 ? 50-w : 50}" y="1" width="${w}" height="6" rx=".7" fill="${r.delta<0 ? "var(--bad)" : "var(--teal)"}"/></svg><b>${sign(r.delta,2)}</b></div>`;
  }).join("");
  const risks = (panel,key) => table(
    [t("Approach", "Подход"),t("Check", "Отбор"),t("Later", "Позже")],
    Object.entries(panel).map(([k,v])=>[names[k]+(k===key?" *":""),...v.map(x=>f(x,5))])
  );
  return `<div class="columns" id="archiveStudy"><article class="pad">
  <div class="eyebrow">08 · UCR · ${t("Time series classification","Классификация временных рядов")}</div>
  <h2>${t("What did the extra context change?", "Что дал дополнительный контекст?")}</h2>
  <p>${t("Four Codex sessions, one program per session. Each program ran separately on all 30 official splits. The baseline received the task alone.","Четыре сессии Codex, по одной программе из каждой. Каждую обучили на 30 официальных разбиениях. Контроль получил только условие задачи.")}</p>
  <label class="against">${t("Context", "Контекст")}<select id="archiveArm" data-focus="archive-arm">${Object.entries(arms).map(([k,label])=>`<option value="${k}" ${k===archiveArm?"selected":""}>${esc(label)}</option>`).join("")}</select></label>
  <div id="archiveCounts" class="trio" aria-live="polite">${stat(t("Wins","Победы"),win)}${stat(t("Ties","Ничьи"),rows.length-win-loss)}${stat(t("Losses","Поражения"),loss)}</div>
  ${table([t("Mean","Среднее"),t("Accuracy","Точность"),t("CPU total, s","CPU всего, с")],[[t("Task only","Задача"),pct(base.score),f(base.cpu,1)],[arms[archiveArm],pct(arm.score),f(arm.cpu,1)]])}
  <div class="note">${t("Each task has one vote. Grouping related series leaves 23 families. The paired intervals for the gains include zero.","У каждой задачи один голос. После объединения родственных рядов осталось 23 группы. Парные интервалы прироста включают ноль.")}</div>
  <details><summary>${t("All accuracies","Точность по задачам")}</summary>${table([t("Dataset","Набор"),t("Task only","Условие"),t("Context","Контекст")],rows.map(r=>[r.name,pct(r.plain),pct(r.score)]))}</details>
  </article><article class="pad"><h2>${t("Accuracy change, percentage points","Изменение точности, п. п.")}</h2>
  <p class="fine">${t("Right means more correct labels. Left means fewer.","Вправо — больше правильных ответов. Влево — меньше.")}</p>
  <div class="changes">${bars}</div></article></div>
  <div class="columns" id="riskStudy"><article class="pad"><div class="eyebrow">09 · BTC / ETH</div>
  <h2>${t("Did the winner transfer?", "Сохранилось ли преимущество?")}</h2>
  <p>${t("Nine proposals and two revisions. The selection (*) lost to the independent solution over the next 72 weeks.","Девять вариантов и две доработки. Выбранная модель (*) уступила самостоятельному решению на следующих 72 неделях.")}</p>
  ${risks(data.ranking,data.choice)}</article><article class="pad">
  <div class="eyebrow">10 · LTC / XRP / DOGE</div><h2>${t("Which change helped?", "Что именно помогло?")}</h2>
  <p>${t("The selected model (*) beat the weekly control on 97 later weeks. Removing the downside feature improved it a little further.","Выбранная модель (*) обошла недельный контроль на 97 следующих неделях. Вариант без доли падений оказался чуть лучше.")}</p>
  ${risks(data.weekly,data.selected)}
  <div class="note">${t("Both studies measure RMSE of log volatility. Lower is better. The two samples have different assets and periods. Neither test measures trading returns.","В обоих опытах измерен RMSE логарифма волатильности. Меньше — лучше. Активы и периоды различаются. Доходность торговли здесь не измеряли.")}</div></article></div>`;
}
document.addEventListener("change", (e) => {
  if (e.target.id !== "archiveArm") return;
  archiveArm = e.target.value;
  studies();
});
function arrivalStudy(tape) {
  if (!tape) return "";
  const {counts: c, means: v} = tape;
  const rows = [
    ["received",t("Received", "По получению")],
    ["event_only",t("Exchange clock","По бирже")],
    ["delayed_signal",t("Lag 10 s", "Сдвиг 10 с")],
    ["opposite",t("Opposite","Наоборот")],
    ["flat",t("Abstain","Пропуск")],
  ];
  return `<div class="columns" id="receiptStudy"><article class="pad">
   <div class="eyebrow">11 · BTCUSDT / ETHUSDT</div>
   <h2>${t("Was the quote available?", "Уже пришла котировка?")}</h2>
   <p>${t("First day of May through August 2026. A decision needs both the exchange timestamp and the collector timestamp. Four dates are shared across both assets.","Первые числа четырёх месяцев с мая по август 2026 года. На момент решения котировка должна появиться на бирже и дойти до получателя. Даты для двух активов совпадают.")}</p>
   <div class="trio">${stat(t("Matched", "Сопоставлено"),c.matched)}${stat(t("Not yet received","Ещё в пути"),c.not_arrived)}${stat(t("Action changed","Другое решение"),c.action_disagreements)}</div>
   <p class="fine">${t("Arrival gaps are counted on exchange history. Decisions are compared where both histories exist. Scores require matching exits as well.", "Задержки считаем по доступной биржевой истории. Сравниваем действия при наличии обеих историй. Для оценки нужен ещё и сопоставимый выход.")}</p>
   </article><article class="pad">
   <h2>${t("Five seconds later", "Спустя пять секунд")}</h2>
   ${table([t("Rule","Правило"),t("Mid","Середина"),t("Spread paid","Со спредом"),t("Net","Итог")],
     rows.map(([id,text])=>[text,...["mid_bps","gross_bps","net_bps"].map(k=>sign(v[id][k],4))]))}
   <p class="fine">${t("Basis points per common decision. Entry delay 250 ms, assumed fee 0.5 bp per side. The receipt-aware rule lost on all eight files. Displayed quotes only.", "Базисные пункты на общий момент решения. Задержка входа 250 мс, комиссия принята равной 0,5 б. п. за сторону. Правило по времени получения убыточно во всех восьми файлах. Оценка по видимым котировкам.")}</p></article></div>`;
}
