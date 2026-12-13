<p align="center">
  <img src="assets/header.svg" width="100%" alt="SuperML для Codex и Claude Code">
</p>

# SuperML

[English](README.md) · [Руководство](GUIDE.md) · [Сравнения](BENCHMARKS.md) · [Индекс методов](benchmarks/campaign/RESEARCH-INDEX.md)

**SuperML — набор инструментов для решения задач ML и ИИ с Codex и Claude Code.** Агент получает описание задачи, ограничения и бюджет. Девять навыков помогают ему проверить данные, изучить похожие решения, выбрать контроль, поставить эксперимент и разобрать ошибки. Для поддерживаемых форматов есть исполняемый Python-код с проверкой на отложенных данных.

Например, можно попросить агента так.

> Нужно спрогнозировать спрос на 28 дней. Акции иногда объявляют с опозданием. Проверь доступность признаков на дату прогноза. Сравни два подхода с сезонным контролем на одинаковых неделях и покажи, где результат стал хуже.

## Как начать

Для Codex укажи путь к своему проекту. Установщик создаёт ссылки на навыки и проверяет конфликты имён.

```bash
git clone https://github.com/moti4k/superml.git
cd superml
python3.12 -m superml codex --project /путь/к/проекту
```

В Codex начни с `$superml:using-superml` или `$superml:ml-verify`. [Установка и удаление](.codex/INSTALL.md)

В Claude Code выполни команды по очереди, затем вызови `/superml:ml-plan`.

```text
/plugin marketplace add moti4k/superml
/plugin install superml@superml
/reload-plugins
```

### Попробовать без аккаунта и API

Из каталога SuperML можно сразу получить гипотезы и ссылки на источники. Для первого примера достаточно стандартной библиотеки Python 3.12.

```bash
python3.12 -m superml brief "Forecast store demand from recent sales history" \
  --available multi-step-forecast --available target-history \
  --unavailable known-future-covariates --limit 1
```

Для этой задачи SuperML предложит сравнить лаги и скользящие признаки с моделью без них, уточнит наличие иерархии товаров и отметит, что расписание будущих акций использовать нельзя. Поиск работает по словам и указанным свойствам данных. Английские запросы обычно лучше совпадают с исходными публикациями.

### Проверить торговую гипотезу

Навык `$superml:ml-trading` в Codex или `/superml:ml-trading` в Claude Code помогает отделить качество прогноза от исполнения сделок. В отдельном [индексе из 110 карточек](skills/ml-trading/references/library.json) у каждой идеи есть источник, контроль и условие отказа от гипотезы. Неподтверждённые публикации можно посмотреть отдельно через `--kind claim`.

```bash
python3.12 -m superml trading plan "Астра 6.3 на крипте" --have daily_closes
python3.12 -m superml trading research "HFT очередь заявок" --limit 3
python3.12 -m superml trading barriers skills/ml-trading/references/limits.json
python3.12 -m superml trading verify
```

Команды работают локально без ключей и доступа к бирже. В [четырёх экспериментах](benchmarks/system/TRADING.md) проверили прогнозы Astra, ошибку учёта входа и перенос торговых правил между корзинами. Например, из 76 кажущихся попаданий в цель 34 произошли без входа. Для собственных данных есть [форматы журнала заявок, прогнозов и дневных цен](skills/ml-trading/references/formats.md).

### Разобрать чужое решение

```bash
python3.12 -m superml atlas --out atlas.html --language ru
python3.12 -m superml notebooks --patterns --method features:tfidf --length 3 --limit 3
python3.12 -m superml notebooks --diagram ca61fa1d91f31e37
python3.12 -m superml effects DART --limit 2
```

В [архиве кода](benchmarks/campaign/NOTEBOOKS.md) есть **39 442 программы с графами зависимостей** из 464 соревнований. Открой `atlas.html`, чтобы сопоставить две программы или два отчёта. Вторая команда найдёт цепочки действий, третья построит диаграмму для конкретного примера. Последняя покажет, как две команды из топ-10 получили прирост на валидации с DART, а на лидерборде их результаты разошлись. Рейтинг автора, описание эксперимента и измеренный эффект хранятся отдельно.

### Обучить модель и перепроверить результат

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r ml_system/requirements.txt
python -m superml doctor
python -m superml demo .superml-runs/demo
python -m superml audit .superml-runs/demo/run
```

Пример работает на CPU с данными из scikit-learn. В проверенном запуске лучшим остался контроль, RMSE составил **53,2042** на 111 отложенных строках. После повторной загрузки обе модели в точности воспроизвели прогнозы. Файл `.superml-runs/demo/run/result.json` содержит метрики, интервал разницы, время и режим изоляции.

### Выбрать модель и проверить, откуда взялся прирост

Для размеченного CSV задай [задачу, целевую колонку и правило разбиения](benchmarks/system/DECISION.md#run-on-your-data). До открытия теста выбери способ объединения прогнозов. В примере SuperML проверяет, как часто каждый вариант выигрывает при изменении веса отдельных объектов или групп.

```bash
python -m superml solve .superml-runs/test --contract case.json --csv train.csv --strategy resampled
python -m superml diagnose .superml-runs/test
python -m superml solve .superml-runs/test --predict incoming.csv --out forecasts.csv
```

На трёх фолдах требуется 12 обучений. Команда `diagnose` показывает парные интервалы и отдельно измеряет эффект порога F1 на тех же вероятностях. На [16 задачах](benchmarks/system/DECISION.md#c96--average-over-uncertain-decisions) усреднение дало 11 побед, 2 ничьи и 3 поражения относительно прежнего правила SuperML. Когда обычный Codex выбирал из таблицы вариантов, результат составил 7 побед, 3 ничьи и 6 поражений. Устойчивое превосходство над Codex пока не доказано. Для работы со своим CSV вызывать модель через API не требуется.

Для таблиц с числовыми признаками и одной целью режим `--strategy features` проверяет три изменения за 24 обучения. [На 40 задачах](benchmarks/system/FEATURES.md) нелинейное преобразование помогло линейной модели 30 раз. В сравнении всей системы с усреднением двух seed при равном бюджете счёт составил 8:8.

### Проверить гипотезы на своих данных

Сначала отложи данные для финальной проверки. В примере для одного клиента есть несколько строк, поэтому при разбиении они остаются вместе.

```bash
python -m superml investigate "Predict cancellation for new customers"   --csv development.csv --target cancelled --group customer_id   --task classification --metric log_loss --k 5 > plan.json
python -m superml probe --plan plan.json --csv development.csv   --group customer_id --html results.html > results.json
```

Сначала SuperML ищет исследования и похожие решения. Затем анализирует данные и предлагает до пяти проверок. В `results.html` видны источники, распределения, контроль, эффект на двух разбиениях, проигрыши и причины пропуска гипотез. В [примере с весами](benchmarks/system/INVESTIGATION.md) пять гипотез потребовали 36 обучений вместо 60 благодаря повторному использованию контроля.

### Проверить свою модель

```bash
python -m superml brief "калибровка вероятности log loss" --with-trials --limit 1
python -m superml compare --truth held.csv --id row_id --target label --unit source_id \
  --metric log_loss --baseline baseline.csv --candidate candidate.csv
```

Первая команда покажет прошлые эксперименты, включая неудачные. Вторая сопоставит два CSV с прогнозами по одним и тем же ID. Если на одного клиента или один документ приходится много строк, `--unit` оставит их вместе при оценке разброса. Для независимых строк укажи `--iid`. В [руководстве](benchmarks/system/PROBABILITIES.md) есть схемы CSV, обучение с нуля и пример ограничения потерь от слишком уверенных ошибок.

## Что удалось измерить

| Проверка | Результат |
| --- | --- |
| Codex, три парных разбора решений | 21/24 без навыков и **23/24** с ними. Один рецензент, маленькая выборка. |
| Claude Code, историческая версия | 282/510 без навыков и **450/510** с ними на 34 заданиях. Ответы оценивали модели. |
| Обучение на семи датасетах | 13 побед над линейной моделью в 14 сравнениях. С FLAML счёт 5:5 при разных лимитах поиска. |
| [Прогноз вероятностей](benchmarks/system/PROBABILITIES.md#six-further-tests) | По сравнению с логистической регрессией средний прогноз снизил log loss на пяти из шести выборок. На шестой ничья. Две выборки взяты из одного корпуса. |
| MLE-bench v1 | 7 задач из 75. На четырёх пройдены медальные пороги архивных таблиц во всех трёх запусках. Официального места среди агентов пока нет. |

В [сравнении на десяти задачах классификации](benchmarks/system/INVESTIGATION.md#what-changes-when-codex-sees-more-evidence) Codex выбирал две модели из шести. После добавления диагностики данных средняя точность составила 82,87% против 82,89% у обычного запроса. Девять ничьих и одно поражение. Выбор по умолчанию остался прежним.

[Точные результаты и сравнение с семью системами](BENCHMARKS.md) включают проигрыши, границы применимости и пересчёт по файлам исходного бенчмарка. В первых двух строках оценивается качество ответа агента. Качество прогнозов измеряется отдельно.

На [задаче с документами](benchmarks/campaign/DOCUMENTS.md) у всех 29 тестовых страниц нашлись версии с тем же оригиналом в обучении. В отдельной проверке на пяти разбиениях по оригиналам RMSE снизился с 0,05366 до 0,02660. В каждом разбиении модель впервые видела отложенные оригиналы при оценке.

## Куда дальше

- [Все девять навыков](README.md#agent-skills) и [выбор режима](GUIDE.md) для обучения, поиска ошибок, дообучения LLM, RAG и инференса.
- [Индекс](benchmarks/campaign/RESEARCH-INDEX.md) с 507 руководствами по методам и 146 разобранными решениями с подтверждёнными местами. [Поиск в `brief`](benchmarks/campaign/IDEA-LOOKUP.md) охватывает 84 гипотезы и 48 разборов научных работ.
- [Свой CSV](GUIDE.md#your-first-dataset), [прогноз временного ряда](benchmarks/system/ORIGINS.md) и [формирование файла для соревнования](benchmarks/campaign/PIZZA.md).
- [Исследование временных рядов и рынка](benchmarks/system/TEMPORAL.md) с проверкой комиссий, задержек и отказа от сделки. Торговые заявки система не отправляет.
- [Как предложить эксперимент](CONTRIBUTING.md) и [как проверяются изменения навыков](benchmarks/kaggle/README.md#refine-the-competition-skill).
