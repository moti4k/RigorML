<h1 align="center">
  <img src="assets/research.svg" width="100%" alt="RigorML">
</h1>

<p align="center">
  <a href="#как-начать"><strong>Установка</strong></a> ·
  <a href="STUDIO.md">Studio</a> ·
  <a href="GUIDE.md">Гид</a> ·
  <a href="BENCHMARKS.md">Результаты</a> ·
  <a href="https://github.com/moti4k/RigorML/releases/tag/v1.8.0">v1.8.0</a> ·
  <a href="README.md">English</a>
</p>

**ML-эксперименты в Codex и Claude Code.** RigorML помогает агенту обучить базовую модель, сравнить варианты на одних данных и сверить прогнозы после экспорта. В журнале видно, что сработало, где стало хуже и как повторить опыт.

**[От первой модели до итоговой проверки](RESEARCH.md)** · Сохраните независимый прогноз, изучите источники и сравните доработки до открытия финальных оценок. [Новые эксперименты](benchmarks/system/auto/STUDIES.md) охватывают 30 задач классификации рядов, прогноз волатильности пяти активов и проверку по восьми записям стакана. В Studio из текущего репозитория откройте исследования 08–11.

**Проверяйте происхождение идей.** Команда `python -m rigorml auto catalog --programs` показывает отдельные наблюдения, источники, версии и пробелы в метаданных. [Как сверить обновление каталога](benchmarks/system/auto/CATALOG.md).

**Продолжайте с последней проверки.** [План проекта](PROGRESS.md) в Studio показывает зависимости, версии и следующий опыт. [Математические проверки](SCIENCE.md) ищут контрпримеры и проверяют пользу признаков поверх вашей модели. В текущей ветке доступны [три независимые сессии](benchmarks/system/auto/forward/README.md) и [сравнение на 16 задачах](benchmarks/system/auto/MATH.md) с разбором ухудшений.

**Для собственных моделей** начните с [открытого маршрута](OPEN.md). Можно использовать привычный стек, зафиксировать прогнозы, сравнить признаки по частям и проверить ансамбль. [Шесть правил выбора](benchmarks/system/auto/OPEN.md) проверены на 16 наборах данных. В Studio из текущего кода откройте «Исследования» → 07 и смените контроль. [Удалённая очередь](STUDIO.md#remote-handoff) позволяет забрать отчёт после разрыва связи.

**Нужны ли дополнительные данные?** [Проверьте доступные источники](SOURCES.md) и [измерьте эффект задержки](benchmarks/system/auto/acquisition/README.md). Для прогноза проката велосипедов поправка по уже известным значениям снизила RMSE на 9,38% во втором полугодии. Эффект погоды менял знак.

**Перед новым обучением** посмотрите, [когда история задач меняет выбор модели](benchmarks/system/auto/history/README.md), [что дал ансамбль с FLAML на 20 задачах](benchmarks/system/auto/compute/README.md) и [как восстановить прерванный запуск](STUDIO.md#checkpointed-training). Для исследования рынков доступно [сопоставление объёма сделок с очередью в стакане](benchmarks/system/auto/passive/README.md).

## Посмотреть примеры

Скачайте HTML-файл и откройте в браузере. Установка и регистрация не нужны.

| Скачать отчёт | Что внутри |
| --- | --- |
| [Studio](https://github.com/moti4k/RigorML/releases/download/v1.8.0/RigorML-Studio.html) | Запись сессии из 16 запусков с очередью, графиками и сравнением моделей |
| [Ошибки модели](https://github.com/moti4k/RigorML/releases/download/v1.6.2/RigorML-model-diagnostics.html) | Почему модель ошибается в прогнозе спроса на искусственных данных |
| [Отбор признаков](https://github.com/moti4k/RigorML/releases/download/v1.6.2/RigorML-feature-selection.html) | Сравнение трёх правил на 62 открытых датасетах |
| [Сравнение моделей](https://github.com/moti4k/RigorML/releases/download/v1.6.2/RigorML-model-comparison.html) | Какие изменения помогли в четырёх исследованиях |
| [Каталог решений](https://github.com/moti4k/RigorML/releases/download/v1.6.2/RigorML-competition-solutions.html) | Подходы команд из 626 соревнований |

## Как начать

**Codex** · Подключите девять навыков к своему проекту. Оставьте каталог RigorML на месте.

```bash
git clone https://github.com/moti4k/RigorML.git rigorml
cd rigorml
python3.12 -m rigorml codex --project /путь/к/проекту
```

Откройте проект в Codex и выберите `$rigorml:using-rigorml` или `$using-rigorml`. [Подключение для всех проектов и удаление](.codex/INSTALL.md)

**Claude Code** · Выполните в сессии Claude Code.

```text
/plugin marketplace add moti4k/RigorML
/plugin install rigorml@rigorml
/reload-plugins
```

Начните с `/rigorml:ml-plan`. [Другие редакторы](GUIDE.md#agent-integrations) · [Обновление](GUIDE.md#upgrading-an-existing-installation)

**Пример запроса для своих данных**

> Предскажи отток в следующем месяце. На клиента приходится несколько строк, бюджет — 12 обучений. Покажи, какие признаки известны на момент прогноза. Отложи последний месяц для проверки, сравни два изменения с базовой моделью и сверь прогнозы после экспорта.

### Первое обучение

Из корня репозитория подготовьте окружение Python 3.12 и запустите пример на CPU. Данные входят в scikit-learn, ключ API не нужен.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r ml_system/requirements.txt
python -m rigorml doctor
python -m rigorml demo .rigorml-runs/demo
python -m rigorml audit .rigorml-runs/demo/run
```

Откройте `.rigorml-runs/demo/run/result.json`. В нашем прогоне обе модели получили RMSE 53,2042 на тех же 111 отложенных строках. После экспорта прогнозы воспроизвелись точно.

[Свой CSV](GUIDE.md#your-first-dataset) · [Форматы данных](GUIDE.md#choose-an-adapter) · [Изоляция тестовой выборки](GUIDE.md#data-boundaries)

### Проект одной командой

Скопируйте [карточку задачи](examples/research/digits.json) и задайте цель, доступные признаки, способ разбиения, метрику и бюджет. В примере модель распознаёт рукописные цифры на 1 797 изображениях из scikit-learn. Разбиение по изображениям проверяет знакомое распределение. Идентификаторы авторов недоступны.

```bash
python examples/research/digits.py .rigorml-runs/digits.csv
python -m rigorml auto run .rigorml-runs/first .rigorml-runs/digits.csv examples/research/digits.json
```

Откройте `.rigorml-runs/first/report.md`. Там есть сравнение с исходной моделью, проверенные гипотезы и материалы для следующего опыта. Прогнозы сохраняются до расчёта итоговой оценки. Для паузы на этом этапе добавьте `--stop-after-freeze` и сохраните выведенный хеш отдельно. Если данных пока нет, начните с `python -m rigorml auto plan examples/research/digits.json --data missing`.

Задать собственные лимиты можно командой `python -m rigorml studio config --mode custom --threads 2 --ram 4 --slots 1 --busy 75`. Значения задают условия старта работы. Операционная система может выделить процессу больше памяти.

[Форматы и повторная проверка](AUTO.md) · [Как совместить стакан и сделки](AUTO.md#join-your-own-trade-tape) · [Семь запусков и разбор издержек на четырёх инструментах](benchmarks/system/auto/README.md) · [Проверка состава базы](benchmarks/system/auto/coverage.json)

**[Оставьте задачу работать в фоне](UNATTENDED.ru.md)** на Linux или macOS. Задайте лимит времени. RigorML сохранит контроль, проверит альтернативы и подготовит отчёт. Поиск статей и репозиториев можно включить отдельно.

## Распределите время до дедлайна

Для большой задачи укажите срок с часовым поясом, доступные машины и минимальный полезный прирост. [Планировщик](ALLOCATION.md) оставляет время на финальную проверку, позволяет закрепить обязательные пробы и пересчитывает очередь после каждой попытки. Влияние истории на приоритет включается отдельно. [Два исследования на 28 дополнительных таблицах](benchmarks/system/auto/allocation/README.md) показали, где такой выбор ошибается.

[Проверьте гипотезу на следующих прогнозах](DISCOVERY.ru.md). В [опыте на семи наборах](benchmarks/system/auto/interactions/README.md) одна поправка помогла в 100 из 108 исходных рядов и ухудшила 224 из 366 туристических рядов. Поэтому её можно проверить отдельно, автоматической замены модели нет.

[Начните с одного исследовательского вопроса](DISCOVERY.md) через `auto brief --focus`. Сравните [бюджеты на час, шесть часов и сутки](ALLOCATION.md#protect-the-first-meaningful-result). На [шести задачах регрессии](benchmarks/system/auto/synthesis/README.md) выбор по валидации дал лучший средний результат, чем обязательное применение самой глубокой формулы.

[Какому эксперименту дать больше времени](HORIZON.md) — сохраните прогноз, а после обучения проверьте его и дополните историю. На [35 задачах OpenML](benchmarks/system/auto/horizon/lcbench/README.md) пополнение истории помогло по сравнению с замороженной базой. Преимущество над отбором по валидации пока не подтверждено.

[Когда можно остановить обучение](FIDELITY.md) — проверьте, предсказывает ли дешёвая проба итоговый порядок моделей. На [19 задачах классификации временных рядов](benchmarks/system/auto/fidelity/README.md) отбор двух из восьми моделей после 256 шагов исключил будущего лидера по валидации на шаге 1 024 в 12 из 38 запусков.

## Следите за обучением

**Выберите глубину поиска.** Добавьте `--hold` к команде `enqueue`. В очереди Studio появятся режимы «Быстро», «По карточке» и «Качество». Последний выделяет три попытки на две модели и ансамбль. Чтобы сохранить восемь обычных попыток, заранее укажите `"trials": 11` в карточке. На [27 задачах](benchmarks/system/auto/effort/README.md) при одинаковом лимите в восемь попыток дорогой режим потребовал в 2,76 раза больше процессорного времени, выиграл на шести задачах и уступил на четырёх. На остальных метрика совпала. На [других 12 таблицах](benchmarks/system/auto/effort/README.md#transfer-to-twelve-other-tables) при лимите 11 попыток получили восемь побед и четыре совпадения. [Настройка CPU, GPU и двух компьютеров](STUDIO.md#schedule-local-training).

В [Studio](STUDIO.md) видно, как меняются ошибка и расход памяти во время обучения, какая задача запустится следующей и что ей мешает. В разделе **Сравнение** можно проверить, стоило ли улучшение качества дополнительного времени. Для запуска в подготовленном окружении нужны три команды.

В разделе **Ресурсы** выберите удалённый узел. Studio покажет размер последнего запроса и ответа, время с учётом сбора данных и доступные датчики CPU и GPU. У AMD значение Tctl управляет охлаждением и может отличаться от температуры кристалла. График сети охватывает все интерфейсы компьютера. Для отдельных команд `studio relay` и `studio route` смотрите [поле exchanges](STUDIO.md#resource-sampling) в выводе CLI.

```bash
python -m pip install -r ml_system/studio/requirements.txt
python -m rigorml studio enqueue .rigorml-runs/digits.csv examples/research/digits.json --auto --name "Digits"
python -m rigorml studio serve --work
```

Откройте `http://127.0.0.1:8765/`. Сначала создайте файл с изображениями из предыдущего раздела. В очереди появится задача распознавания цифр. Кнопка **Пример** открывает отдельную запись сессии. Для просмотра своей очереди без запуска задач достаточно команды `python -m rigorml studio`.

[Свой скрипт обучения](STUDIO.md#follow-your-own-trainer) · [Поиск методов](STUDIO.md#research-methods) · [Результаты на 18 задачах и двух неделях рыночных данных](benchmarks/system/studio/README.md)

[Скачать интерактивный пример Studio](https://github.com/moti4k/RigorML/releases/download/v1.8.0/RigorML-Studio.html) · Записанные данные, Python не нужен

<details><summary>Посмотреть панель</summary>

![В тёмной теме видны кривые обучения и валидации, загрузка компьютера и порядок запуска задач](benchmarks/system/studio/dark.png)

В примере выберите под графиком **Defects · adaptive** и нажмите **Подробнее**. Откройте фолды поиска, сравните запуски на одинаковых данных или перейдите к методике из раздела **Что проверить дальше**.

</details>

[Подбор размера пакета](STUDIO.md#choose-a-batch-for-a-custom-trainer) для CPU показывает прогноз времени и памяти. Проверяйте и качество на валидации. Самый быстрый режим проиграл по ошибке во всех трёх [контрольных опытах](benchmarks/system/studio/BATCHES.md).

## Где ошибается модель

В примере на искусственных данных влияние скидки на спрос зависит от трафика. Мы специально сделали эту связь сильной. На 480 отложенных строках базовая модель получила RMSE 9,33. Раздельный учёт скидки и трафика дал 9,32, а учёт их взаимодействия снизил ошибку до **3,52**.

```bash
python -m rigorml eda demo .rigorml-runs/eda
python -m rigorml eda verify .rigorml-runs/eda
```

Откройте `.rigorml-runs/eda/report.html`. На вкладке **Error groups** видны группы с повторяющимися ошибками. На **Comparisons** можно проверить, сколько даёт каждое изменение. [Подставить свои прогнозы](benchmarks/system/DEEP-EDA.md#bring-your-model)

[![Ошибки прогноза спроса на искусственных данных](assets/deep-eda.png)](https://github.com/moti4k/RigorML/releases/download/v1.6.2/RigorML-model-diagnostics.html)

**Помогает ли этот подход на других данных?** На 62 открытых датасетах отбор признаков в стандартном режиме улучшил результат базовой линейной модели в 25 случаях, сохранил его в 35 и ухудшил в двух. Медианный выигрыш был нулевым. [Результаты по каждому датасету](https://github.com/moti4k/RigorML/releases/download/v1.6.2/RigorML-feature-selection.html) · [Методика](benchmarks/system/DEEP-EDA.md#what-changed-on-62-datasets)

## Как сравнить модели

При сравнении одного агента с командой [сначала сверьте бюджеты](benchmarks/system/auto/roles/README.md). Локальная проверка учитывает продолженные диалоги, отдельные сессии, неудачные попытки и время CPU.

[Lab Arena](benchmarks/system/ARENA.md) обучает несколько стартовых моделей, проверяет изменения и фиксирует выбор перед итоговой оценкой. В [карточке задачи](examples/arena/card.json) задаются цель, доступные признаки, метрика и бюджет.

```bash
python examples/arena/make.py .rigorml-runs/batches
python -m rigorml lab arena run .rigorml-runs/batches/run .rigorml-runs/batches/train.csv examples/arena/card.json
```

Откройте `.rigorml-runs/batches/run/report.html`. В [примере отчёта](https://github.com/moti4k/RigorML/releases/download/v1.6.2/RigorML-model-selection.html) видны выбранная модель, запасной вариант и прогнозы. [Инструкция для агента](examples/arena/workflow.json) · [Прогноз на новых данных](benchmarks/system/ARENA.md#run-one-job)

| Локальное сравнение | Победы | Ничьи | Поражения |
| --- | ---: | ---: | ---: |
| Поиск с проверкой против лучшей стартовой модели | 6 | 24 | 0 |
| Arena против самостоятельных программ Codex | 2 | 0 | 4 |
| Одна попытка со специализированной моделью против исходного плана | 6 | 6 | 0 |

В каждой строке свой набор задач. Ничьей считали изменение ошибки в пределах ±0,5 пункта. У самостоятельных программ Codex отличался вычислительный бюджет. [Протоколы, разбиения и ограничения](benchmarks/system/arena16/README.md)

## Какую идею проверить первой

Сначала сохраните собственную идею. Затем изучите чужие решения и сравните свои гипотезы с приёмами из похожих задач.

```bash
python -m rigorml ideas fresh "Прогноз продаж на следующую неделю" --json
python -m rigorml ideas evidence "Прогноз продаж на следующую неделю" --limit 4
python -m rigorml ideas rank "Прогноз продаж на следующую неделю" --limit 4
```

В локальном индексе **7 963 записи и 875 меток методов**. Убедительный выигрыш поднимает метод в очереди, проигрыш опускает, а неопределённый результат оставляет его на месте. На отдельных задачах более долгий поиск ухудшал результат.

[Как записать результат](benchmarks/system/IDEAS.md#learn-from-a-comparison) · [Сравнить источники идей](https://github.com/moti4k/RigorML/releases/download/v1.6.2/RigorML-experiment-selection.html) · [Сравнить число попыток](https://github.com/moti4k/RigorML/releases/download/v1.6.2/RigorML-trial-budget.html)

## С чего начать в своей задаче

| Задача | Первый шаг |
|---|---|
| Нужны данные | [Сравнить открытые источники, сбор, разметку и лицензируемую выборку](skills/ml-research/references/fieldwork.md) |
| Уже есть решение | [Сохранить контроль](benchmarks/system/CHALLENGE.md) и [проверить две независимые идеи](benchmarks/system/LAB.md) |
| Таблицы и сигналы | [Продолжить поиск](benchmarks/system/LOOPS.md) или [изучить ошибки на 100 задачах](benchmarks/system/REPAIR.md) |
| Прогноз временного ряда | [Проверить несколько дат прогноза](benchmarks/system/ORIGINS.md) |
| Текст, изображения, поиск | [Выбрать способ оценки и формат данных](GUIDE.md#choose-an-adapter) |
| Рыночные данные | [Проверить задержку, очередь и неблагоприятное движение цены](benchmarks/system/LOOPS.md#execution) |
| Самоулучшение | [Сравнить исходное решение с экспертным](benchmarks/system/REFLECT.md) и [проследить, как изменения влияют на прогноз](benchmarks/system/LOOPS.md#learning-across-tasks) |

Для нестандартных архитектур и генеративных задач используйте свой код обучения и оценки. Навыки помогут зафиксировать протокол, проверить данные и воспроизвести результат.

### Как организовать исследование

```bash
python -m rigorml research start "прогноз спроса при смене сезона" .rigorml-runs/sources --domain series --data thin
python -m rigorml brief "Прогноз на ранее не встречавшихся устройствах" --semantic --with-code
```

Первая команда формирует локальный план для десяти направлений. Доступные источники открывает агент. В журнал он заносит проверенные выводы, противоречия и пробелы. Если данных пока нет, укажите `--data missing`. Перед чтением решений похожего соревнования сохраните собственную попытку. Условия закрытого теста остаются в силе.

### Как продолжить поиск

Для независимых строк с числовыми признаками и метками 0 и 1 можно увеличить число попыток с сохранением прежних результатов.

```bash
python -m rigorml endurance fit.csv study --target y --independent-rows --budget 4
python -m rigorml progress study
python -m rigorml endurance fit.csv study --target y --independent-rows --budget 16 --predict query.csv
```

Команда `progress` показывает повторы прогнозов и предупреждает, если следующая настройка даст тот же набор признаков. В `query.csv` нужны те же признаки в том же порядке без целевого столбца. Если строки связаны или прогноз зависит от времени, используйте [групповое или временное разбиение](GUIDE.md#choose-an-adapter).

## Поиск решений

Библиотека содержит **3 501 источник по 627 соревнованиям**. Для просмотра достаточно стандартной библиотеки Python.

```bash
python3.12 -m rigorml solutions --html solutions.html
python3.12 -m rigorml solutions --contest kelp-wanted
```

[![Сравнение решений команд в задаче сегментации спутниковых снимков](assets/explorer.png)](https://github.com/moti4k/RigorML/releases/download/v1.6.2/RigorML-competition-solutions.html)

В [каталоге](benchmarks/campaign/SOLUTIONS.md) есть 36 обзоров организаторов, 2 661 публикация участников с местами и 804 ссылки сообщества. В [индексе кода](benchmarks/campaign/NOTEBOOKS.md) — 85 295 программ и 39 614 графов. Источники пересекаются. Упоминание приёма в решении может означать, что он не сработал. Для переноса нужны первоисточник и контрольный эксперимент.

В [разборе десяти задач и Wunder](benchmarks/system/auto/retrospective/README.md) показано, как сравнить исходный план с решениями финалистов. В [проверке на четырёх задачах](benchmarks/system/auto/focus/README.md) отбор строк высокого риска для финальной модели ухудшил качество вероятностного прогноза во всех четырёх случаях.

[Обзоры статей](benchmarks/system/PAPERS.md) · [Пилоты MLE-bench](BENCHMARKS.md#mle-bench) · [Участие в разработке](CONTRIBUTING.md) · [Лицензия](LICENSE)
