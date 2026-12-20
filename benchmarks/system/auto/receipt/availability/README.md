# Which observation could the model actually use?

[Protocol](PROTOCOL.md) · [Per-file counts](results.json) · [Reproduce](evaluate.py) · [Forecast training with delays](../../decisions/FOLLOWUP.md) · [Earlier quote study](../README.md)

A fraud model may receive a chargeback correction late. A forecasting model may load a revised measurement. A historical archive may show the eventual value at the original event time. Retain the versions that were available at each decision, including the first release. If a source only exposes final values, ask for a historical change log with receipt times. A fixed delay can measure sensitivity but cannot certify historical availability.

## Quick check on one series

Run from the checkout with NumPy and pandas. The example uses integer seconds. At time 14 the correction has been published, but the consumer receives it at 16. The observation from time 9 also arrives late.

```sh
work=$(mktemp -d)
printf 'source,event,published,received,version\na,10,11,12,1\na,10,13,16,2\na,9,10,17,1\n' > "$work/rows.csv"
printf 'source,decision\na,12\na,14\na,16\na,17\na,18\n' > "$work/decisions.csv"
python -m rigorml auto visibility "$work/rows.csv" "$work/decisions.csv" \
  --key source --event event --published published --receipt received \
  --revision version --decision decision --delay 1 --max-age 10
```

The measured row positions are `[-1, 0, 0, 1, 1]`. The simulated delay yields `[0, 1, 1, 1, 1]`. Three decisions use a row too soon. The first has no usable observation at all. The older backfill at 17 cannot overwrite the correction. The command prints aggregate counts only.

For an actual feature join, the [Python interface](../../../../../ml_system/auto/visibility.py) returns input row positions. Run separately for each entity and source. Keep a missingness flag for unavailable inputs.

```python
from ml_system.auto.visibility import Stream

feed = Stream([10, 10, 9], [12, 16, 17], published=[11, 13, 10], revision=[1, 2, 1])
positions = feed.at([12, 14, 16, 17, 18], max_age=10)
values = [42, 44, 37]
feature = [None if i < 0 else values[i] for i in positions]
assert feature == [None, 42, 42, 44, 44]
```

**Contract.** Use a single partition of complete observations that fits in memory. `--key` verifies a single matching identifier in both files. Use `--single-stream` only after partitioning externally. Clock fields, query times, ages and delays must use the same integer unit and time base. All clocks must be nonnegative and fit signed 64 bits. Investigate inversions and reused parent timestamps with `auto clocks` before relying on the result.

- Require event, publication (when supplied) and actual receipt strictly before each decision. Without publication time only the other two clocks are checked. Include downstream processing time in receipt if the model sees the data later.
- Prefer the latest eligible event. For repeated events provide an immutable increasing version or sequence. Each pair must be unique. A delayed older version cannot replace a newer visible one. The maximum age applies to the event itself and includes equality.
- The alternative changes only receipt to event plus the specified delay. `premature` counts selected rows still in transit. It overlaps `false_available` and `different`. The five disjoint outcomes are identical available rows, both absent, false availability, missed availability and different available rows.
- The API returns −1 for missing. Mask it before indexing to avoid silently taking the last row. For historical panels of many dates, reconstruct each requested observation's versions separately. Incremental order book changes need an ordered snapshot reconstruction first. This tool cannot recover deleted revisions or validate the truth of a supplied clock.

## What happened on the previous archive?

The [manifest](../files.sha256) covers 13,521,634 full snapshots from the [Tardis sample](https://docs.tardis.dev/downloadable-csv-files). We calibrated on 1 May 2026 for BTCUSDT and ETHUSDT separately. The median lag was 2,614 and 2,578 µs respectively. The 99th percentiles were 5,808 and 7,537 µs. We checked 1 June, 1 July and 1 August on a fixed ten-second grid. This follow-up uses a stricter cutoff and a different grid from the earlier study. No data from a preceding day were inferred.

| Assumed receipt | Too early | Different row or coverage | Available in proxy only | Available in archive only | Bid or ask changed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Event time | 2,062 | 2,062 | 27 | 0 | 141 |
| May median | 241 | 804 | 6 | 3 | 76 |
| May 99th percentile | 160 | 4,469 | 6 | 51 | 166 |

There were 51,840 scheduled decisions. Each row or coverage disagreement counts once. Price comparisons require both observations. Every file had premature selections even at the 99th percentile. The larger delay reduced those cases by 81 versus the median and increased all disagreements by 3,665. These counters measure different risks. The collector's clock describes one view of the feed. The archive has no separate publication times or revisions. Those cases are covered by [fixtures and randomized tests](../../../tests/test_visibility.py). No return, fills or trading outcome is inferred.

Use the [previously documented local files](../README.md#replay). The first command checks source hashes and recomputes totals. The second reads the original eight files, verifies hashes and compares every row index against a separate binary search on both ordered clocks.

```sh
python -m benchmarks.system.auto.receipt.availability.evaluate
python -m benchmarks.system.auto.receipt.availability.evaluate --folder /path/to/receipt-data
```

## Коротко по-русски

Если модель получила данные после решения, архив с окончательными значениями завысит доступный ей объём информации. Сохраните время события, публикации, фактического получения и номер версии. Обрабатывайте каждый источник и объект отдельно. В примере выше первое значение ещё недоступно, затем дважды видна исходная версия, дважды исправленная. Более старое событие приходит последним и не меняет текущего состояния.

В шести файлах после калибровки даже задержка по 99-му перцентилю оставила 160 преждевременных обращений к данным. Показатель `premature` входит в другие счётчики. Складывать все столбцы нельзя. Без журнала получения можно оценивать чувствительность к задержке. Для вывода о доступности нужен журнал. Для оценки качества модели после такой проверки заново соберите признаки и переобучите модель на данных, доступных на каждом шаге.
