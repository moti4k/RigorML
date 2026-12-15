# Would more data help?

[Run a source pilot](#measure-a-source) · [See the matched studies](benchmarks/system/auto/acquisition/README.md) · [Return to the research workflow](RESEARCH.md)

Start with a decision the current data cannot settle. If the largest errors happen during a demand surge, the missing variable might be a local event, a delayed count or a change in opening hours. Test the alternatives against a correction made from counts you already have.

## Review a task

```bash
python -S -m rigorml auto sources examples/auto/market.json
python -S -m rigorml auto sources examples/auto/market.json --input quotes.csv --mode open
```

The second command takes a local CSV header. Parquet schemas require the core environment. These two commands make no network requests. A match suggests something to verify. An unmapped field may exist under another name. A declaration requires review of its evidence by the operator.

For an optional search by dataset title, supply a short **public** phrase explicitly.

```bash
python -S -m rigorml auto sources examples/auto/market.json --mode open --public-query "limit order book"
```

Only the public phrase and fixed search options enter the [DataCite metadata request](https://support.datacite.org/docs/api-queries). Check the phrase yourself before sending it. The CLI groups the first fifteen matches by title and publisher and returns up to five leads. Check versions and permissions with the original provider. License hints leave rights unknown. Open the returned sources separately if appropriate. Offline and blind modes reject external searches.

The same review appears in `auto brief` and `auto plan`, in `plan.json` and `report.md` for a local run and in `auto research start` after the independent control. After `research develop`, inspect `errors.data_review`. The planner flags three patterns in development errors.

- The worst tenth of units carries over half the loss. Check the sampling process and blindly adjudicate a matched random subset.
- Incomplete rows have over 25% higher mean loss with at least twelve rows on each side. Check missingness and collection failures. This row comparison excludes ranking.
- The last quarter has over 25% higher mean loss than the first on at least 48 chronological units. Check releases, regime changes and stale inputs.

These are triage rules. Verify the explanation on new data. Keep the final audit sealed. Use the same code revision for freezing and verification of prior runs.

| Situation | First evidence to request | Alternative explanation to test |
|---|---|---|
| A short-horizon model has only candles | Best quotes and sizes, local receipt and gap records, fees. Add depth and prints only for a precise question. | Spread or publication delay explains the apparent gain. |
| A passive order seems likely to fill | Own acknowledgements, partial fills, rejects, cancels and unfilled orders | Trading at a price does not establish a fill. Compare markouts at matched latency. |
| Another venue may lead | Matched instruments and clocks from both venues, stale periods included | Own lagged returns, receipt time and outages explain the lead. |
| Events may move prices | Permitted news or X sample with first observation, quiet periods and edit history | Count events, remove reposts and delay receipts. Exclude later likes and replies. |
| Text, images or supervised tables | Pseudonymous subject and collection keys, annotation versions | Repeat on new origins and reviewers. Keep identity out of learned features. |
| Recommendation or ranking | Eligible sets, nonclicks and exposure probabilities | Compare retrieval and ranking separately with overlap checks. |
| Demand forecasts | Announced schedule versions or weather forecasts as issued | Test a seasonal residual and stale releases before paying for another feed. |

For a public study check the original [exchange stream semantics](https://github.com/binance/binance-spot-api-docs/blob/master/web-socket-streams.md), [market updates](https://docs.polymarket.com/market-data/websocket/market-channel) or [X search coverage](https://docs.x.com/x-api/posts/search/introduction) against the intended prediction time. Keep private symbols, identifiers, raw values, credentials and client names out of public searches. Confirm permitted use, retention, cost and coverage before any acquisition. Nothing here submits orders, accepts terms or buys data.

## Add a source outside the catalog

Merge these fields into the private task card. A new role carries a mechanism, a sampling plan and a control. The agent can investigate a hypothesis beyond the supplied examples. `source_tests` selects priority questions. Development error triggers can come first.

```json
{
  "extra_sources": {
    "footfall": {
      "mechanism": "Arrival counts may precede rental demand.",
      "sample": "Consented hourly aggregate counts near the station, including closures.",
      "control": "Compare the seasonal correction alone, availability only and a one-day stale count."
    }
  },
  "source_tests": ["footfall"],
  "source_inventory": {
    "footfall": {
      "columns": ["visits"],
      "clock": "unknown",
      "rights": "unknown",
      "cost": 0
    }
  }
}
```

Replace the declaration only after checking the actual source. Allowed rights are `unknown`, `denied` and `permitted`. Clocks are `unknown`, `late`, `scenario` or `on_time`. Provide a private `basis` reference for any rights grant or on-time claim. Use `scenario` for assumed delays. A numeric `cost` is the estimated pilot cost in the project's chosen currency. A positive estimate requires separate approval before spending. A free extract still needs permission. The offline pilot uses files already held locally and cannot certify a license.

Built-in roles include `clock`, `vintage`, `book`, `depth`, `tape`, `fills`, `peer`, `posts`, `weather`, `chain`, `entity`, `origin`, `labels`, `exposure`, `calendar` and `resolution`. Treat clocks, vintages, fills, entities, origins, annotators, exposures and resolution rules as audit inputs. The numeric pilot rejects those roles. Never encode a label, future activity or identity as a new role.

In blind mode the planner restricts suggestions to supplied roles and header hints and omits the open research prompt. Keep outside solution files and graphs closed. In open mode use the agent's permitted tools to verify a public lead. A query or a title alone supplies no evidence.

## Audit the clocks

For integer clocks in the same units, scan a CSV or Parquet file in batches. The optional parent file needs unique keys. Partition by source for more than 500,000 parents. The command reads the selected fields only. It reports exact counts and three gap quantiles, omitting the quantiles if distinct gaps exceed 250,000.

```bash
python -m rigorml auto clocks events.parquet --event event_ms --receipt received_ms
python -m rigorml auto clocks events.parquet --event event_ms --receipt received_ms --anchor groups.parquet --key batch_id --anchor-time group_ms
```

[An archive of 41.6 million events](benchmarks/system/auto/acquisition/TAPE.md) illustrates how a parent timestamp can resemble an arrival field. Verify the source clock before fitting. Do not repair negative gaps by sorting, clipping or assuming a constant offset.

## Measure a source

This pilot covers one regular time series with an RMSE target. For other tasks use the [open evaluator](OPEN.md) and the original metric. For trading, a forecast comparison alone cannot establish execution quality or profit.

Obtain the UCI archive using the [study instructions](benchmarks/system/auto/acquisition/README.md#reproduce). Use a new directory for each run.

```bash
out=.rigorml-runs/acquisition
python -m examples.research.air_source "$out/raw" "$out/demo"
d="$out/demo"
python -m rigorml auto sources "$d/card.json" --input "$d/peer.csv"
token=$(python -m rigorml auto pilot freeze "$d/run" "$d/local.csv" "$d/peer.csv" "$d/card.json")
python -m rigorml auto pilot assess "$d/run" "$d/local.csv" "$d/peer.csv" "$d/card.json" --expect "$token"
```

Keep the printed receipt separately. [Example generator](examples/research/air_source.py) documents the full card. Local CSV needs `decision`, `label_ready`, numeric control features and the target. A second CSV needs `event`, `receipt` and the numeric candidate columns. Use nonnegative integer clocks in the same units. Keep missing slots on the local grid. Verify that every baseline feature exists at decision time.

Fit labels must have arrived strictly before `split_at`. At each decision use the newest event received by then, with the latest known revision and a cap of `max_age` ticks since the event. A tie in receipt and decision means the message is already visible. Shift receipt if ordering is ambiguous. Set `stress` to the additional receipt delay in ticks. `block` counts consecutive decision rows, with at least four blocks. Preselect a dependence horizon and reserve fresh later units.

The primary contrast is a standardized ridge with the extra values versus their availability flags alone. Controls keep identical rows, including outages. The report includes a delayed comparison with its own mask, the local control, exponentially smoothed innovations, coverage and purged rows. The primary interval resamples calendar blocks conditional on the fitted models. The delayed interval is descriptive. Repeat under a new origin before interpreting either as a reason to acquire data.

Training-only diagnostics select a 1–12 step lag and spectral peak on the first half of a contiguous stretch, then measure the fixed contrasts on the second half. Up to 2,048 paired rows are used. [Welch spectra](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.welch.html) and [coherence](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.coherence.html) use 64 rows per segment. Circular shifts assume approximate stationarity. Holm correction covers those two diagnostics for the first candidate column. Trends, sampling and common causes can still produce associations.

## Try a mechanism using existing counts

```bash
python -m rigorml auto seasonal hourly.csv features.csv --period 168 --delay 1
python -m rigorml auto graph --implementation
python -S -m rigorml auto review-code solution.ipynb --description writeup.md
```

`hourly.csv` contains integer `decision` and nonnegative `count` on a complete hourly grid for one series. Leave unknown counts empty. At time t, compute A as the median at the same hour over four prior weeks with at least three observations. Let B be the deviation of the most recently released count from its own A. Multiply B by the ratio of current to earlier A, adding an offset of 10 to each and clipping the ratio to [0.25, 4]. Compare A+B features against A+B plus this rescaled deviation. All three are columns, with coefficients learned inside the fit. Period and release delay are grid steps. Only the hourly one-step variant has been measured here. Reassess the offset for different units. For multi-step forecasts never use intervening outcomes that will be unknown at the forecast origin.

The optional graph separates static clues, inspiration and measured effects. Inspect the linked code before transferring a technique. `review-code` parses a Python file or notebook up to 32 MiB without running it. It searches nine patterns and compares them with supplied prose, notebook Markdown or a module docstring. Cell and line numbers start at one. Some syntax, magics and synonyms will be missed. The graph accepts repeated `--exclude` family names, including `m5`, `bike`, `risk` and `air`. Excluding M5 also removes its derived trial. This research graph is unsuitable for blind work.
