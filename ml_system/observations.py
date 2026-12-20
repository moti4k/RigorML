"""Portable claims. An observation keeps its comparison, population and failure mode."""

from hashlib import sha256
from pathlib import Path
import json

from . import papers
from .campaign import effects

REPORTS = Path(__file__).resolve().parents[1] / "benchmarks/system"


def comparisons():
    """Each pair points to measurements, never a manually transcribed score."""

    def pair(file, path, a, b, metric, higher, family, name, terms, change, test, limit):
        raw = (REPORTS / file).read_bytes()
        panel = json.loads(raw)
        for key in filter(None, path.split("/")):
            panel = panel[key]

        def score(key):
            row = panel
            for field in key.split("/"):
                row = row[field]
            return float(row)

        before, after = score(a), score(b)
        return dict(
            method=name,
            title=name.replace("-", " ").capitalize(),
            mechanism=change,
            terms=terms,
            experiment=test,
            scope=limit,
            provenance=family.split(),
            metric=metric,
            higher=higher,
            control=a,
            candidate=b,
            before=before,
            after=after,
            delta=(after - before) * (1 if higher else -1),
            source="benchmarks/system/" + file,
            digest=sha256(raw).hexdigest(),
            locator=path,
        )

    def connect(a, b, key, change, test):
        return pair(
            "connectome-c113.json",
            "confirmation/scored",
            a + "/wp",
            b + "/wp",
            "WP",
            True,
            "connectome wunderfund",
            "connectome-" + key,
            "Wunderfund Connectome streaming GRU teacher student distillation hidden mask weighted Pearson дистилляция учитель будущее маска",
            change,
            test,
            "Two development folds and limited fits. No inference-time lookahead or public score.",
        )

    yield connect(
        "causal_student",
        "future_student",
        "privileged-teacher",
        "Use later observations only for the fit teacher producing labels for a causal student.",
        "Match teacher width and past/future offset. Split complete sequences before fitting either teacher.",
    )
    yield connect(
        "raw",
        "focus",
        "selected-label-weight",
        "Increase loss weight on known marked examples inside fit without exposing the mask to the predictor.",
        "Compare marked, unmarked and overall correlations on disjoint sequences.",
    )
    yield connect(
        "equal",
        "joint",
        "joint-distillation",
        "Change teacher supervision and row weights in one gradient instead of averaging two predictions.",
        "Measure both switches alone, their joint fit and the equal mixture using matching seeds.",
    )
    yield connect(
        "raw",
        "causal_student",
        "causal-distillation",
        "Train a student from a past-only teacher on the same features.",
        "Keep direct supervision as the strong control. A weak teacher can propagate its errors.",
    )
    yield connect(
        "raw",
        "contrast",
        "temporal-contrast",
        "Add differences of short and long causal means to emphasize local departures.",
        "Compare the unchanged recurrent model with and without contrast. Check reset and warm-up.",
    )
    yield pair(
        "flow-november.json",
        "audit",
        "control",
        "score",
        "log loss",
        False,
        "polymarket",
        "polymarket-conditional-flow",
        "prediction markets рынки прогнозов полимаркет история действий account activity",
        "Gate action persistence by stale and concentrated account activity.",
        "Freeze the decision clock. Purge unmatured labels and check the probability of activity separately.",
        "Conditional on an observed action. Interval includes zero. No execution estimate.",
    )
    for key in ("calibration", "context"):
        yield pair(
            "kalshi-binary-result-c39.json",
            "evaluation",
            "market_midpoint/log_loss",
            key + "/log_loss",
            "log loss",
            False,
            "kalshi",
            "kalshi-" + key,
            "binary contract calibration probability prediction markets калибровка вероятности",
            "Recalibrate midpoint probabilities"
            + (" with volume, opening quote, spread and momentum." if key == "context" else "."),
            "Compare to the contemporaneous midpoint. Hold out entire settlement dates.",
            "35 contracts. Missing markets and settlement lag can change the sample. No profit estimate.",
        )
    for key, metric in [
        ("base", "net_bps"),
        ("delay", "late_net_bps"),
        ("stress", "stress_fee_bps"),
    ]:
        yield pair(
            "auto/prints.json",
            "paired",
            "control/" + metric,
            "treatment/" + metric,
            "net bp/clock",
            True,
            "ethusdt binance binance-futures",
            "signed-volume-" + key,
            "order book latency execution ETH spread trades fee стакан сделки комиссия задержка",
            "Add signed aggressive volume available before the decision to a shallow depth tree.",
            "Preserve decision times, measure activity and repeat under fee and arrival stresses.",
            "Reused ETH files, assumed arrival lag. Both net results are negative.",
        )
    for key in ("BTCUSDT", "ETHUSDT"):
        for stem in ("price-to-queue", "own-to-cross"):
            yield pair(
                "temporal-results.json",
                f"C79/panels/{key}-move/gains/{stem}",
                "control",
                "candidate",
                "RMSE bp",
                False,
                "binance binance-futures btcusdt ethusdt",
                "book-" + key.lower() + "-" + stem,
                "price forecast queue cross asset ликвидность стакан дисбаланс задержка",
                (
                    "Add displayed queue imbalance, depth and lags."
                    if stem == "price-to-queue"
                    else "Add the second asset on matching receipt clocks."
                ),
                "Measure the two-second price forecast on shared clocks. Repeat at order arrival.",
                "Sparse dates, two related assets. No fills inferred.",
            )
    for study, freq, a, b, mechanism in [
        (
            "C77",
            "Daily",
            "last",
            "direct",
            "Predict each horizon directly from normalized lags. Compare against persistence.",
        ),
        (
            "C78",
            "Hourly",
            "local",
            "week",
            "Align weekly history to each hour of a daily residual forecast.",
        ),
    ]:
        yield pair(
            "temporal-results.json",
            f"{study}/panels/{freq}/mase",
            a,
            b,
            "MASE",
            False,
            "m4",
            "m4-" + freq.lower(),
            "forecast MASE rolling origin horizon сезонность прогноз временной ряд",
            mechanism,
            "Compare loss by series and origin. Check whether selection reverses on later periods.",
            "Archive follow-up. Neither an official rank nor a guaranteed winner on new horizons.",
        )

    for a, b, key, what, test in [
        (
            "independent",
            "contrarian",
            "selection",
            "Pick the smallest development error across nine independent approaches plus two revisions.",
            "Freeze before the later period. Keep the independent solver as control.",
        ),
        (
            "refine",
            "reframe",
            "reframe",
            "Replace a weak volatility model assumption rather than refining its estimator.",
            "Match prompts, wall clock and data. Compare on later timestamps.",
        ),
    ]:
        yield pair(
            "auto/risk/audit.json",
            "",
            a + "/mean",
            b + "/mean",
            "log RMS RMSE",
            False,
            "coinmetrics-weekly btc eth",
            "weekly-risk-" + key,
            "volatility forecasting crypto риск волатильность",
            what,
            test,
            "One author draw per arm on two correlated assets. Later mean over 72 weeks. No execution estimate.",
        )
    for a, b, key, what in [
        (
            "weekly",
            "multi",
            "horizons",
            "Model next-week volatility using daily, weekly, four-week and eight-week log scales.",
        ),
        (
            "multi",
            "asymmetric",
            "downside",
            "Add the share of squared negative returns to a multi-horizon volatility model.",
        ),
    ]:
        yield pair(
            "auto/risk/weekly.json",
            "result/scores",
            a,
            b,
            "log RMS RMSE",
            False,
            "coinmetrics-weekly ltc xrp doge",
            "weekly-risk-" + key,
            "downside risk realized volatility forecast асимметрия волатильность",
            what,
            "Compare at fixed regularization. Group all assets by common date and omit a week before scoring.",
            "Diagnostic pair, three assets over 97 later weeks. Daily closes cannot identify intraday jumps or executions.",
        )

    # Exclude the entire pooled comparison when even one constituent task is held out.
    folder = REPORTS / "auto/multichannel"
    first, second = [json.loads((folder / f).read_bytes())["tasks"] for f in ("protocol.json", "repeat.json")]
    if set(first) & set(second):
        raise ValueError("Overlapping multichannel panels")
    repeat = (folder / "strict2.json").read_bytes()
    scores = json.loads(repeat)
    for policy, key, change, limit in [
        ("guide_switch", "paired-accuracy-switch",
         "Keep an independent incumbent unless the alternative wins by more than one paired standard error on development accuracy.",
         "The strict threshold corrects one rounded boundary after grading. Both task intervals touch zero. Check independent units and charge refits."),
        ("minimal", "multichannel-guide-replacement",
         "Replace the original waveform classifier with a second program written with a short research guide.",
         "One archived author per arm. Unconditional replacement lost on average on the second panel."),
        ("moments", "multichannel-lag-moments",
         "Compare lagged cross-channel moments of levels and increments against concatenated waveform kernels.",
         "Can discard phase and temporal location. Secondary comparison, not a component ablation."),
    ]:
        item = pair(
            "auto/multichannel/strict.json", "", "plain/accuracy", policy + "/accuracy",
            "accuracy", True, "uea multichannel " + " ".join(first + second), key,
            "multivariate time series classification out of fold switch accuracy baseline временные ряды классификация выбор модели",
            change, "Freeze the comparison on training folds. Check all methods on the same held units and charge the search.",
            limit + " Ten UEA tasks and five follow-ups including related SCP datasets. No automatic promotion.",
        )
        item["follow_up"] = dict(
            source="benchmarks/system/auto/multichannel/strict2.json",
            digest=sha256(repeat).hexdigest(), control="plain", candidate=policy,
            before=scores["plain"]["accuracy"], after=scores[policy]["accuracy"],
            interval=scores[policy]["interval"], units=len(second),
        )
        yield item

    archive = (REPORTS / "auto/archive30/tasks.txt").read_text().split()
    aliases = "ucr ucr-archive ucr2018 archive30 cricket phalanx " + " ".join(archive)
    for arm, key, change, test in [
        (
            "repeat_levels",
            "waveform-levels-vs-increments",
            "Keep the number and width of dilated filters fixed. Use first differences in the second bank.",
            "Replace differences with levels excluding the first position. Retain all kernel draws and thresholds by quantile level.",
        ),
        (
            "no_changes",
            "waveform-add-increments",
            "Append responses to first differences alongside filters on the levels.",
            "Remove the entire difference bank and measure accuracy and inference cost separately.",
        ),
        (
            "no_raw_kernel",
            "waveform-kernel-bypass",
            "Add a kernel on the normalized raw waveform to kernels on pooled filter responses.",
            "Drop the separate waveform kernel. Check timing sensitivity on phase-shifted series.",
        ),
        (
            "equal_votes",
            "waveform-kernel-weighting",
            "Exponentially weight kernel votes by fit-only estimates of classification accuracy.",
            "Compare equal votes with fixed exponential weighting on identical kernel scores.",
        ),
    ]:
        item = pair(
            "auto/archive30/deltas.json",
            arm,
            "control_accuracy",
            "full_accuracy",
            "accuracy",
            True,
            aliases,
            key,
            "time series classification waveform dilated filters kernel ridge временные ряды свертки разности",
            change,
            test,
            "Exploratory removal on the same 30 UCR tasks after inspecting results. All four comparisons share one parent. Each 23-group interval includes zero.",
        )

        if arm in {"repeat_levels", "no_raw_kernel"}:
            folder = REPORTS / "auto/archive30"
            later = json.loads((folder / "later.json").read_bytes())
            if set(later) & set(archive):
                raise ValueError("Overlapping UCR follow-up")
            summary = (folder / "later-summary.json").read_bytes()
            scores = json.loads(summary)
            row = scores[arm]
            low, high = row["interval"]
            item["provenance"].extend(later)
            item["follow_up"] = dict(
                source="benchmarks/system/auto/archive30/later-summary.json",
                digest=sha256(summary).hexdigest(),
                control=arm,
                candidate="analogy",
                before=row["mean"],
                after=scores["analogy"]["mean"],
                interval=[low, high],
                units=len(later),
            )
            item["scope"] += (
                f" On {len(later)} additional tasks, {row['mean']:.4f} to {scores['analogy']['mean']:.4f}."
                f" Paired 95% interval [{low:.4f}, {high:.4f}]. Keep an independent control."
            )
        yield item

    for folder, method, policy, explanation in (
        ("", "historical-allocation", "history",
         "Maximize the expected count of clear development wins, using one vote per task family."),
        ("followup/", "coverage-allocation", "coverage",
         "Try at most one expensive repeat per family before spending residual time on more seeds."),
    ):
        directory = "auto/allocation/" + folder
        families = json.loads((REPORTS / directory / "panel.json").read_bytes())
        yield pair(
            directory + "audit.json", "results/policies", "cheapest/mean", policy + "/mean",
            "mean relative loss reduction", True, " ".join(families), method,
            "CPU budget scheduling historical odds expensive training планирование экспериментов бюджет",
            explanation, "Compare to cheapest and fixed orders at one CPU cap on new families.",
            "14 tables, two seeds. Cost quotes supplied to all schedulers. No promotion over cheapest.",
        )

    # Keep one local source per population. An exclusion must remove every
    # derivative of that population before retrieval or ranking.
    populations = {
        "long275": "uci-275 bike-sharing-demand",
        "long374": "uci-374 appliances",
        "long560": "uci-560 seoul-bike-sharing",
        "frequent": "uci-222 bank-marketing",
    }
    for case, sources in populations.items():
        path = f"auto/decisions/{case}.json"
        scope = (
            "Eight ordered marketing blocks after eight pilot blocks. File order is a proxy for time."
            if case == "frequent" else
            "56 daily windows after eight pilot days. Point-in-time base forecasts stay fixed."
        )
        terms = (
            "online selection feedback lag delayed labels model shift rolling window leader "
            "выбор модели лидер скользящее окно задержка разметки метки меток смена режима "
            "последовательная проверка дрейф обновление ранжирование " + sources
        )
        for delay in (0, 1, 4):
            for policy in ("expanding", "rolling"):
                memory = "all" if policy == "expanding" else "the latest eight"
                item = pair(
                    path, f"analysis/selection/{delay}/rules", "fixed/score", policy + "/score",
                    "log_loss" if case == "frequent" else "rmse", False, sources,
                    f"feedback-{case}-{policy}-{delay}", terms,
                    f"Reconsider the pilot leader on {sources} using {memory} resolved blocks, withholding {delay} extra blocks.",
                    "Freeze the same initial leader as control. Replay chronologically and count switches, losses and changes after dropping one evaluation block.",
                    scope + " Selector delay alone changes. Reused development data.",
                )
                yield dict(item, comparison_group="feedback-" + policy,
                           title=f"Select on {memory} resolved blocks with {delay} extra blocks of feedback delay")
        if case == "frequent":
            continue
        for hours in (1, 12):
            for arm, description in (
                ("lead", "Use the latest legal daily matches for each forecast lead"),
                ("partial", "Fit on the already observed labels of a partially resolved training period"),
                ("both", "Combine lead-specific daily matches and partial training labels"),
            ):
                variant = pair(
                    f"auto/decisions/clocks/{case}.json",
                    f"analysis/{hours}/arms",
                    "control/linear_mean/refit", f"{arm}/linear_mean/refit", "rmse", False,
                    sources, f"clock-{case}-{arm}-{hours}",
                    "partial labels delayed reporting ragged edge hourly forecast demand per-lead daily lags "
                    "задержка наблюдений суточные лаги прогноз горизонт частично доступные метки " + sources,
                    f"{description} with a reporting delay of {hours} hour(s) on {sources}.",
                    "Keep issue times, coverage and the equal Ridge and histogram blend fixed. Check each arm separately.",
                    "56 days after eight pilot days. Previously inspected hourly data. Weekly anchors unchanged.",
                )
                yield dict(variant, comparison_group="clock-" + arm,
                           title=f"{description} with {hours} h delay")
        for delay in (0, 4):
            for control, candidate in (
                ("pooled", "pooled_clip"), ("equal", "equal_clip"),
                ("pooled_clip", "equal_clip"), ("half", "equal_clip"),
            ):
                item = pair(
                    path, f"analysis/blend/{delay}", control, candidate, "rmse", False,
                    sources, f"blend-{case}-{control}-{candidate}-{delay}",
                    "forecast averaging convex projection least squares blend ensemble disagreement "
                    "ансамбль веса прогнозов смешивание взвешивание прогнозирование расхождение "
                    "усреднение моделей ограничение влияния выбросов " + sources,
                    f"Compare {candidate} with {control} on {sources} at lag {delay}. Clip each period's optimal weight before combining. Equal gives each informative period one vote. Pooled weights by squared disagreement.",
                    "Hold Ridge and histogram forecasts fixed. Compare against half and the historical blend with one neutral pseudo-period. Check incomplete days and zero disagreement.",
                    scope + " Check against the equal blend before extending any historical gain.",
                )

                yield dict(item, comparison_group=f"projection-{control}-{candidate}",
                           title=f"Test {candidate} against {control} with {delay} extra blocks of feedback delay")

    yield pair(
        "auto/receipt/results.json",
        "summary/means",
        "flat/net_bps",
        "received/net_bps",
        "net bp/clock",
        True,
        "binance binance-futures btcusdt ethusdt tardis",
        "receipt-clock-imbalance",
        "latency timing high frequency cryptocurrency queue imbalance BTC ETH spread стакан задержка комиссия",
        "Take the direction of a large displayed imbalance only after the snapshot arrives.",
        "Compare abstention, exchange-only time and one extra decision interval of lag. Stress both costs and delay.",
        "Eight later asset-days on four shared dates. Positive mid move, negative after fees on every file. Displayed quotes do not establish fills.",
    )


def extend(record):
    for item in comparisons():
        key = item["method"]
        scope = f"{item['metric']} {item['before']:.6g} to {item['after']:.6g}. " + item["scope"]
        follow = item.get("follow_up")
        refs = [(item["source"], item["digest"])]
        decision = "historical_gain" if item["delta"] > 0 else "no_gain"
        if follow:
            refs.append((follow["source"], follow["digest"]))
            if follow["interval"][0] <= 0:
                decision = "unconfirmed_transfer"
        r = record(
            "observed:" + key,
            key,
            item["title"],
            item["mechanism"],
            item["experiment"],
            item["terms"],
            scope,
            item["provenance"],
            refs,
            decision=decision,
        )
        yield dict(
            r,
            evidence_type="local_measurement",
            locator=item["locator"],
            metric=item["metric"],
            control=item["control"],
            candidate=item["candidate"],
            observed=[item["before"], item["after"]],
            higher_is_better=item["higher"],
            delta=item["delta"],
            **({"comparison_group": item["comparison_group"]} if "comparison_group" in item else {}),
            **({"follow_up": follow} if follow else {}),
        )
    from .methods import cards

    for card in cards():
        if card["kind"] != "source" or "locator" not in card:
            continue
        r = record(
            "implementation:" + card["id"], card["id"], card["title"], card["mechanism"],
            card["control"], card["domain"] + " " + card["tags"],
            card["evidence"] + " Reject if " + card["reject"], [card["repo"]],
            [(card["url"], card["sha256"])], requires=card["requires"],
        )
        yield dict(r, evidence_type="implementation", locator=card["locator"])
    for k, p in papers.load().items():
        url = f"https://arxiv.org/abs/{k}"
        r = record(
            "paper:" + k,
            "reading-" + k,
            p["title"],
            p["reported"],
            p["test"],
            (p["topic"] + " " + p["scope"] + " " + p.get("keywords_ru", "")).strip(),
            p["limit"],
            ["arxiv-" + k],
            [(url, p["sha256"])],
        )
        yield dict(
            r,
            evidence_type="paper",
            locator=", ".join(str(a["page"]) for a in p["anchors"]),
        )
    for claim in effects.checked_effects():
        name = "report-" + sha256(json.dumps(claim, sort_keys=True).encode()).hexdigest()[:16]
        outcomes = ", ".join(f"{k} {v}" for k, v in sorted(claim["outcomes"].items()))
        r = record(
            "claim:" + name,
            name,
            claim["method"] + " in " + claim["contest"],
            claim["change"],
            "Compare against " + claim["control"] + ". " + claim["scope"],
            claim["method"].replace(":", " "),
            "Reported only. " + outcomes,
            [claim["contest"]],
            [(claim["url"], claim["span_sha256"])],
        )
        yield dict(
            r,
            evidence_type="author_report",
            locator=str(claim["lines"]),
            rank=claim["rank"],
        )
