"""Read-only local rendering of a single temporal report. No raw fields or external assets."""

from hashlib import sha256
from html import escape
import json
from math import isfinite
from pathlib import Path


def bind(cmds):
    p = cmds.add_parser(
        "time-report", help="Render a timecheck result as private offline HTML"
    )
    p.add_argument("report", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--expect", required=True, help="SHA256 printed by timecheck")
    p.add_argument("--lang", choices=("en", "ru"), default="en")


def number(x):
    if type(x) not in (int, float) or not isfinite(x):
        raise ValueError("Invalid report measurement")
    return x


def label(x):
    return escape(str(x))


def table(headers, rows):
    head = "".join(f'<th scope="col">{label(h)}</th>' for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{label(cell)}</td>" for cell in row) + "</tr>"
        for row in rows
    )
    return f'<div class="table" tabindex="0"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def render(data, receipt, lang):
    def t(en, ru):
        return ru if lang == "ru" else en

    def score(v):
        return "—" if v is None else f"{number(v):.6g}"

    def diff(v):
        return f"{number(v):+.5g}"

    def pill(v):
        value = number(v)
        return f'<span class="{"loss" if value < 0 else "gain"}">{diff(value)}</span>'

    def plot(items, top):
        bars = []
        for k, v in items.items():
            n = abs(v) * 50 / top
            left = 50 if v >= 0 else 50 - n
            bars.append(
                f'<div class="bar"><span>{label(k)}</span><div class="axis"><i style="left:{left:.4f}%;width:{n:.4f}%"></i></div>{pill(v)}</div>'
            )
        return "".join(bars)

    folds = data["folds"]
    pilot = data["pilot"]
    if type(pilot) is not bool or len(folds) != (1 if pilot else 3):
        raise ValueError("Unexpected evaluation periods")
    transfer = data["transfer"]
    title = (
        t("Pilot shortlist", "Варианты пилота")
        if pilot
        else t("Which history helped?", "Какая история помогла?")
    )
    status = (
        t("Pilot only", "Только пилот")
        if pilot
        else (
            t("Frozen pilot replay", "Повтор закреплённого пилота")
            if data.get("frozen_receipt")
            else t("Retrospective replay", "Ретроспективный расчёт")
        )
    )
    style = Path(__file__).with_name("time_report.css").read_text()
    out = [
        f'''<!doctype html><html lang="{lang}"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'">
    <title>RigorML · {title}</title><style>{style}</style><main><header><small>RigorML / {status}</small>
    <h1>{title}</h1><p>{t("Rows", "Строк")} {number(data["rows"])} · {t("Horizon", "Горизонт")} {number(data["horizon"])} · {t("Cycle", "Цикл")} {number(data["period"])} · {score(data["elapsed"])} s</p></header>'''
    ]
    if not pilot:
        out.append(
            "<article><h2>"
            + t("Cost of early screening", "Цена раннего отсева")
            + "</h2>"
            + table(
                [
                    t("Context", "История"),
                    t("Top two", "Два лучших"),
                    t("Missed best long recipe", "Пропущен лидер"),
                    t("RMSE penalty", "Потеря RMSE"),
                ],
                [
                    (
                        t("Short", "Короткая")
                        if k == "short"
                        else t("Long", "Длинная"),
                        ", ".join(transfer["early_" + k]),
                        t("Yes", "Да") if transfer[k + "_miss"] else t("No", "Нет"),
                        "—"
                        if transfer[k + "_regret"] is None
                        else f"{100 * number(transfer[k + '_regret']):.3f}%",
                    )
                    for k in ("short", "long")
                ],
            )
            + "<p>"
            + t(
                "Best long recipe in hindsight",
                "Лучший вариант с длинной историей по итогам проверки",
            )
            + " · "
            + label(transfer["later_long"])
            + ". "
            + t(
                "Penalty compares the best survivor including both controls to this recipe.",
                "Потеря рассчитана для лучшего из оставшихся вариантов с учётом обоих контролей.",
            )
            + "</p></article>"
        )
    if data["overrun"]:
        out.append(
            "<p class='alert'>"
            + t(
                "Fit allowance exceeded. Costs are not comparable.",
                "Превышен лимит обучения. Сравнение по бюджету ненадёжно.",
            )
            + "</p>"
        )
    out.append(
        "<article><h2>"
        + t("Choices made on the second quarter", "Выбор на второй четверти")
        + "</h2>"
    )
    out.append(
        table(
            [
                t("Recipe", "Рецепт"),
                t("Pilot RMSE", "Пилот RMSE"),
                t("Later RMSE", "Позже RMSE"),
            ],
            [
                (
                    transfer[k + "_pick"],
                    score(folds[0]["rmse"][transfer[k + "_pick"]]),
                    score(transfer.get(k + "_pick_rmse")),
                )
                for k in ("short", "long")
            ],
        )
    )
    out.append(
        "<p>"
        + t(
            "Lower RMSE is better. Each later period uses an expanding fit.",
            "Меньшая RMSE лучше. Перед каждым следующим периодом обучающая выборка расширяется.",
        )
        + "</p></article>"
    )
    if pilot:
        out.append(
            "<article><h2>"
            + t("Retained candidates", "Варианты для следующей проверки")
            + "</h2>"
        )
        for k in ("short", "long"):
            out.append(
                "<p>" + k + " · " + label(", ".join(transfer["early_" + k])) + "</p>"
            )
        out.append(
            t(
                "Keep the receipt below before opening later observations.",
                "Сохраните хеш ниже до открытия новых наблюдений.",
            )
            + "</article>"
        )
    else:
        out.append(
            "<article><h2>"
            + t("Gain over each control", "Прирост к своему контролю")
            + "</h2><p>"
            + t(
                "Right of zero means lower RMSE. The long control is compared with the short one. Both periods use the same scale.",
                "Справа от нуля ошибка уменьшилась. Длинный контроль сравнивается с коротким. Оба периода показаны в одном масштабе.",
            )
            + "</p><section>"
        )
        peak = max(
            [
                abs(number(v["gain"]))
                for f in folds[1:]
                for v in f["comparisons"].values()
            ]
            + [1e-12]
        )
        for j, f in enumerate(folds[1:], 1):
            values = {k: v["gain"] for k, v in sorted(f["comparisons"].items())}
            out.append(
                f"<div><h3>{t('Later period', 'Поздний период')} {j} · {number(f['rows'])} {t('origins', 'прогнозов')}</h3>{plot(values, peak)}</div>"
            )
        out.append(
            "</section><h2>"
            + t("When does the effect reverse?", "Где меняется знак эффекта?")
            + "</h2><p>"
            + t(
                "Open a row to compare volatility and frequency slices. Counts vary. Slice differences are descriptive. Holm covers 13 contrasts on this series.",
                "Раскройте строку для сравнения режимов волатильности и частоты. Срезы описательные. Поправка Холма охватывает 13 сравнений этого ряда.",
            )
            + "</p>"
        )
        for k, row in sorted(data["contrasts"].items()):
            a, b = row["gains"]
            out.append(
                f"<details><summary><strong>{label(k)}</strong> {pill(a)} {pill(b)} · p {score(row['p_holm'])}</summary>"
            )
            lines = []
            for j, f in enumerate(folds[1:], 1):
                for key, v in f["comparisons"][k]["slices"].items():
                    lines.append(
                        [
                            j,
                            key,
                            v["rows"],
                            score(v["base"]),
                            score(v["candidate"]),
                            diff(v["base"] - v["candidate"]) if v["rows"] else "—",
                        ]
                    )
            out.append(
                table(
                    [
                        t("Period", "Период"),
                        t("Slice", "Режим"),
                        "N",
                        t("Control", "База"),
                        t("Candidate", "Модель"),
                        t("Gain", "Прирост"),
                    ],
                    lines,
                )
                + "</details>"
            )
        out.append("</article>")
        if data.get("stress"):
            out.append(
                "<article><h2>"
                + t("Does the filter add value?", "Что добавляет фильтр?")
                + "</h2><p>"
                + t(
                    "Compare state with direct source lags. The delayed arm uses history as its reference. Six separate sensitivity checks.",
                    "Сравните state с обычными лагами source. Для задержанного источника база — история цели. Здесь отдельные шесть проверок устойчивости.",
                )
                + "</p>"
            )
            out.append(
                table(
                    [
                        t("Model", "Модель"),
                        t("Contrast", "Сравнение"),
                        "Δ 1",
                        "Δ 2",
                        "p Holm",
                    ],
                    [
                        (
                            x["model"],
                            x["reference"] + " → " + x["change"],
                            *map(diff, x["gain"]),
                            score(x["p_holm"]),
                        )
                        for x in data["stress"]["tests"]
                    ],
                )
                + "</article>"
            )
    out.append(
        "<footer>"
        + t(
            "Development only. Check availability and block assumptions. Report SHA256",
            "Только для разработки. Проверьте доступность данных и зависимость блоков. SHA256 отчёта",
        )
        + f"<code>{label(receipt)}</code></footer></main></html>"
    )
    return "".join(out)


def main(a):
    with a.report.open("rb") as f:
        blob = f.read(4 * 1024 * 1024 + 1)
    if len(blob) > 4 * 1024 * 1024 or sha256(blob).hexdigest() != a.expect:
        raise ValueError("Report too large or receipt mismatch")
    html = render(json.loads(blob), a.expect, a.lang)
    with a.output.open("x", encoding="utf-8") as f:
        f.write(html)
