"""Responsive, keyboard and queue tests. Use only a disposable --work server."""

import argparse
from pathlib import Path
import re
from playwright.sync_api import sync_playwright, expect


def check(page, base, out, width, offline, *, require_queue=False):
    page.set_default_timeout(5000)
    page.goto(base)
    button = lambda name: page.get_by_role("button", name=name, exact=True)

    def nav(name):
        if width <= 1030:
            page.locator("#mobile").click()
        page.get_by_role("navigation").get_by_role("button", name=re.compile("^" + name)).click()

    def layout(tag):
        dims = page.evaluate("() => [document.documentElement.scrollWidth,innerWidth]")
        assert dims[0] <= dims[1], (tag, dims, width)
        if out and (tag == "overview" or width in (390, 1440)):
            page.screenshot(path=out / f"{tag}-{width}.png")

    if not offline:
        expect(button("Pause queue")).to_be_visible()
        button("Pause queue").click()
        expect(button("Resume queue")).to_be_visible()
        if width == 1440 and (require_queue or page.locator("[data-action='release']").count()):
            nav("Queue")
            for action in ("release", "first", "hold"):
                with page.expect_response(
                    lambda r: r.request.method == "POST" and r.url.endswith("/" + action)
                ) as reply:
                    page.locator(f"[data-action='{action}']").first.click()
                assert reply.value.ok, action
            expect(page.locator("[data-action='release']").first).to_be_visible()
        button("Resume queue").click()
        expect(button("Pause queue")).to_be_visible()
        if width == 1440 and page.locator("#trackSelect option").filter(has_text="Digits").count():
            nav("Overview")
            page.get_by_label("Chart run", exact=True).select_option(label="Digits")
            page.get_by_label("Metric", exact=True).select_option("accuracy")
            expect(page.locator("[data-plot='hero']")).to_be_visible()
            page.get_by_label("Search runs", exact=True).fill("Digits")
            with page.expect_download() as save:
                button("Export filtered runs as CSV").click()
            import csv

            with save.value.path().open(encoding="utf-8-sig") as file:
                record = next(csv.DictReader(file))
                assert record["metric"] == "accuracy" and record["trainer_stage"] == "Validation"
                assert record["trainer_step"] == "48" and 0 <= float(record["trainer_value"]) <= 1
                assert not record["audit"] and not record["development"]
        if width in (1440, 390) and page.get_by_text("ETH depth", exact=True).count():
            nav("Resources")
            expect(page.get_by_text("Logical CPU load", exact=True)).to_be_visible()
            assert page.locator(".cores meter").count() > 0
            assert page.locator(".hardware").evaluate("(el) => el.scrollWidth <= el.clientWidth")
            layout("cores")
            page.locator(".cores").scroll_into_view_if_needed()
            layout("meters")
            nav("Runs")
            page.get_by_role("button", name="ETH depth", exact=True).first.click()
            dialog = page.get_by_role("dialog")
            expect(dialog).to_contain_text("Locked decision")
            expect(dialog).to_contain_text("32287")
            dialog.locator("#stress summary").click()
            expect(dialog).to_contain_text("Higher fee")
            layout("costs")
            dialog.locator("#review summary").click()
            dialog.locator("#review [data-method]").first.click()
            expect(page.locator("#cards article").first).to_be_visible()
            nav("Overview")
        button("View example").click()
        expect(button("Back to live")).to_be_visible()
    expect(page.get_by_text("Learning curves", exact=True)).to_be_visible()
    # Reproduce a fast CPU run with two nearly simultaneous final attempts.
    page.evaluate("""() => {
        const fixture = document.createElement('div');
        const points = [1.9936, 2.515, 2.644, 2.742, 3.007, 3.17, 3.176, 3.26].map((x,i) => [x,i]);
        fixture.innerHTML = plot("irregular", [{label: "validation", points}]);
        document.body.append(fixture);
        try {
            const axis = Array.from(fixture.querySelectorAll("text.observation"));
            const boxes = axis.map(n => n.getBBox());
            if (axis[0].textContent !== "1.9936" || axis.at(-1).textContent !== "3.26"
                || boxes.slice(1).some((b,i) => boxes[i].x + boxes[i].width >= b.x)
                || graphs.get("irregular").rows.length !== points.length)
                throw Error("Overlapping labels or missing measurements");
        } finally {
            fixture.remove();
            graphs.delete("irregular");
        }
    }""")
    layout("overview")
    nav("Reports")
    expect(page.locator("#reports")).to_contain_text("Finished runs")
    expect(page.locator("#reports")).to_contain_text("Passed checks")
    expect(page.locator("#reports")).to_contain_text("Remaining")
    layout("reports")
    nav("Project plan")
    expect(page.locator("#plan h2").first).to_contain_text("Test whether downside")
    expect(page.locator("#plan li[data-stage=blocked]")).to_have_count(1)
    # A blocked check can have prerequisites of its own. Preserve their IDs without
    # counting that row twice. Exercise this on a detached copy of the demo plan.
    if width == 1440:
        details = page.evaluate("""() => {
            const p = structuredClone(state.plan);
            p.tasks.find(r => r.status === "blocked").needs = ["03"];
            p.tasks.find(r => r.status === "active").reframe = true;
            const root = document.createElement("section");
            root.innerHTML = planDetails(p);
            const counts = Object.fromEntries([...root.querySelectorAll("[data-count]")].map(el =>
                [el.dataset.count, Number(el.textContent.split("·").pop())]));
            return [counts, root.querySelector('[data-stage="blocked"]').textContent];
        }""")
        assert details[0] == {"open": 2, "waiting": 1, "blocked": 1, "reframe": 1}
        assert "Needs 03" in details[1] and "Blocked" in details[1]
    first = page.locator("#plan summary").first
    first.focus()
    first.press("Enter")
    layout("plan")
    page.locator("#lang").click()
    expect(page.locator("#plan [data-count=waiting]")).to_contain_text("Ждут · 1")
    expect(page.locator("#plan h2").first).to_contain_text("Проверить, улучшает ли доля падений")
    layout("plan-ru")
    page.locator("#lang").click()
    nav("Overview")
    chart = page.locator("[data-plot='hero']")
    chart.focus()
    expect(chart).to_have_attribute("aria-valuenow", "42")
    chart.press("ArrowRight")
    expect(chart).to_have_attribute("aria-valuenow", "43")
    chart.press("ArrowLeft")
    expect(chart.locator(".tip")).to_contain_text("Step")
    chart.press("Escape")
    expect(chart.locator(".tip")).to_be_hidden()
    expect(chart).to_have_attribute("aria-valuenow", "42")
    page.get_by_label("Chart run", exact=True).select_option(label="Defects · adaptive")
    button("Details").click()
    expect(page.get_by_role("dialog")).to_contain_text("0.2430")
    page.get_by_text("Search folds", exact=False).first.click()
    expect(page.get_by_text("Fold scores", exact=True)).to_be_visible()
    layout("detail")
    page.get_by_text("Next checks", exact=True).click()
    button("Open method").click()
    expect(page.get_by_role("heading", name="One-parameter logit scaling")).to_be_visible()
    nav("Overview")
    button("Details").click()
    button("Compare matched runs").click()
    expect(page.get_by_text("Cost frontier", exact=True)).to_be_visible()
    layout("compare")
    nav("Queue")
    expect(page.get_by_text("Execution timeline", exact=True)).to_be_visible()
    layout("queue")
    nav("Runs")
    page.get_by_label("Status", exact=True).select_option("queued")
    expect(page.locator("tbody tr:visible")).to_have_count(4)
    page.get_by_label("Search runs", exact=True).fill("unmatched")
    expect(page.get_by_text("No runs in this view.")).to_be_visible()
    page.get_by_label("Search runs", exact=True).fill("UKgas")
    with page.expect_download() as save:
        button("Export filtered runs as CSV").click()
    with save.value.path().open(encoding="utf-8-sig") as file:
        body = file.read()
        assert "UKgas" in body and "xd6" not in body
    nav("Resources")
    expect(page.get_by_text("Physical RAM")).to_be_visible()
    layout("resources")
    nav("Methods")
    page.get_by_label("Find a method").fill("constructor")
    page.get_by_label("Find a method").fill("queue positoin")
    expect(page.get_by_text("Partial or spelling matches", exact=False)).to_be_visible()
    expect(page.get_by_role("heading", name="Queue position sensitivity")).to_be_visible()
    page.get_by_label("Find a method").fill("queue position")
    expect(page.get_by_role("heading", name="Queue position sensitivity")).to_be_visible()
    page.get_by_label("Domain", exact=True).select_option("Causal")
    expect(page.get_by_text("No matches")).to_be_visible()
    page.get_by_label("Find a method").fill("")
    if button("Open full index").count():
        button("Open full index").click()
        expect(button("Curated only")).to_be_visible(timeout=65000)
        # A catalogue refresh can add other evidence without adding notebooks.
        counter = page.get_by_text(re.compile(r"^\d+ / \d+ · Evidence records"))
        total = int(counter.inner_text().split()[2])
        assert total >= 7000
        page.get_by_label("Source type").select_option("notebook")
        expect(counter).to_have_text(f"414 / {total} · Evidence records")
    layout("methods")
    nav("Studies")
    expect(page.get_by_text("0.38639", exact=True)).to_be_visible(timeout=20000)
    expect(page.get_by_text("0.31343", exact=True)).to_be_visible()
    page.get_by_text("Results by task").click()
    expect(page.get_by_text("calendarDOW", exact=True).last).to_be_visible()
    expect(page.get_by_text("Where did the signal go?", exact=True)).to_be_visible()
    page.locator("#depthCoverage summary").click()
    expect(page.locator("#depthCoverage")).to_contain_text("13694")
    page.locator("[data-plot='book']").focus()
    page.locator("[data-plot='book']").press("ArrowLeft")
    expect(page.locator("[data-plot='book'] .tip")).to_contain_text("ETH")
    page.locator("[data-plot='book']").press("Escape")
    expect(page.get_by_text("Did trade direction help?", exact=True)).to_be_visible()
    page.locator("[data-plot='signed']").scroll_into_view_if_needed()
    expect(page.locator("[data-plot='signed']")).to_be_visible()
    assert page.locator("#tradeCosts .scroll").evaluate("(el) => el.scrollWidth <= el.clientWidth")
    layout("studies")
    archive=page.locator("#archiveArm")
    archive.scroll_into_view_if_needed()
    for arm, counts in [("analogy",["13","4","13"]),("minimal",["15","4","11"]),("evidence",["16","5","9"])]:
        archive.select_option(arm)
        expect(page.locator("#archiveCounts b")).to_have_text(counts)
    expect(page.locator("#archiveStudy .change")).to_have_count(30)
    expect(page.locator("#riskStudy")).to_contain_text("0.47950")
    expect(page.locator("#receiptStudy")).to_contain_text("-0.2875")
    page.locator("#archiveStudy").evaluate("(el) => el.scrollIntoView({block:'start'})")
    layout("archive")
    selector = page.get_by_role("combobox", name="Compare with", exact=True)
    selector.scroll_into_view_if_needed()
    expect(page.locator("#mixCounts b")).to_have_text(["12", "3", "1"])
    selector.select_option("guarded")
    expect(page.locator("#mixCounts b")).to_have_text(["11", "3", "2"])
    expect(page.locator("#deltaPanel .change")).to_have_count(16)
    expect(page.locator("#deltaPanel")).to_contain_text("-26.7%")
    page.get_by_role(
        "heading", name="How much does the selection rule matter?"
    ).scroll_into_view_if_needed()
    page.locator("#selectorPanel").evaluate("(el) => el.scrollIntoView({block:'start'})")
    layout("selection")
    page.get_by_text("Scores by dataset", exact=True).click()
    expect(page.locator("#mixResults")).to_contain_text("new_thyroid")
    selector.select_option("direct")
    expect(page.locator("#mixCounts b")).to_have_text(["12", "3", "1"])
    button("Language").click()
    expect(page.get_by_role("heading", name="Исследования", exact=True)).to_be_visible()
    assert page.locator("#tradeCosts .scroll").evaluate("(el) => el.scrollWidth <= el.clientWidth")
    expect(page.get_by_role("combobox", name="Сравнить с", exact=True)).to_be_attached()
    nav("Обзор")
    page.get_by_label("Запуск на графике", exact=True).select_option(label="Polymarket · activity")
    expect(page.get_by_text("Кривые обучения", exact=True)).to_be_visible()
    layout("ru")
    button("Сменить тему").click()
    expect(page.locator("html")).to_have_attribute("data-theme", "dark")
    layout("dark")
    if not offline:
        button("К мониторингу").click()
        expect(button("Пауза очереди")).to_be_visible()


def main(*, require_queue=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", type=Path)
    parser.add_argument("--engine", choices=["chromium", "firefox", "webkit"], default="chromium")
    parser.add_argument("--port", default=8765, type=int)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--file", type=Path)
    args = parser.parse_args()
    base = args.file.resolve().as_uri() if args.file else f"http://127.0.0.1:{args.port}"
    errors = []
    if args.out:
        args.out.mkdir(exist_ok=True, parents=True)
    with sync_playwright() as pw:
        browser = getattr(pw, args.engine).launch(executable_path=args.browser)
        for width in (1440, 1280, 1024, 768, 390, 320):
            page = browser.new_page(
                viewport=dict(width=width, height=1000), locale="en-US", offline=bool(args.file)
            )
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on(
                "request",
                lambda r: (
                    errors.append("Unexpected request")
                    if not (r.url == base or r.url.startswith(base + "/") or r.url.startswith("blob:"))
                    else None
                ),
            )
            try:
                check(page, base, args.out, width, bool(args.file), require_queue=require_queue)
            except Exception:
                if args.out:
                    page.screenshot(path=args.out / "error.png")
                print(errors[:3], width, flush=True)
                raise
            page.close()
            print(f"{width} px OK", flush=True)
        browser.close()
    assert not errors, errors[:5]


if __name__ == "__main__":
    main()
