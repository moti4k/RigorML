"""Run against a disposable Studio --work instance with at least one completed demo."""

import argparse
from pathlib import Path
from playwright.sync_api import sync_playwright, expect


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--browser", type=Path)
    parser.add_argument("--port", default=8765, type=int)
    parser.add_argument("--out", type=Path)
    a = parser.parse_args()
    base = f"http://127.0.0.1:{a.port}"
    errors = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(executable_path=a.browser)
        for width in (1280, 768, 390, 320):
            page = browser.new_page(viewport=dict(width=width, height=906), locale="en-US")
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.on(
                "request",
                lambda req: (
                    errors.append("Unexpected request") if not req.url.startswith(base + "/") else None
                ),
            )
            button = lambda label: page.get_by_role("button", name=label, exact=True)

            def layout():
                assert page.evaluate("document.body.scrollWidth <= window.innerWidth"), width

            page.goto(base)
            expect(page.get_by_text("Live", exact=True)).to_be_visible()
            page.get_by_role("button", name="Manufacturing · synthetic").first.click()
            expect(page.get_by_text("0.2430", exact=True).first).to_be_visible()
            layout()
            button("Pause queue").click()
            expect(button("Resume queue")).to_be_visible()
            button("Resume queue").click()
            expect(button("Pause queue")).to_be_visible()
            if a.out:
                page.screenshot(path=a.out / f"studio-{width}.png")
            page.get_by_label("Status", exact=True).select_option("queued")
            expect(page.get_by_text("No runs in this view.")).to_be_visible()
            page.get_by_label("Status", exact=True).select_option("")
            page.get_by_text("Search folds", exact=False).first.click()
            expect(page.get_by_text("Fold scores")).to_be_visible()
            button("Resources").click()
            expect(page.get_by_text("Physical RAM")).to_be_visible()
            layout()
            button("Methods").click()
            page.get_by_role("searchbox").fill("queue position")
            expect(page.get_by_role("heading", name="Queue position sensitivity")).to_be_visible()
            layout()
            page.get_by_label("Domain", exact=True).select_option("Causal")
            expect(page.get_by_text("No matches")).to_be_visible()
            button("Studies").click()
            expect(page.get_by_text("0.31343", exact=True)).to_be_visible()
            page.get_by_text("Results by task").click()
            expect(page.get_by_text("calendarDOW", exact=True)).to_be_visible()
            layout()
            button("Language").click()
            expect(page.get_by_role("heading", name="Результаты опытов")).to_be_visible()
            layout()
            button("Запуски").click()
            expect(page.get_by_role("heading", name="Мониторинг запусков")).to_be_visible()
            layout()
            if a.out:
                page.screenshot(path=a.out / f"studio-ru-{width}.png")
            page.close()
            print(f"{width} px OK", flush=True)
        browser.close()
    assert not errors, errors


if __name__ == "__main__":
    main()
