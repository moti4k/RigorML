"""Regression test on a throwaway queue. No live worker, user data or network services."""

from pathlib import Path
import re
import sys
import tempfile

from playwright.sync_api import expect, sync_playwright

from ml_system.studio import runtime
from .portable import serve


def check(home, port, browser, width, screenshots):
    page = browser.new_page(viewport=dict(width=width, height=920), locale="en-US")
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto(f"http://127.0.0.1:{port}")
    if width <= 1030:
        page.locator("#mobile").click()
    page.get_by_role("navigation").get_by_role("button", name=re.compile("^Queue")).click()
    group = page.get_by_role("group", name="Search depth · Handwritten digits")
    expect(group.get_by_role("button", name="Card")).to_have_attribute("aria-pressed", "true")
    for mode in ("Fast", "Quality"):
        button = group.get_by_role("button", name=mode)
        button.press("Enter")
        expect(button).to_have_attribute("aria-pressed", "true")
        job = next(j for j in runtime.snapshot(home)["jobs"] if j["label"] == "Handwritten digits")
        assert job["held"] and job["effort"]["mode"] == mode.lower()
    expect(page.get_by_text("Up to 3 fold workers", exact=False)).to_be_visible()
    page.get_by_role("button", name="Language").click()
    controls = page.get_by_role("group", name="Глубина поиска · Handwritten digits")
    expect(controls.get_by_role("button", name="Качество")).to_have_attribute("aria-pressed", "true")
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    if screenshots:
        page.screenshot(path=screenshots / f"depth-{width}.png", full_page=True)
    controls.get_by_role("button", name="По карточке").click()
    expect(controls.get_by_role("button", name="По карточке")).to_have_attribute("aria-pressed", "true")
    page.close()
    assert not errors, errors


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder, sync_playwright() as pw:
        home = runtime.dbdir(Path(folder) / "depth")
        data = home / "placeholder.csv"
        data.write_text("digit,pixel\n0,1\n")
        for label, card, effort in (("Handwritten digits", "research/digits", "card"),
                                    ("BTC · depth", "auto/market", "quality")):
            runtime.register(home, label, runtime.request(3, 5), csv=data, hold=True,
                             card=runtime.ROOT / f"examples/{card}.json", automatic=True, effort=effort)
        browser = pw.chromium.launch()
        with serve(home, True) as port:
            for width in (1440, 390, 320):
                check(home, port, browser, width, Path(sys.argv[1]) if len(sys.argv) > 1 else None)
                print(width, "OK")
        browser.close()
