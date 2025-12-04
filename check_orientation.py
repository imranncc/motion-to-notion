"""Verify both tables for every control combination in Chrome."""
from pathlib import Path
from tempfile import TemporaryDirectory
from playwright.sync_api import sync_playwright
from orientation import page
from decision import report


def check():
    reference = report()
    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        path = Path(tmp) / "orientation.html"
        path.write_text(page(), encoding="utf-8")
        browser = pw.chromium.launch(channel="chrome", headless=True)
        tab = browser.new_page(offline=True)
        errors = []
        tab.on("pageerror", lambda error: errors.append(str(error)))
        tab.on("request", lambda req: errors.append(req.url)
               if req.url.startswith(("http:", "https:")) else None)
        tab.set_default_timeout(3000)
        for width in (390, 1280):
            tab.set_viewport_size({"width": width, "height": 900})
            tab.goto(path.as_uri())
            for key, cohort in reference.items():
                tab.select_option("#set", key)
                for row in cohort["rows"]:
                    tab.select_option("#pitch", str(row["pitch"]))
                    tab.select_option("#strength", f'{row["factor"]:g}')
                    for selector, field in (("#left", "counts"), ("#right", "candidate")):
                        cells = tab.locator(selector + " td").all_text_contents()
                        assert list(map(int, cells)) == sum(row[field], [])
                    assert tab.evaluate("document.body.scrollWidth <= innerWidth")
            tab.press("#tie", "Enter")
            assert "Sitting +20 / Walking -20" in tab.inner_text("#summary")
            print(width, "32 conditions passed")
        browser.close()
        assert not errors, errors


if __name__ == "__main__":
    check()
