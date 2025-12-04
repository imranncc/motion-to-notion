from pathlib import Path
from tempfile import TemporaryDirectory
from playwright.sync_api import sync_playwright
from compare_effort import report
from effort_report import page


def check():
    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        path = Path(tmp) / "comparison.html"
        path.write_text(page())
        browser = pw.chromium.launch(channel="chrome", headless=True)
        tab = browser.new_page(offline=True)
        errors = []
        tab.on("pageerror", lambda exc: errors.append(str(exc)))
        tab.goto(path.as_uri())
        for width in (375, 1280):
            tab.set_viewport_size({"width": width, "height": 820})
            for signal, rows in report().items():
                tab.select_option("select", signal)
                cards = tab.locator("article")
                assert cards.count() == len(rows)
                for index, (name, row) in enumerate(rows.items()):
                    card = cards.nth(index)
                    assert card.locator("h2").inner_text() == name
                    fn, tp = row["counts"][1]
                    assert card.locator("strong").inner_text() == f"{fn} of {fn+tp} missed"
                    assert card.locator("dd").nth(2).inner_text() == str(row["counts"][0][1])
                assert tab.evaluate("document.body.scrollWidth <= innerWidth")
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    check()
