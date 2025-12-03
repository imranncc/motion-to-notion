"""Optional Chrome walkthrough on an isolated, offline page."""
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright

from device import document, playback, trained


def check():
    model = trained()
    data = playback(model)
    with TemporaryDirectory() as tmp, sync_playwright() as pw:
        path = Path(tmp) / "replay.html"
        path.write_text(document(model), encoding="utf-8")
        browser = pw.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(offline=True)
        page.set_default_timeout(3000)
        errors = []
        page.on("pageerror", lambda err: errors.append(str(err)))
        page.on("request", lambda req: errors.append(req.url)
                if req.url.startswith(("http:", "https:")) else None)
        for width in (390, 1280):
            page.set_viewport_size({"width": width, "height": 840})
            page.goto(path.as_uri())
            assert page.locator("#pair option").count() == 12
            for pair, frames in data["switches"].items():
                page.select_option("#pair", pair)
                page.click("#reset")
                assert page.input_value("#step") == "5"
                assert "Mixed window" in page.inner_text("#note")
                assert "320–447" in page.inner_text("#clock")
                page.press("#step", "Home")
                assert page.is_disabled("#prev")
                for index in (0, 10):
                    if index:
                        page.press("#step", "End")
                    for key in ("expected", "raw", "filtered"):
                        assert page.inner_text("#" + key) == data["lights"][frames[index][key]][0]
                assert page.is_disabled("#next")
                assert page.evaluate("document.body.scrollWidth <= innerWidth")
            print(width, "12 switches passed")
        browser.close()
        assert not errors, errors


if __name__ == "__main__":
    check()
