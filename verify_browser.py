"""Verify the real sample workflow in a running local Chrome or Edge browser."""
import argparse

from playwright.sync_api import expect, sync_playwright

from pipeline import DATA, SAMPLE


def main():
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("--channel", default="chrome", choices=["chrome", "msedge"])
    options.add_argument("--url", default="http://127.0.0.1:8765")
    args = options.parse_args()
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel=args.channel)
        page = browser.new_page()
        page.goto(args.url)
        page.wait_for_function("document.querySelector('.room img').naturalWidth > 0")
        page.get_by_role("button", name="Use UCD sample").press("Enter")
        expect(page.locator("#source")).to_contain_text("demonstration sample used in training")
        pending = []
        page.route("**/api/analyze", lambda route: pending.append(route), times=1)
        page.get_by_role("button", name="Analyze recording").click()
        expect(page.locator("#waveform")).to_be_visible()
        expect(page.get_by_role("status")).to_have_text("Analyzing recording\u2026")
        expect(page.locator(".room")).to_be_hidden()
        expect(page.locator("#analyze")).to_be_disabled()
        page.wait_for_timeout(800)
        expect(page.locator("#waveform")).to_be_visible()
        assert len(pending) == 1
        assert page.locator("#waveform span").evaluate("(el) => getComputedStyle(el).animationName") == "trace-sweep"
        page.emulate_media(reduced_motion="reduce")
        assert page.locator("#waveform span").evaluate("(el) => getComputedStyle(el).animationName") == "none"
        pending[0].continue_()
        expect(page.get_by_role("heading", name="Research prediction")).to_be_visible(timeout=120_000)
        expect(page.get_by_role("status")).to_have_text("Analysis complete.")
        expect(page.locator("#waveform")).to_be_hidden()
        expect(page.locator("#duration")).to_have_text("6 h 14 min 30 s")
        expect(page.locator("#channel-count")).to_have_text("14 detected channels")
        print("Model", page.locator("#result-model").inner_text())
        score = page.locator("#score").inner_text().rsplit(" ", 1)[-1]
        print("Sample", page.locator("#group").inner_text(), "positive-class score", score)
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth === innerWidth")
        assert page.locator("#analysis").bounding_box()["y"] > page.locator("#study").bounding_box()["y"]
        with page.expect_file_chooser() as chooser:
            page.get_by_role("button", name="Browse files").press("Enter")
        chooser.value.set_files(DATA / (SAMPLE + ".rec"))
        expect(page.get_by_role("status")).to_have_text("Recording is ready to analyze.")
        expect(page.locator("#source")).to_have_text(SAMPLE + ".rec")
        expect(page.locator("#result")).to_be_hidden()
        page.get_by_role("button", name="Analyze recording").click()
        expect(page.get_by_role("status")).to_have_text("Analysis complete.", timeout=120_000)
        page.locator("#file").set_input_files(DATA / (SAMPLE + "_lifecard.edf"))
        expect(page.get_by_role("status")).to_contain_text("A full sleep study is required. Missing channels:")
        expect(page.get_by_role("button", name="Analyze recording")).to_be_disabled()
        print("ECG-only upload", page.get_by_role("status").inner_text())
        page.locator("#file").set_input_files(
            {"name": "unreadable.rec", "mimeType": "application/octet-stream", "buffer": b"unreadable"}
        )
        expect(page.get_by_role("status")).to_contain_text("could not be read")
        print("Unreadable upload", page.get_by_role("status").inner_text())
        browser.close()


if __name__ == "__main__":
    main()

