"""Browser check of tool/review.html (not part of pytest; needs playwright and a Chromium):

    python tests/browser/check_review_tool.py tool/review.html <pack_dir> <chromium_executable>

<pack_dir> comes from `python -m eus.review_pack ... --reference` (use a run on training images, never test images).
Checks: decisions and undo are recorded, the reference outline is drawn, a reader name is required, and the page
makes no network request. CSP is bypassed for the harness only (the page CSP blocks script evaluation).
"""

import json
import sys

from playwright.sync_api import sync_playwright

COUNT_GREEN = """(() => {
  const c = document.getElementById('overlay');
  const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
  let g = 0;
  for (let i = 0; i < d.length; i += 4) if (d[i + 1] === 224 && d[i + 3] === 255) g++;
  return g;
})()"""


def main(tool: str, pack: str, exe: str) -> None:
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=exe)
        page = browser.new_context(accept_downloads=True, bypass_csp=True).new_page()
        errors, requests = [], []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.on("request", lambda r: None if r.url.startswith(("file:", "blob:", "data:")) else requests.append(r.url))
        page.on("dialog", lambda d: (errors.append("dialog: " + d.message), d.accept()))
        page.goto("file://" + tool)
        page.set_input_files("#folder", pack)
        page.wait_for_function(
            "window.__review.st.items.length > 0 && window.__review.st.items.every(i => i.image_sha256)"
        )
        n = page.evaluate("window.__review.st.items.length")
        page.press("body", "1")  # no reader yet: an alert, nothing recorded
        page.fill("#reader", "HE")
        page.click("#view")
        for key in ("1", "3", "4", "z", "r"):
            page.keyboard.press(key)
            page.wait_for_timeout(300)
        green = page.evaluate(COUNT_GREEN)
        with page.expect_download() as dl:
            page.click("#export")
        rec = json.loads(open(dl.value.path()).read())
        browser.close()
    statuses = [i["status"] for i in rec["items"]]
    print("items", n, "statuses", statuses, "log entries", len(rec["change_log"]))
    print("reference outline pixels", green, "page errors/dialogs", errors, "network requests", requests)
    assert statuses[:3] == ["accepted", "rejected", "pending"], statuses  # third decision undone
    assert any(a.get("undo") for a in rec["change_log"]) and green > 0 and not requests
    assert errors == ["dialog: Enter a reader name or initials first."], errors


if __name__ == "__main__":
    main(*sys.argv[1:4])
