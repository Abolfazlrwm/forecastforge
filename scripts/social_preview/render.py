"""Render the ForecastForge social preview card (1280x640 PNG).

The card is the repository's share image: the branded 1280x640 PNG that
GitHub shows when the repository is linked on social media and in chat
previews. Layout and copy live in ``card.html`` next to this script; the
render is a headless-browser screenshot, the same technique as
``scripts/demo_screencast.py`` (Playwright + Chromium, no image editor).

The output is written to ``docs/assets/social-preview.png`` and committed,
so the card is regenerable but never stale. Uploading it to GitHub is a
one-time, owner-only UI step (Settings -> General -> Social preview); the
REST API does not accept social-preview uploads, so the step is documented
in the changelog entry rather than automated.

Run from a checkout with Playwright's Chromium installed:

    python scripts/social_preview/render.py
"""

from __future__ import annotations

import pathlib
import sys

from playwright.sync_api import sync_playwright

HERE = pathlib.Path(__file__).parent
OUT = HERE.parent.parent / "docs" / "assets" / "social-preview.png"


def main() -> int:
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 640}, device_scale_factor=1)
        page.goto((HERE / "card.html").as_uri())
        page.wait_for_timeout(400)
        page.screenshot(path=str(OUT))
        browser.close()
    size_kb = OUT.stat().st_size // 1024
    sys.stdout.write(f"wrote {OUT}: {size_kb} KB\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
