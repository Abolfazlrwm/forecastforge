"""Capture the interactive demo's animated walkthrough as a GIF.

Drives the built documentation site's demo page through its interactions —
scrubbing the fold slider, switching models, flipping between the forecast
view and the per-step error view — and screenshots every distinct visual
state. The states are assembled into a looping, palette-optimized GIF with
Pillow; no video encoder is involved.

Prerequisites (maintainer machine):
    pip install playwright pillow
    playwright install chromium
    mkdocs build --strict --site-dir /tmp/site-cast   # or any site dir

Usage::

    mkdocs build --strict --site-dir /tmp/site-cast
    python scripts/demo_screencast.py --site-dir /tmp/site-cast \
        --output docs/assets/demo_screencast.gif

The committed GIF must stay reproducible in *content*: it shows only the
committed demo page's own interactions, driven by the same public controls
a visitor uses, so regenerating after a demo-page change is one command.
"""

from __future__ import annotations

import argparse
import http.server
import socketserver
import sys
import threading
from collections.abc import Sequence
from pathlib import Path

from PIL import Image
from playwright.sync_api import Locator, Page, sync_playwright

__all__ = ["assemble_gif", "capture_frames", "main"]

# Viewport for the capture; the GIF crops to the demo card itself.
VIEWPORT = {"width": 1180, "height": 780}
# Render at 2x for crisp text, then downscale.
SCALE = 2
# Final GIF width in device pixels.
TARGET_WIDTH = 780


def _start_server(site_dir: Path, port: int) -> tuple[socketserver.TCPServer, threading.Thread]:
    """Serve ``site_dir`` over HTTP in a daemon thread and return the server.

    The demo page needs no network itself, but the Material theme's assets
    resolve reliably over HTTP and Playwright's networkidle wait expects
    them to load.

    Args:
        site_dir: The built MkDocs site directory.
        port: Local port to bind.

    Returns:
        The server (call ``shutdown()`` when done) and its thread.
    """

    class _Handler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, directory=str(site_dir), **kwargs)  # type: ignore[arg-type]

        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            """Silence request logging; the capture is the output."""

    server = socketserver.ThreadingTCPServer(("127.0.0.1", port), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def _select(page: Page, selector: str) -> Locator:
    """Return the page's single match for ``selector``."""
    return page.locator(selector)


def _set_fold(page: Page, value: int) -> None:
    """Move the fold slider to ``value`` and notify the page."""
    page.eval_on_selector(
        "#ff-fold",
        "((el, v) => { el.value = String(v); el.dispatchEvent(new Event('input')); })",
        arg=value,
    )


def _click_button(page: Page, selector: str) -> None:
    """Click one of the demo's controls."""
    _select(page, selector).click()


def capture_frames(
    page: Page,
    *,
    url_path: str = "/demo/",
    settle_ms: int = 120,
) -> tuple[list[Image.Image], list[int]]:
    """Drive the demo through its interactions and screenshot every state.

    Args:
        page: A Playwright page already sized for the capture.
        url_path: The demo page's path on the local server.
        settle_ms: Milliseconds to let the DOM settle before a screenshot.

    Returns:
        The frames (RGB, downscaled to ``TARGET_WIDTH``) and each frame's
        duration in milliseconds — one entry per frame.
    """
    page.goto(url_path)
    page.wait_for_selector("#ff-chart svg")
    page.wait_for_timeout(settle_ms * 2)

    # Clip to the demo card, from its top edge to the bottom of the caption:
    # controls + chart + caption, without the metrics table's full height.
    demo_box = _select(page, ".ff-demo").bounding_box()
    caption_box = _select(page, ".ff-caption").bounding_box()
    if demo_box is None or caption_box is None:
        raise RuntimeError("the demo card or its caption did not render")
    clip = {
        "x": demo_box["x"],
        "y": demo_box["y"],
        "width": demo_box["width"],
        "height": caption_box["y"] + caption_box["height"] - demo_box["y"] + 8,
    }

    frames: list[Image.Image] = []
    durations: list[int] = []

    def snap(duration_ms: int) -> None:
        page.wait_for_timeout(settle_ms)
        png = page.screenshot(clip=clip)
        import io  # noqa: PLC0415 - local to the capture closure

        image = Image.open(io.BytesIO(png)).convert("RGB")
        ratio = TARGET_WIDTH / image.width
        image = image.resize((TARGET_WIDTH, round(image.height * ratio)), Image.LANCZOS)
        frames.append(image)
        durations.append(duration_ms)

    def hold(frames_count: int, duration_ms: int) -> None:
        # A hold is one visual state shown longer: repeat the frame with a
        # per-frame duration so the loop timing stays exact.
        for _ in range(frames_count):
            snap(duration_ms)

    # 1. opening state: fold 0, naive, forecast view
    hold(4, 420)
    # 2. scrub the fold slider across the whole backtest
    for fold in range(1, 12):
        _set_fold(page, fold)
        snap(190)
    # 3. brief pause on the last fold
    hold(2, 420)
    # 4. switch models: drift, then ets
    _click_button(page, "#ff-view-forecast")
    models = _select(page, "#ff-models .ff-model")
    models.nth(3).click()  # drift
    snap(420)
    models.nth(4).click()  # ets
    hold(2, 420)
    # 5. per-step error view
    _click_button(page, "#ff-view-error")
    hold(4, 420)
    # 6. switch the model inside the error view
    models.nth(1).click()  # seasonal_naive
    hold(2, 420)
    # 7. back to the forecast view with the baseline model, reset the loop
    _click_button(page, "#ff-view-forecast")
    models.nth(0).click()  # naive
    _set_fold(page, 0)
    hold(3, 460)

    return frames, durations


def assemble_gif(
    frames: Sequence[Image.Image],
    durations: Sequence[int],
    output: Path,
) -> Path:
    """Quantize the frames and write the looping GIF.

    Args:
        frames: RGB frames, all the same size.
        durations: Per-frame durations in milliseconds.
        output: Destination GIF path.

    Returns:
        ``output``, for chaining.
    """
    if len(frames) != len(durations):
        raise ValueError("frames and durations must pair up")
    palette_frames = [
        frame.quantize(colors=256, method=Image.MEDIANCUT, dither=Image.FLOYDSTEINBERG)
        for frame in frames
    ]
    output.parent.mkdir(parents=True, exist_ok=True)
    palette_frames[0].save(
        output,
        save_all=True,
        append_images=palette_frames[1:],
        duration=list(durations),
        loop=0,
        optimize=True,
        disposal=2,
    )
    return output


def main(argv: Sequence[str] | None = None) -> int:
    """Capture the demo walkthrough and write the GIF.

    Args:
        argv: Command-line arguments, defaulting to ``sys.argv[1:]``.

    Returns:
        ``0`` on success.
    """
    parser = argparse.ArgumentParser(
        prog="python scripts/demo_screencast.py",
        description="Capture the interactive demo's walkthrough as a GIF.",
    )
    parser.add_argument(
        "--site-dir",
        type=Path,
        default=None,
        help="built MkDocs site directory (required unless --url is given)",
    )
    parser.add_argument("--output", type=Path, default=Path("docs/assets/demo_screencast.gif"))
    parser.add_argument("--port", type=int, default=8923)
    arguments = parser.parse_args(argv)
    if arguments.site_dir is None:
        raise SystemExit("--site-dir is required: point it at a built MkDocs site")

    server, _thread = _start_server(arguments.site_dir.resolve(), arguments.port)
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            page = browser.new_page(
                viewport=VIEWPORT,
                device_scale_factor=SCALE,
            )
            frames, durations = capture_frames(
                page, url_path=f"http://127.0.0.1:{arguments.port}/demo/"
            )
            browser.close()
    finally:
        server.shutdown()

    gif = assemble_gif(frames, durations, arguments.output)
    size_kb = gif.stat().st_size // 1024
    sys.stdout.write(f"wrote {gif}: {len(frames)} frames, {size_kb} KB\n")
    return 0


if __name__ == "__main__":
    main()
