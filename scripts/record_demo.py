"""Record a scripted demo of the HyPath-KG console with Playwright (<=60 s)."""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8011")
    ap.add_argument("--out_dir", default=str(ROOT / "video" / "raw"))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        ctx = browser.new_context(
            viewport={"width": 1440, "height": 900},
            record_video_dir=str(out_dir),
            record_video_size={"width": 1440, "height": 900},
            device_scale_factor=1,
        )
        page = ctx.new_page()
        t0 = time.monotonic()

        def at(t):
            delay = t0 + t - time.monotonic()
            if delay > 0:
                time.sleep(delay)

        page.goto(args.url, wait_until="domcontentloaded")
        page.wait_for_selector(".example-btn", timeout=20000)
        # initial 1-hop example auto-runs; wait for its answer
        try:
            page.wait_for_selector(".answer-list .answer-chip", timeout=12000)
        except Exception:
            pass

        # 18.3s: 3-hop example
        at(18.3)
        page.locator(".example-btn").nth(1).click()
        # 29.5s: inspect candidate #2, then back at 31.8s
        at(29.5)
        page.locator(".cand-row").nth(1).click()
        at(31.8)
        page.locator("#backFinal").click()
        # 33.6s: unanswerable masked example (full system -> abstain)
        at(33.6)
        page.locator(".example-btn").nth(2).click()
        # 42.4s: switch to search-only mode (hallucination)
        at(42.4)
        page.locator('#modeSeg button[data-mode="hybrid"]').click()
        # 46.7s: switch back to full system (abstain again)
        at(46.7)
        page.locator('#modeSeg button[data-mode="full"]').click()
        # 52.0s: final 3-hop example for closing shot
        at(52.0)
        page.locator(".example-btn").nth(1).click()
        at(57.4)
        ctx.close()
        browser.close()

    vids = sorted(out_dir.glob("*.webm"))
    print("recorded:", vids[-1] if vids else "NONE", vids[-1].stat().st_size if vids else 0)


if __name__ == "__main__":
    main()
