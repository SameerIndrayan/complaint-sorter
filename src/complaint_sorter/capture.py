"""screenshot and gif of the real chat page: start streamlit, paste a test window complaint in a headless browser, save docs/ images"""

from __future__ import annotations

import argparse
import io
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

from complaint_sorter.split import WINDOWS

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "app" / "streamlit_app.py"
DEFAULT_DATA = ROOT / "data" / "extract" / "complaints_sample.csv.gz"
DEFAULT_ID = 7625159  # debt collection from 2023-10-01, the same one the readme chat page section walks through
TFIDF, BERT = "TF-IDF (linear SVM)", "Small BERT (4 layers)"  # radio labels on the page
TEST = WINDOWS[-1]


def load_complaint(complaint_id: int, data: str | Path = DEFAULT_DATA) -> dict:
    """one complaint from the extract, it has to be in the test window so the models never saw it"""
    df = pd.read_csv(data, dtype={"complaint_id": "int64"}, keep_default_na=False, na_values=[""])
    rows = df[df["complaint_id"] == complaint_id]
    if rows.empty:
        raise ValueError(f"complaint {complaint_id} is not in {data}")
    row = rows.iloc[0].to_dict()
    day = str(row["date_received"])[:10]
    if not TEST.start <= day <= TEST.end:  # iso strings compare like dates
        raise ValueError(f"complaint {complaint_id} is from {day}, outside the test window {TEST.start} to {TEST.end}")
    if not isinstance(row["narrative"], str) or not row["narrative"].strip():
        raise ValueError(f"complaint {complaint_id} has no narrative")
    return row


def typing_steps(text: str, n: int) -> list[str]:
    """n growing prefixes of text cut at word ends, the last one is the whole text, used as gif frames while it is typed"""
    if n < 1:
        raise ValueError("n must be at least 1")
    ends = [i for i, ch in enumerate(text) if ch == " "] + [len(text)]  # cut only after whole words
    picks = sorted({ends[min(len(ends) - 1, max(0, round((k + 1) * len(ends) / n) - 1))] for k in range(n)})  # set drops repeats when n is more than the words
    return [text[:e] for e in picks]


def make_gif(frames: list, durations: list[int], out: str | Path, width: int = 800) -> Path:
    """pillow images to one looping gif, every frame scaled to the same width, durations in ms"""
    from PIL import Image

    if not frames or len(frames) != len(durations):
        raise ValueError("need one duration per frame and at least one frame")
    scaled = []
    for im in frames:
        h = round(im.height * width / im.width)  # keep the aspect ratio
        scaled.append(im.convert("RGB").resize((width, h), Image.LANCZOS))
    height = max(im.height for im in scaled)  # pages grow as answers come in, pad to the tallest
    padded = []
    for im in scaled:
        canvas = Image.new("RGB", (width, height), "white")  # streamlit light theme is white
        canvas.paste(im, (0, 0))
        padded.append(canvas.quantize(colors=128, method=Image.Quantize.MEDIANCUT))  # few colours keeps the file small
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    padded[0].save(out, save_all=True, append_images=padded[1:], duration=durations, loop=0, optimize=True)
    return out


def free_port() -> int:
    """a port nothing listens on right now"""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_app(port: int, env: dict | None = None) -> subprocess.Popen:
    """streamlit in the background on port, headless so it does not open a browser tab"""
    cmd = [sys.executable, "-m", "streamlit", "run", str(APP), "--server.headless", "true",
           "--server.port", str(port), "--server.address", "127.0.0.1", "--browser.gatherUsageStats", "false",
           "--client.toolbarMode", "viewer"]  # viewer mode hides the deploy button
    return subprocess.Popen(cmd, cwd=ROOT, env={**os.environ, **(env or {})},
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def wait_healthy(url: str, proc: subprocess.Popen, timeout: float = 60) -> None:
    """poll the streamlit health endpoint until it answers ok"""
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"streamlit exited with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"{url}/_stcore/health", timeout=2) as r:
                if r.status == 200:
                    return
        except OSError:
            pass  # not up yet
        time.sleep(0.5)
    raise TimeoutError(f"streamlit did not come up at {url} in {timeout} s")


def shot(page, full: bool = False):
    """current page as a pillow image"""
    from PIL import Image
    return Image.open(io.BytesIO(page.screenshot(full_page=full)))


def ask(page, text: str, model: str, frames: list, durations: list, steps: int, timeout_ms: int) -> None:
    """pick the model, type the complaint a few words at a time with a frame each, send it and wait for the answer"""
    page.get_by_text(model, exact=True).click()  # the radio label
    page.wait_for_timeout(500)  # rerun after the radio click
    box = page.get_by_test_id("stChatInputTextArea")
    for prefix in typing_steps(text, steps):
        box.fill(prefix)
        frames.append(shot(page))
        durations.append(250)
    box.press("Enter")
    answers = page.get_by_text(f"Product from {model}", exact=True)
    answers.last.wait_for(timeout=timeout_ms)  # caption under every answer
    page.wait_for_timeout(800)  # let the tables finish drawing
    answers.last.scroll_into_view_if_needed()
    page.mouse.wheel(0, 2000)  # chat input is pinned at the bottom, scroll so the whole answer shows
    page.wait_for_timeout(300)
    frames.append(shot(page))
    durations.append(3000)  # hold on the answer


def capture(text: str, png: str | Path, gif: str | Path | None, models: list[str], env: dict | None = None,
            width: int = 900, height: int = 1000, steps: int = 6, timeout_ms: int = 120_000) -> dict:
    """run the app, ask each model in turn, save a full page png after the first answer and a gif of the whole session"""
    from playwright.sync_api import sync_playwright

    port = free_port()
    url = f"http://127.0.0.1:{port}"
    proc = start_app(port, env)
    frames, durations = [], []
    try:
        wait_healthy(url, proc)
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=1)
            page.goto(url)
            page.get_by_test_id("stChatInputTextArea").wait_for(timeout=timeout_ms)  # first load imports the models
            frames.append(shot(page))
            durations.append(1200)
            for i, model in enumerate(models):
                ask(page, text, model, frames, durations, steps, timeout_ms)
                if i == 0:  # png is the first answer, the gif carries the rest
                    Path(png).parent.mkdir(parents=True, exist_ok=True)
                    shot(page, full=True).save(png)
            browser.close()
    finally:
        proc.terminate()
        proc.wait(timeout=10)
    if gif:
        make_gif(frames, durations, gif, width=min(width, 800))
    return {"frames": len(frames), "png": str(png), "gif": str(gif) if gif else None}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--complaint-id", type=int, default=DEFAULT_ID, help="test window complaint from the extract")
    ap.add_argument("--data", default=str(DEFAULT_DATA))
    ap.add_argument("--png", default="docs/screenshot_chat.png")
    ap.add_argument("--gif", default="docs/chat.gif", help="empty string to skip the gif")
    ap.add_argument("--models", nargs="+", default=["tfidf", "bert"], choices=["tfidf", "bert"],
                    help="asked in this order, the png shows the first")
    args = ap.parse_args(argv)
    row = load_complaint(args.complaint_id, args.data)
    labels = [TFIDF if m == "tfidf" else BERT for m in args.models]
    print(f"complaint {row['complaint_id']} from {row['date_received']}, filed as {row['product']} / {row['issue']}")
    res = capture(row["narrative"], args.png, args.gif or None, labels)
    print(f"saved {res['png']} and {res['gif']} from {res['frames']} frames")


if __name__ == "__main__":
    main()
