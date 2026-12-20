import importlib.util
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from complaint_sorter.baseline import TfidfBaseline
from complaint_sorter.capture import DEFAULT_ID, TFIDF, capture, load_complaint, make_gif, typing_steps
from complaint_sorter.issue_model import IssueRouter
from test_app import ISSUES, LABELS, RAW_ISSUES, TEXTS


def test_default_complaint_is_the_real_test_window_one():
    row = load_complaint(DEFAULT_ID)
    assert row["date_received"] == "2023-10-01"  # first day of the test window
    assert row["product"] == "Debt collection" and row["issue"] == "Attempts to collect debt not owed"
    assert row["narrative"].startswith("Dont know know who they are. Never had a debt with XXXX XXXX.")


def test_load_complaint_refuses_train_window_and_missing_ids(tmp_path):
    path = tmp_path / "c.csv"
    pd.DataFrame({"complaint_id": [1, 2, 3], "date_received": ["2023-06-30", "2024-02-09", "2024-02-10"],
                  "product": ["Mortgage"] * 3, "issue": ["x"] * 3,
                  "narrative": ["late fee", "escrow shortage", "too new"]}).to_csv(path, index=False)
    assert load_complaint(2, path)["narrative"] == "escrow shortage"  # last day of the test window is in
    with pytest.raises(ValueError, match="outside the test window"):
        load_complaint(1, path)  # last train day, the model saw it
    with pytest.raises(ValueError, match="outside the test window"):
        load_complaint(3, path)  # one day after the mirror ends
    with pytest.raises(ValueError, match="not in"):
        load_complaint(99, path)


def test_typing_steps_grow_by_whole_words_and_end_on_the_text():
    text = "never had a debt with them"
    steps = typing_steps(text, 3)
    assert steps == ["never had", "never had a debt", "never had a debt with them"]  # 6 words, 2 per step
    assert typing_steps(text, 1) == [text]
    assert typing_steps("one two", 10) == ["one", "one two"]  # more steps than words collapses to one per word
    with pytest.raises(ValueError):
        typing_steps(text, 0)


def test_make_gif_keeps_frames_durations_and_pads_to_the_tallest(tmp_path):
    frames = [Image.new("RGB", (400, 200), "red"), Image.new("RGB", (400, 300), "blue"),
              Image.new("RGB", (800, 400), "green")]
    out = make_gif(frames, [100, 200, 3000], tmp_path / "a" / "x.gif", width=200)
    with Image.open(out) as gif:
        assert gif.n_frames == 3
        assert gif.size == (200, 150)  # 400x300 scaled to width 200 is the tallest
        assert gif.info["loop"] == 0
        got = []
        for i in range(3):
            gif.seek(i)
            got.append(gif.info["duration"])
            if i == 0:
                assert gif.convert("RGB").getpixel((100, 140)) == (255, 255, 255)  # red frame is 100 tall, white padding below
        assert got == [100, 200, 3000]
    with pytest.raises(ValueError):
        make_gif(frames, [100], tmp_path / "y.gif")


def browser_ready() -> bool:
    """playwright is optional, the browser test runs only where it and its chromium are installed"""
    if importlib.util.find_spec("playwright") is None:
        return False
    from playwright.sync_api import sync_playwright
    try:
        with sync_playwright() as p:
            p.chromium.launch().close()
    except Exception:
        return False
    return True


@pytest.mark.skipif(not browser_ready(), reason="needs pip install playwright and playwright install chromium")
def test_capture_against_the_running_app(tmp_path):
    model, issues = tmp_path / "m.joblib", tmp_path / "i.joblib"
    TfidfBaseline(alpha=0.1).fit(TEXTS, LABELS).save(model)  # same nine synthetic rows as the app tests
    IssueRouter(alpha=0.1).fit(TEXTS, LABELS, ISSUES, RAW_ISSUES).save(issues)
    env = {"COMPLAINT_SORTER_MODEL": str(model), "COMPLAINT_SORTER_ISSUE_MODEL": str(issues),
           "COMPLAINT_SORTER_BERT_MODEL": str(tmp_path / "no_bert")}
    png, gif = tmp_path / "s.png", tmp_path / "c.gif"
    res = capture("a debt collector keeps calling me", png, gif, [TFIDF], env=env, steps=2, timeout_ms=60_000)
    assert res["frames"] == 4  # empty page, two typing frames, the answer
    with Image.open(png) as im:
        assert im.width == 900 and im.height >= 1000  # full page is at least the viewport
    with Image.open(gif) as im:
        assert im.n_frames == 4 and im.width == 800
