import json

import numpy as np
import pytest

from complaint_sorter.confusion_figure import cell_text, main, plot_confusion, row_normalise, top_swaps

LABELS = ["a", "b", "c"]
CM = [[3, 1, 1],  # same 12 row matrix as test_evaluate, true a: 5 rows
      [1, 3, 0],  # true b: 4 rows
      [0, 0, 3]]  # true c: 3 rows


def test_row_normalise_by_hand():
    shares = row_normalise(CM)
    assert shares[0] == pytest.approx([3 / 5, 1 / 5, 1 / 5])  # 0.6 0.2 0.2
    assert shares[1] == pytest.approx([1 / 4, 3 / 4, 0.0])  # 0.25 0.75 0
    assert shares[2] == pytest.approx([0.0, 0.0, 1.0])
    assert np.allclose(shares.sum(axis=1), 1.0)
    assert np.diag(shares) == pytest.approx([0.6, 0.75, 1.0])  # diagonal is recall, same as test_evaluate


def test_row_normalise_empty_row_and_bad_input():
    shares = row_normalise([[2, 0], [0, 0]])
    assert shares.tolist() == [[1.0, 0.0], [0.0, 0.0]]  # no rows of the class, zeros not nan
    with pytest.raises(ValueError):
        row_normalise([[1, 2, 3], [4, 5, 6]])  # not square
    with pytest.raises(ValueError):
        row_normalise([[1, -1], [0, 1]])


def test_top_swaps_by_hand():
    swaps = top_swaps(CM, LABELS, k=5)
    assert [(s["true"], s["predicted"], s["count"]) for s in swaps] == [("a", "b", 1), ("a", "c", 1), ("b", "a", 1)]  # ties in matrix order
    assert swaps[0]["share_of_true"] == pytest.approx(0.2)
    assert swaps[2]["share_of_true"] == pytest.approx(0.25)
    assert swaps[2]["true_total"] == 4
    big = top_swaps([[5, 0, 1], [7, 2, 0], [0, 3, 4]], LABELS, k=2)
    assert [(s["true"], s["predicted"], s["count"]) for s in big] == [("b", "a", 7), ("c", "b", 3)]


def test_plot_confusion_three_classes(tmp_path):
    path = tmp_path / "figs" / "cm.png"
    texts = plot_confusion(CM, LABELS, path, "toy")
    assert texts == [["60", "20", "20"], ["25", "75", ""], ["", "", "100"]]  # zero counts left blank
    assert texts == cell_text(CM)
    assert path.read_bytes()[:4] == b"\x89PNG"
    with pytest.raises(ValueError):
        plot_confusion(CM, ["a", "b"], tmp_path / "x.png", "wrong labels")


def test_main_reads_results_json_only(tmp_path):
    run = {"model": "toy", "test": {"labels": LABELS, "confusion": CM}}  # no model file anywhere, only the json
    (tmp_path / "t.json").write_text(json.dumps(run))
    (tmp_path / "b.json").write_text(json.dumps({**run, "model": "toy2"}))
    out = tmp_path / "confusion.json"
    main(["--results", str(tmp_path / "t.json"), "--bert-results", str(tmp_path / "b.json"),
          "--fig-dir", str(tmp_path / "figs"), "--out", str(out)])
    result = json.loads(out.read_text())
    assert set(result["models"]) == {"tfidf", "bert"}
    assert result["models"]["tfidf"]["n"] == 12
    assert result["models"]["tfidf"]["row_share"][1] == [0.25, 0.75, 0.0]
    for name in ("confusion_tfidf.png", "confusion_bert.png"):
        assert (tmp_path / "figs" / name).read_bytes()[:4] == b"\x89PNG"


def test_main_stops_on_missing_json(tmp_path):
    with pytest.raises(SystemExit):
        main(["--results", str(tmp_path / "nope.json"), "--models", "tfidf", "--out", str(tmp_path / "c.json")])
