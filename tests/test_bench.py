import json

import pytest

from complaint_sorter.baseline import TfidfBaseline
from complaint_sorter.bench import bench_model, format_table, latency_stats, load_model, main, time_batch, time_single
from test_transformer import tiny  # tiny random bert, nothing downloaded


class FakeClock:
    """time only moves when the fake model says so"""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


class WordCostModel:
    """each call costs 1 ms per word, so latencies are known by hand"""

    def __init__(self, clock):
        self.clock = clock
        self.calls = []

    def top_k(self, texts, k=3):
        self.calls.append((list(texts), k))
        self.clock.now += 0.001 * sum(len(t.split()) for t in texts)
        return [[("a", 1.0)] for _ in texts]


class ScriptedCostModel:
    """call i costs costs[i] seconds, to check the batch timer keeps the fastest pass"""

    def __init__(self, clock, costs):
        self.clock = clock
        self.costs = list(costs)

    def top_k(self, texts, k=3):
        self.clock.now += self.costs.pop(0)
        return [[("a", 1.0)] for _ in texts]


TEXTS = ["one", "one two", "one two three", "one two three four"]
RUN = {"model": "fake", "redaction_mode": "mask", "train_seconds": 12.5,
       "test": {"macro_f1": 0.7, "accuracy": 0.71, "top3_accuracy": 0.9}}


def test_latency_stats_hand_values():
    # 1..20 ms, numpy linear percentiles: p50 = 10.5, p95 = 19.05
    secs = [i / 1000 for i in range(1, 21)]
    s = latency_stats(secs)
    assert s["n"] == 20
    assert s["p50_ms"] == pytest.approx(10.5)
    assert s["p95_ms"] == pytest.approx(19.05)
    assert s["mean_ms"] == pytest.approx(10.5)


def test_time_single_times_each_text_alone_after_warmup():
    clock = FakeClock()
    model = WordCostModel(clock)
    secs = time_single(model, TEXTS, warmup=2, clock=clock)
    # 1 2 3 4 words is 1 2 3 4 ms, the 2 warmup calls are not in the list
    assert secs == pytest.approx([0.001, 0.002, 0.003, 0.004])
    assert [c[0] for c in model.calls] == [["one"], ["one two"]] + [[t] for t in TEXTS]
    assert all(k == 3 for _, k in model.calls[2:])
    # p50 of 1..4 ms is 2.5, p95 is 3 + 0.85 * (4 - 3) = 3.85
    s = latency_stats(secs)
    assert s["p50_ms"] == pytest.approx(2.5)
    assert s["p95_ms"] == pytest.approx(3.85)


def test_time_batch_keeps_the_fastest_pass():
    clock = FakeClock()
    model = ScriptedCostModel(clock, [0.03, 0.01, 0.02])
    # best pass is 10 ms for 4 texts, 400 per second
    assert time_batch(model, TEXTS, repeats=3, clock=clock) == pytest.approx(400.0)
    assert model.costs == []


def test_bench_model_joins_run_scores_with_timings():
    clock = FakeClock()
    out = bench_model(WordCostModel(clock), TEXTS, RUN, single=2, repeats=2, clock=clock)
    assert out["model"] == "fake" and out["train_seconds"] == 12.5
    assert out["test_macro_f1"] == 0.7 and out["test_accuracy"] == 0.71 and out["test_top3_accuracy"] == 0.9
    # single only times the first 2 texts, 1 and 2 ms
    assert out["single_latency"]["n"] == 2
    assert out["single_latency"]["p50_ms"] == pytest.approx(1.5)
    # a full pass is 1+2+3+4 = 10 ms either time, 4 texts in 10 ms is 400 per second
    assert out["batch_per_second"] == pytest.approx(400.0)


def test_bench_model_refuses_no_texts():
    with pytest.raises(ValueError):
        bench_model(WordCostModel(FakeClock()), [], RUN)


def test_format_table_hand_values():
    report = {"test_rows": 1000, "models": {
        "tfidf": {"test_macro_f1": 0.75, "test_accuracy": 0.7449, "test_top3_accuracy": 0.92, "train_seconds": 12.63,
                  "single_latency": {"p50_ms": 2.0, "p95_ms": 4.0}, "batch_per_second": 2000.0},
        "bert": {"test_macro_f1": 0.743, "test_accuracy": 0.74, "test_top3_accuracy": 0.921, "train_seconds": 378.31,
                 "single_latency": {"p50_ms": 10.0, "p95_ms": 15.5}, "batch_per_second": 500.0},
    }}
    lines = format_table(report).splitlines()
    assert lines[0] == "| metric (test window) | tfidf | bert |"
    assert lines[1] == "|---|---|---|"
    assert "| accuracy | 0.745 | 0.740 |" in lines
    assert "| training time | 12.6 s | 378.3 s |" in lines
    assert "| latency, one complaint at a time, p50 / p95 | 2.00 ms / 4.00 ms | 10.00 ms / 15.50 ms |" in lines
    assert "| batch throughput | 2,000 complaints/s | 500 complaints/s |" in lines
    # 1000 rows at 2000 and 500 per second
    assert "| time to score the test window in batch | 0.50 s | 2.00 s |" in lines


def test_load_model_rejects_unknown_name():
    with pytest.raises(ValueError):
        load_model("svm", "nowhere")


def test_real_models_time_through_the_same_code():
    texts = ["late fee on my mortgage escrow", "debt collector keeps calling", "card charged twice"] * 2
    labels = ["mortgage", "debt_collection", "credit_card"] * 2
    for model in (TfidfBaseline(alpha=0.1).fit(texts, labels), tiny()):
        single = time_single(model, texts, warmup=1)
        assert len(single) == len(texts) and all(s > 0 for s in single)
        assert time_batch(model, texts, repeats=2) > 0


def test_main_writes_both_models(tmp_path):
    texts = ["late fee on my mortgage escrow", "debt collector keeps calling", "card charged twice"] * 2
    labels = ["mortgage", "debt_collection", "credit_card"] * 2
    TfidfBaseline(alpha=0.1).fit(texts, labels).save(tmp_path / "tfidf.joblib")
    tiny().save(tmp_path / "bert")
    (tmp_path / "tfidf.json").write_text(json.dumps(RUN))
    (tmp_path / "bert.json").write_text(json.dumps({**RUN, "model": "bert_small", "train_seconds": 300.0}))
    out = tmp_path / "bench.json"
    main(["--model", str(tmp_path / "tfidf.joblib"), "--results", str(tmp_path / "tfidf.json"),
          "--bert-model", str(tmp_path / "bert"), "--bert-results", str(tmp_path / "bert.json"),
          "--single", "3", "--repeats", "1", "--out", str(out)])
    report = json.loads(out.read_text())
    assert list(report["models"]) == ["tfidf", "bert"]
    assert report["test_rows"] == 1190  # the committed extract test window
    assert report["models"]["bert"]["train_seconds"] == 300.0
    assert all(m["single_latency"]["n"] == 3 and m["batch_per_second"] > 0 for m in report["models"].values())
    assert report["machine"]["torch_threads"] >= 1


def test_main_stops_on_missing_model(tmp_path):
    with pytest.raises(SystemExit):
        main(["--models", "bert", "--bert-model", str(tmp_path / "nope"), "--out", str(tmp_path / "b.json")])
