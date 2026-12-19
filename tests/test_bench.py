import pytest

from complaint_sorter.baseline import TfidfBaseline
from complaint_sorter.bench import latency_stats, time_batch, time_single


def test_latency_stats_hand_values():
    # 1..20 ms, numpy linear percentiles: p50 = 10.5, p95 = 19.05
    secs = [i / 1000 for i in range(1, 21)]
    s = latency_stats(secs)
    assert s["n"] == 20
    assert s["p50_ms"] == pytest.approx(10.5)
    assert s["p95_ms"] == pytest.approx(19.05)
    assert s["mean_ms"] == pytest.approx(10.5)


def test_timers_return_positive_numbers():
    texts = ["late fee on my mortgage escrow", "debt collector keeps calling", "card charged twice"] * 2
    labels = ["mortgage", "debt_collection", "credit_card"] * 2
    model = TfidfBaseline(alpha=0.1).fit(texts, labels)
    single = time_single(model, texts, warmup=1)
    assert len(single) == len(texts) and all(s > 0 for s in single)
    assert time_batch(model, texts, repeats=2) > 0
