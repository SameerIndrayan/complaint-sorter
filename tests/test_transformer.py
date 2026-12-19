import json

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import BertConfig, BertForSequenceClassification, BertTokenizer

from complaint_sorter.labels import CLASSES
from complaint_sorter.run import load_extract
from complaint_sorter.transformer import BertClassifier, batches, cap_per_class, fine_tune, main

# tiny randomly initialised bert so nothing is downloaded, the vocab is written by hand
WORDS = ("the debt collector keeps calling me about a i do not owe called my work an old collection account agency "
         "threatened to sue over that is mine mortgage servicer lost escrow payment and charged late fee company "
         "refused loan modification started foreclosure shortage on after transfer credit card was twice bank "
         "dispute raised interest rate without notice unauthorized charge statement reversed").split()
VOCAB = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + sorted(set(WORDS))

TEXTS = [
    "the debt collector keeps calling me about a debt i do not owe",
    "collector called my work about an old collection account",
    "collection agency threatened to sue over a debt that is not mine",
    "my mortgage servicer lost my escrow payment and charged a late fee",
    "the mortgage company refused my loan modification and started foreclosure",
    "escrow shortage on my mortgage after the servicer transfer",
    "my credit card was charged twice and the bank refused the dispute",
    "credit card company raised my interest rate without notice",
    "unauthorized charge on my credit card statement was not reversed",
]
LABELS = ["debt_collection"] * 3 + ["mortgage"] * 3 + ["credit_card"] * 3
THREE = ["credit_card", "debt_collection", "mortgage"]


def tiny(classes=THREE, max_length=32, seed=0) -> BertClassifier:
    tok = BertTokenizer(vocab={w: i for i, w in enumerate(VOCAB)}, do_lower_case=True)  # word piece over the hand vocab
    torch.manual_seed(seed)  # the random init depends on the torch seed
    config = BertConfig(vocab_size=len(VOCAB), hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                        intermediate_size=64, max_position_embeddings=64, num_labels=len(classes),
                        id2label=dict(enumerate(classes)), label2id={c: i for i, c in enumerate(classes)})
    return BertClassifier(BertForSequenceClassification(config), tok, max_length)


@pytest.fixture(scope="module")
def trained():
    model = tiny()
    fit = fine_tune(model, TEXTS, LABELS, epochs=30, batch_size=3, lr=1e-2, warmup=0.0, seed=0,
                    log=lambda s: None)  # a random tiny model needs a much bigger lr than real fine tuning
    return model, fit


def test_batches_cover_every_index_once():
    # 10 rows in batches of 4 is 0-3 4-7 8-9
    assert [list(r) for r in batches(10, 4)] == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
    assert batches(0, 4) == []


def test_cap_per_class_keeps_at_most_cap_and_small_classes_whole():
    df = pd.DataFrame({"product_class": ["a"] * 5 + ["b"] * 2 + ["c"] * 3,
                       "date_received": [f"2021-01-{d:02d}" for d in range(10, 0, -1)]})  # newest first on purpose
    out = cap_per_class(df, 3, seed=0)
    assert out["product_class"].value_counts().to_dict() == {"a": 3, "c": 3, "b": 2}  # a cut from 5 to 3, b keeps both
    assert out["date_received"].is_monotonic_increasing  # back in time order
    assert cap_per_class(df, 3, seed=0).equals(out)  # same seed same rows
    with pytest.raises(ValueError):
        cap_per_class(df, 0)


def test_cap_on_extract_keeps_whole_train_window():
    # the extract has 840 train rows per class so the default cap of 1000 leaves it as is
    from complaint_sorter.split import time_split
    train = time_split(load_extract())["train"]
    assert len(cap_per_class(train, 1000)) == len(train) == 8400
    assert len(cap_per_class(train, 100)) == 1000


def test_encode_cuts_to_max_length():
    model = tiny(max_length=8)
    enc = model.encode(["the debt collector keeps calling me about a debt i do not owe", "debt"])
    assert enc["input_ids"].shape == (2, 8)  # 13 words cut to 6 plus cls and sep
    assert enc["input_ids"][1].tolist()[:3] == [2, VOCAB.index("debt"), 3]  # cls debt sep then padding
    assert enc["attention_mask"][1].tolist() == [1, 1, 1, 0, 0, 0, 0, 0]


def test_fine_tune_learns_hand_set(trained):
    model, fit = trained
    assert list(model.predict(TEXTS)) == LABELS
    assert model.predict(["a collector keeps calling about a debt"])[0] == "debt_collection"  # not in the train set
    assert model.predict(["foreclosure and an escrow shortage from the servicer"])[0] == "mortgage"  # only mortgage words, from is unknown
    assert fit["history"][-1]["train_loss"] < fit["history"][0]["train_loss"]
    assert fit["best_epoch"] == 30  # no val given so the last epoch is kept


def test_probabilities_sum_to_one_and_top_k_sorted(trained):
    model, _ = trained
    proba = model.predict_proba(TEXTS[:4])
    assert proba.shape == (4, 3)
    assert np.allclose(proba.sum(axis=1), 1.0)
    for row in model.top_k(TEXTS, k=3):
        conf = [p for _, p in row]
        assert conf == sorted(conf, reverse=True)
        assert {c for c, _ in row} == set(THREE)


def test_length_sorting_keeps_row_order(trained):
    # predict sorts by length inside, the answer must still line up with the input
    model, _ = trained
    one_by_one = np.vstack([model.predict_proba([t]) for t in TEXTS])
    assert np.allclose(model.predict_proba(TEXTS, batch_size=4), one_by_one, atol=1e-6)


def test_same_seed_same_weights():
    a, b = tiny(), tiny()
    for m in (a, b):
        fine_tune(m, TEXTS, LABELS, epochs=2, batch_size=4, lr=1e-3, seed=7, log=lambda s: None)
    for (k, va), vb in zip(a.model.state_dict().items(), b.model.state_dict().values()):
        assert torch.equal(va, vb), k


def test_val_picks_best_epoch():
    model = tiny()
    fit = fine_tune(model, TEXTS, LABELS, epochs=3, batch_size=9, lr=1e-3, seed=0, val=(TEXTS, LABELS),
                    log=lambda s: None)
    scores = [h["val_macro_f1"] for h in fit["history"]]
    assert fit["best_epoch"] == scores.index(max(scores)) + 1  # first epoch with the top score


def test_save_and_load_round_trip(trained, tmp_path):
    model, _ = trained
    model.save(tmp_path / "m")
    back = BertClassifier.load(tmp_path / "m")
    assert back.classes == THREE
    assert back.max_length == 32
    assert np.allclose(back.predict_proba(TEXTS), model.predict_proba(TEXTS), atol=1e-6)


def test_main_writes_model_and_results(tmp_path):
    # 3 rows per class per window and a 10 class tiny model saved to a folder stands in for the hub download
    extract = load_extract()
    window = pd.cut(pd.to_datetime(extract["date_received"]),
                    pd.to_datetime(["2019-12-31", "2023-06-30", "2023-09-30", "2024-02-09"]), labels=False)
    small = (extract.assign(_w=window).groupby(["_w", "product_class"], group_keys=False).head(3)
             .drop(columns=["_w", "product_class"]))
    data = tmp_path / "small.csv.gz"
    small.to_csv(data, index=False)
    tiny(classes=CLASSES).save(tmp_path / "base")
    main(["--data", str(data), "--base", str(tmp_path / "base"), "--max-length", "32", "--epochs", "1",
          "--cap", "2", "--model-out", str(tmp_path / "out"), "--results", str(tmp_path / "r.json")])
    r = json.loads((tmp_path / "r.json").read_text())
    assert r["train_rows_used"] == 20  # cap of 2 over 10 classes
    assert r["split"]["train"]["rows"] == 30
    assert r["test"]["n"] == r["split"]["test"]["rows"] == 30
    assert r["base_revision"] is None  # local folder, no hub commit
    assert set(r["test"]) >= {"accuracy", "macro_f1", "weighted_f1", "per_class", "confusion", "top3_accuracy"}
    assert BertClassifier.load(tmp_path / "out").classes == CLASSES
