# How it works

This walks through the project in the order the data flows. It assumes you know basic Python and pandas and have seen a classifier before. Nothing more.

## 1. The data

The CFPB (Consumer Financial Protection Bureau) publishes complaints people send about banks, lenders, debt collectors and similar companies. Each complaint has a date, a **product** and an **issue**, both picked by the consumer from drop-down lists. If the consumer agreed, it also has their own text, the **narrative**.

The live CFPB download no longer has the narrative column, so we use the last export that did (February 2024) from a public mirror. `fetch.py` downloads it and keeps a small sample in `data/extract/`. See [DATA.md](DATA.md) for the source and why.

## 2. Labels that survive renames (`labels.py`)

The CFPB renamed products several times. "Credit reporting" became "Credit reporting, credit repair services, or other personal consumer reports" in 2017. In 2023 it became "Credit reporting or other personal consumer reports". "Credit card or prepaid card" was split back into "Credit card" and "Prepaid card" in the same change.

If we used the raw names as labels, the model would train on old names and then be tested on names it has never seen. So `labels.py` holds a hand-written table that maps all 21 raw names to 10 stable classes. Two old products need the sub-product too:

- "Credit card or prepaid card" with a prepaid sub-product (gift card, payroll card, government benefit card...) goes to `prepaid_card`, the rest to `credit_card`.
- "Consumer Loan" with a vehicle sub-product goes to `vehicle_loan`, the rest to `personal_loan`.

Two tiny products with no clear queue are dropped. The test `test_labels.py` checks every raw name against a table written by hand.

## 3. Cleaning and the XXXX placeholders (`clean.py`)

Before publishing, the CFPB removes personal details:

| original | published as |
|---|---|
| a name, account number, company name | `XXXX` |
| a date | `XX/XX/XXXX` or `XX/XX/2023` |
| a dollar amount | `{$250.00}` |

About 80 percent of the narratives in the extract contain `XXXX`. `clean_text` has three modes:

- **keep**: leave them as they are. The model sees `xxxx` as a very common word.
- **mask**: replace them with `_redacted_`, `_date_` and `_amount_`. The model can still learn that "an amount was mentioned".
- **drop**: delete them.

The default is mask. Comparing the three modes is on the roadmap.

## 4. Splitting by time (`split.py`)

A random split puts complaints from the same week into both train and test. They share news events, company names and wording, so the test score looks better than it would on next month's complaints. Instead:

| window | dates | rows in extract |
|---|---|---|
| train | 2020-01-01 to 2023-06-30 | 8,400 |
| validation | 2023-07-01 to 2023-09-30 | 600 |
| test | 2023-10-01 to 2024-02-09 | 1,190 |

The test checks that the last training date is before the first test date and that no complaint id is in two windows.

## 5. TF-IDF features (`baseline.py`)

A model needs numbers, not text. TF-IDF turns each complaint into a long, mostly-zero vector with one slot per word or phrase:

- **TF (term frequency)**: how often the term appears in this complaint. We use `1 + log(count)` (sublinear TF) so a word said ten times does not count ten times as much.
- **IDF (inverse document frequency)**: `log(N / number of complaints with the term)`, roughly. Words in every complaint ("the", "account") get a low weight, rarer words ("escrow", "repossessed") a high one.
- Each block of the vector is scaled to length 1 so long complaints do not dominate.

We build two sets of terms and put them side by side:

- **word 1-2 grams**: single words and pairs, like `late fee` or `collection agency`.
- **character 3-5 grams inside words**: pieces like `mort`, `ortg`. These help with typos and odd spellings ("morgage").

## 6. Logistic regression

For 10 classes, multinomial logistic regression learns one weight per term per class. For a complaint it adds up `tfidf value x weight` for each class and turns the 10 sums into probabilities with softmax, so they are positive and add to 1.

- `class_weight="balanced"` gives mistakes on small classes more weight in training.
- `alpha` is the regularisation strength (it is `1/C` in older scikit-learn). Bigger alpha means smaller weights and a simpler model.

Because the score is a sum over terms, we can show *why* a complaint got its class: the word terms with the largest `tfidf value x weight` for that class. That is the "TF-IDF terms that pushed it there" line in the app.

## 7. Measuring it (`evaluate.py`)

Everything comes from the **confusion matrix**: rows are the true class, columns the predicted class. For one class:

- **precision** = right predictions of the class / all predictions of the class (column total)
- **recall** = right predictions of the class / all complaints really in the class (row total)
- **F1** = `2 x precision x recall / (precision + recall)`

Worked example from the test file (12 complaints, classes a, b, c):

```
            predicted a  b  c
true a               3  1  1
true b               1  3  0
true c               0  0  3
```

Class a: precision 3/4 = 0.75, recall 3/5 = 0.60, F1 = 0.667. Class c: precision 3/4, recall 3/3 = 1.0, F1 = 0.857.

- **macro F1** is the plain average of the class F1 scores. Every class counts the same.
- **weighted F1** weights each class by how many complaints it has.
- **top-3 accuracy** counts a complaint as right if the true class is in the model's top three. That matters for routing, because a reviewer could pick from three suggestions.

## 8. Benchmark (`bench.py`)

`bench.py` loads the saved model and the test window and measures:

- latency for one complaint at a time (as in the app): median (p50) and 95th percentile (p95) in milliseconds
- throughput when the whole test window is scored at once, in complaints per second

It writes `docs/results/bench.json`, and the README table is copied from that file.

## 9. The app (`predict.py`, `app/streamlit_app.py`)

`predict.route` cleans one pasted complaint the same way as in training, asks the model for its top 3, and collects the driving terms. The Streamlit page wraps that in a chat layout with `st.chat_input` and `st.chat_message`. If a text is only placeholders (`XXXX XXXX`), it refuses, because there is nothing to classify.

## What is not built yet

The small BERT model, issue prediction, calibration, bootstrap confidence intervals and the written error analysis. They are listed in order in [ROADMAP.md](ROADMAP.md).
