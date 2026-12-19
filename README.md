# complaint-sorter

Routes free-text consumer finance complaints from the public CFPB Consumer Complaint Database to a product queue, and measures how well that works on complaints newer than anything the model was trained on.

![Streamlit chat page routing a debt collection complaint from the test window](docs/screenshot_chat.png)

The complaint in the screenshot is a real CFPB narrative from 2023-10-26, which is inside the held-out test window.

## Problem

A consumer finance operations or compliance analytics team gets thousands of free-text complaints and has to send each one to the right product and issue queue. Two questions come up:

1. Is a cheap TF-IDF linear model good enough, or is a small fine-tuned transformer worth its extra cost?
2. Where does each model go wrong, and why?

Random train/test splits make text models look better than they are, because complaints from the same week share wording, companies and events. Here the models train on older complaints and are tested on the newest months only. The CFPB also renamed several products in 2023, so the test window uses product names the training data never saw. That drift is part of the problem, not noise to clean away.

## Approach

- **Data**: real CFPB complaints with consumer narratives, 2020-01-01 to 2024-02-09. The live CFPB file no longer includes narratives, so the project reads the February 2024 CFPB export from a public CC0 mirror. Details, licence and retrieval date are in [docs/DATA.md](docs/DATA.md).
- **Labels**: 21 raw CFPB product names, from three generations of the CFPB taxonomy, map to 10 stable classes (`labels.py`). Some old products are split by sub-product, for example prepaid cards inside the old "Credit card or prepaid card".
- **Cleaning**: the CFPB replaces names and numbers with `XXXX`, dates with `XX/XX/XXXX` and wraps amounts as `{$250.00}`. `clean.py` can keep, mask or drop these placeholders, so their effect can be measured.
- **Split**: train 2020-01-01 to 2023-06-30, validation 2023-07-01 to 2023-09-30, test 2023-10-01 to 2024-02-09.
- **Baseline**: TF-IDF on word 1-2 grams and character 3-5 grams, then a class-weighted logistic regression. It gives probabilities, a top-3 list and the words that pushed a complaint toward its class.
- **Metrics**: per-class precision, recall and F1, macro and weighted F1, top-3 accuracy and the confusion matrix. They are computed from the confusion matrix in `evaluate.py` and checked against a matrix worked out by hand.

The small fine-tuned BERT, the issue model, the error analysis and the findings report are planned next. See [docs/ROADMAP.md](docs/ROADMAP.md).

## Architecture

```mermaid
flowchart LR
    M[(CFPB Feb 2024 export<br/>CC0 parquet mirror)] --> F[fetch.py<br/>download, stratified extract]
    F --> X[(data/extract<br/>10,190 complaints)]
    X --> L[labels.py<br/>21 product names to 10 classes]
    L --> C[clean.py<br/>XXXX keep / mask / drop]
    C --> S[split.py<br/>train, val, test by date]
    S --> B[baseline.py<br/>TF-IDF + logistic regression]
    B --> E[evaluate.py<br/>per-class P/R/F1, confusion]
    E --> R[(docs/results/*.json)]
    B --> P[predict.py]
    P --> A[app/streamlit_app.py<br/>chat page]
    B --> K[bench.py<br/>latency, throughput]
    S -. planned .-> T[transformer.py<br/>small BERT on CPU]
    E -. planned .-> ER[errors.py and report.py]
```

Each module in `src/complaint_sorter/` does one job. `run.py` chains them into one end-to-end run.

## Results

Measured on the committed extract (10 classes, at most 60 complaints per class per quarter, so classes are close to balanced). Train window 8,400 complaints, test window 1,190 complaints from 2023-10-01 to 2024-02-07. Produced by:

```
python -m complaint_sorter.run
python -m complaint_sorter.bench
```

| metric (test window, TF-IDF + logistic regression) | value |
|---|---|
| macro F1 | 0.745 |
| accuracy | 0.741 |
| top-3 accuracy | 0.923 |
| validation window macro F1 | 0.781 |
| training time | 21.5 s |
| latency, one complaint at a time, p50 / p95 | 0.96 ms / 2.31 ms |
| batch throughput | 1,656 complaints/s |

Timings are from one run on an Apple arm64 machine (28 CPUs, Python 3.12). They will differ on other hardware.

Per class on the test window:

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| credit_reporting | 0.580 | 0.758 | 0.657 | 120 |
| debt_collection | 0.619 | 0.608 | 0.613 | 120 |
| credit_card | 0.741 | 0.667 | 0.702 | 120 |
| prepaid_card | 0.816 | 0.850 | 0.833 | 120 |
| checking_savings | 0.613 | 0.792 | 0.691 | 120 |
| mortgage | 0.944 | 0.850 | 0.895 | 120 |
| student_loan | 0.970 | 0.882 | 0.924 | 110 |
| vehicle_loan | 0.788 | 0.683 | 0.732 | 120 |
| personal_loan | 0.700 | 0.700 | 0.700 | 120 |
| money_transfer | 0.800 | 0.633 | 0.707 | 120 |

The two largest confusions in the test window are debt collection complaints predicted as credit reporting (34 of 120) and money transfer complaints predicted as checking or savings (33 of 120). Both make sense: many debt collection complaints are really about a collection showing on a credit report, and many payment app complaints are about money leaving a bank account. A written error analysis on real examples is the next step.

Raw numbers: [docs/results/baseline_product.json](docs/results/baseline_product.json) and [docs/results/bench.json](docs/results/bench.json).

## How to run

Needs Python 3.12 or newer.

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

pytest -q                                # all tests, offline
python -m complaint_sorter.run           # train and score the baseline on the committed extract
python -m complaint_sorter.bench         # latency and throughput of the saved model
streamlit run app/streamlit_app.py       # chat page at http://localhost:8501
```

To rebuild the extract from the source (downloads about 906 MB of parquet into `data/raw/`):

```
python -m complaint_sorter.fetch
python -m complaint_sorter.fetch --check-official   # shows the live CFPB file has no narrative column
```

How the pieces work, in plain terms: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md).

## Limitations

- The data stops at 2024-02-09 because the CFPB stopped publishing narratives after that export. The "newest months" are late 2023 and early 2024, not today.
- The extract is capped per class and quarter, so it is close to balanced. On the real stream credit reporting is most complaints, and accuracy there would be different. A full-data run is on the roadmap.
- Labels are what consumers picked on the CFPB form, not checked routing decisions. Some are wrong, which puts a ceiling on any score.
- Narratives are cut to the first 4,000 characters.
- Only the product is predicted so far. Issue prediction and the transformer comparison are not built yet.
- The app is a study tool for one complaint at a time. It is not a production routing service and has no authentication or logging.

## License

MIT. The CFPB data is US government open data in the public domain; the mirror is CC0.
