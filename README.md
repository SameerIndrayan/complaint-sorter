# complaint-sorter

[![ci](https://github.com/SameerIndrayan/complaint-sorter/actions/workflows/ci.yml/badge.svg)](https://github.com/SameerIndrayan/complaint-sorter/actions/workflows/ci.yml)

Routes free-text consumer finance complaints from the public CFPB Consumer Complaint Database to a product queue and an issue queue inside that product, and measures how well that works on complaints newer than anything the model was trained on.

![Streamlit chat page routing a debt collection complaint from the test window with the TF-IDF model](docs/screenshot_chat.png)

The complaint in the screenshot is a real CFPB narrative from 2023-10-01, the first day of the held-out test window, so neither model saw it in training. The screenshot is of the running app with the current models and was taken by `python -m complaint_sorter.capture` (see the chat page section below).

## Problem

A consumer finance operations or compliance analytics team gets thousands of free-text complaints and has to send each one to the right product and issue queue. Two questions come up:

1. Is a cheap TF-IDF linear model good enough, or is a small fine-tuned transformer worth its extra cost?
2. Where does each model go wrong, and why?

Random train/test splits make text models look better than they are, because complaints from the same week share wording, companies and events. On this data a random split reports 0.793 macro F1 for a model that gets 0.751 on newer complaints (measured below). Here the models train on older complaints and are tested on the newest months only. The CFPB also renamed several products in 2023, so the test window uses product names the training data never saw. That drift is part of the problem, not noise to clean away.

## Approach

- **Data**: real CFPB complaints with consumer narratives, 2020-01-01 to 2024-02-09. The live CFPB file no longer includes narratives, so the project reads the February 2024 CFPB export from a public CC0 mirror. Details, licence and retrieval date are in [docs/DATA.md](docs/DATA.md).
- **Labels**: 21 raw CFPB product names, from three generations of the CFPB taxonomy, map to 10 stable classes (`labels.py`). Some old products are split by sub-product, for example prepaid cards inside the old "Credit card or prepaid card".
- **Issue labels**: issue names drifted the same way, for example "Cont'd attempts collect debt not owed" became "Attempts to collect debt not owed" in 2017. A second table in `labels.py` maps all 236 (product class, issue name) pairs in the 2015 to 2024 export to 72 stable issues inside their product, or to an explicit drop. `issues.py` checks it on real rows (results below).
- **Cleaning**: the CFPB replaces names and numbers with `XXXX`, dates with `XX/XX/XXXX` and wraps amounts as `{$250.00}`. `clean.py` can keep, mask or drop these placeholders. `ablation.py` trains the baseline once per mode on the same rows to measure the effect (results below).
- **Split**: train 2020-01-01 to 2023-06-30, validation 2023-07-01 to 2023-09-30, test 2023-10-01 to 2024-02-09. `splitgap.py` also scores the same model on random splits of the same sizes to measure how much a random split would flatter it (results below).
- **Baseline**: TF-IDF on word 1-2 grams and character 3-5 grams, then a class-weighted linear model. It gives probabilities, a top-3 list and the words that pushed a complaint toward its class.
- **Tuning**: `tune.py` tries 20 settings (logistic regression or a linear SVM with sigmoid probability calibration, word-only or word+char features, five regularisation strengths each). Each is trained on the train window and scored on the validation window. The test window is dropped before tuning starts, and a test checks that no test complaint is ever read. `run.py` then trains the setting with the best validation macro F1.
- **Issue model**: `issue_model.py` trains one TF-IDF logistic regression per product class on the stable issues. The product model picks the product, then that product's issue model picks the issue. The setting (regularisation and class weighting) is picked on the validation window. Issue accuracy is reported with the true product and with the predicted product (results below).
- **Small BERT**: `transformer.py` fine-tunes `google/bert_uncased_L-4_H-256_A-4` (4 layers, 256 hidden, about 11 million parameters) on CPU with PyTorch. Same cleaned text and windows as the baseline, complaints cut to 256 tokens, at most 1000 training complaints per class, 4 epochs, seed 0, and the epoch with the best validation macro F1 is kept (results below).
- **Cost**: `bench.py` times both saved models with the same code: latency for one complaint at a time (p50 and p95), batch throughput on the whole test window, and the training time each run recorded (results below).
- **Metrics**: per-class precision, recall and F1, macro and weighted F1, top-3 accuracy and the confusion matrix. They are computed from the confusion matrix in `evaluate.py` and checked against a matrix worked out by hand.
- **Is the gap real**: `bootstrap.py` runs a paired bootstrap over the test complaints. Each of 10,000 resamples draws 1,190 test rows with replacement and scores both models on the same rows, giving a 95 percent interval for each model's macro F1 and for the difference (results below).
- **Error analysis**: `errors.py` collects every test window error of both saved models and tags four candidate causes with simple rules. A random sample of 100 TF-IDF errors was read in full and hand-labelled into cause groups in [docs/results/error_sample.csv](docs/results/error_sample.csv), and the cause shares are computed from that file (results below).
- **Full data**: `run.py --full` trains and scores on the downloaded export with its natural class mix instead of the balanced extract, and saves those results separately (results below).

- **Report**: `report.py` writes [docs/FINDINGS.md](docs/FINDINGS.md) from the results files and the hand-labelled sample: per-class tables for both models, confusion matrices, calibration, the bootstrap interval, cost, the split gap, the redaction ablation and one quoted complaint per error cause. It is generated, not hand-edited, and CI fails if it is stale.

What comes next is in [docs/ROADMAP.md](docs/ROADMAP.md).

## Architecture

```mermaid
flowchart TB
    subgraph prep [data and labels]
        M[(CFPB Feb 2024 export<br/>CC0 parquet mirror)] --> F[fetch.py<br/>download, stratified extract]
        F --> X[(data/extract<br/>10,190 complaints)]
        X --> L[labels.py<br/>21 product names to 10 classes<br/>236 issue names to 72 issues]
        L --> IS[issues.py<br/>issue table coverage and drift]
        L --> C[clean.py<br/>XXXX keep / mask / drop]
        C --> S[split.py<br/>train, val, test by date]
    end
    subgraph train [training]
        TU[tune.py<br/>pick setting on validation] --> RUN[run.py<br/>end-to-end run, --full for the whole export]
        RUN --> B[baseline.py<br/>TF-IDF + calibrated linear SVM]
        RUN --> IM[issue_model.py<br/>one issue model per product]
        T[transformer.py<br/>small BERT fine-tuned on CPU]
    end
    S --> TU
    S --> RUN
    S --> T
    E[evaluate.py<br/>P/R/F1, confusion, bootstrap, ECE] --> RUN
    E --> T
    B --> SM[(artifacts<br/>saved models)]
    IM --> SM
    T --> SM
    subgraph measure [measuring the saved models]
        K[bench.py<br/>latency, throughput, train time]
        BS[bootstrap.py<br/>paired 95% interval on macro F1 gap]
        CA[calibration.py<br/>ECE and reliability curves]
        ER[errors.py<br/>rule tags, hand-labelled sample]
    end
    SM --> measure
    E --> BS
    E --> CA
    HL[(error_sample.csv<br/>100 hand labels)] --> ER
    subgraph checks [same baseline, one thing changed]
        AB[ablation.py<br/>keep vs mask vs drop]
        SG[splitgap.py<br/>time vs random split]
    end
    RUN --> checks
    RUN --> R[(docs/results/*.json)]
    T --> R
    IS --> R
    measure --> R
    checks --> R
    subgraph reporting [report and figures]
        CF[confusion_figure.py<br/>row-normalised matrix per model]
        RP[report.py<br/>renders docs/FINDINGS.md]
        FE[findings_errors.py<br/>errors part of FINDINGS, quotes]
        RT[readme_tables.py<br/>README tables between markers]
        MD[markdown.py<br/>number and table formatting]
        WE[worked_example.py<br/>toy example in docs/WORKED_EXAMPLE.md]
    end
    R --> CF
    R --> RP
    R --> RT
    HL --> FE
    FE --> RP
    MD --> RP
    MD --> RT
    MD --> WE
    B --> WE
    E --> WE
    CF --> FG[(docs/figures)]
    CA --> FG
    SM --> P[predict.py<br/>clean, top 3 product and issue]
    P --> A[app/streamlit_app.py<br/>chat page]
    CP[capture.py<br/>Playwright drives the page] --> A
    CP --> IMG[(docs/screenshot_chat.png<br/>docs/chat.gif)]
```

Each module in `src/complaint_sorter/` does one job and has a box above and a section in [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md). `run.py` chains the data steps, the TF-IDF product model and the issue models into one end-to-end run. `transformer.py` uses the same split and metrics on its own, because it takes minutes and a download. Every script that measures a model loads the saved one from `artifacts/` instead of retraining it, except `ablation.py` and `splitgap.py`, which retrain the baseline on purpose with one thing changed.

To see the method on a scale you can check with a calculator, [docs/WORKED_EXAMPLE.md](docs/WORKED_EXAMPLE.md) follows one complaint through the same cleaning, TF-IDF and linear model code trained on nine short complaints: the IDF of each term, the TF-IDF values, the class scores, the softmax probabilities, the terms the chat page shows, and precision, recall and macro F1 on six test complaints. `python -m complaint_sorter.worked_example` writes it, and CI fails if it no longer matches the code.

## Results

Measured on the committed extract (10 classes, at most 60 complaints per class per quarter, so classes are close to balanced). Train window 8,400 complaints, test window 1,190 complaints from 2023-10-01 to 2024-02-07. Produced by:

```
python -m complaint_sorter.tune
python -m complaint_sorter.run
python -m complaint_sorter.transformer
python -m complaint_sorter.bench
python -m complaint_sorter.bootstrap
python -m complaint_sorter.calibration
python -m complaint_sorter.confusion_figure
python -m complaint_sorter.errors
python -m complaint_sorter.ablation
python -m complaint_sorter.splitgap
python -m complaint_sorter.issues --raw-dir data/raw
python -m complaint_sorter.report
python -m complaint_sorter.readme_tables
```

Every table in this section is written by `python -m complaint_sorter.readme_tables` from the json files in `docs/results`, between hidden marker comments named after each table, so none of them is typed by hand. CI runs it with `--check` and fails if a table no longer matches the committed json.

The same results in one report, with full confusion matrices, the calibration bins and quoted complaints: [docs/FINDINGS.md](docs/FINDINGS.md).

### Tuning on the validation window

Validation window: 600 complaints from 2023-07-01 to 2023-09-30. Macro F1 for each setting (alpha is the regularisation strength, `C = 1/alpha`):

<!-- results:tuning -->

| classifier | features | alpha values tried | best alpha | val macro F1 at best |
|---|---|---|---|---|
| logistic regression | word | 0.0625, 0.125, 0.25, 0.5, 1 | 0.125 | 0.777 |
| logistic regression | word+char | 0.0625, 0.125, 0.25, 0.5, 1 | 0.0625 | 0.784 |
| linear SVM, calibrated | word | 0.5, 1, 2, 4, 8 | 0.5 | 0.794 |
| linear SVM, calibrated | word+char | 0.5, 1, 2, 4, 8 | 2 | **0.800** |

<!-- /results:tuning -->

The chosen setting is the calibrated linear SVM on word+char features with alpha 2. The old fixed setting (logistic regression, word+char, alpha 0.25) scored 0.781. With either feature set the best SVM beat the best logistic regression, and adding character n-grams raised the best score of both classifiers. Inside the best row the five alphas are within 0.003 of each other, so the alpha choice there is close to noise on 600 complaints. Logistic regression on word+char tied at alpha 0.0625 and 0.125 to four decimals. Every setting is in [docs/results/tuning.json](docs/results/tuning.json).

### Test window, tuned model

<!-- results:tuned_vs_before -->

| metric (test window) | tuned: calibrated linear SVM | before tuning: logistic regression, alpha 0.25 |
|---|---|---|
| macro F1 | 0.751 | 0.745 |
| accuracy | 0.749 | 0.741 |
| top-3 accuracy | 0.920 | 0.923 |
| validation window macro F1 | 0.800 | 0.781 |
| training time | 13.1 s | 21.5 s |
| latency, one complaint at a time, p50 / p95 | 2.08 ms / 3.41 ms | 0.96 ms / 2.31 ms |
| batch throughput | 1,530 complaints/s | 1,656 complaints/s |

<!-- /results:tuned_vs_before -->

Tuning moved test macro F1 up by 0.006, much less than the 0.019 gain on validation. Part of the validation gain was picking the best of 20 on the same 600 complaints. Top-3 accuracy fell slightly. One complaint takes about twice as long because the calibrated model averages three SVMs, one per calibration fold. That is still a few milliseconds.

Timings are from one run on an Apple arm64 machine (28 CPUs, Python 3.12). They will differ on other hardware. The before-tuning column is the benchmark of the old fixed setting, run before `tune.py` existed and kept in [docs/results/pre_tuning_bench.json](docs/results/pre_tuning_bench.json). Its validation score is that setting's row in `tuning.json`.

Per class on the test window, tuned model:

<!-- results:tfidf_per_class -->

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| credit_reporting | 0.577 | 0.750 | 0.652 | 120 |
| debt_collection | 0.654 | 0.583 | 0.617 | 120 |
| credit_card | 0.739 | 0.708 | 0.723 | 120 |
| prepaid_card | 0.841 | 0.883 | 0.862 | 120 |
| checking_savings | 0.641 | 0.775 | 0.702 | 120 |
| mortgage | 0.929 | 0.867 | 0.897 | 120 |
| student_loan | 0.952 | 0.909 | 0.930 | 110 |
| vehicle_loan | 0.759 | 0.708 | 0.733 | 120 |
| personal_loan | 0.704 | 0.675 | 0.689 | 120 |
| money_transfer | 0.794 | 0.642 | 0.710 | 120 |

<!-- /results:tfidf_per_class -->

The two largest confusions in the test window are debt collection complaints predicted as credit reporting (35 of 120) and money transfer complaints predicted as checking or savings (29 of 120). The error analysis below reads real examples of both.

The row-normalised confusion matrix of the tuned model on the test window. Each row is one true class and sums to 100, so the diagonal is the recall of the class and every other cell is the percent of that class sent to the wrong queue. Empty cells had no complaints.

![Row-normalised confusion matrix of the tuned TF-IDF SVM on the test window](docs/figures/confusion_tfidf.png)

`python -m complaint_sorter.confusion_figure` draws it from the confusion matrix saved in [docs/results/baseline_product.json](docs/results/baseline_product.json), so no model is loaded or retrained. It draws the small BERT one the same way ([docs/figures/confusion_bert.png](docs/figures/confusion_bert.png)) and writes the five biggest swaps of each model to [docs/results/confusion.json](docs/results/confusion.json):

<!-- results:swaps -->

| biggest swaps, test window | tuned TF-IDF SVM | small BERT |
|---|---|---|
| debt collection called credit reporting | 35 of 120 (29.2%) | 35 of 120 (29.2%) |
| money transfer called checking or savings | 29 of 120 (24.2%) | 30 of 120 (25.0%) |
| vehicle loan called credit reporting | 12 of 120 (10.0%) | 12 of 120 (10.0%) |
| vehicle loan called personal loan | 11 of 120 (9.2%) | 5 of 120 (4.2%) |
| personal loan called debt collection | 11 of 120 (9.2%) | 5 of 120 (4.2%) |
| checking or savings called prepaid card | 8 of 120 (6.7%) | 13 of 120 (10.8%) |
| personal loan called vehicle loan | 8 of 120 (6.7%) | 12 of 120 (10.0%) |

<!-- /results:swaps -->

The swaps are not symmetric. For the tuned model, 29 percent of debt collection goes to credit reporting but only 8 percent of credit reporting (10 of 120) goes the other way, and 24 percent of money transfer goes to checking or savings against 5 percent (6 of 120) back. So the model is not confusing two look-alike classes at random. It pulls complaints toward the class whose words they share: a collection on a credit report reads like a credit reporting complaint, and a payment app transfer that left a bank account reads like a checking complaint.

### Where and why it goes wrong: error analysis

`python -m complaint_sorter.errors` scores both saved models on the 1,190 test complaints. TF-IDF gets 299 wrong and BERT 309. 225 complaints are wrong for both, and on 179 of those both pick the same wrong class, so most errors are in the complaints, not in one model.

**Rule tags.** Four simple rules tag each error with a candidate cause:

- **taxonomy drift**: the raw CFPB product name never appears in the train window (for example "Credit card" after the 2022 split of "Credit card or prepaid card"), so only the label map connects it to its class.
- **heavy redaction**: at least 1 whitespace token in 10 is an `XX` placeholder. 0.10 is about the 90th percentile of train narratives (0.104).
- **multi product**: the narrative has a hand-picked strong term from both the true and the predicted class, for example "collection agency" and "TransUnion". The term list is in `errors.py`, matched as whole words.
- **near duplicate issue**: the issue name the consumer picked also exists under the predicted product. The CFPB form offers the seven credit report issues under every lender product, so "Incorrect information on your report" filed under a credit card is a credit report complaint in all but name.

A tag only points at a cause if tagged complaints go wrong more often than untagged ones. The last two rules need the prediction, so they can only fire on errors. For the base rate the script uses the same ideas without the prediction (strong terms from any two classes, an issue name that exists under any other product):

<!-- results:rule_tags -->

| rule, TF-IDF, test window | errors tagged (of 299) | error rate with the tag | error rate without |
|---|---|---|---|
| taxonomy drift (480 complaints) | 118 | 24.6% | 25.5% |
| heavy redaction (147) | 54 | 36.7% | 23.5% |
| multi product / strong terms from two classes (137) | 21 | 28.5% | 24.7% |
| near duplicate issue / issue name under another product (652) | 52 | 24.1% | 26.4% |

<!-- /results:rule_tags -->

Taxonomy drift does not raise the error rate: the label map carries the renamed products. Heavy redaction does, by 13 points for TF-IDF and 6 for BERT (31.3% vs 25.2%). Strong terms from two classes raise it a little. The issue rule has no base rate effect, because the shared credit report issues are filed under almost every product, but it tags 52 errors. 126 TF-IDF errors carry no tag at all.

**Hand labels.** 100 of the 299 TF-IDF errors were drawn at random (seed 0) and each was read in full and put into one cause group, with a short note per complaint, in [docs/results/error_sample.csv](docs/results/error_sample.csv). The script computes the shares from that file. Intervals are Wilson 95 percent intervals for a share of 100.

<!-- results:hand_labels -->

| cause (hand label) | errors | 95% interval | median TF-IDF confidence | BERT right on these |
|---|---|---|---|---|
| filed elsewhere: the text is about the predicted product, the consumer picked another one | 22 | 15% to 31% | 0.66 | 2 |
| both products: the text is about the true and the predicted product, either queue fits | 21 | 14% to 30% | 0.58 | 6 |
| vague: too short, too general, or a legal template with no product in it | 21 | 14% to 30% | 0.35 | 3 |
| model miss: the product is clear from the text | 19 | 13% to 28% | 0.41 | 11 |
| redaction: the word that names the product, app or card is `XXXX` | 7 | 3% to 14% | 0.43 | 1 |
| third product: the text is about a product that is neither the true nor the predicted one | 6 | 3% to 12% | 0.55 | 0 |
| shared issue: a credit report issue filed under a lender product | 4 | 2% to 10% | 0.80 | 0 |

<!-- /results:hand_labels -->

What this says:

- **About half the errors are label problems, not model problems.** Filed elsewhere, both products, third product and shared issue add up to 53 of 100. A router cannot be right on these by reading the text, and a person reading them would often pick the same queue as the model. These errors also come with higher confidence (median 0.55 to 0.80) than the real misses (0.41) and the vague ones (0.35), so a confident error is more likely a labelling question than a model mistake.
- **The biggest confusion is credit report dispute letters.** All 11 sampled debt collection complaints predicted as credit reporting are filed elsewhere: dispute letters to a credit bureau ("your bureau", FCRA, remove these accounts), filed as debt collection, 7 of them with the issue "Written notification about debt" and 4 with the sub-product "I do not know". The confusion matrix section guessed these were collections showing on a credit report; reading them shows most are plain credit report disputes.
- **Money transfer vs checking is a real overlap.** Of the 10 sampled money transfer complaints called checking, 4 are about both (Zelle or ACH fraud inside a bank account), 2 have the payment app name redacted ("send money through XXXX") and 2 are vague.
- **BERT fixes the clear misses, not the rest.** BERT gets 11 of the 19 clear misses right (for example "never get the car paid off", an RV loan, a CD at a credit union) but only 12 of the other 81.
- **Heavy redaction is the wrong measure of redaction.** Only 1 of the 7 errors where the key word is redacted crosses the 1-in-10 threshold. What matters is which word is hidden (the payment app, the car, the benefit program), not how many.
- **Vague is short text and legal templates.** Of the 21 vague ones, 4 are 26 words or fewer and 4 are legal template letters (three sovereign citizen style, one demanding proof of a debt "under the doctrine of estoppel") with no product in them. The rest never name the product, for example a home equity loan described only as "the bill".

One person labelled the sample, once, with no second labeller, so the groups carry judgement: "both products" and "filed elsewhere" in particular blur into each other. The note column gives the reason for each label so it can be checked.

### Small BERT vs TF-IDF

`python -m complaint_sorter.transformer` fine-tunes the 4-layer small BERT on the same 8,400 training complaints (the cap of 1000 per class does not bite on the extract) and scores the same test window. Max length 256 tokens, batch 32, learning rate 1e-4 with 10 percent warmup, 4 epochs, seed 0.

<!-- results:bert_vs_tfidf -->

| metric (test window) | tuned TF-IDF SVM | small BERT |
|---|---|---|
| macro F1 | **0.751** | 0.743 |
| accuracy | **0.749** | 0.740 |
| top-3 accuracy | 0.920 | **0.921** |
| weighted F1 | **0.750** | 0.742 |
| validation window macro F1 | **0.800** | 0.766 |
| training time | **13.1 s** | 378.3 s |
| scoring the 1,190 test complaints |  | 1.1 s |

<!-- /results:bert_vs_tfidf -->

Per class on the test window:

<!-- results:bert_per_class -->

| class | TF-IDF F1 | BERT precision | BERT recall | BERT F1 | BERT minus TF-IDF |
|---|---|---|---|---|---|
| credit_reporting | 0.652 | 0.596 | 0.800 | 0.683 | +0.031 |
| debt_collection | 0.617 | 0.700 | 0.583 | 0.636 | +0.020 |
| credit_card | 0.723 | 0.692 | 0.692 | 0.692 | -0.032 |
| prepaid_card | 0.862 | 0.790 | 0.783 | 0.787 | -0.075 |
| checking_savings | 0.702 | 0.599 | 0.683 | 0.638 | -0.064 |
| mortgage | 0.897 | 0.945 | 0.858 | 0.900 | +0.003 |
| student_loan | 0.930 | 0.934 | 0.900 | 0.917 | -0.014 |
| vehicle_loan | 0.733 | 0.792 | 0.792 | 0.792 | +0.059 |
| personal_loan | 0.689 | 0.717 | 0.675 | 0.695 | +0.006 |
| money_transfer | 0.710 | 0.743 | 0.650 | 0.693 | -0.016 |

<!-- /results:bert_per_class -->

On this extract the small BERT does not beat TF-IDF: 0.008 lower macro F1 for about 29 times the training time. It is better on vehicle loans, credit reporting and debt collection and worse on prepaid cards and checking and savings. Both models make the same two biggest mistakes (35 debt collection complaints called credit reporting, and 29 or 30 money transfer complaints called checking or savings), which points at the labels and overlapping products more than at the model. The 0.008 gap is within noise for 1,190 test complaints (paired bootstrap below).

Two things hold BERT back here. 36.5 percent of the training complaints are longer than 256 tokens and lose their end, while TF-IDF reads everything. And 840 complaints per class is not much for fine-tuning. Validation macro F1 was still rising at epoch 4 (0.703, 0.731, 0.762, 0.766), so an 8 epoch run was tried too: its best validation score was 0.767 at epoch 6, only 0.0016 higher, for twice the time, so 4 epochs stays the default ([docs/results/bert_product_8_epochs.json](docs/results/bert_product_8_epochs.json)).

The weights come from the Hugging Face repo at a pinned commit that holds them as `model.safetensors` (the main branch only has the old pickle format). Training ran on 20 PyTorch threads on the same Apple arm64 machine as the other timings. All numbers are in [docs/results/bert_product.json](docs/results/bert_product.json).

### Is the 0.008 gap real? Paired bootstrap

`python -m complaint_sorter.bootstrap` loads both saved models and predicts the 1,190 test complaints once. Then it draws 10,000 resamples of 1,190 rows with replacement (seed 0) and scores both models on the same rows of each resample. The intervals are the 2.5th and 97.5th percentiles of the 10,000 values. From [docs/results/bootstrap.json](docs/results/bootstrap.json):

<!-- results:bootstrap -->

| test window macro F1 | point | 95 percent interval | bootstrap sd |
|---|---|---|---|
| tuned TF-IDF SVM | 0.7515 | 0.7262 to 0.7733 | 0.0120 |
| small BERT | 0.7433 | 0.7181 to 0.7655 | 0.0123 |
| TF-IDF minus BERT | +0.0082 | -0.0123 to +0.0290 | 0.0105 |

<!-- /results:bootstrap -->

The interval for the difference contains 0, so this test window cannot tell the two models apart on macro F1. TF-IDF is ahead in 78 percent of resamples. Complaint by complaint, 807 are right for both, 225 wrong for both, 84 right only for TF-IDF and 74 right only for BERT. A rerun with seed 1 moves every interval end by less than 0.0015.

Pairing matters here. The two models' resampled scores have a correlation of about 0.63, because a resample full of easy complaints is easy for both. The paired standard deviation of the gap (0.0105) is well below the 0.0172 that two independent resamples would give, so an unpaired comparison would report an interval about 1.6 times too wide. Even with pairing, a gap of about 0.02 macro F1 would be needed to call it at this test size.

The point values match the macro F1 that `run.py` and `transformer.py` wrote (the script checks this and records `matches_run_json: true`), so the interval belongs to the same saved models as the tables above. With the scores tied, the choice between the models comes down to cost, below.

### Does the confidence mean anything? Calibration

The chat page shows a confidence next to the product. If the model says 0.8, about 8 in 10 such complaints should be right. `python -m complaint_sorter.calibration` loads both saved models, takes the probability of the top class for each of the 1,190 test complaints, and checks that claim. Before scoring, it checks that every probability row sums to 1 (within 1e-6), that each top-3 list is sorted high to low with no class twice, and that the first top-3 guess is the argmax of the probabilities. It stops if any check fails.

Expected calibration error (ECE) puts the complaints into 10 equal-width bins by confidence, (0, 0.1], (0.1, 0.2] and so on up to (0.9, 1]. In each bin it takes the gap between the accuracy and the mean confidence, then averages the gaps weighted by how many complaints fall in each bin. 0 means the confidence is exactly as often right as it says. From [docs/results/calibration.json](docs/results/calibration.json):

<!-- results:calibration -->

| test window | tuned TF-IDF SVM | small BERT |
|---|---|---|
| accuracy | 0.749 | 0.740 |
| mean top class confidence | 0.666 | 0.761 |
| ECE, 10 bins | 0.0840 | 0.0579 |
| ECE, 5 / 15 / 20 bins | 0.0840 / 0.0844 / 0.0852 | 0.0399 / 0.0532 / 0.0589 |
| worst bin gap (MCE), 10 bins | 0.185 | 0.188 |
| Brier score | 0.3788 | 0.3924 |
| log loss | 0.8575 | 0.8670 |

<!-- /results:calibration -->

![Reliability curves of both models on the test window](docs/figures/reliability_both.png)

The two models miss in opposite directions:

- **TF-IDF is underconfident.** Its mean confidence (0.666) is 0.083 below its accuracy (0.749), and every bin with more than 3 complaints is above the diagonal. The 307 complaints at 0.8 to 0.9 have a mean confidence of 0.850 and are right 92.8 percent of the time; the 248 at 0.7 to 0.8 say 0.753 and are right 87.9 percent of the time. A 0.75 on the chat page is closer to 0.88 in practice.
- **BERT is overconfident in the middle.** At 0.6 to 0.7 (95 complaints) it says 0.650 and is right 52.6 percent of the time, at 0.7 to 0.8 (171) it says 0.755 and is right 66.1 percent. Its lowest bins are underconfident and the top bin (235 complaints, 0.937 vs 0.979) is a little underconfident too, so the errors partly cancel and the mean is only 0.021 above accuracy.

The TF-IDF underconfidence is not drift between train and test. On the validation window it is larger (confidence 0.670, accuracy 0.800, ECE 0.130). It comes from how scikit-learn turns the SVM scores into probabilities. `CalibratedClassifierCV` fits one sigmoid per class, class against the rest, on 3 folds of the train window. Each sigmoid only sees its own class's score, not that this score beat nine others, so the top class gets less than it should. The script follows the steps for the test window: the top one-vs-rest sigmoid averages 0.700, dividing each row by its sum brings each fold to 0.684, 0.683 and 0.659, and averaging the three folds gives the final 0.666. BERT's softmax is fit on all 10 classes at once and lands closer, though it picked its best epoch on validation accuracy (where its ECE is 0.038), which flatters that number.

Some caveats on the numbers. ECE depends on the bins: BERT's moves from 0.040 with 5 bins to 0.059 with 20, while TF-IDF's barely moves because its gap has the same sign in every bin. The worst bin gap (MCE) is set by bins of 3 complaints (TF-IDF) and 1 complaint (BERT) at 0.1 to 0.2, so it says little here. Brier score and log loss, which also reward being right and sure, slightly favour TF-IDF, so lower ECE does not make BERT the better probability model overall. A temperature or per-class rescaling fit on the validation window could fix most of the TF-IDF gap and is not tried here. Per-model figures: [docs/figures/reliability_tfidf.png](docs/figures/reliability_tfidf.png) and [docs/figures/reliability_bert.png](docs/figures/reliability_bert.png). The script also checks that each saved model reproduces the accuracy in its run json (`matches_run_json: true` for both).

### Cost: training and scoring time, both models

`python -m complaint_sorter.bench` loads both saved models and times them with the same code on the 1,190 test complaints. Latency is one complaint per call, as in the chat page: 5 warmup calls, then the first 300 test complaints one by one. Throughput is the whole test window in one call (BERT splits it into batches of 64 inside), best of 3 passes. Training time is what `run.py` and `transformer.py` measured when the models were trained. From [docs/results/bench.json](docs/results/bench.json), PyTorch on its default 20 threads:

<!-- results:cost -->

| metric (test window) | tuned TF-IDF SVM | small BERT |
|---|---|---|
| macro F1 | **0.751** | 0.743 |
| accuracy | **0.749** | 0.740 |
| top-3 accuracy | 0.920 | **0.921** |
| training time | **13.1 s** | 378.3 s |
| latency, one complaint at a time, p50 / p95 | **2.08 ms / 3.41 ms** | 8.06 ms / 9.63 ms |
| batch throughput | **1,530 complaints/s** | 1,208 complaints/s |
| time to score the test window in batch | **0.78 s** | 0.99 s |

<!-- /results:cost -->

The same run with `--threads 1`, closer to a small one-core server ([docs/results/bench_1_thread.json](docs/results/bench_1_thread.json)):

<!-- results:cost_1_thread -->

| metric (test window) | tuned TF-IDF SVM | small BERT |
|---|---|---|
| latency, one complaint at a time, p50 / p95 | **2.11 ms / 3.55 ms** | 3.39 ms / 5.36 ms |
| batch throughput | **1,643 complaints/s** | 470 complaints/s |

<!-- /results:cost_1_thread -->

TF-IDF is cheaper on every count: 29 times less training time, 1.6 times (1 thread) to 3.9 times (20 threads) lower latency per complaint, and 1.3 times (20 threads) to 3.5 times (1 thread) the batch throughput, for 0.008 more macro F1, a gap the bootstrap puts within noise. BERT is still fast in absolute terms. A few milliseconds per complaint is far below what a person routing complaints would notice, so with accuracy tied, the choice at this scale comes down to the 29 times training cost on every retrain, not to serving speed.

One surprise: BERT answers a single complaint faster on 1 thread (3.39 ms) than on 20 (8.06 ms). A batch of one is too little work to split, and handing it out to 20 threads costs more than it saves. Batches are the other way round, 1,208 vs 470 complaints per second. TF-IDF does not use PyTorch, so its numbers barely move between the two runs. The two runs before this one gave 7.04 ms and 8.01 ms and 1,106 and 1,089 per second on 20 threads, and 3.85 ms and 3.98 ms and 442 and 427 per second on 1 thread, so the pattern holds, and differences of 10 percent between runs are noise.

### Full data: the natural class mix

Every result above is on the extract, which caps each class at 60 complaints per quarter. A real routing desk gets the raw stream, where credit reporting is most complaints. `python -m complaint_sorter.run --full` trains and scores on the downloaded parquet shards instead, with no per-class cap. Its results go to [docs/results/full/](docs/results/full/) with `"dataset": "full"` and `"class_mix": "natural"`, so they never overwrite or mix with the extract results. CI still uses the extract only.

Rows, from the 2020-01-01 to 2024-02-09 part of the export:

<!-- results:full_windows -->

| window | complaints in the shards | used | credit reporting share |
|---|---|---|---|
| train | 947,956 | 300,000, random sample | 63.9% available, 64.0% used |
| validation | 129,361 | all | 72.7% |
| test | 118,944 | all | 69.3% |

<!-- /results:full_windows -->

The train window is cut to 300,000 random complaints with `--max-train-rows 300000`. A first run on all 947,956 was still fitting the calibrated SVM when it hit the 2 hour limit of the session it ran in, and saved nothing. A plain random sample, not one per class, keeps the natural class mix. The validation and test windows are complete. The model settings are the ones tuned on the extract (calibrated linear SVM, word+char, alpha 2, balanced class weights) and the issue setting is the one the extract run picked, not searched again.

Runtime on the same 28 CPU Apple arm64 machine: 3,212 s for the whole command (53.5 minutes), of which 1,244 s is fitting the product model, about 260 s cleaning and scoring the 248,305 validation and test complaints plus the comparisons below (which retrain the extract model), and 1,692 s the issue models. Peak memory was 27.7 GB. The product fit uses one core.

<!-- results:full_compare -->

| test window metric | full model, full test (118,944) | extract model, full test (118,944) | full model, extract test rows (1,190) | extract model, extract test rows (1,190) |
|---|---|---|---|---|
| accuracy | 0.882 | 0.804 | 0.670 | 0.749 |
| macro F1 | 0.740 | 0.640 | 0.678 | 0.751 |
| weighted F1 | 0.876 | 0.818 | 0.676 | 0.750 |
| top-3 accuracy | 0.978 | 0.938 | 0.893 | 0.920 |

<!-- /results:full_compare -->

The two middle columns are the same model trained on the other data, scored on the same rows, so each pair is a fair comparison. The 1,190 extract test complaints are all inside the full test window.

- **On the real stream, train on the real stream.** The full model beats the extract model on the full test window by 0.078 accuracy and 0.100 macro F1.
- **Each model wins on the mix it was trained on.** On the balanced extract rows the full model falls to 0.678 macro F1, below the 0.751 of the extract model. It sends too much to credit reporting: 73.6% of its full test predictions are credit reporting against 69.3% of the true labels, and 7,648 of its 13,979 test errors are complaints sent there. The SVM loss uses balanced class weights, but the sigmoid calibration on top is fitted on unweighted natural-mix folds, which is a likely reason the lean survives.
- **Accuracy and macro F1 tell different stories.** 0.882 accuracy is mostly credit reporting (F1 0.940 on 82,461 complaints). Macro F1 counts the 851 prepaid card complaints as much as those 82,461, and the small classes are where it struggles: personal loan F1 0.498, vehicle loan 0.643.
- **The same confusions, worse.** Debt collection called credit reporting is 3,266 of 8,846 (36.9%) against 29.2% on the extract, credit card called credit reporting is 2,642 of 9,033 (29.2%), vehicle loan called credit reporting 514 of 1,726 (29.8%, 10.0% on the extract) and money transfer called checking or savings 547 of 2,126 (25.7%, 24.2% on the extract).

Per class, full model on the full test window:

<!-- results:full_per_class -->

| class | precision | recall | F1 | support |
|---|---|---|---|---|
| credit_reporting | 0.913 | 0.970 | 0.940 | 82,461 |
| debt_collection | 0.735 | 0.582 | 0.650 | 8,846 |
| credit_card | 0.795 | 0.631 | 0.703 | 9,033 |
| prepaid_card | 0.864 | 0.569 | 0.686 | 851 |
| checking_savings | 0.803 | 0.838 | 0.820 | 6,697 |
| mortgage | 0.873 | 0.888 | 0.881 | 3,333 |
| student_loan | 0.935 | 0.832 | 0.881 | 2,844 |
| vehicle_loan | 0.771 | 0.552 | 0.643 | 1,726 |
| personal_loan | 0.655 | 0.402 | 0.498 | 1,027 |
| money_transfer | 0.753 | 0.647 | 0.696 | 2,126 |

<!-- /results:full_per_class -->

Validation window: accuracy 0.903, macro F1 0.755.

The issue models trained on the 299,990 train complaints whose issue maps to a stable issue. On the 118,938 such test complaints, top-1 and top-3 issue accuracy are 0.656 and 0.959 with the true product and 0.592 and 0.857 with the predicted product. The no-text baseline (the most common issue of the true product) gets 0.420 top-1. These are higher than the extract numbers (0.603 and 0.476 top-1) partly because 69% of the full test rows are credit reporting, so they are not a like-for-like comparison.

Raw numbers: [docs/results/full/baseline_product.json](docs/results/full/baseline_product.json) and [docs/results/full/issue_model.json](docs/results/full/issue_model.json).

### Random split vs time split

`python -m complaint_sorter.splitgap` takes the 10,190 complaints the time split uses and deals them out at random into train, validation and test windows of the same sizes (8,400, 600 and 1,190), stratified on the class. It trains the tuned setting (calibrated linear SVM, word+char, alpha 2, mask) on the random train window and scores the random test window. This is repeated with 5 seeds. The time split model is trained and scored by the same code.

<!-- results:split_gap -->

| metric (test window) | time split | random split, mean of 5 seeds | random split range | gap (random minus time) |
|---|---|---|---|---|
| macro F1 | 0.751 | 0.793 | 0.785 to 0.800 | +0.041 |
| accuracy | 0.749 | 0.792 | 0.784 to 0.798 | +0.044 |
| top-3 accuracy | 0.920 | 0.941 | 0.933 to 0.950 | +0.021 |

<!-- /results:split_gap -->

A random split would report about 0.79 macro F1 for a model that gets 0.75 on complaints newer than its training data. The gap is not seed noise: the 5 random seeds have a standard deviation of 0.006, and even the worst seed is 0.033 above the time split. A test checks that the random windows have the same sizes as the time windows and are drawn from exactly the same complaints.

Per-class test F1 shows where the gap comes from:

<!-- results:split_gap_per_class -->

| class | time split | random split, mean of 5 seeds | gap |
|---|---|---|---|
| credit_reporting | 0.652 | 0.793 | +0.141 |
| debt_collection | 0.617 | 0.754 | +0.137 |
| money_transfer | 0.710 | 0.790 | +0.080 |
| vehicle_loan | 0.733 | 0.788 | +0.055 |
| credit_card | 0.723 | 0.758 | +0.035 |
| checking_savings | 0.702 | 0.718 | +0.016 |
| mortgage | 0.897 | 0.907 | +0.010 |
| student_loan | 0.930 | 0.922 | -0.009 |
| personal_loan | 0.689 | 0.679 | -0.010 |
| prepaid_card | 0.862 | 0.821 | -0.041 |

<!-- /results:split_gap_per_class -->

Most of it is in credit reporting and debt collection, the pair the time-split model mixes up most. The 2023 CFPB rename is not the reason. In the time test window 40.3 percent of complaints were filed under a product name that never appears in the training window (0 percent in every random split), but those complaints are not the hard ones: accuracy is 0.754 on the 480 complaints with a new name and 0.745 on the 710 with a name seen in training. Debt collection kept its name and is the weakest class. So the gap looks like drift in what people write about and how, which a random split hides by putting complaints from the newest months into training. Three classes score a little lower on the random split. Their changes are within about 0.04, which is about the per-class spread between seeds.

On the validation window the order flips: the time split scores 0.800 and the random splits 0.785 on average. That is expected, because the tuned setting was picked on the time split's validation window, so that number is flattered. Every number is in [docs/results/split_gap.json](docs/results/split_gap.json).

### Issue within the product

`python -m complaint_sorter.run` now also trains one issue model per product class (TF-IDF word+char, logistic regression, mask) on the train window and scores it in two ways:

- **true product**: the issue model of the complaint's real product answers. This scores the issue step alone.
- **predicted product**: the tuned product model picks the product and that product's issue model answers. A complaint only counts as right if the product is right and the issue is right (or in the top 3). This is what an analyst would see.

Logistic regression is used rather than the calibrated SVM because some issues have a single training complaint (for example `monitoring_identity_theft` under credit reporting), too few for 3-fold calibration. Eight settings were tried, picked on validation top-1 accuracy with the true product: alpha 0.015625, 0.0625, 0.25 and 1, with and without balanced class weights. Balanced weights with alpha 0.015625 won at 0.640, but the lowest two alphas with balanced weights were within 0.002 of each other, and the winner is at the edge of the grid. Without class weights the best was 0.637. Product classes have 4 to 13 issues each in the train window.

The baseline is the no-text guess: always the most common train issue (or the 3 most common) of the routed product.

<!-- results:issue_summary -->

| test window, 1,190 complaints | top-1 | top-3 | most common issue, top-1 | 3 most common issues, top-3 |
|---|---|---|---|---|
| issue model, true product | 0.603 | 0.889 | 0.434 | 0.774 |
| issue model, predicted product | 0.476 | 0.686 | 0.339 | 0.597 |

<!-- /results:issue_summary -->

On the validation window (600 complaints) the same numbers are 0.640 and 0.907 with the true product and 0.517 and 0.733 with the predicted product.

The product step costs more than the issue step loses. The product model gets 74.9 percent of test complaints right, so 0.749 is a ceiling on any routed score. On the complaints whose product was right, issue top-1 is 0.636, a little higher than the 0.603 over all complaints with the true product, so the complaints the product model gets wrong also tend to have harder issues. With the predicted product, top-3 (0.686) is below the no-text top-3 guess with the true product (0.774): a wrong product puts the complaint in a queue whose issue list does not contain the right answer at all.

Per product on the test window (120 complaints each, 110 for student loans):

<!-- results:issue_per_product -->

| product | issues in train | top-1, true product | top-3, true product | top-1, predicted product | top-3, predicted product | most common issue, true product |
|---|---|---|---|---|---|---|
| checking_savings | 6 | 0.633 | 0.933 | 0.483 | 0.725 | 0.558 |
| credit_card | 10 | 0.642 | 0.833 | 0.467 | 0.600 | 0.250 |
| credit_reporting | 6 | 0.583 | 0.992 | 0.433 | 0.742 | 0.492 |
| debt_collection | 6 | 0.517 | 0.825 | 0.325 | 0.492 | 0.500 |
| money_transfer | 10 | 0.525 | 0.808 | 0.375 | 0.575 | 0.417 |
| mortgage | 5 | 0.717 | 0.958 | 0.650 | 0.833 | 0.592 |
| personal_loan | 13 | 0.417 | 0.750 | 0.292 | 0.517 | 0.208 |
| prepaid_card | 6 | 0.633 | 0.933 | 0.600 | 0.850 | 0.300 |
| student_loan | 4 | 0.827 | 0.991 | 0.745 | 0.900 | 0.764 |
| vehicle_loan | 5 | 0.558 | 0.875 | 0.417 | 0.642 | 0.292 |

<!-- /results:issue_per_product -->

Debt collection is the weak spot again. With the true product its issue model is only 0.017 above always guessing "Attempts to collect debt not owed", and with the predicted product it scores lowest (0.325) because 35 of its 120 complaints go to credit reporting first. Credit reporting has a top-3 of 0.992 because three of its six issues (incorrect information, investigation, improper use) hold 822 of its 840 train complaints, but top-1 is 0.583: telling "incorrect information" from "the investigation of incorrect information" is hard from the text, as the consumer often describes both. Personal loans have the most issues (13) and the lowest top-1. Two test complaints have a stable issue the train window never had (the 2023 personal loan advertising and disclosure issues) and count as misses. Every number is in [docs/results/issue_model.json](docs/results/issue_model.json).

`predict.route` returns the issue, its confidence within the predicted product, the top 3 issues and `route_confidence`, the product confidence times the issue confidence. It takes either product model: the TF-IDF SVM or the small BERT.

### The chat page

`streamlit run app/streamlit_app.py` opens a chat page with a model picker above it: **TF-IDF (linear SVM)**, the default, or **Small BERT (4 layers)**, loaded from `artifacts/bert_product` once `python -m complaint_sorter.transformer` has been run. Each answer shows the product with the top 3 products and their confidence, the issue with the top 3 issues inside that product, and which model made it. With TF-IDF it also lists the terms that pushed the complaint to its product. BERT has no per term weights, so it shows none. There is no BERT issue model, so with BERT the issue comes from the TF-IDF issue model of the product BERT picked.

For example, on test complaint 7625159 (2023-10-01, filed as debt collection, "Attempts to collect debt not owed"), which says "Never had a debt with XXXX XXXX ... now they sold this account am reporting on my credit report", both models pick debt collection: TF-IDF at 0.56 with credit reporting second at 0.27, BERT at 0.68 with credit reporting at 0.22. Both then get "Attempts to collect debt not owed" at 0.82. TF-IDF names "debt", "never had", "with _redacted_" and "sold this" among its terms. The calibration section above says how far to trust those numbers: the TF-IDF ones run low.

![The same complaint typed into the chat page, answered by TF-IDF and then by the small BERT](docs/chat.gif)

The screenshot at the top and this GIF come from the real page, not a mockup. `python -m complaint_sorter.capture` starts `streamlit run app/streamlit_app.py` on a free local port, opens it in headless Chromium with Playwright, types complaint 7625159 into the chat box a few words at a time, sends it with TF-IDF, then switches the picker to BERT and sends it again. It saves a full page PNG after the first answer to `docs/screenshot_chat.png` and every frame (15 here, 800 px wide) to `docs/chat.gif`. It refuses a complaint id from outside the test window. Playwright is an optional extra: `pip install -e ".[capture]"` and `playwright install chromium`. The capture test in `tests/test_capture.py` runs the whole thing against tiny models and is skipped where Playwright or Chromium is missing, as in CI.

### Issue labels across the renames

`python -m complaint_sorter.issues --raw-dir data/raw` maps the issue of every complaint and counts what the table changes. These are the labels the issue model above trains on.

<!-- results:issue_drift -->

|  | complaints | issue name new to the train window (same product) | stable issue new to the train window |
|---|---|---|---|
| validation window | 600 | 25 (4.2 percent) | 0 |
| test window | 1,190 | 76 (6.4 percent) | 2 (0.2 percent) |

<!-- /results:issue_drift -->

The new names in the test window come from the August 2023 form change: "Problem with a company's investigation into an existing problem" under five products, "Repossession" for car loans (split out of "Struggling to pay your loan"), "Electronic communications" for debt collection (split out of "Communication tactics"), "Trouble accessing funds in your mobile or digital wallet", "Issue where my lender is my school" and two personal loan advertising and disclosure issues. Only the last two have no older issue to map to, which leaves the 2 complaints.

None of the 10,190 extract complaints lands on a dropped issue. On the whole export, 1,686,176 complaints from 2015-03-19 to 2024-02-09, 10,233 (0.6 percent) do, and 10,193 of those are from before April 2017, mostly old catch-all issues that the 2017 form split into several new ones. Per-product counts are in [docs/results/issue_labels.json](docs/results/issue_labels.json).

### Redaction ablation: keep vs mask vs drop

`python -m complaint_sorter.ablation` trains the tuned setting (calibrated linear SVM, word+char, alpha 2) three times, once per redaction mode, and scores each on the validation and test windows. Only the text cleaning changes. The split is by date, so every mode sees the same complaints, and a test checks that the sorted complaint ids of each window hash to the same value in all three runs.

Placeholders are common: 84.8 percent of train narratives, 79.3 percent of validation and 80.7 percent of test contain at least one `XX` placeholder.

<!-- results:ablation -->

| mode | val macro F1 | test macro F1 | test accuracy | test top-3 accuracy |
|---|---|---|---|---|
| keep (`XXXX` left as a word) | 0.802 | 0.753 | 0.750 | 0.916 |
| mask (`_redacted_`, `_date_`, `_amount_`, the default) | 0.800 | 0.751 | 0.749 | 0.920 |
| drop (placeholders removed) | 0.794 | 0.751 | 0.749 | 0.918 |

<!-- /results:ablation -->

Per-class F1 on the test window:

<!-- results:ablation_per_class -->

| class | keep | mask | drop |
|---|---|---|---|
| credit_reporting | 0.647 | 0.652 | 0.657 |
| debt_collection | 0.622 | 0.617 | 0.619 |
| credit_card | 0.726 | 0.723 | 0.704 |
| prepaid_card | 0.859 | 0.862 | 0.859 |
| checking_savings | 0.697 | 0.702 | 0.702 |
| mortgage | 0.900 | 0.897 | 0.897 |
| student_loan | 0.939 | 0.930 | 0.930 |
| vehicle_loan | 0.734 | 0.733 | 0.733 |
| personal_loan | 0.692 | 0.689 | 0.695 |
| money_transfer | 0.710 | 0.710 | 0.716 |

<!-- /results:ablation_per_class -->

The three modes are within 0.0014 test macro F1 of each other, so on this extract the redaction mode makes no real difference. A paired count on the 1,190 test complaints says the same: against mask, keep changes 24 predictions, gets 8 right that mask got wrong and 7 wrong that mask got right; drop changes 14 predictions, 6 each way. A likely reason: placeholders are in 76 to 90 percent of the complaints of every class in the extract, so a placeholder token gets a low IDF weight and says little about the class, whatever it is called. Mask stays the default. The tuned setting was picked with mask, which if anything favours mask, and it still did not come out ahead. One training narrative is empty after drop because it was only placeholders. All numbers are in [docs/results/redaction_ablation.json](docs/results/redaction_ablation.json).

Raw numbers: [docs/results/tuning.json](docs/results/tuning.json), [docs/results/baseline_product.json](docs/results/baseline_product.json), [docs/results/bert_product.json](docs/results/bert_product.json), [docs/results/bench.json](docs/results/bench.json), [docs/results/bench_1_thread.json](docs/results/bench_1_thread.json), [docs/results/bootstrap.json](docs/results/bootstrap.json), [docs/results/calibration.json](docs/results/calibration.json), [docs/results/errors.json](docs/results/errors.json), [docs/results/error_sample.csv](docs/results/error_sample.csv), [docs/results/redaction_ablation.json](docs/results/redaction_ablation.json), [docs/results/split_gap.json](docs/results/split_gap.json), [docs/results/issue_labels.json](docs/results/issue_labels.json) and [docs/results/issue_model.json](docs/results/issue_model.json).

## How to run

Needs Python 3.12 or newer.

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt          # on linux, install cpu torch first: pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e .

pytest -q                                # all tests, offline
python -m complaint_sorter.tune          # try 20 settings on the validation window, about 3 minutes here
python -m complaint_sorter.run           # train the chosen product setting and the issue models, score both on the test window, about 2.5 minutes here
python -m complaint_sorter.transformer   # fine-tune the small BERT on cpu, downloads about 43 MB once, about 6.5 minutes here
python -m complaint_sorter.bench         # latency, throughput and train time of both saved models, about 15 s here
python -m complaint_sorter.bootstrap     # paired bootstrap interval on the macro F1 gap of both saved models, about 7 s here
python -m complaint_sorter.calibration   # ece and reliability figures of both saved models, about 12 s here
python -m complaint_sorter.confusion_figure  # confusion matrix figures from the saved results json, under 1 s
python -m complaint_sorter.errors        # rule tags on the test errors of both saved models and the hand label shares, about 8 s here
python -m complaint_sorter.ablation      # keep vs mask vs drop on the same rows, about 1 minute here
python -m complaint_sorter.splitgap      # time split vs 5 random splits of the same sizes, about 1.5 minutes here
python -m complaint_sorter.issues        # issue table coverage and issue name drift on the extract
python -m complaint_sorter.report        # write docs/FINDINGS.md from docs/results, about 1 s, --check only compares
python -m complaint_sorter.readme_tables # rewrite the README results tables from docs/results, --check only compares
streamlit run app/streamlit_app.py       # chat page at http://localhost:8501
python -m complaint_sorter.capture       # screenshot and gif of the running chat page, needs the capture extra, about 12 s here
```

To rebuild the extract from the source (downloads about 906 MB of parquet into `data/raw/`):

```
python -m complaint_sorter.fetch
python -m complaint_sorter.fetch --check-official   # shows the live CFPB file has no narrative column
python -m complaint_sorter.issues --raw-dir data/raw # issue table on every complaint in the export
python -m complaint_sorter.run --full --max-train-rows 300000  # full data, natural class mix, about 54 minutes and 28 GB here
```

The full run writes to `docs/results/full/` and `artifacts/full/`, so the extract results and the models the app loads stay as they are. Without `--max-train-rows` it fits on all 947,956 train complaints, which did not finish within 2 hours here.

How the pieces work, in plain terms: [docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md).

The current version is 1.0.0. What changed in each version is in [CHANGELOG.md](CHANGELOG.md), and the 1.0.0 release notes are in [docs/releases/v1.0.0.md](docs/releases/v1.0.0.md).

## What I learned

Every number here is in docs/results, and a test checks that.

- **The small transformer did not beat TF-IDF here.** On the test window the TF-IDF SVM gets 0.751 macro F1 and the small BERT 0.743. The paired bootstrap puts the gap at +0.008 with a 95 percent interval of -0.012 to +0.029, so on 1,190 test complaints I cannot call either one better. BERT took 378 s to train against 13.1 s and 8.06 ms per complaint against 2.08 ms. On this data and at this size, the cheap model is the sensible default. That is a statement about a 4 layer model fine-tuned on CPU with untuned settings, not about transformers in general.
- **The two models mostly fail on the same complaints.** 225 test complaints are wrong for both, 179 of them with the same wrong class, against 84 that only TF-IDF gets right and 74 that only BERT gets right. Debt collection called credit reporting is the biggest swap for both, 35 of 120. Two quite different models making the same mistake points at the text or the label more than at either model, which the hand labels below bear out.
- **Many errors are label questions, not model mistakes.** Of 100 TF-IDF errors read by hand, 22 were mainly about the predicted product but filed under another one and 21 were about both products, against 19 clear model misses. The labels are what consumers picked on the form, so part of the remaining error is not reachable by a better model.
- **A random split would have flattered the model.** The same setting gets 0.793 macro F1 on random splits of the same sizes against 0.751 on the newest months, a gap of +0.041. The smallest of the 5 random gaps is 0.033, so it is not seed noise. Most of the gap is in credit reporting and debt collection (per-class table above), which get only 0.652 and 0.617 F1 on the time split.
- **The taxonomy drift I expected to hurt did not.** 40.3 percent of test complaints carry a product name the train window never saw, after the 2023 rename, but accuracy on them is 0.754 (480 complaints) against 0.745 on names seen in training (710). Mapping old and new names to stable classes was enough. Debt collection kept its name and is still among the weakest classes, so the gap looks like a change in what people write, not in the labels. On the issue level the drift is small too: 76 test complaints (6.4 percent) have an issue name new to the train window.
- **The confidence numbers need a second look before anyone trusts them.** The TF-IDF SVM is underconfident: expected calibration error 0.084, with mean confidence 0.083 below accuracy. The small BERT has an ECE of 0.058.
- **The class mix matters as much as the model.** Trained and scored on the natural stream the TF-IDF model reaches 0.882 accuracy and 0.740 macro F1 on 118,944 test complaints, but that accuracy is mostly credit reporting, and the same model scores 0.678 macro F1 on the balanced test rows.
- **Some choices I expected to matter did not.** Keeping, masking or dropping the XXXX placeholders gives test macro F1 0.753, 0.751 and 0.751, no real difference.

## Next steps

- **A newer narrative source.** The export with narratives stops at 2024-02-09. If the CFPB puts the narrative column back, `python -m complaint_sorter.fetch --check-official` will show `"has_narrative": true`, and the first thing to run is the same time split on the newer months, to see whether the random split gap grows the further the test window is from training.
- **Route the issue with the product, not after it.** Top-1 issue accuracy is 0.603 with the true product and 0.476 with the predicted one, so a wrong product costs a lot. A model that ranks (product, issue) pairs together could recover some of that.
- **Rescale the TF-IDF confidence.** Fit a temperature or isotonic map on the validation window only and check the ECE again on the test window, so the confidence on the chat page means what it says.
- **Treat two-product complaints as two-product.** With 21 of 100 sampled errors about both products and top-3 accuracy at 0.920, showing the top two queues when the first two are close may help an analyst more than chasing a single label.
- **Give BERT a fair second try before dropping it.** Its learning rate, epochs and length were not tuned, and it only reads the first 256 tokens. A tuned run, scored with the same paired bootstrap, would say whether the tie holds.

## Limitations

- The data stops at 2024-02-09 because the CFPB stopped publishing narratives after that export. The "newest months" are late 2023 and early 2024, not today.
- The extract is capped per class and quarter, so it is close to balanced. The full-data run above scores the natural stream, but it trains on 300,000 of the 947,956 train complaints, uses settings tuned on the extract, and was run once with one seed. The small BERT, the bootstrap, calibration and error analysis are on the extract only.
- Labels are what consumers picked on the CFPB form, not checked routing decisions. Some are wrong, which puts a ceiling on any score.
- Narratives are cut to the first 4,000 characters.
- The error causes come from one labeller on 100 TF-IDF errors. The shares have intervals about 15 points wide, and the strong term list for the multi product rule is hand-picked and misses plurals and spellings not on it.
- The small BERT only reads the first 256 tokens of a complaint, and its settings (learning rate, epochs, batch size) were not tuned beyond the 4 vs 8 epoch check. The issue models are TF-IDF only, also when the app uses BERT for the product.
- The confidences on the chat page are the raw model probabilities. The TF-IDF ones run about 0.08 low on average (calibration section above) and are not rescaled yet.
- The issue model trusts the product model: a wrong product always gives a wrong issue. A joint model that ranks (product, issue) pairs could recover some of those, and is not tried here.
- The issue table is a judgement call where an old issue was split into several new ones. Those are dropped unless the new form lists the old name as a sub-issue, and some merges (for example billing statement problems into `making_payments` for credit cards) are the closest fit, not an exact match.
- The app is a study tool for one complaint at a time. It is not a production routing service and has no authentication or logging.

## License

MIT. The CFPB data is US government open data in the public domain; the mirror is CC0.
