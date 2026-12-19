# Design: complaint-sorter

## Problem
A consumer-finance operations or compliance analytics team gets thousands of free-text complaints and must route each to the right product and issue queue. The analyst has to say whether a small fine-tuned transformer is worth its cost over a TF-IDF linear model, and where each one fails. Random splits flatter text models, so the test is forward in time. Both models train on older CFPB complaints and are tested on the newest months. The report gives per-class precision, recall and F1, a confusion matrix and a written error analysis. The error analysis uses real misclassified complaints. It covers XXXX redaction placeholders, CFPB product-name changes over time, and confusion between near-identical issues. A chat-style page lets a reviewer paste a complaint and see the predicted product and issue with confidence.

Target roles: Data analyst, data scientist, machine learning or NLP intern, analytics and operations roles in fintech, banking and compliance

## Data (real, public)
- CFPB Consumer Complaint Database, Feb 2024 export with consumer narratives, via the CC0 mirror https://huggingface.co/datasets/BEE-spoke-data/consumer-finance-complaints (config has-text) (US government open data, public domain (CFPB); mirror licence CC0-1.0)
- CFPB live bulk CSV, only to check its columns: https://files.consumerfinance.gov/ccdb/complaints.csv.zip (US government open data, public domain (CFPB))
- google/bert_uncased_L-4_H-256_A-4 small BERT weights (anonymous download, no sign-in): https://huggingface.co/google/bert_uncased_L-4_H-256_A-4 (Apache-2.0)

Change from the first plan (2026-12-19): the live CFPB bulk file and search API no longer include the "Consumer complaint narrative" column (`python -m complaint_sorter.fetch --check-official` shows this), so the project reads the last CFPB export that still had narratives, from a public CC0 mirror. Its newest complaint is from 2024-02-09, so the "newest months" test window is 2023-10-01 to 2024-02-09. The datasets-server filter API on the mirror was tried for small date-window pulls but timed out on large offsets, so the fetch script downloads the three parquet shards instead. See docs/DATA.md.

Project type: analysis-report

## Architecture
ml-model-service; UI: chat; stack: Python 3.12 (scikit-learn 1.10 needs 3.12 or newer), pandas, scikit-learn (TfidfVectorizer, LogisticRegression, LinearSVC, probability calibration), Hugging Face transformers and datasets with PyTorch on CPU (small BERT, 4 layers, 256 hidden), Streamlit chat elements (st.chat_input, st.chat_message), matplotlib, pytest, joblib

## Modules
- fetch: downloads the parquet shards of the narrative export, caches them on disk, cuts a stratified extract per class and quarter, and can check the live CFPB header
- clean: normalises text and compares keeping vs masking XXXX redaction tokens as an ablation
- labels: maps CFPB product names across taxonomy changes to a stable set of classes and keeps issue as a second target within product
- split: forward-in-time train, validation and test windows with no overlap, plus a random split run only to show how much it inflates scores
- baseline: TF-IDF word and character n-grams with logistic regression and linear SVM, class weights, tuned on the validation window
- transformer: fine-tunes the small BERT on a capped sample on CPU, records training time and CPU inference latency per complaint
- evaluate: per-class precision, recall and macro/weighted F1, confusion matrix, calibration curve, bootstrap confidence intervals on the test window
- errors: pulls real misclassified complaints, groups them by cause (taxonomy drift, redaction, multi-product narratives, near-duplicate issues) and counts each group
- report: writes docs/FINDINGS.md with tables, figures and quoted examples, and docs/HOW_IT_WORKS.md
- app: Streamlit chat page where a pasted complaint gets product and issue predictions from either model with top-3 confidence, plus the TF-IDF terms that drove the baseline result

## Results to measure
- Macro-F1 and per-class precision, recall and F1 for product on the held-out latest-months window, TF-IDF baseline vs fine-tuned small BERT
- Top-1 and top-3 accuracy for issue within predicted product
- Score gap between random split and time split, showing the inflation from leakage
- Bootstrap 95 percent confidence interval on the macro-F1 difference between the two models
- Share of test errors per cause group, from hand-labelled sample of 100 errors
- Expected calibration error of each model
- CPU inference latency per complaint and training time for each model

## Tests
- Label-mapping test: each old and new CFPB product name maps to the expected stable class, checked against a hand-written table
- Split test: max training date is earlier than min test date and no complaint id appears in two windows
- Cleaning test: XXXX tokens, dates and amounts are masked or kept as specified on hand-written strings
- Metric test: per-class precision, recall and F1 equal values computed by hand on a 12-row confusion matrix
- Calibration test: predicted probabilities sum to 1 and the top-3 list is sorted
- Smoke test: the Streamlit app function returns a product, an issue and a confidence for a sample complaint, using a tiny saved model

## Demo
Screenshot of the Streamlit chat page. A reviewer pastes a complaint about an unknown debt collector call. The reply shows product Debt collection at 0.91, issue Attempts to collect debt not owed, top-3 alternatives, and the TF-IDF terms that drove it. Beside it is the FINDINGS.md confusion matrix for the time-split test window.
