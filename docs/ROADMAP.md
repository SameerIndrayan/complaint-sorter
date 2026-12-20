# Roadmap

The first session built the foundation on `main`: the data fetch script and committed extract, the label map, cleaning, the time split, the TF-IDF baseline, metrics, the benchmark, the Streamlit chat page, tests and CI. Every planned item after it is done and released as 1.0.0. Ideas past the release are in the Next steps section of the README.

## Done in the foundation

- `fetch.py` downloads the CC0 mirror of the Feb 2024 CFPB export and cuts a stratified extract (10,190 complaints), and checks the live CFPB header for the narrative column.
- `labels.py` maps 21 raw product names to 10 stable classes.
- `clean.py` keeps, masks or drops the XXXX placeholders.
- `split.py` gives train, validation and test windows by date.
- `baseline.py`, `evaluate.py`, `run.py` and `bench.py` give the first measured results on the test window.
- `app/streamlit_app.py` is the chat page for one complaint at a time.

## Done since

- Tuned the TF-IDF baseline on the validation window (`tune.py`). The calibrated linear SVM on word+char features won and is now what `run.py` trains.
- Measured the XXXX redaction ablation (`ablation.py`). Keep, mask and drop are within 0.0014 test macro F1, so mask stays the default.
- Measured how much a random split inflates the scores (`splitgap.py`). Random splits of the same sizes score 0.793 test macro F1 on average against 0.751 on the time split.
- Mapped CFPB issue names across the taxonomy changes (`labels.py`, checked by `issues.py`). 236 (product, issue) names go to 72 stable issues or an explicit drop. In the test window, issue names new to the train window fall from 6.4 to 0.2 percent of complaints.
- Predicted the issue within the predicted product (`issue_model.py`), one TF-IDF logistic regression per product class. Test issue top-1 and top-3 are 0.603 and 0.889 with the true product and 0.476 and 0.686 with the predicted product.
- Fine-tuned the small BERT on CPU (`transformer.py`), 4 layers and 256 hidden, max length 256, seed 0. Test macro F1 is 0.743 against 0.751 for TF-IDF, with 378 s of training against 13.1 s.
- Benchmarked both models side by side (`bench.py`). On 20 PyTorch threads BERT takes 8.06 ms per complaint and 1,208 complaints/s in batch against 2.08 ms and 1,530/s for TF-IDF, with 378 s of training against 13.1 s (numbers from the 1.0.0 rerun).
- Put a paired bootstrap interval on the macro F1 gap (`evaluate.paired_bootstrap`, `bootstrap.py`). Over 10,000 resamples of the 1,190 test complaints, TF-IDF minus BERT is +0.0082 with a 95 percent interval of -0.0123 to +0.0290, so the gap is within noise.
- Measured calibration on the test window (`evaluate.expected_calibration_error`, `calibration.py`). With 10 equal-width bins, ECE is 0.084 for TF-IDF and 0.058 for BERT. TF-IDF is underconfident (mean confidence 0.666 against 0.749 accuracy) because of the one-vs-rest sigmoids in `CalibratedClassifierCV`, BERT is overconfident between 0.6 and 0.9. Reliability curves are in `docs/figures`.
- Drew row-normalised confusion matrices for both models from the saved results json (`confusion_figure.py`), in `docs/figures`. The biggest swaps are the same for both: 35 of 120 debt collection complaints called credit reporting, and 29 (TF-IDF) or 30 (BERT) of 120 money transfer complaints called checking or savings.
- Pulled and grouped the real test window errors (`errors.py`). Four rule tags on every error of both models, and 100 random TF-IDF errors read and hand-labelled in `docs/results/error_sample.csv`: 22 filed under another product, 21 vague, 21 about both products, 19 clear model misses, 7 redaction, 6 a third product, 4 a shared credit report issue.
- Wrote the findings report (`report.py`). It renders `docs/FINDINGS.md` from the results json files, the hand-labelled error sample and the narratives in the extract, so the report is never edited by hand. A test and a CI step fail if the committed file differs from a fresh render.
- Ran on the full narrative data (`run.py --full`). 300,000 random train complaints of 947,956 and the whole validation and test windows (118,944 test complaints, 69.3 percent credit reporting). Test accuracy 0.882 and macro F1 0.740, against 0.804 and 0.640 for the extract-trained model on the same rows. Results in `docs/results/full`, 54 minutes and 27.7 GB here.
- Let the chat page pick the product model (`app/streamlit_app.py`). TF-IDF by default or the small BERT, each with the top 3 products and top 3 issues. Terms only for TF-IDF, and the issue always from the TF-IDF issue models.
- Scripted the screenshot and GIF of the chat page (`capture.py`). Playwright drives the running app in headless Chromium with test window complaint 7625159 for both models, and the README images are retaken from the current models.
- Brought the architecture diagram and HOW_IT_WORKS up to date with the code. Every module in `src/complaint_sorter/` has a box in the README diagram and a section in HOW_IT_WORKS, the error groups have their own table with Wilson intervals, and `tests/test_docs.py` fails if a module or a group is missing.
- Generated the README results tables (`readme_tables.py`). All 22 tables in the README results section are written from `docs/results` between marker comments, CI fails if one is stale, and the README has the CI badge. It fixed two hand-typed numbers (0.784 to 0.785, 0.795 to 0.794).
- Added CHANGELOG.md in Keep a Changelog style, with a dated 0.1.0 heading for the foundation and an Unreleased section for everything since. `tests/test_changelog.py` fails if the newest version heading differs from pyproject.toml or `complaint_sorter.__version__`.
- Wrote What I learned and Next steps in the README from the measured results: the TF-IDF vs small BERT tie, the random split gap, the taxonomy drift that did not hurt and what to run next. `tests/test_learned.py` fails if a number in either section is not in docs/results.
- Released 1.0.0 on 2026-12-20. Version 1.0.0 in pyproject.toml and `complaint_sorter.__version__`, the Unreleased entries moved under a dated 1.0.0 heading in CHANGELOG.md, run, bench and report rerun on the release code (same scores, new timings), and release notes in `docs/releases/v1.0.0.md`.
