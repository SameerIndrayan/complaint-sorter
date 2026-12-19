# Changelog

## [Unreleased]

- Tune the TF-IDF baseline on the validation window: `python -m complaint_sorter.tune` tries logistic regression and a calibrated linear SVM, word-only and word+char features and several alpha values, writes every score to docs/results/tuning.json, and `run.py` now trains the setting with the best validation macro F1. ([#21])
