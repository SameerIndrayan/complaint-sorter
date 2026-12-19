# Changelog

## [Unreleased]

- Tune the TF-IDF baseline on the validation window: `python -m complaint_sorter.tune` tries logistic regression and a calibrated linear SVM, word-only and word+char features and several alpha values, writes every score to docs/results/tuning.json, and `run.py` now trains the setting with the best validation macro F1. ([#21])
- Measure the XXXX redaction ablation: `python -m complaint_sorter.ablation` trains the tuned baseline with keep, mask and drop on the same rows and writes macro and per-class F1 per mode to docs/results/redaction_ablation.json. The three modes land within 0.0014 test macro F1 of each other. ([#22])
