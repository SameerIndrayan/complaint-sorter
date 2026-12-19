# Changelog

## [Unreleased]

- Tune the TF-IDF baseline on the validation window: `python -m complaint_sorter.tune` tries logistic regression and a calibrated linear SVM, word-only and word+char features and several alpha values, writes every score to docs/results/tuning.json, and `run.py` now trains the setting with the best validation macro F1. ([#21])
- Measure the XXXX redaction ablation: `python -m complaint_sorter.ablation` trains the tuned baseline with keep, mask and drop on the same rows and writes macro and per-class F1 per mode to docs/results/redaction_ablation.json. The three modes land within 0.0014 test macro F1 of each other. ([#22])
- Measure the random split gap: `python -m complaint_sorter.splitgap` scores the tuned baseline on the time split and on 5 random splits with the same window sizes and writes both to docs/results/split_gap.json. Random splits report 0.793 test macro F1 on average, 0.041 above the 0.751 of the time split. ([#23])
- Map CFPB issue names across taxonomy changes: `labels.py` now has an issue table that sends all 236 (product, issue) names in the 2015 to 2024 export to 72 stable issues within each product or an explicit drop, and `python -m complaint_sorter.issues` writes coverage and issue name drift to docs/results/issue_labels.json. ([#24])
