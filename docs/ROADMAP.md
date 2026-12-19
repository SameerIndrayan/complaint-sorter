# Roadmap

The first session built the foundation on `main`: the data fetch script and committed extract, the label map, cleaning, the time split, the TF-IDF baseline, metrics, the benchmark, the Streamlit chat page, tests and CI. Everything below comes next, one pull request per item, in this order.

1. **Tune the TF-IDF baseline on the validation window**: Add a tuning step that tries alpha values, word-only vs word+char features, and a LinearSVC with probability calibration (CalibratedClassifierCV), picking the best by validation macro F1 only.
2. **Measure the XXXX redaction ablation: keep vs mask vs drop**: Run the baseline with each redaction mode on the same time split and save the scores per mode.
3. **Show how much a random split inflates the scores**: Score the baseline on a random split with the same window sizes as the time split (split.random_split already exists) and report the gap.
4. **Map CFPB issue names across taxonomy changes**: Add an issue table to labels.py that maps old and new CFPB issue names to stable issue classes within each product (for example 'Cont'd attempts collect debt not owed' and 'Attempts to collect debt not owed').
5. **Predict issue within the predicted product**: Train one TF-IDF issue classifier per product class and report top-1 and top-3 issue accuracy on the test window, both with the true product and with the predicted product.
6. **Fine-tune a small BERT on CPU**: Add transformer.py that fine-tunes google/bert_uncased_L-4_H-256_A-4 (Apache-2.0, anonymous download) with Hugging Face transformers and PyTorch CPU on a capped training sample, with max length 256 and a fixed seed, and records training time.
7. **Benchmark both models side by side**: Extend bench.py to time the BERT model (single complaint latency p50/p95 and batch throughput on CPU) next to the baseline, plus training time for each.
8. **Bootstrap confidence interval on the macro F1 difference**: Add a paired bootstrap over test complaints (resample rows, score both models on the same resample) giving a 95 percent interval for macro F1 of each model and for their difference.
9. **Calibration curve and expected calibration error**: Compute expected calibration error (ECE) with equal-width bins and draw a reliability curve for each model on the test window.
10. **Confusion matrix figures for the test window**: Draw a row-normalised confusion matrix for each model with matplotlib and save it to docs/figures.
11. **Error analysis: pull and group real misclassified complaints**: Add errors.py that collects test-window errors and tags candidate causes with simple rules: taxonomy drift (raw product name not seen in training), heavy redaction (share of XXXX tokens), multi-product narratives (strong terms from two classes), near-duplicate issues. Then hand-label a random sample of 100 errors into cause groups in a committed CSV.
12. **Write docs/FINDINGS.md from the results**: Add report.py that renders docs/FINDINGS.md from the results json files: per-class tables for both models, confusion matrices, calibration, the bootstrap interval, the split gap, the redaction ablation and quoted misclassified complaints from the error sample.
13. **Run on the full narrative data, not only the extract**: Add a --full option that trains and scores on every 2020 to 2024 complaint from the downloaded parquet shards with the natural class mix, capped only by memory and CPU time.
14. **App: choose the model and show the issue**: Add a model selector (TF-IDF or small BERT) to the chat page and show product and issue with top-3 confidence for each, plus the TF-IDF terms when the baseline is used.
15. **Screenshot and GIF of the chat page**: Script the headless-browser capture of the running Streamlit page (pasting a real test-window complaint) and save a PNG and a short GIF under docs/.
16. **Update the architecture diagram and HOW_IT_WORKS**: Redraw the README mermaid diagram with the transformer, error and report modules now real (no dashed planned edges), and extend docs/HOW_IT_WORKS.md with sections on fine-tuning, calibration, the bootstrap and the error groups.
17. **Render README results from the results files and add the CI badge**: Add a small script that writes the README results tables between marker comments from docs/results/*.json, and add the GitHub Actions CI status badge.
18. **Add CHANGELOG.md with version headings**: Add CHANGELOG.md with a 0.1.0 heading for the foundation and an Unreleased section for the work since, in Keep a Changelog style.
19. **Add What I learned and Next steps to README**: Write two short README sections grounded in the measured results: what the comparison showed about TF-IDF vs a small transformer, the effect of the time split and the taxonomy drift, and what would come next (for example, a newer narrative source if the CFPB restores it).
20. **Release v1.0.0**: Bump the version to 1.0.0 in pyproject.toml and __init__, move the Unreleased changelog entries under a 1.0.0 heading with the date, rerun run, bench and report so every committed result matches the release code, and write release notes.

## Done in the foundation

- `fetch.py` downloads the CC0 mirror of the Feb 2024 CFPB export and cuts a stratified extract (10,190 complaints), and checks the live CFPB header for the narrative column.
- `labels.py` maps 21 raw product names to 10 stable classes.
- `clean.py` keeps, masks or drops the XXXX placeholders.
- `split.py` gives train, validation and test windows by date.
- `baseline.py`, `evaluate.py`, `run.py` and `bench.py` give the first measured results on the test window.
- `app/streamlit_app.py` is the chat page for one complaint at a time.
