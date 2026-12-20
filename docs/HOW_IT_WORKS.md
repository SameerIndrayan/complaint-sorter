# How it works

This walks through the project in the order the data flows. It assumes you know basic Python and pandas and have seen a classifier before. Nothing more. If you want to see the numbers of sections 3 to 8 on one small complaint first, read [WORKED_EXAMPLE.md](WORKED_EXAMPLE.md), where every value can be redone with a calculator.

## 1. The data (`fetch.py`)

The CFPB (Consumer Financial Protection Bureau) publishes complaints people send about banks, lenders, debt collectors and similar companies. Each complaint has a date, a **product** and an **issue**, both picked by the consumer from drop-down lists. If the consumer agreed, it also has their own text, the **narrative**.

The live CFPB download no longer has the narrative column, so we use the last export that did (February 2024) from a public mirror. `fetch.py` downloads it and keeps a small sample in `data/extract/`. See [DATA.md](DATA.md) for the source and why.

What `python -m complaint_sorter.fetch` does, step by step:

1. Downloads the three parquet shards of the mirror (about 906 MB) into `data/raw/`, which git ignores.
2. Keeps complaints received from 2020-01-01 to 2024-02-09.
3. Gives each one a product class with `labels.py` (section 2) and drops the rows with no class.
4. Takes at most 60 complaints per class per calendar quarter, with a fixed seed. This is a stratified sample: every class and every quarter gets its own cap, so no class swamps the others and the newest months are not thinner than the old ones.
5. Cuts each narrative to its first 4,000 characters, so the committed file stays small.
6. Writes `data/extract/complaints_sample.csv.gz`, 10,190 complaints.

`--check-official` reads only the first 64 KB of the live CFPB zip file and prints the column names, which is how we know the narrative column is gone.

## 2. Labels that survive renames (`labels.py`)

The CFPB renamed products several times. "Credit reporting" became "Credit reporting, credit repair services, or other personal consumer reports" in 2017. In 2023 it became "Credit reporting or other personal consumer reports". "Credit card or prepaid card" was split back into "Credit card" and "Prepaid card" in the same change.

If we used the raw names as labels, the model would train on old names and then be tested on names it has never seen. So `labels.py` holds a hand-written table that maps all 21 raw names to 10 stable classes. Two old products need the sub-product too:

- "Credit card or prepaid card" with a prepaid sub-product (gift card, payroll card, government benefit card...) goes to `prepaid_card`, the rest to `credit_card`.
- "Consumer Loan" with a vehicle sub-product goes to `vehicle_loan`, the rest to `personal_loan`.

Two tiny products with no clear queue are dropped. The test `test_labels.py` checks every raw name against a table written by hand.

**Issues drift too.** The issue is the second thing a complaint gets routed on, for example "Attempts to collect debt not owed" inside debt collection. The CFPB renamed issues at the same points in time:

| product | older name | newer name |
|---|---|---|
| debt collection | Cont'd attempts collect debt not owed (until April 2017) | Attempts to collect debt not owed |
| credit reporting | Problem with a credit reporting company's investigation into an existing problem (until August 2023) | Problem with a company's investigation into an existing problem |
| mortgage | Loan modification,collection,foreclosure (until April 2017) | Struggling to pay mortgage |

So `labels.py` has a second table, `ISSUE_MAP`. It is keyed by the product class first, because the same issue name can mean different things in different products. "Fraud or scam" on an old prepaid card complaint is now "Problem with a purchase or transfer", but for money transfers it is still its own issue. It covers all 236 (product class, issue name) pairs that appear in the whole February 2024 export (2015 to 2024) and turns them into 72 stable issues across the 10 classes. Some rules it follows:

- **A plain rename** maps both names to the same stable issue.
- **An old catch-all that was split into several new issues** is mapped to one of them only when the new form lists the old name as a sub-issue. "Late fee" became a sub-issue of "Fees or interest", so it goes to `fees_interest`. Otherwise it is dropped on purpose (written as `None` in the table), for example "Account opening, closing, or management", which became three separate issues for bank accounts in 2017. A missing name raises an error instead of being dropped quietly.
- **A 2023 split is merged back.** In August 2023 the CFPB moved the repossession sub-issues of car loans out of "Struggling to pay your loan" into a new issue "Repossession". The test window starts after that, so a model trained on the old form never saw "Repossession". Both go to `struggling_to_pay`. "Electronic communications" in debt collection is handled the same way.
- **Credit report issues filed under another product** (for example "Incorrect information on your report" under a car loan) go to one `credit_report` issue for that product.
- **Stray names** that belong to a different product and show up a handful of times (for example "Closing on a mortgage" under credit reporting, 2 complaints) are dropped.

### Checking the issue table (`issues.py`)

`python -m complaint_sorter.issues` checks the table on the extract. None of the 10,190 extract complaints hits a dropped name. In the test window, 6.4 percent of complaints (76 of 1,190) have an issue name that the train window never had for that product. After mapping, 0.2 percent (2 complaints) have a stable issue the train window never had: personal loan advertising and disclosure issues, which were added to that product in 2023 and have no older version. With `--raw-dir data/raw` it also runs on all 1,686,176 complaints in the downloaded export, where 10,233 complaints (0.6 percent) hit a dropped name. 10,193 of those are from before April 2017.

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

### Does the choice matter? (`ablation.py`)

The default is mask. `ablation.py` checks whether the choice matters. It trains the tuned model three times, once per mode, on exactly the same complaints (the split is by date, not by text, and a test compares a hash of the complaint ids in each window across the three runs). Only the cleaning differs.

On this extract it does not matter: test macro F1 is 0.753 for keep, 0.751 for mask and 0.751 for drop. Comparing the predictions complaint by complaint, keep fixes 8 of mask's mistakes but makes 7 new ones, out of 1,190. That is noise. Placeholders are in 76 to 90 percent of the complaints of every class, so in TF-IDF terms the placeholder token is a near-universal word with a low IDF and no class signal, whichever spelling it has. Mask stays the default, since neither other mode beat it.

## 4. Splitting by time (`split.py`)

A random split puts complaints from the same week into both train and test. They share news events, company names and wording, so the test score looks better than it would on next month's complaints. Instead:

| window | dates | rows in extract |
|---|---|---|
| train | 2020-01-01 to 2023-06-30 | 8,400 |
| validation | 2023-07-01 to 2023-09-30 | 600 |
| test | 2023-10-01 to 2024-02-09 | 1,190 |

The test checks that the last training date is before the first test date and that no complaint id is in two windows.

### How much does the time split matter? (`splitgap.py`)

Instead of just saying a random split flatters the model, we measure it. `splitgap.py` takes the same 10,190 complaints, shuffles them, and deals them into train, validation and test windows of exactly the same sizes (8,400, 600, 1,190). The split is stratified, meaning each window gets the same class mix as the whole pool. Then it trains the same model with the same settings and scores the random test window. It does this 5 times with different random seeds, so we can see how much the number moves by luck alone.

| | test macro F1 |
|---|---|
| time split | 0.751 |
| random split, 5 seeds | 0.785 to 0.800, mean 0.793 |

The random split reports about 0.04 more macro F1. The seeds differ from each other by a standard deviation of only 0.006, so this is a real gap, not luck. Nearly all of it is in two classes, credit reporting (+0.14) and debt collection (+0.14).

A natural guess is the 2023 product rename: 40 percent of the time-split test complaints use a product name the model never saw in training. But we checked, and those complaints are scored as well as the others (accuracy 0.754 vs 0.745). The model only ever sees the narrative text, not the product name, so the rename does not hurt it directly. The gap is more likely drift in the text itself: what people complain about and how they write it changes from month to month, and a random split hides that by letting the model train on complaints from the very weeks it is tested on.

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

## 7. Linear SVM, calibration and tuning (`tune.py`)

Logistic regression is one of two linear models we try. The other is a **linear SVM** (`LinearSVC`). It also learns one weight per term per class (one class against the rest), but it is trained differently. It only cares about getting each complaint on the right side of the line with some margin, and ignores complaints that are already easily right. On sparse text features this often works a little better.

An SVM gives a score, not a probability. The app needs probabilities for its confidence and top-3 list, so we wrap the SVM in `CalibratedClassifierCV`:

1. The train window is cut into 3 folds.
2. An SVM is trained on 2 folds and scores the third fold, which it has not seen.
3. A sigmoid (`1 / (1 + exp(-(a x score + b)))`) is fitted per class to turn those unseen scores into probabilities. This is Platt scaling.
4. This repeats for each fold, and at prediction time the three calibrated SVMs are averaged.

That is why the SVM is about twice as slow per complaint: it runs three models. For the "terms that pushed it there" line we average the three SVMs' weights.

**Tuning** means picking the settings that are not learned from data. We try 20:

| choice | values |
|---|---|
| classifier | logistic regression, calibrated linear SVM |
| features | word only, word + character |
| alpha (regularisation, `C = 1/alpha`) | logistic regression 0.0625 to 1, SVM 0.5 to 8, five values each, doubling |

Each setting is trained on the train window and scored on the **validation** window by macro F1, and the highest wins. The test window must not help pick the setting, or its score would no longer be a fair estimate for new complaints. So `tune.py` splits with only the train and validation windows, and test rows are dropped before any text is read. `tests/test_tune.py` checks this two ways. First it overwrites every test-window complaint with a nonsense word and a label that does not exist, and checks the nonsense word is never read and the scores do not change. Second it checks the scores equal those from a tuning run with the test rows deleted.

To save time, the TF-IDF vocabulary is fitted once per feature set and shared by all the alphas and both classifiers. Another test checks this gives exactly the same validation scores as fitting the whole pipeline from scratch.

`tune.py` writes every setting and its score to `docs/results/tuning.json`. `run.py` reads the winner from that file, trains it on the train window and only then scores the test window, once.

One caution: picking the best of 20 on 600 validation complaints flatters the winner a bit. On this data the winner gained 0.019 macro F1 on validation over the old setting but only 0.006 on test.

## 8. Measuring it (`evaluate.py`)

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

### Drawing the matrix (`confusion_figure.py`)

Raw counts are hard to compare when classes have different sizes (student loan has 110 test complaints, the others 120). So the figure divides each row by its total. On the 12-complaint example above:

```
            predicted a     b     c
true a             60%   20%   20%     (3, 1, 1 out of 5)
true b             25%   75%    0%     (1, 3, 0 out of 4)
true c              0%    0%  100%     (0, 0, 3 out of 3)
```

Every row now sums to 100 percent. The diagonal (60, 75, 100) is the recall of each class, and an off-diagonal cell answers "of the complaints that really are a, what share went to b?". A class with no complaints at all would give a row of zeros instead of dividing by zero. `tests/test_confusion_figure.py` checks these exact numbers and that the figure writes them into the cells.

The script only reads the confusion matrix that `run.py` and `transformer.py` already saved in their results json, so redrawing the figure never retrains anything. On the real test window it shows that the swaps are one-sided: 35 of 120 debt collection complaints go to credit reporting, but only 10 of 120 credit reporting complaints go to debt collection.

## 9. The issue inside the product (`issue_model.py`)

An analyst routes a complaint to a product queue and then to an issue queue inside it. We do this in two steps:

1. The product model from sections 5 to 7 picks the product, say `vehicle_loan`.
2. A second, separate model that was trained **only on vehicle loan complaints** picks the issue among the vehicle loan issues (`managing_loan`, `end_of_loan`, `struggling_to_pay`, `credit_report`, `getting_loan`).

So there are 10 issue models, one per product. Each is the same kind of TF-IDF model as before, but trained on about 840 complaints instead of 8,400 and with 4 to 13 issues to choose from. Splitting it this way means the vehicle loan model never has to tell "Struggling to pay your loan" from a mortgage issue, and a product with a single issue would need no model at all.

Two choices are different from the product model:

- **Logistic regression, not the calibrated SVM.** Some issues have only one training complaint. The calibrated SVM cuts the training data into 3 folds and needs each class in every fold, which one complaint cannot do.
- **Class weighting is tried both ways.** Products were capped to be close to balanced, but issues are not: inside debt collection, "debt not owed" has 424 of 840 train complaints and "improper contact" has 24. Balanced weights help the rare issues and can cost accuracy on the common one. We try both, with 4 alphas, and pick on the validation window, by top-1 accuracy with the true product. Balanced weights won, but only by 0.003.

**Two ways to score it.**

- *With the true product*: use the issue model of the complaint's real product. This measures the issue step on its own. Test top-1 is 0.603 and top-3 0.889.
- *With the predicted product*: let the product model choose, then use that product's issue model. If the product is wrong, the issue is counted wrong, because the complaint is now in the wrong queue. Test top-1 is 0.476 and top-3 0.686.

The second number can never beat the first, and can never beat the product accuracy (0.749). A test checks both rules.

**A baseline to compare with.** Always guessing the most common issue of the product, without reading the text, gets 0.434 top-1 with the true product. So the text helps: 0.603 against 0.434. But for debt collection the issue model gets 0.517 against 0.500 for always saying "debt not owed", barely better.

**What the app shows.** The issue confidence is the probability the issue model gives, *assuming the product is right*. `route_confidence` multiplies it with the product confidence to give a rough chance that both are right. That multiplication is only fair if both probabilities are well calibrated, which is checked later (roadmap item on calibration).

The issue name shown is the raw CFPB name used most often for that issue in the training window, which is the current form's wording, for example "Attempts to collect debt not owed" rather than the 2017 "Cont'd attempts collect debt not owed".

## 10. A small fine-tuned BERT (`transformer.py`)

TF-IDF sees a complaint as a bag of words and short phrases. It does not know that "repo man took my truck" and "vehicle was repossessed" mean the same thing unless both phrasings were in the training data. A transformer reads the words in order and has already learned a lot about English from pretraining on books and Wikipedia, so in principle it can do better with less data. The question is whether it does, and whether that is worth the cost.

**The model.** `google/bert_uncased_L-4_H-256_A-4` is one of the small BERTs Google released. It has 4 layers, a hidden size of 256 and 4 attention heads, about 11 million parameters in total. BERT-base has 110 million. It is small enough to fine-tune on a laptop CPU.

**Tokens.** BERT does not use whole words. Its tokenizer splits text into pieces from a fixed list of 30,522 entries: common words stay whole and rare words are cut into pieces, so "refinance" becomes `ref`, `##ina`, `##nce`. The masked placeholders from `clean.py` turn into three pieces each, for example `_`, `date`, `_`. A `[CLS]` token is added at the start and `[SEP]` at the end.

**Max length 256.** Attention cost grows with the square of the length, so we cut every complaint to its first 256 tokens. On the extract the median complaint is 189 tokens (train) and 183 (test). 36.5 percent of training complaints and 34.9 percent of test complaints are longer and lose their end. TF-IDF reads the whole narrative, so this is a real handicap for BERT.

**Fine-tuning.** We put a fresh layer on top that maps the 256 numbers of the `[CLS]` token to 10 class scores. Then we train the whole network, the pretrained layers included, on our complaints:

1. Shuffle the training complaints (the shuffle uses its own seeded generator, so the order is the same on every run).
2. Take a batch of 32, run it through the model, compare the 10 scores with the true class using cross-entropy loss.
3. Backpropagate and take one AdamW step. The learning rate is `1e-4`. It rises from 0 over the first 10 percent of steps (warmup), then falls in a straight line to 0 at the end. Gradients are clipped to norm 1 so one odd batch cannot throw the weights off.
4. After each pass over the data (an epoch), score the validation window. Keep a copy of the weights with the best validation macro F1.

After 4 epochs the best copy is loaded back, and only then is the test window scored. The seed is fixed (`--seed 0`) for Python, NumPy and PyTorch.

**A cap on the training rows.** `--cap` sets the most training complaints per class (default 1000). The extract only has 840 per class in the train window, so here BERT sees the same 8,400 complaints as TF-IDF. The cap matters on the full data, where credit reporting has hundreds of thousands of complaints.

**Where the weights come from.** The main branch of the Hugging Face repo only has the weights in the old PyTorch pickle format, which current PyTorch refuses to load safely. The repo has an open pull request from the Hugging Face conversion bot that adds the same weights as `model.safetensors`, a format that cannot run code. We pin that commit (`43ca9bb...`). Downloads go to `artifacts/hf_cache/`.

**Tests without a download.** The unit tests build a tiny BERT with random weights (2 layers, hidden size 32) and a hand-written vocabulary of about 70 words. It learns the 9 hand-written complaints from the baseline tests, and the tests check probabilities, top-3 order, that a long text is cut to the max length, that the same seed gives the same weights, and that saving and loading gives the same answers.

**What it scored.** On the test window BERT gets 0.743 macro F1 against 0.751 for the tuned TF-IDF SVM, with 0.740 accuracy and 0.921 top-3 accuracy. Training took 378 seconds on 20 CPU threads, about 29 times the 13.1 seconds of the SVM. It wins on vehicle loans (+0.059 F1), credit reporting (+0.031) and debt collection (+0.020), and loses on prepaid cards (-0.075) and checking and savings (-0.064). Both models make the same two biggest mistakes: 35 debt collection complaints called credit reporting, and 29 (TF-IDF) or 30 (BERT) money transfer complaints called checking or savings. Whether the 0.008 gap is more than noise is checked with a bootstrap in section 12. It is not.

**Why not train longer?** Validation macro F1 was still going up at epoch 4 (0.703, 0.731, 0.762, 0.766), so we also ran 8 epochs. The best validation score was 0.767 at epoch 6, only 0.0016 higher, for twice the training time. That is too small a difference on 600 complaints to choose on, so 4 epochs stays the default. The 8 epoch run is kept in `docs/results/bert_product_8_epochs.json`. It scored 0.728 on test, which we only looked at after deciding.

## 11. Benchmark (`bench.py`)

Accuracy is half of the TF-IDF vs BERT question. The other half is cost: how long a model takes to train, and how long it takes to answer. `bench.py` loads both saved models and the test window and measures, for each:

- latency for one complaint at a time (as in the app): median (p50) and 95th percentile (p95) in milliseconds. The p95 is the time 95 percent of calls finish within, so it shows the slow calls the median hides
- throughput when the whole test window is scored in one call, in complaints per second
- training time, read from the result file the training run wrote

**One timing code for both models.** The two models are different kinds of objects, a scikit-learn pipeline and a PyTorch network, but both have a `top_k(texts, k)` method. The timers only call that method, so the same code times both and neither gets a different stopwatch. Five warmup calls come first, because the first calls pay one-off costs such as memory allocation. For throughput the whole window is scored three times and the fastest pass counts, since slower passes are mostly the computer doing something else at the same time.

**Testing a stopwatch.** Real times change from run to run, so a test cannot check them exactly. The tests hand the timers a fake clock and a fake model that moves the clock forward by 1 ms per word. Then the answers are known by hand: texts of 1, 2, 3 and 4 words take 1, 2, 3 and 4 ms, the median is 2.5 ms, and 4 texts in 10 ms is 400 per second.

**What it found.** On 20 PyTorch threads BERT takes 8.06 ms per complaint against 2.08 ms for TF-IDF, and scores 1,208 complaints per second in batch against 1,530. Training is 378 s against 13.1 s, 29 times longer. With PyTorch on 1 thread, BERT is faster for one complaint (3.39 ms), because one complaint is too little work to share between 20 threads, but its batch speed falls to 470 per second. TF-IDF does not use PyTorch, so it stays at about 2.1 ms and 1,530 to 1,643 per second. At a few milliseconds both are fast enough for a person pasting one complaint, so the real cost gap is in training and retraining.

It writes `docs/results/bench.json` (and `docs/results/bench_1_thread.json` for the 1 thread run), and the README table is copied from what it prints.

## 12. Is the gap real? The paired bootstrap (`bootstrap.py`)

TF-IDF scores 0.751 macro F1 and BERT 0.743. The test window is only 1,190 complaints. With a different 1,190 complaints from the same months, both numbers would move a little, and the order could flip. The bootstrap asks how much they would move, using only the complaints we have.

**One resample.** Draw 1,190 row numbers from 0 to 1,189 at random *with replacement*. Some complaints come up twice or three times, and about a third (on average 1/e, 36.8 percent) do not come up at all. Score both models on that resampled test set. This acts like a new test window drawn from the same kind of complaints.

**Many resamples.** Do it 10,000 times and keep three numbers each time: TF-IDF macro F1, BERT macro F1 and their difference. The 95 percent interval is the range between the 2.5th and 97.5th percentile of the 10,000 values (the percentile bootstrap). If the interval for the difference contains 0, the test window cannot tell which model is better.

**Why paired.** Both models are scored on *the same* resample each time. Some resamples happen to have many easy complaints and both models go up together. The difference cancels that shared luck. Here the two models' scores move together with a correlation of about 0.63 across resamples. The bootstrap standard deviation of the difference is 0.0105, against 0.0172 if the two models had been resampled separately. An unpaired comparison would give an interval about 1.6 times too wide.

**Macro F1 needs the whole resample.** Accuracy is an average over complaints, so the right-or-wrong of each complaint is all you need. Macro F1 is not: each class's F1 depends on its precision and recall, which depend on every complaint in the resample. So `evaluate.py` rebuilds the true positive, false positive and false negative counts per class for each resample, and uses F1 = 2 TP / (2 TP + FP + FN). That is the same F1 as 2PR / (P + R), written so that it never divides by zero. All 10,000 resamples are counted with NumPy `bincount` in blocks of 500, which takes about 0.2 seconds here.

**A class missing from a resample.** On 1,190 complaints with about 120 per class this practically never happens, but in small tests it does. A class that is neither in the truth nor in the predictions of a resample is left out of that resample's average, as scikit-learn does, instead of counting as F1 = 0, which would drag the scores down for no reason.

**Checks by hand.** If both models make exactly the same predictions, every resample gives the same F1 to both, so the difference interval must be exactly 0 to 0. A test checks this. Another test passes three resamples chosen by hand on a 4-row example and checks every number against values worked out on paper (for example, the difference interval at level 0.5 is 2/15 to 7/15). A third checks the per-resample macro F1 against scikit-learn's `f1_score` on 40 random resamples.

**What it found.** TF-IDF minus BERT is +0.0082, with a 95 percent interval of -0.0123 to +0.0290. The interval contains 0, so the gap is noise at this test size. TF-IDF is ahead in 78 percent of the resamples, which is not the same as a 78 percent chance that it is better, but shows the lean. Each model on its own has an interval about 0.047 wide (TF-IDF 0.726 to 0.773, BERT 0.718 to 0.766). Counting complaints gives the same picture: 84 complaints only TF-IDF gets right and 74 only BERT gets right, out of 1,190. A different random seed moves the interval ends by less than 0.0015.

So the honest conclusion is "the two models are about equally accurate on this extract, and TF-IDF is far cheaper", not "TF-IDF is more accurate".

`bootstrap.py` also checks that the saved models reproduce the macro F1 written by `run.py` and `transformer.py` (`matches_run_json` in `docs/results/bootstrap.json`), so the interval belongs to the models in the tables.

## 13. Does the confidence mean anything? Calibration (`calibration.py`)

A model is **calibrated** if, among all complaints where it says 0.8, about 80 percent are right. Accuracy does not tell you this: a model can be right 75 percent of the time and still say 0.99 every time. The chat page shows the confidence to a person, so it should be honest.

**First, sanity checks.** Before anything is scored, `calibration.py` checks that every row of `predict_proba` sums to 1, that each top-3 list goes from highest to lowest with no class twice, and that the first top-3 guess is the class with the highest probability. If any fails it stops, because the numbers after it would be meaningless.

**Confidence and right or wrong.** For each test complaint keep two things: the probability of the top class (the confidence) and whether that class is the true one.

**Bins.** Split 0 to 1 into 10 equal-width bins: (0, 0.1], (0.1, 0.2], ..., (0.9, 1]. A value on an edge, like exactly 0.7, goes to the lower bin. In each bin compute the mean confidence and the accuracy. The **reliability curve** plots accuracy against mean confidence, one point per bin. A calibrated model sits on the diagonal. Points above it mean the model is right more often than it says (underconfident), points below mean it is overconfident.

**ECE.** Expected calibration error is the gap in each bin, weighted by the share of complaints in that bin:

```
ECE = sum over bins of (complaints in bin / all complaints) x |accuracy in bin - mean confidence in bin|
```

Worked example from the test file, 8 complaints:

| bin | confidences | right? | sum of confidences | number right | gap x count |
|---|---|---|---|---|---|
| (0.9, 1] | 0.95, 0.92 | yes, yes | 1.87 | 2 | 0.13 |
| (0.8, 0.9] | 0.85 | no | 0.85 | 0 | 0.85 |
| (0.6, 0.7] | 0.70, 0.65, 0.62 | yes, no, no | 1.97 | 1 | 0.97 |
| (0.3, 0.4] | 0.40, 0.35 | yes, no | 0.75 | 1 | 0.25 |

In a bin, count x |accuracy - mean confidence| is just |number right - sum of confidences|, so ECE = (0.13 + 0.85 + 0.97 + 0.25) / 8 = 2.2 / 8 = 0.275. The test checks the code gets exactly this. Note 0.70 and 0.40 sit on bin edges and go down.

**MCE, Brier and log loss.** The maximum calibration error is the worst single bin gap; a bin with one complaint can set it, so read it with the bin counts. The **Brier score** is the squared distance between the whole probability row and the one-hot truth (0 is perfect, 2 is all mass on a wrong class), and **log loss** is minus the log of the probability given to the true class. These two also reward being right and sure, not just honest, so a model can have lower ECE and still a worse Brier score.

**What it found.** TF-IDF has ECE 0.084 and is underconfident: it says 0.666 on average and is right 74.9 percent of the time. BERT has ECE 0.058, overconfident between 0.6 and 0.9 and underconfident below 0.5 and above 0.9, so its errors partly cancel.

**Why TF-IDF is underconfident.** A linear SVM gives scores, not probabilities. `CalibratedClassifierCV` fits a sigmoid per class, that class against all the rest, on 3 folds of the training data. Each sigmoid looks at its own class's score alone. It does not know that this score was the highest of ten, which is extra evidence for the top class. So the top probability comes out too low. Then each row is divided by its sum and the 3 folds are averaged, which shaves off a little more. The script measures each step on the test window: 0.700 for the top one-vs-rest sigmoid, about 0.68 after dividing by the row sum, 0.666 after averaging the folds. The same shortfall is there on the validation window (ECE 0.130), so it is the method, not the newer complaints.

**Bin choice matters.** With few complaints per bin the accuracy in a bin is noisy, and with few bins different confidences get lumped together. BERT's ECE is 0.040 with 5 bins and 0.059 with 20, so compare ECE values only at the same bin count. 10 is the headline here.

## 14. Where and why it goes wrong (`errors.py`)

A confusion matrix says how often debt collection is called credit reporting. It does not say why. For that you have to read the complaints. `errors.py` does it in two steps.

**Step 1, rules on every error.** Each wrong test complaint gets four yes/no tags from simple rules:

| rule | fires when | example |
|---|---|---|
| taxonomy drift | the raw product name never appears in the train window | "Credit card", which only exists after the 2022 split |
| heavy redaction | `XX` placeholders are at least 1 token in 10 | "XXXX XXXX paid me on XX/XX/XXXX" is 3 of 6 |
| multi product | a strong term of the true class and one of the predicted class are both in the text | "collection agency" and "TransUnion" |
| near duplicate issue | the issue the consumer picked also exists under the predicted product | "Incorrect information on your report" filed under a credit card |

The strong terms are a short hand-written list per class ("escrow" for mortgage, "Zelle" for money transfer and so on), matched as whole words, so "atm" does not fire inside "treatment" and "ebt" does not fire inside "debt". The tests check each rule on strings like these.

A rule that tags many errors is not automatically a cause. If 40 percent of errors are renamed products but 40 percent of the right answers are too, the rename is not why the model fails. So the script also compares the error rate of complaints with and without each tag. On the TF-IDF model, renamed products go wrong 24.6 percent of the time and the rest 25.5 percent, so the label map handles the renames. Heavily redacted complaints go wrong 36.7 percent of the time against 23.5 percent, so redaction matters.

**Step 2, read a sample by hand.** Rules only see the surface. 100 of the 299 TF-IDF errors are drawn at random with a fixed seed, and each one is read in full and put in one group: filed elsewhere (the text is about the predicted product), both products, a third product, a shared credit report issue, redaction (the one word that names the product is `XXXX`), vague, or model miss (the product is clear and the model still got it wrong). The labels and a one-line reason each sit in `docs/results/error_sample.csv`, and the script counts them.

**Why a random sample.** Picking the most interesting errors would overstate whatever made them interesting. A random 100 out of 299 gives shares you can generalise to all the errors, with an interval. The interval is the Wilson interval. For 20 of 100 it works out as

- p = 0.20, z = 1.96, z²/n = 0.0384
- centre = (p + z²/2n) / (1 + z²/n) = (0.2 + 0.0192) / 1.0384 = 0.211
- half width = z × sqrt(p(1 − p)/n + z²/4n²) / (1 + z²/n) = 1.96 × 0.0412 / 1.0384 = 0.078
- so 13.3 to 28.9 percent

It is used instead of p ± 1.96 × sqrt(p(1 − p)/n) because that simpler one gives a zero width interval at 0 of 100 and can go below 0 for small shares. With 100 labels every share is uncertain by about ±8 points, which is why the groups are reported as rough sizes.

### The error groups

Each sampled error goes in exactly one group, and the note column in the csv says why. The first four are **label problems**: the model's answer is defensible and the consumer's form choice is the odd one out. The last three are about the text or the model.

| group | what it means | count of 100 | 95% Wilson interval | median confidence | BERT right |
|---|---|---|---|---|---|
| filed elsewhere | the text is mainly about the predicted product, the consumer picked another one on the form | 22 | 15.0 to 31.1 | 0.66 | 2 |
| both products | the text is about the true and the predicted product, either queue is defensible | 21 | 14.2 to 30.0 | 0.58 | 6 |
| third product | the text is mainly about a product that is neither the true nor the predicted one | 6 | 2.8 to 12.5 | 0.55 | 0 |
| shared issue | a credit report issue filed under a lender product, so the text reads like credit reporting | 4 | 1.6 to 9.8 | 0.80 | 0 |
| vague | too short or too general to name a product, or a legal template letter | 21 | 14.2 to 30.0 | 0.35 | 3 |
| redaction | the word that names the product, app or card is `XXXX` | 7 | 3.4 to 13.7 | 0.43 | 1 |
| model miss | the product is clear from the text, sometimes only from a lender's name, and the model still got it wrong | 19 | 12.5 to 27.8 | 0.41 | 11 |

"Median confidence" is the TF-IDF model's top probability on those wrong answers, and "BERT right" counts how many of the group the small BERT gets right. All three columns come from `docs/results/errors.json`, and a test checks this table against it.

Two things to read off it. First, the label problem groups are wrong with fairly high confidence (median 0.55 to 0.80), while vague, redaction and model miss are wrong with low confidence (0.35 to 0.43). In the sample, 34 of the 47 text or model errors are under 0.5 confidence, against 15 of the 53 label problems. So a rule like "send anything under 0.5 to a person" would catch most of the errors a person could fix, and fewer of the ones where the form choice itself is the problem. Second, BERT fixes 11 of the 19 model misses but only 12 of the 81 others, so the two models mostly disagree where the text is clear, and agree where the label is the problem.

**What it found.** About half of the sampled errors (53 of 100) are label problems, where the text fits the predicted queue as well or better than the one the consumer picked. All 11 sampled debt collection complaints called credit reporting are credit bureau dispute letters filed under debt collection. 19 are clear model misses, and BERT gets 11 of those right but only 12 of the other 81. Only 1 of the 7 complaints where the key word is redacted crosses the heavy redaction threshold: what matters is which word is hidden, not how many.

**Limits.** One person labelled each complaint once. Two of the groups, both products and filed elsewhere, blur into each other, so the note column says why each label was picked.

## 15. The report (`report.py`)

Every step above writes a json file to `docs/results`. `report.py` reads those files and the hand-labelled csv and writes one markdown file, [FINDINGS.md](FINDINGS.md), that a manager can read top to bottom. It does not train or load a model, so it runs in about a second.

Three choices keep the report honest:

- **Generated, never typed.** Every number in it is formatted from a json value. If a model is retrained, rerunning `report.py` updates the report. `python -m complaint_sorter.report --check` renders it again and fails if the file on disk is different, and CI runs that check. A hand edit or a forgotten rerun fails the build.
- **Verdicts follow the numbers.** Sentences such as "the two models are tied" come from a rule, not from the writer. The bootstrap sentence says tied only if the 95 percent interval on the gap contains 0. Otherwise it names the better model. The test changes the fixture's interval and checks that the sentence changes with it.
- **Quotes are picked by a fixed rule.** For each hand-labelled cause the report quotes the first sampled complaint, by complaint id, cut to about 320 characters at a word boundary. Picking the most striking example would make each cause look clearer than it is. The narrative text comes from the committed extract, with the CFPB's own XXXX redaction left in.

The test renders the report from a 3-class fixture whose numbers can be checked by hand. For example, the TF-IDF confusion matrix [[3, 1, 1], [1, 3, 0], [0, 0, 3]] gives class a a precision of 3/4, a recall of 3/5 and an F1 of 2/3. The test then looks for the row `| a | 0.750 | 0.600 | 0.667 |` in the output.

Writing the quotes turned up one wrong hand label. The note on complaint 8012801 had been copied from another complaint (7743307, a RefiJet car loan refinance). Its real text is about Cash App freezing a paycheck that was deposited into the app, filed as checking. That fits both the true and the predicted queue, so the label moved from third product to both products.

### The errors part (`findings_errors.py`)

The errors section is the longest part of FINDINGS.md, so it has its own file. `report.py` builds the sections about the models and asks `findings_errors.py` for the rest. The section has three pieces, each in its own function: the rule tag tables for every test error, the hand-labelled cause table, and the quoted complaints. Each piece shows up only when its input exists. The rule tags are always there. The hand-label table needs `hand_labels` in `errors.json`. The quotes also need every row of `error_sample.csv` to have a cause. This file also reads the csv and pulls the narrative of each quoted complaint out of the extract.

### Shared formatting (`markdown.py`)

FINDINGS.md and the README tables print the same numbers, so both use one set of small helpers: `f3` gives three decimals (2/3 prints as 0.667), `pct` gives a percent, `signed` puts a plus sign on a gap (+0.008), and `table` builds a markdown table. `shorten` and `md_escape` prepare the quoted complaints. Before, `readme_tables.py` imported these from `report.py`. Now neither script depends on the other, and a test checks that both use the same functions, so they always round the same way.

### The README tables (`readme_tables.py`)

The README has its own results tables, shorter than FINDINGS.md. They used to be typed in by hand after each run, and two numbers had drifted: the lowest random split macro F1 was written 0.784 when the json says 0.7845 (0.785 rounded), and the validation score of the drop mode was written 0.795 when the json says 0.7945 (0.794). Small, but a typed number can always be wrong.

Now each table sits between two HTML comments that GitHub does not show:

```
<!-- results:bootstrap -->
| test window macro F1 | point | 95 percent interval | bootstrap sd |
...
<!-- /results:bootstrap -->
```

`readme_tables.py` has one small function per name (`bootstrap`, `swaps`, `cost` and so on). Each reads the json files it needs and returns a markdown table. The script finds every marker pair, throws away whatever is between them and puts the fresh table there. Text outside the markers, including the sentences that explain the tables, is not touched. A marker with no writer, a start with no end, or the same name twice stops the script with an error instead of guessing.

A few rules are in the code rather than in someone's head: the better model is in bold only when the two numbers print differently, lower is better for times, a tie in the tuning grid keeps the smaller alpha, and the swaps table reads each swap off both models' confusion matrices so a swap that is only in one model's top 5 still gets a count for the other.

`python -m complaint_sorter.readme_tables --check` renders the tables and fails if the README differs, and CI runs it next to the FINDINGS check. The tests fill a small fixture README from hand-made results for two classes, for example a TF-IDF confusion matrix of [[3, 1], [2, 4]] must give checking_savings a precision of 3/5 and a recall of 3/4, and they check that a changed json or a hand edit inside a block makes `--check` fail.

### The worked example (`worked_example.py`)

[WORKED_EXAMPLE.md](WORKED_EXAMPLE.md) is the method at a size you can check by hand. `worked_example.py` trains the real `TfidfBaseline` on nine short complaints written for the page (three classes, three each), word block only and plain logistic regression, and routes one redacted complaint. It prints every step: the cleaned text, which tokens the vocabulary drops and why, the IDF from `ln((1 + n) / (1 + df)) + 1`, the TF-IDF values, one score per class as a sum of value x weight, the softmax that turns the scores into the probabilities `predict_proba` returns, and the `top_terms` list. Then it scores six test complaints with `evaluate.summarize` and works out precision, recall and macro F1 from the confusion matrix.

Like the report, the page is generated, never typed, and `--check` fails if it is stale. Two choices keep it checkable. The char block and the calibrated SVM are left out, because hundreds of char n-grams and three averaged sigmoid fits cannot be redone on paper. And the learned weights are printed to three decimals, so the page also says how far the sums from those rounded weights land from the real scores (under 0.002). `tests/test_worked_example.py` checks the IDF, the length, the softmax and the metrics against values worked out on paper.

## 16. The app (`predict.py`, `app/streamlit_app.py`)

`predict.route` cleans one pasted complaint the same way as in training, asks the product model for its top 3, collects the driving terms, and if the issue models are saved (`artifacts/issue_models.joblib`) asks the predicted product's issue model for its top 3 issues. The Streamlit page wraps that in a chat layout with `st.chat_input` and `st.chat_message`. If nothing a model can read is left once the placeholders are dropped, it refuses, because there is nothing to classify. "Something to read" means at least two letters or digits in a row (`has_words` in `clean.py`), the same smallest word the TF-IDF word block counts. Checking only for an empty string was not enough: `XXXX/XXXX` or `XX/XX/XXXX.` leave a lone `/` or `.`, and before this check the saved TF-IDF model answered `XXXX/XXXX` with credit reporting at 0.578, built only from the `_redacted_` token. A text with one real word, such as `XXXX/XXXX escrow`, still gets an answer.

`route` does not care which product model it gets, as long as the model has a `top_k` method that returns classes with probabilities, highest first. The TF-IDF model and the BERT wrapper both have one, so a radio button on the page picks which one answers. Two things differ:

- **Terms.** For TF-IDF, a class score is a sum of `tfidf value x weight` over the words in the complaint (section 5), so the biggest pieces of that sum are an honest answer to "which words drove this". BERT mixes every token with every other token through 4 attention layers, so there is no single weight per word to read off. Showing "important words" for BERT would need a separate method (for example removing one word at a time and watching the probability), which is not built. So the page shows terms only for TF-IDF.
- **Issue.** There is only a TF-IDF issue model per product. With BERT, the product comes from BERT and the issue from the TF-IDF issue model of that product. If BERT and TF-IDF pick the same product, the issue answer is identical, which is why the README example shows 0.82 for both.

Each answer keeps the name of the model that made it, because the chat history can hold answers from both after the picker is switched.

### The screenshot and GIF (`capture.py`)

The images in the README are taken from the real page by a script, so they can be retaken whenever the models change. It starts Streamlit in the background, waits until its health address answers, and drives a headless Chromium browser with Playwright the way a person would: click the model, type the complaint, press Enter, wait until the "Product from ..." caption shows up. A screenshot after every few typed words becomes one GIF frame, and Pillow joins the frames into a looping GIF with a longer pause on each answer. The complaint has to come from the test window, because a complaint the model trained on would make the answer look better than it is.

## 17. The end-to-end run (`run.py`)

`python -m complaint_sorter.run` is the one command that goes from the committed extract to a trained model and its scores. In order it:

1. reads the winning setting from `docs/results/tuning.json` (section 7), unless a flag such as `--alpha` overrides it
2. loads the extract and adds the product and issue labels (section 2)
3. cleans the narratives in mask mode (section 3) and splits them by date (section 4)
4. trains the TF-IDF product model on the train window (sections 5 to 7) and scores validation and test (section 8)
5. trains one issue model per product and scores the issue with the true and with the predicted product (section 9)
6. saves both models to `artifacts/` and their scores to `docs/results/baseline_product.json` and `docs/results/issue_model.json`

Everything after that (benchmark, bootstrap, calibration, errors, figures, report, app) loads the saved model instead of training again, so the numbers in every file belong to the same model. `transformer.py` is not part of this run, because it takes minutes and a download. It uses the same `load_extract`, cleaning, split and metrics, so its scores are comparable. CI runs `run.py` on every push, then the other scripts on its output, but writes to `/tmp` so the committed results stay as they are.

### The full data run (`run.py --full`)

The extract takes at most 60 complaints per class per quarter, so all 10 classes are about the same size. That makes per-class scores easy to compare, but it is not what a routing desk sees. In the real test window 69.3 percent of complaints are credit reporting and only 0.7 percent are prepaid card.

`--full` reads the parquet shards that `fetch.py` downloaded, keeps every complaint from 2020-01-01 to 2024-02-09 with the same cleaning and labels as the extract, and runs the same training and scoring. Nothing is sampled per class.

**Why accuracy and macro F1 split apart.** Take a "model" that answers credit reporting for every complaint in the full test window. Its accuracy is 82,461 / 118,944 = 0.693. Credit reporting gets precision 0.693 and recall 1, so its F1 is 2 x 0.693 / 1.693 = 0.819. The other nine classes are never predicted, so their F1 is 0. Macro F1 is the plain average, 0.819 / 10 = 0.082. Accuracy rewards the big class, macro F1 treats every queue the same. On the natural stream you need both.

**Comparing fairly.** A score on the full test window and a score on the extract test window are on different rows, so a gap between them could just be the rows. The run therefore also scores:

- the full model on the 1,190 extract test complaints, which are all inside the full test window
- a model trained on the extract, with the same settings, on the full test window

Then each comparison is two models on the same rows. The result: each model wins on the mix it was trained on (README, full data section).

**Why the lean toward the big class survives class weights.** `class_weight="balanced"` makes each credit reporting mistake count less in the SVM loss, in proportion to how common the class is. But the calibrated SVM also fits a sigmoid per class on held-out folds of the train data, and those folds have the natural mix with no weights. So the probabilities learn that most complaints are credit reporting again. That is a likely reason, not something this run proves.

**Memory and time.** TF-IDF on word+char n-grams stores about 1,100 non-zero values per complaint. For 948k train complaints that is about a billion values, roughly 12 GB as a sparse matrix, before the model makes copies for its 3 calibration folds. Fitting on all of it did not finish within 2 hours here, so `--max-train-rows` takes a plain random sample of the train window. Plain, not per class, so the sample keeps the natural mix (credit reporting is 63.9 percent of the train window and 64.0 percent of the 300,000 sample). Validation and test are never cut, because they are what the scores are measured on.

The results go to `docs/results/full/` and the models to `artifacts/full/`, each json labelled `"dataset": "full"`, so the extract results, the report and the app never pick them up by mistake. CI does not run `--full`. It has no shards and would need almost an hour.

## What is not built yet

Any rescaling of the confidences shown in the app, and an issue model or word importance for BERT. They are listed in order in [ROADMAP.md](ROADMAP.md).
