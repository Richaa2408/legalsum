# LegalSum: 8-minute presentation script

About 1,050 words at roughly 130 words per minute. The time budget for each slide is in brackets, and the clock column shows the running total. Speakers are split into three blocks of about 2.5–3 minutes each; change the names if you divide it differently.

| Block | Speaker | Slides | Time |
|---|---|---|---|
| Problem, data, models | Richa | 1–5 | 0:00–2:45 |
| Tuning, tracking, evaluation design | Niyush | 6–10 | 2:45–5:30 |
| Results, limits, conclusion | Aditya | 11–15 | 5:30–8:00 |

---

## Richa

### 1 · Title [0:20] · clock 0:20

Good morning. We are Richa, Niyush and Aditya, and our project is LegalSum. Given a commercial contract, our system finds each type of clause a lawyer would review, summarises it with a citation on every sentence, and abstains when the evidence is not good enough.

### 2 · Project overview [0:40] · clock 1:00

Contracts are long: 32,000 characters on average and up to 300,000. Lawyers review them clause by clause, and a summariser that invents content is worse than none at all.

So we have three objectives: locate 41 clause types, cite a source span for every summary sentence, and abstain when the evidence is weak.

As an ML problem this is classification. An extractive question-answering model classifies each token as the start or end of a clause span. The pipeline at the bottom runs from normalising the contract to a final decision: found, review or abstain. Our target is precision of at least 0.40 at 80% recall on the ten most frequent categories.

### 3 · Dataset [0:40] · clock 1:40

We use CUAD: 510 real commercial contracts from SEC filings, with 13,823 spans annotated by lawyers across 41 categories.

Two facts shaped our design. First, 68% of contract–category pairs have no clause at all, so “absent” is the most common correct answer. Second, 74% of contracts are longer than a 4,096-token context, so we cannot truncate; we split them into overlapping windows.

Preprocessing verifies the archive by hash, normalises the text while keeping an exact offset map back to the original, windows it, removes near-duplicates, and splits it.

### 4 · Model selection [0:40] · clock 2:20

We compared four candidates on what a reviewer needs. BM25 is our baseline: cheap and fully interpretable, but it works on sentences, so it cannot return short spans like dates or names. RoBERTa-base, with the CUAD authors’ weights, is the strong published baseline. DeBERTa-v3, trained by us, is our selected locator. Mistral-7B with QLoRA is the generative alternative; its evaluation is still pending.

We chose extractive QA because it returns exact character offsets, which is what makes citations possible.

### 5 · Baseline [0:25] · clock 2:45

BM25 fits its vocabulary statistics on the training contracts only. Adding 30 expansion terms per category more than doubles test AUPR, from 0.118 to 0.283. But recall stays capped near 50%, so precision at 80% recall is zero. That cap is a property of the method, not a bug. Every run is logged with its exact commit.

---

## Niyush

### 6 · Parameters and hyperparameters [0:25] · clock 3:10

DeBERTa learns about 184 million weights, plus a small head that predicts start and end positions. The hyperparameters we set beforehand follow the CUAD paper: learning rate 1e-4, 4 epochs, an effective batch size of 32, and one negative window per positive. The right-hand column shows the ranges we plan to search for DeBERTa once we have GPU time.

### 7 · Optuna [0:40] · clock 3:50

We ran a real Optuna study on the BM25 baseline: 40 trials with the TPE sampler, about 10 seconds each on a CPU.

The objective is head-10 AUPR on the validation contracts. To keep that score honest, calibration inside each trial used 37 separate training contracts, never validation. Trial 0 is our original default, so the comparison is fair.

35 of 40 trials beat the default. The best setting raised test AUPR from 0.283 to 0.342. One caveat: the number of expansion terms ended at the top of its range, so a wider search might gain more.

### 8 · Experiment tracking [0:30] · clock 4:20

Every number in this presentation comes from an MLflow run; there are 20 in total. Each run records its configuration, its git commit and the hashes of the dataset it used. GPU runs from Kaggle and Colab are imported into the same store. This screenshot is our real dashboard. The best run is the per-answer DeBERTa model.

### 9 · Train, validation and test [0:30] · clock 4:50

We keep CUAD’s official test set of 102 contracts unchanged and use it once, for final reporting. From the 408 training contracts we hold out 41 for validation, grouped so near-duplicate contracts never sit on both sides. Weights and vocabulary are fitted on train; thresholds and calibration on validation. One exception: CUAD’s released RoBERTa had seen our validation contracts, so we only score it on test.

### 10 · Evaluation metrics [0:40] · clock 5:30

We don’t use accuracy: predicting “absent” everywhere would already score 68%. Our primary metric is AUPR, the area under the precision–recall curve: precision at each threshold, weighted by how much recall increases. A prediction counts as correct when it overlaps a gold span with a Jaccard similarity of at least 0.5.

Our operating metric is precision at 80% recall. On our test data that is 0.669 for DeBERTa. In plain terms, when it finds 80% of the 1,490 clauses, two out of every three spans it returns are correct.

---

## Aditya

### 11 · Model comparison [0:35] · clock 6:05

DeBERTa with per-answer labels is our best model. The biggest gain came from a data fix, not from tuning. Our first run gave each window only one label, which hurt categories like Parties that have many answers. Fixing that raised head-10 AUPR from 0.565 to 0.684.

Against CUAD’s RoBERTa, we are level on the top ten categories and clearly better across all 41: 0.469 against 0.378, with non-overlapping confidence intervals.

### 12 · Calibration [0:35] · clock 6:40

Abstaining means thresholding a score, so the score should behave like a probability. The raw scores don’t. The reliability diagram shows them far from the diagonal. RoBERTa’s raw scores are even worse than always predicting the average.

We fitted isotonic regression on validation. On test, it lowers the Brier score from 0.179 to 0.107 and the calibration error from 0.171 to 0.013.

### 13 · Challenges [0:35] · clock 7:15

Every row in this table is a real incident from our decision log. The most instructive one is the labelling defect: the model looked undertrained, and we first suspected the learning rate, but the data was the cause. Fixing the data alone took precision at 80% recall from zero to 0.669.

On compute, our laptop CPU was too slow, so GPU work ran on Kaggle and Colab, with a 4-bit decoder to fit a free T4 GPU.

### 14 · Conclusion [0:35] · clock 7:50

To summarise: the locator meets its target, with 0.669 against a goal of 0.40; the verifier catches 87% of injected errors; and Optuna improved our baseline.

Still pending: end-to-end summary quality on GPU, evaluation of the Track A decoder, and DeBERTa tuning.

Deployment is self-hosted with no external APIs, and every output goes to a lawyer for review. We will monitor abstention rates and score drift.

### 15 · Questions [0:10] · clock 8:00

Thank you. Our code, MLflow runs and decision record are all available. We’re happy to take questions.

---

## Likely viva questions (not part of the 8 minutes)

- **Why AUPR, not accuracy?** 68% of cells are empty, so accuracy rewards always saying “absent”.
- **How was the test set protected?** It is CUAD’s official test set, used once at the end; no threshold, calibrator or Optuna trial ever saw it.
- **Why tune BM25 and not DeBERTa?** One DeBERTa run takes 4.4 GPU hours, while a BM25 trial takes 10 seconds on a CPU. DeBERTa tuning is planned.
- **Is 0.684 better than RoBERTa?** Not on head-10 (the confidence intervals overlap); yes across all 41 categories.
- **What does the verifier’s 87% mean?** Detection of errors we inserted ourselves (negations, changed numbers, wrong citations), so it is optimistic. Modal flips like “shall” to “may” are the weakest type, at 58%.
- **What happens when the model abstains?** The clause goes to human review, with the candidate evidence attached.
