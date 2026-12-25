# 04. Final results and application of the decision rules

> **Translation.** English translation of [`docs/04_hasil_final.md`](../04_hasil_final.md) (Indonesian, the reference version). Numbers, tables, and file names are the same; decimal commas are written as decimal points. References such as `01` §3.2 and `02` §6 point to the Indonesian documents `docs/01_research_gap_dan_klaim.md` and `docs/02_protokol_kepatuhan.md`. Translator's note: this document is a snapshot of 19 Dec 2026. Later work (the report in `paper/` and the additional evidence E1 and E2) is described in the [README](../../README.md); for example, limitation 8 below predates the partial rerun on another machine (E2).

**Status:** draft of 19 Dec 2026, made with the help of AI. Edit the language and verify every number against `results/hasil_gabungan/` before it goes into the report (lecturer's rule). Each table names its source file.

**Contents.** Combined results of all runs (Run A, B1, P1 to P4): 688 result rows (16 holdout, 192 LOSO, 480 randomcv), 8 models, two targets, 0 errors. The decision rules in `01` §3.2 were written on 15 Dec 2026, after Run A and B1 were visible and before the RF, MLP, and EBM results were visible. The rules are applied as written in §2. Analyses made after the results were visible are kept apart in §3 and must not be called pre-specified.

---

## 1. Main result: pooled RMSE per scheme

Source: `summary.csv` and `generalization_gap.csv`. Pooled RMSE = all out-of-fold predictions combined (for randomcv: computed per repeat, then averaged over the 3 repeats; rechecked from `preds.csv`). Gap = LOSO ÷ randomcv. Bold = lowest in that column (excluding dummy). Rows are sorted by the smallest randomcv RMSE.

**Y1 (heating load)**

| model | holdout | randomcv | LOSO | LOSO ÷ randomcv | pooled R² randomcv → LOSO |
|---|---|---|---|---|---|
| xgb | **0.379** | **0.330** | 5.875 | 17.82 | 0.999 → 0.660 |
| mlp | 0.460 | 0.456 | 12.331 | 27.07 | 0.998 → −0.495 |
| rf | 0.529 | 0.503 | 6.327 | 12.57 | 0.998 → 0.606 |
| svr | 1.066 | 1.033 | **4.248** | 4.11 | 0.990 → 0.823 |
| ebm | 1.101 | 1.047 | 4.358 | 4.16 | 0.989 → 0.813 |
| ridge | 2.874 | 2.828 | 4.256 | 1.50 | 0.921 → 0.822 |
| linear | 2.872 | 2.829 | 4.723 | 1.67 | 0.921 → 0.781 |
| dummy | 10.238 | 10.096 | 10.919 | 1.08 | −0.002 → −0.173 |

**Y2 (cooling load)**

| model | holdout | randomcv | LOSO | LOSO ÷ randomcv | pooled R² randomcv → LOSO |
|---|---|---|---|---|---|
| xgb | 1.203 | **0.693** | 6.130 | 8.85 | 0.995 → 0.584 |
| mlp | **0.693** | 0.724 | 7.631 | 10.54 | 0.994 → 0.356 |
| svr | 1.549 | 1.406 | 4.492 | 3.20 | 0.978 → 0.777 |
| rf | 1.664 | 1.514 | 6.246 | 4.13 | 0.975 → 0.568 |
| ebm | 1.857 | 1.784 | **4.256** | 2.39 | 0.965 → 0.800 |
| linear | 3.120 | 3.205 | 5.304 | 1.66 | 0.886 → 0.689 |
| ridge | 3.122 | 3.205 | 4.654 | 1.45 | 0.886 → 0.760 |
| dummy | 9.666 | 9.521 | 10.306 | 1.08 | −0.003 → −0.175 |

Figures: `figures/fig1_randomcv_vs_loso.png` (randomcv → LOSO RMSE per model, log scale), `figures/fig2_peringkat.png` (rankings), `figures/fig3_rmse_per_bentuk.png` (RMSE per held-out shape).

---

## 2. Decision rules of `01` §3.2 applied

| Hypothesis | Rule | Result | May be written |
|---|---|---|---|
| H1 | The model with the lowest randomcv RMSE has LOSO ÷ randomcv ≥ 3 on both targets | xgb: 17.8 (Y1) and 8.85 (Y2) | **Satisfied.** On ENB2012, the random-split score is not an indicator of performance on new building shapes. |
| H2 | randomcv winner ≠ LOSO winner **and** Kendall τ(randomcv, LOSO, without dummy) < 0.5 on both targets | randomcv winner: xgb. LOSO winner: svr (Y1) and ebm (Y2). τ = −0.33 (Y1) and −0.33 (Y2) | **Satisfied.** The model ranking changes. Do not write "reversed". |
| H3 | "A is better than B" only if Wilcoxon/Holm p < 0.05 | 0 of 42 pairs significant. Friedman LOSO: p = 0.448 (Y1), 0.195 (Y2) | **No winner.** Under LOSO the models cannot be told apart on 12 shapes. |
| H4 | State the best LOSO error and the range across shapes; no superiority claim if the bootstrap CIs overlap | svr Y1 4.248; ebm Y2 4.256; about 39% and 41% of the dummy error; CIs of the top models overlap | **Satisfied as an error report**, without a best-model claim. |
| H5 | "Dominated by a few shapes" if the leader changes under the jackknife or the CI across shapes is very wide | The leader changes in 6 of 12 shape drops (Y1) and 1 of 12 (Y2); wide CIs (§2.5) | **Satisfied.** LOSO error is dominated by a few shapes. The mechanism remains a hypothesis. |

### 2.1 H1: random-split score vs new shapes

The model with the lowest randomcv RMSE is xgb for Y1 (0.330) and xgb for Y2 (0.693). Its RMSE rises 17.8 times (Y1) and 8.85 times (Y2) under LOSO, far above the threshold of 3. All seven non-dummy models rise (1.45 to 27.1 times); the linear models rise the least (ridge 1.50 and 1.45), while the models with the lowest randomcv error (xgb, mlp, rf) tend to rise the most. Dummy hardly changes (1.08), as it should.

Do not write that the random split is "wrong". It answers a different question: how well a model interpolates among variations of shapes it has already seen.

### 2.2 H2: the ranking changes

The randomcv winner is xgb for both targets. By pooled RMSE the LOSO winner is svr (Y1) and ebm (Y2); by the Friedman mean rank it is svr (Y1) and svr (Y2). The LOSO winner differs from xgb under both metrics, but the Y2 winner depends on the metric, so state which metric you use. Kendall τ between the randomcv and LOSO rankings, seven models without dummy, computed from the pooled RMSE at full precision: Y1 = −0.33 (p = 0.38), Y2 = −0.33 (p = 0.38). Both are below 0.5, so H2 is satisfied.

The word "reversed" is not supported: τ of about −0.33 with p ≈ 0.38 does not differ significantly from 0 with seven models. Write "the ranking changes". `rank_agreement.csv` uses eight models including dummy (τ = −0.07 and 0.00); rule §3.2 says "without dummy", so use the numbers above.

### 2.3 H3: no model is shown to be better under LOSO

Friedman test under LOSO (seven models, 12 shapes as blocks): Y1 p = 0.448, Y2 p = 0.195. Pairwise Wilcoxon tests with Holm correction: 0 of 42 pairs (21 per target) are significant. The smallest Holm p is 0.051 (mlp vs svr, Y2). Mean LOSO rank (1 = best): Y1: svr 3.25, ridge 3.67, linear 3.92, xgb 3.92, ebm 4.00, rf 4.00, mlp 5.25; Y2: svr 3.25, ebm 3.33, ridge 3.50, xgb 4.08, linear 4.17, rf 4.25, mlp 5.42.

Under randomcv the situation is different: Friedman p < 0.001 for both targets, and 35 of 42 pairs are significant. The report marks the randomcv tests as **indicative** because the folds overlap (Nadeau–Bengio corrects only partly).

The safe claim: "Under LOSO, the differences between models cannot be told apart with 12 shapes." Do not write that svr, ridge, or ebm is better than xgb, rf, or mlp as a conclusion. With 12 blocks, the Wilcoxon test can only detect differences that are consistent in almost all shapes, and Holm over 21 pairs makes that harder; "not significant" here means "not enough evidence", not "the same".

Directional hint, exploratory (not a claim): the bootstrap across shapes gives CIs of the pooled RMSE difference against the best model that do not include 0 for Y1: mlp [2.54; 13.84], rf [0.26; 3.96]; Y2: xgb [0.16; 4.03], mlp [1.77; 5.08], rf [0.63; 3.62]. These intervals are not corrected for multiple comparisons and compare against a model that was chosen because it is the best on the same sample, so they lean away from 0. Use them as a direction, not as evidence.

### 2.4 H4: a reasonable error on new shapes, and its cost

| target | lowest model (pooled LOSO RMSE) | pooled RMSE | 95% bootstrap CI across shapes | ratio to dummy | RMSE per shape (min – max) |
|---|---|---|---|---|---|
| Y1 | svr | 4.248 | 2.42 – 5.74 | 0.389 | 0.75 (RC 0.69) – 8.63 (RC 0.79) |
| Y2 | ebm | 4.256 | 2.19 – 5.95 | 0.413 | 0.65 (RC 0.66) – 9.70 (RC 0.79) |

Source: `summary.csv`, `sens_bootstrap.csv`, `per_shape_loso.csv`. The best error on new shapes is about 40% of the error of predicting the mean (the draft claim in `01` §3 wrote "one third"; that is wrong, see §5). The CIs of the top models overlap (Y1: svr 2.42–5.74, ridge 2.24–6.05, ebm 2.09–6.26; Y2: ebm 2.19–5.95, svr 2.74–6.08, ridge 2.61–6.44), so there is no superiority claim.

Cost: median tuning time per task on Kaggle (4 cores, `tuning_s` in `efficiency.csv`): ebm 286.0 s, mlp 96.7 s, rf 79.8 s, xgb 14.7 s, svr 10.8 s, ridge 1.9 s. EBM takes about 27 times longer than SVR to tune, and under LOSO it cannot be told apart from it. The timing numbers are rough because EBM runs with `n_jobs=1` per model and the tasks are split across 4 processes.

### 2.5 H5: dominance of a few shapes, and ranking stability

Source: `sensitivity_report.md`, `sens_jackknife.csv`, `sens_bootstrap.csv`, `per_shape_loso.csv`.

- **Jackknife (drop one shape).** Y1: the leader (svr) changes in 6 of 12 drops (RC 0.98 (H 7.0) → ridge; RC 0.82 (H 7.0) → ebm; RC 0.79 (H 7.0) → ridge; RC 0.74 (H 3.5) → ridge; RC 0.69 (H 3.5) → ridge; RC 0.66 (H 3.5) → ridge). Y2: the leader (ebm) changes in 1 of 12 (RC 0.76 (H 7.0) → svr).
- **Bootstrap across shapes.** Probability of being the best: svr 0.39 (Y1), ebm 0.66 (Y2). Width of the 95% CI of the best model's pooled RMSE: 3.3 (Y1) and 3.8 (Y2), i.e. 78% and 88% of its RMSE value.
- **Error concentration.** The table below shows the share of the LOSO squared error that comes from just two shapes, RC 0.79 and RC 0.82 (both H 7.0). If the error were spread evenly, the share of those two shapes would be 16.7%.

| model | Y1 | Y2 |
|---|---|---|
| ebm | 77% | 70% |
| ridge | 68% | 60% |
| linear | 58% | 46% |
| rf | 49% | 45% |
| svr | 46% | 61% |
| xgb | 35% | 42% |
| dummy | 24% | 26% |
| mlp | 10% | 26% |

Conclusion for H5 that may be written: LOSO error is dominated by a few shapes, and the model ranking under LOSO is sensitive to the removal of particular shapes. The mechanism (e.g. "trees cannot extrapolate") may only be written as a hypothesis; see §3.

---

## 3. Exploratory post-hoc analysis

This section was made **after** the main results were visible. Do not present it as a test of hypotheses fixed in advance.

### 3.1 LOSO error is almost entirely a level shift of one shape

For one model, one target, and one held-out shape (64 rows), MSE = bias² + variance within the shape. Because the 12 shapes are equally large, pooled RMSE² = the mean MSE across shapes. Source: `bias_decomposition.csv` (computed from `preds.csv`, matched against `summary.csv`).

| model | Y1: pooled RMSE | Y1: share of squared error that is a level shift | Y1: RMSE within shape | Y2: pooled RMSE | Y2: level-shift share | Y2: RMSE within shape |
|---|---|---|---|---|---|---|
| svr | 4.248 | 96.9% | 0.752 | 4.492 | 86.3% | 1.663 |
| ridge | 4.256 | 92.4% | 1.171 | 4.654 | 85.8% | 1.754 |
| ebm | 4.358 | 93.8% | 1.085 | 4.256 | 83.2% | 1.743 |
| linear | 4.723 | 94.7% | 1.086 | 5.304 | 89.2% | 1.745 |
| xgb | 5.875 | 98.4% | 0.732 | 6.130 | 94.4% | 1.457 |
| rf | 6.327 | 98.1% | 0.870 | 6.246 | 94.1% | 1.515 |
| mlp | 12.331 | 99.6% | 0.731 | 7.631 | 95.1% | 1.692 |
| dummy | 10.919 | 92.2% | 3.053 | 10.306 | 93.3% | 2.660 |

For the non-dummy models, 83% to 99.6% of the LOSO squared error is a level shift of the whole shape, and the error within the shape is only 0.73 to 1.75. So what fails to transfer to a new shape is the load level of each shape, not the effect of the other features within a shape (orientation, glazing area, glazing distribution).

How to read this carefully: this is an algebraic decomposition of the error, not a causal explanation. Under random splits, rows of one shape appear in both train and test (`sanity_report.md` §1: 100% of test rows have rows from the same shape in the training data, median 50 to 56 rows; under LOSO 0%); X1 to X5 are constant within a shape, so recognising the shape is the same as knowing its level. That is a **hypothesis** consistent with this table for the H1 gap, but it has not been tested directly (e.g. by dropping X1 to X5 or by building a split that holds out part of the variation within a shape).

The mean load of each shape (from `y_true` in `preds.csv`) shows that the relation between RC and the level is not monotonic:

| shape | RC 0.98 (H 7.0) | RC 0.90 (H 7.0) | RC 0.86 (H 7.0) | RC 0.82 (H 7.0) | RC 0.79 (H 7.0) | RC 0.76 (H 7.0) | RC 0.74 (H 3.5) | RC 0.71 (H 3.5) | RC 0.69 (H 3.5) | RC 0.66 (H 3.5) | RC 0.64 (H 3.5) | RC 0.62 (H 3.5) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mean Y1 | 27.6 | 31.6 | 28.6 | 25.6 | 38.6 | 35.7 | 11.9 | 12.0 | 12.4 | 12.8 | 16.6 | 14.3 |
| mean Y2 | 29.2 | 33.8 | 30.9 | 28.0 | 40.2 | 36.4 | 14.8 | 15.0 | 15.2 | 15.9 | 20.2 | 15.2 |

RC 0.82 (mean Y1 25.6) is lower than both of its neighbours at H 7.0, RC 0.79 (38.6) and RC 0.86 (28.6). All non-dummy models estimate RC 0.82 too high (mean bias +5.0 to +9.5 on Y1, +6.2 to +10.8 on Y2) and RC 0.79 too low (−7.4 to −12.7 on Y1, −7.8 to −12.2 on Y2). At RC 0.82 dummy is better than all the models: the mean of that shape is only 3.5 away from the training mean on Y1, the smallest of the 12 shapes (next 5.8), while the models that learn a trend from the other shapes miss by more. Because RC 0.82 lies **between** other shapes on the RC axis, the "extrapolation" explanation alone is not enough; a conjecture closer to the data is that 12 shapes provide only 12 level points and the function is not smooth. This remains a hypothesis.

### 3.2 A single holdout does not show the problem

Kendall τ between schemes, seven models without dummy, from pooled RMSE: holdout vs randomcv = 0.90 (Y1) and 0.90 (Y2); holdout vs LOSO = −0.43 and −0.43 (p = 0.24); randomcv vs LOSO = −0.33 and −0.33. A single random 80:20 split orders the models almost the same as 30 random folds, so the shift in ranking only becomes visible when validation holds out whole shapes. With seven models, the p-value of τ is coarse.

### 3.3 Difficult shapes

`figures/fig3_rmse_per_bentuk.png` shows the RMSE of each held-out shape. All non-dummy models have RMSE ≥ 5 at RC 0.79 and RC 0.82 (H 7.0), for both targets. Other difficult shapes depend on the model: RC 0.76 (H 7.0) is small for ebm and ridge (Y1 1.49 and 1.85) but large for xgb and mlp (13.54 and 35.04); RC 0.74 (H 3.5) is large for rf (11.13) and moderate for xgb (5.97).

### 3.4 MLP

Under LOSO Y1, MLP has a pooled RMSE of 12.331, worse than predicting the mean (ratio 1.13); RC 0.76 alone (35.0) contributes 67% of its squared error. The spread across seeds is large: for the mean fold RMSE under LOSO Y1, the SD across five seeds is 1.79 (min 6.27, max 10.64; `seed_spread.csv`). The final model is an ensemble of five seeds; tuning uses only one seed.

---

## 4. Limitations

1. **Only 12 shapes.** The effective sample size for "new shape" is 12, not 768. ENB2012 is simulated data (Ecotect) with a discrete design: 12 shapes × 64 variations. The results do not automatically apply to real buildings.
2. **Small and equal tuning budget** for all models (20 random trials × 5 inner folds). The search ranges touch the edge for some hyperparameters and have not been widened (list below). The effect on the ranking is unknown; if they are widened, report both versions.
   - ebm `learning_rate` (range 0.005..0.1 (log)): 34.9% at the lower edge, 0.0% at the upper edge.
   - ebm `max_leaves` (range 2..5): 41.9% at the lower edge, 18.6% at the upper edge.
   - mlp `base__regressor__learning_rate_init` (range 0.001..0.03 (log)): 0.0% at the lower edge, 53.5% at the upper edge.
   - rf `min_samples_leaf` (range 1..7): 87.2% at the lower edge, 0.0% at the upper edge.
   - rf `max_features` (range 0.3..1): 53.5% at the lower edge, 36.0% at the upper edge.
   - svr `regressor__epsilon` (range 0.001..0.1 (log)): 3.5% at the lower edge, 72.1% at the upper edge.
   - xgb `min_child_weight` (range 1..5): 46.5% at the lower edge, 0.0% at the upper edge.
3. **Statistical tests.** Under LOSO there are only 12 blocks, so the power of Wilcoxon is low. Under randomcv the folds overlap, so the Nadeau–Bengio p-values are indicative.
4. **One seed** for the split and the search (seed 42). Variation across split seeds is not quantified; only the seeds of the MLP model are quantified.
5. **Model choices.** EBM was run without interactions (`interactions=0`); `ebm_ga2m` was not run. MLP early stopping uses 15% random rows of the training data as validation; under LOSO those rows come from the same shapes as the other training rows, so early stopping does not measure generalisation to new shapes (it only decides when training stops).
6. **Winner metric.** "Best under LOSO" depends on the metric: by pooled RMSE it is svr (Y1) and ebm (Y2); by the Friedman mean rank it is svr for both targets. State the metric used.
7. **Linear vs ridge** are almost identical under randomcv (pooled RMSE difference < 0.001); their order there is meaningless.
8. **Machine.** All runs were done on Kaggle. The library versions are recorded as the same for Run A, B1, and the combined P1–P4 output; the versions of each individual P1–P4 run were not checked one by one (§6). Reproduction on another machine or with other versions has not been tested; small numerical differences may appear.
9. **Embedded vs post-hoc XAI was not tested.** The benchmark only uses EBM as a prediction model. Write it as future work.

---

## 5. Corrections to the earlier draft

- `01` §3, draft H4 claim: "best error about X (one third of the baseline)". The correct figure is about 40% (ratio to dummy 0.389 for Y1 and 0.413 for Y2).
- `01` §3.1 (provisional evidence) contains a cell "(B2)" for rf and mlp under randomcv and a τ for four models. The table in §1 above replaces it; the seven-model τ is −0.33 for both targets.
- In the initial analysis with only P1–P4, the Y2 τ was written as −0.29. That came from pooled RMSE rounded to three decimals, so that linear and ridge tied (3.205). At full precision τ = −0.33 for Y1 and Y2. The H2 decision does not change.
- The EBM time estimate in the notebook (P3 about 10 minutes, P4 20–30 minutes) was too low. From the task durations recorded in `results.csv`: P3 about 30 minutes and P4 about 75 minutes (sum of task durations ÷ 4 cores). The cell 0 text in `notebooks/presets/` has been corrected; the code cells are the same as in the notebook version sent to the team before the runs.
- `01` §2 noted that all models lose to dummy at RC 0.82. That is correct; the context is in §3.1: dummy is closest to the mean of that shape, so "loses to dummy" there does not mean the models fail in general.

---

## 6. Environment and reproduction

Recorded in `meta.json`. The versions and hardware are identical for run A, B1, and the combined P1–P4 output (the combined `meta.json` copies the P1 meta). For P2, P3, P4 only the settings (`n_iter`, `inner`, `final_seeds`, `seed`, `seed_split`, `k`, `repeats`) are matched automatically by the merge cell; the library versions of each P run were not checked one by one because only the combined P5 output was downloaded. Full summary: `tables/reproducibility.md`.

| item | value |
|---|---|
| python | 3.13.16 |
| platform | Linux-6.18.55+-x86_64-with-glibc2.39 |
| cpu_count | 4 |
| sklearn | 1.6.1 |
| numpy | 2.1.3 |
| pandas | 2.3.3 |
| xgboost | 3.4.1 |
| interpret | 0.7.8 |
| torch | 2.11.0+cu130 (installed, not used by the models that were run) |
| scipy, matplotlib | not recorded in `meta.json`; they do not affect the models, only the analysis and figures |
| settings | `n_iter`=20, `inner`=5, `k`=10, `repeats`=3, `final_seeds`=5, `seed`=42, `seed_split`=42, `n_jobs`=4 |

| run | notebook | OUT | models | schemes |
|---|---|---|---|---|
| A | `enb_benchmark_kaggle.ipynb` (initial version, old `benchmark.py`) | `hasil_a` | dummy, linear, ridge, svr, rf, xgb, mlp | holdout, loso |
| B1 | `enb_benchmark_kaggle.ipynb` (initial version, old `benchmark.py`) | `hasil_b1` | dummy, linear, ridge, svr, xgb | randomcv |
| P1 | `P1_rf_randomcv` | `hasil_b2_rf` | dummy, rf | randomcv |
| P2 | `P2_mlp_randomcv` | `hasil_b2_mlp` | dummy, mlp | randomcv |
| P3 | `P3_ebm_holdout_loso` | `hasil_c1` | dummy, ebm | holdout, loso |
| P4 | `P4_ebm_randomcv` | `hasil_c2` | dummy, ebm | randomcv |
| P5 | `P5_gabung_laporan` | `hasil_gabungan` (merge of P1–P4) | - | - |

Code version. Run A and B1 used the initial version of `benchmark.py` (sha256 `01eb3a0d8635`, 27130 bytes; its copy is in `results/provenance/benchmark_runA_B1.py`, byte-identical between A and B1). Notebooks P1 to P4 contain the `benchmark.py` of this repo version (sha256 `98abaf4f4484`, 29050 bytes). The difference (`results/provenance/benchmark_diff_runA_B1_vs_repo.diff`) is only additions: `--resume`, which refuses different settings, `--max-minutes`, and `status.json`. Models, search space, scoring, and CV did not change. The output folders of P1 to P4 do not keep a copy of the script, so the version that ran on Kaggle for P1 to P4 is inferred from the notebooks, not from the output files.

Number of rows observed: Run A 182, B1 300, combined P1–P4 292 (60 rf, 60 mlp, 86 ebm, 86 dummy); the P5 output was copied to `results/hasil_p1p4`. The final merge (688 rows) was run outside Kaggle by `merge_runs.py` with the same merge cell as notebook P5, over `hasil_a`, `hasil_b1`, and `hasil_p1p4`. 86 duplicate dummy rows were dropped (the first is kept). The duplicate rows were compared one by one: the RMSE, MAE, and R² of dummy on the 86 folds that exist in two folders are identical (difference 0), their predictions differ by at most 4e-15, and the train/test indices of the 43 splits (1 holdout, 12 LOSO, 30 randomcv) are identical between Run A or B1 and the combined P1–P4. So the data split (seed 42) is the same across Kaggle sessions. This check and the other checks of the merged results are in `verify_results.py`; its output is saved in `results/verifikasi_gabungan.txt`.

**Data:** `ENB2012_data.csv` (UCI id 242). SHA-256 of the file and its source: **[ISI (fill in) by the team: `sha256sum ENB2012_data.csv` (Linux, Mac) or `Get-FileHash ENB2012_data.csv -Algorithm SHA256` (Windows PowerShell)]**. Fingerprint from `y_true`: see `02` §6.

**Commands:**

```
python merge_runs.py results                                   # merges results/hasil_a, hasil_b1, hasil_p1p4 -> results/hasil_gabungan + report.md
python verify_results.py results                                # independent check from preds.csv; exits with code 1 if anything fails
python make_tables.py --results results/hasil_gabungan --runs results --out tables
python sensitivity.py results/hasil_gabungan --boot 5000
python bias_decomposition.py results/hasil_gabungan
python make_figures.py --results results/hasil_gabungan --out figures
```

---

## 7. What the team still has to do

1. Read the source PDFs that will be cited (see `01` §4 and `03_search_log.md`). Do not cite the Al-Azazi/Sci Rep claim. Check the Ansar & Ashraf claim in the PDF.
2. Fill in all remaining **[ISI]** ("fill in") in `02` (data hash, who verified, protocol date).
3. Rewrite the language of this document and of `01`/`02` in your own voice; the numbers stay matched to `results/hasil_gabungan/`.
4. Record AI use in `02` §8.1 (a row for the work of 16–19 Dec already exists).
5. Commit to GitHub. The commit date of `01` determines what may be called pre-specified: if `01` was only committed after the results were visible, say so in the report.
