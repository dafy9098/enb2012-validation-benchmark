# Cross-family model benchmark on ENB2012: model list and tuning protocol

> **Translation.** English translation of [`MODELS_AND_TUNING.md`](../../MODELS_AND_TUNING.md) (Indonesian, the reference version). Commands, code spans, and numbers are unchanged. Translator's note: section 6 is a snapshot from before the real runs on Kaggle (it says the real ENB2012 data had not been tried yet); the results of those runs are in [`04_final_results.md`](04_final_results.md).

This document explains what is in `benchmark.py` and `analyze.py`: which models there are, which hyperparameters are tuned, and the tuning fairness rules that are used.

## 1. The question answered

Does the ranking of models (and the differences between models) on random splits survive when a model has to predict a **building shape it has never seen** (leave-one-shape-out, LOSO)? Computed separately for Y1 (Heating Load) and Y2 (Cooling Load).

Three validation schemes:

| Scheme | Content | Purpose |
|---|---|---|
| `holdout` | one random 80:20 split (614 train / 154 test), fixed `random_state` | comparable with the proposal and the literature |
| `randomcv` | RepeatedKFold, 10 folds x 3 repeats (30 outer folds) | basis of the Nadeau-Bengio test |
| `loso` | 12 folds, each fold holds out one shape (group = tuple X1..X5) | test of generalisation to new shapes |

## 2. Model list

| Code | Family | Tuned hyperparameters (range) | Preprocessing |
|---|---|---|---|
| `dummy` | trivial | none (always predicts the mean of the training y; the bottom rung of the ladder) | same |
| `linear` | linear | none (baseline) | one-hot X6, X8 + StandardScaler |
| `ridge` | linear + L2 | `alpha` log-uniform 1e-4..1e2 | same |
| `svr` | RBF kernel | `C` 1e-1..1e3, `gamma` 1e-3..1, `epsilon` 1e-3..1e-1 (log-uniform; target is standardised) | same |
| `rf` | bagging | `max_depth` 4..29, `min_samples_leaf` 1..7, `max_features` 0.3..1.0; 300 trees | same |
| `xgb` | boosting | `n_estimators` 100..599, `learning_rate` 0.02..0.3, `max_depth` 2..7, `subsample` 0.6..1, `colsample_bytree` 0.6..1, `reg_lambda` 0.01..10, `min_child_weight` 1..5 | same |
| `mlp` | neural net | `hidden_layer_sizes` {(32), (64), (128), (64,32), (32,32), (128,64)}, `alpha` 1e-6..1e-1, `learning_rate_init` 1e-3..3e-2, `activation` {relu, tanh}; target is standardised, early stopping | same |
| `ebm` | additive, embedded (EBM without interactions) | `learning_rate` 0.005..0.1, `max_leaves` 2..5, `min_samples_leaf` 2..11; `outer_bags`=4, `max_rounds`=3000 | raw features (X6, X8 nominal) |
| `nam` (optional) | Neural Additive Model, embedded | `hidden` 8..64, `n_layers` 1..2, `dropout` 0..0.2, `lr` 1e-3..1e-2, `weight_decay` 1e-6..1e-2 | one-hot + StandardScaler; one sub-network per original feature |
| `tabpfn` (optional) | tabular foundation model | not tuned (default) | raw features |
| `ebm_ga2m` (optional) | EBM + 8 pairwise interactions | same as `ebm` | raw features |

Add models with `--models`, for example `--models linear,ridge,svr,rf,xgb,mlp,ebm,nam,tabpfn`.

## 3. Tuning fairness rules

1. **Equal budget.** All models that have hyperparameters get `RandomizedSearchCV` with `n_iter=20` trials (`--n-iter`), the same inner CV (5 folds), and the same selection metric (RMSE).
2. **Nested CV.** The hyperparameter search is rerun inside every outer fold, only on the training data of that fold. The test data of the outer fold is never used to choose anything.
3. **The inner CV follows the outer scheme.** Under `loso`, the inner CV uses a shape-based `GroupKFold`. Under the random schemes, the inner CV uses a random `KFold`.
4. **Models without tuning are reported as they are.** `dummy` and `linear` have no hyperparameters, and `tabpfn` is used with its default settings. The `tuned` and `n_iter` columns in `results.csv` record this. State in the report that both models did not get a tuning budget.
5. **Seeds.** The seeds of the tuning sampler, the split, and the models are fixed (`--seed`, `--seed-split`). For `mlp`/`nam`, tuning uses 1 seed, then the final model is averaged over 5 seeds (`--final-seeds`). This treatment is the same for both. The RMSE of each seed is also recorded (`seed_rmse_*` in `results.csv`), and `analyze.py` reports the mean +- SD across seeds (section 9), in line with the advice not to report the best seed.
6. **One note on a deviation from the proposal.** The proposal mentions the same pipeline for all algorithms. Here `ebm` and `tabpfn` receive raw features because EBM needs feature names and the nominal type for X6/X8, and TabPFN processes its own features. All other models use the same one-hot + StandardScaler.

## 4. How to run

```bash
pip install numpy pandas scipy scikit-learn joblib openpyxl xgboost interpret   # + torch, tabpfn for nam/tabpfn

python benchmark.py --data ENB2012_data.xlsx --out hasil
python analyze.py hasil          # writes hasil/report.md and the supporting CSVs
```

- `--resume` continues from `results.csv` if the process was interrupted.
- The computational load is large. Rough count: 7 models x 2 targets x (1 + 30 + 12 folds) tasks, and each task runs 20 x 5 fits for tuning. Measure first with `--quick`, then start from `--schemes holdout,loso --repeats 1` and add `randomcv` if time allows.
- To reduce the load while staying fair: reduce `--n-iter` and `--inner` for **all** models at once, not only for the slow ones.

## 5. Analysis output (`analyze.py`)

- Metrics per scheme and target: mean +- SD across folds, and pooled RMSE/R2.
- **Generalization gap**: pooled RMSE `loso` / `randomcv`, per model and target.
- **Kendall tau** between the model rankings for each pair of schemes.
- **Statistical tests**: Friedman + mean rank. Model pairs are tested with Wilcoxon (loso) or the Nadeau-Bengio corrected t-test on the per-fold MSE (randomcv), both with Holm correction. A comparison of the best model against the second is also presented.
- RMSE **per held-out shape**, plus efficiency (tuning time, final fit, prediction).
- **Margin against the mean baseline**, **training metrics next to test metrics**, **spread across seeds** of the neural models, **a check for optima at the edge of the search range**, and **95% bootstrap CIs** for the holdout RMSE (only ~154 test cases).
- A separate `sanity_checks.py`: shape overlap between train and test, shuffled labels, and duplicates.

## 6. Verification status

What has been tried: the whole flow was run on **synthetic** data with the ENB2012 structure (8 models including `dummy`, 3 schemes, 256 tasks, no errors) through `run.py --preset quick`, including `sanity_checks.py` and all the new tables in `analyze.py`. Earlier, `--resume` was also checked, as was that the train/test groups are separate in all LOSO folds and inner CVs, and that `ebm_ga2m` runs. Results from synthetic data are meaningless and must not be cited.

What has **not** been tried:
- The real ENB2012 data. Column names are read by order (X1..X8, Y1, Y2), so first check that your file is in that order and gives 768 rows and 12 shape groups (the script warns if not).
- `nam` and `tabpfn`: torch and tabpfn could not be installed in my environment, so the `NAMRegressor` code has never been run. Treat it as a draft that may need small fixes. TabPFN also downloads model weights, so check its licence before using it.

## 7. Limitations to write in the report

- LOSO has only 12 folds, so the Friedman/Wilcoxon tests have low power. A large p means "not shown to differ", not "the same".
- The per-fold R2 under LOSO can be very low or negative because the variation of the target within one shape is small. Also report the RMSE per shape and the pooled R2.
- Extreme shapes (smallest or largest compactness) test extrapolation. Tree models cannot go outside the range of the training target.
- ENB2012 is simulated data, not real buildings.
- Not included: LightGBM/CatBoost, KAN, multi-output, and the XAI stability analysis (permutation, SHAP, EBM/NAM shape functions across LOSO folds). KAN has already been compared with MLP for heating load on this dataset, so if it is added, the novelty is not there.

## 8. Novelty note

The novelty of the claim depends on the combination of model x protocol, not on a single model. Before writing it in the proposal, recheck on Google Scholar/Scopus, especially for NAM, EBM, TabPFN/TabICL, and "leave-one-group-out" on this dataset.
