# Tabel tuning

Semua model yang dituning memakai anggaran yang sama: **20 percobaan** `RandomizedSearchCV`, skor RMSE. CV dalam: GroupKFold(5) pada LOSO; KFold(5, acak) pada holdout/randomcv. Kombinasi dicuplik dengan seed tetap, jadi daftar kandidatnya sama di semua fold.

Tidak dituning (tidak punya hyperparameter yang dicari): `dummy`, `linear`. MLP dan NAM: model akhir adalah rata-rata beberapa seed (lihat `reproducibility.md`).

`terpilih_*` = median [min-maks] nilai terpilih antar fold luar dan target (n = jumlah fit yang dituning).

| model | hyperparameter | distribusi | rentang | terpilih_holdout | terpilih_loso | terpilih_randomcv |
|---|---|---|---|---|---|---|
| ebm | learning_rate | log-uniform | 0.005 .. 0.1 | 0.00538 [0.00501-0.00575] (n=2) | 0.00511 [0.00511-0.0351] (n=24) | 0.0271 [0.00575-0.0858] (n=60) |
| ebm | max_leaves | bilangan bulat seragam | 2 .. 5 | 4.5 [4-5] (n=2) | 2 [2-2] (n=24) | 3.5 [2-5] (n=60) |
| ebm | min_samples_leaf | bilangan bulat seragam | 2 .. 11 | 7 [6-8] (n=2) | 2 [2-3] (n=24) | 7 [3-11] (n=60) |
| mlp | hidden_layer_sizes | kategorikal | {(32,), (64,), (128,), (64, 32), (32, 32), (128, 64)} | [32, 32] (2/2) | [32, 32] (14/24); [64, 32] (4/24); [128] (3/24) | [32, 32] (36/60); [128, 64] (21/60); [64] (2/60) |
| mlp | alpha | log-uniform | 1e-06 .. 0.1 | 0.000689 [0.000689-0.000689] (n=2) | 0.000689 [6.03e-06-0.00961] (n=24) | 0.000689 [0.000159-0.00598] (n=60) |
| mlp | learning_rate_init | log-uniform | 0.001 .. 0.03 | 0.0271 [0.0271-0.0271] (n=2) | 0.0108 [0.00136-0.0271] (n=24) | 0.0271 [0.00195-0.0271] (n=60) |
| mlp | activation | kategorikal | {relu, tanh} | tanh (2/2) | tanh (20/24); relu (4/24) | tanh (60/60) |
| rf | max_depth | bilangan bulat seragam | 4 .. 29 | 25.5 [25-26] (n=2) | 25 [7-25] (n=24) | 25.5 [25-26] (n=60) |
| rf | min_samples_leaf | bilangan bulat seragam | 1 .. 7 | 1 [1-1] (n=2) | 1 [1-5] (n=24) | 1 [1-1] (n=60) |
| rf | max_features | uniform | 0.3 .. 1 | 0.647 [0.305-0.988] (n=2) | 0.305 [0.301-0.778] (n=24) | 0.647 [0.305-0.988] (n=60) |
| ridge | alpha | log-uniform | 0.0001 .. 100 | 0.266 [0.141-0.391] (n=2) | 66 [15.7-66] (n=24) | 0.391 [0.000133-0.404] (n=60) |
| svr | C | log-uniform | 0.1 .. 1e+03 | 625 [625-625] (n=2) | 0.485 [0.137-24.6] (n=24) | 625 [625-625] (n=60) |
| svr | gamma | log-uniform | 0.001 .. 1 | 0.266 [0.266-0.266] (n=2) | 0.00772 [0.00138-0.0636] (n=24) | 0.266 [0.266-0.266] (n=60) |
| svr | epsilon | log-uniform | 0.001 .. 0.1 | 0.0854 [0.0854-0.0854] (n=2) | 0.0153 [0.00123-0.0698] (n=24) | 0.0854 [0.0854-0.0854] (n=60) |
| xgb | n_estimators | bilangan bulat seragam | 100 .. 599 | 261 [233-289] (n=2) | 388 [195-443] (n=24) | 233 [233-289] (n=60) |
| xgb | learning_rate | log-uniform | 0.02 .. 0.3 | 0.247 [0.246-0.248] (n=2) | 0.0343 [0.0313-0.0345] (n=24) | 0.248 [0.209-0.248] (n=60) |
| xgb | max_depth | bilangan bulat seragam | 2 .. 7 | 6.5 [6-7] (n=2) | 4 [2-4] (n=24) | 6 [5-7] (n=60) |
| xgb | subsample | uniform | 0.6 .. 1 | 0.721 [0.687-0.755] (n=2) | 0.971 [0.656-0.971] (n=24) | 0.687 [0.687-0.889] (n=60) |
| xgb | colsample_bytree | uniform | 0.6 .. 1 | 0.711 [0.664-0.758] (n=2) | 0.606 [0.606-0.776] (n=24) | 0.664 [0.623-0.758] (n=60) |
| xgb | reg_lambda | log-uniform | 0.01 .. 10 | 0.164 [0.0946-0.234] (n=2) | 0.657 [0.153-1.22] (n=24) | 0.234 [0.0148-0.234] (n=60) |
| xgb | min_child_weight | bilangan bulat seragam | 1 .. 5 | 2.5 [1-4] (n=2) | 3 [1-4] (n=24) | 1 [1-4] (n=60) |
