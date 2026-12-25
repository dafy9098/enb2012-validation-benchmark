# Tangga model

Setiap tingkat punya wakil, semuanya lewat jalur yang sama: split beku, praproses di dalam pipeline (dipelajari dari data latih saja), anggaran tuning sama.

| tingkat | model | keluarga | dituning | jumlah_hyperparameter | skema_tersedia | n_baris_hasil | n_seed_model_akhir |
|---|---|---|---|---|---|---|---|
| 0 | dummy | baseline trivial | tidak | 0 | holdout, loso, randomcv | 86 | 1 |
| 1 | linear | klasik (linear) | tidak | 0 | holdout, loso, randomcv | 86 | 1 |
| 1 | ridge | klasik (linear + L2) | ya | 1 | holdout, loso, randomcv | 86 | 1 |
| 2 | svr | kernel | ya | 3 | holdout, loso, randomcv | 86 | 1 |
| 3 | rf | pohon: bagging | ya | 3 | holdout, loso, randomcv | 86 | 1 |
| 4 | xgb | pohon: boosting | ya | 7 | holdout, loso, randomcv | 86 | 1 |
| 5 | mlp | jaringan saraf (model besar) | ya | 4 | holdout, loso, randomcv | 86 | 5 |
| 6 | ebm | glass-box: boosting aditif | ya | 3 | holdout, loso, randomcv | 86 | 1 |
