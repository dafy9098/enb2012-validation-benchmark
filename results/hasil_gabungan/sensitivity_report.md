# Analisis sensitivitas LOSO (tanpa melatih ulang)

Unit analisis adalah **bentuk bangunan** (12 fold LOSO), bukan baris. Dengan hanya 12 bentuk, ketidakpastian antar-bentuk jauh lebih besar daripada yang tampak dari 768 baris. Hasil ini bersifat eksploratif dan tidak menggantikan uji Friedman/Wilcoxon di `report.md`.

## Y1

Model terbaik pada pooled RMSE LOSO (tanpa dummy): **svr**.

### Jackknife: buang satu bentuk, hitung ulang peringkat

| model | rmse_pooled | peringkat | peringkat_min | peringkat_maks | n_jackknife_peringkat_sama |
|---|---|---|---|---|---|
| svr | 4.248 | 1 | 1 | 3 | 6 |
| ridge | 4.256 | 2 | 1 | 3 | 6 |
| ebm | 4.358 | 3 | 1 | 4 | 9 |
| linear | 4.723 | 4 | 2 | 4 | 11 |
| xgb | 5.875 | 5 | 5 | 6 | 10 |
| rf | 6.327 | 6 | 5 | 6 | 10 |
| mlp | 12.331 | 7 | 7 | 7 | 12 |

Pemimpin berganti bila bentuk berikut dibuang: RC=0.98 H=7 -> ridge; RC=0.82 H=7 -> ebm; RC=0.79 H=7 -> ridge; RC=0.74 H=3.5 -> ridge; RC=0.69 H=3.5 -> ridge; RC=0.66 H=3.5 -> ridge.

### Bootstrap klaster antar bentuk (5000 ulangan)

| model | rmse_pooled | ci95_low | ci95_high | p_terbaik | rasio_ke_dummy |
|---|---|---|---|---|---|
| svr | 4.248 | 2.423 | 5.735 | 0.395 | 0.389 |
| ridge | 4.256 | 2.243 | 6.049 | 0.260 | 0.390 |
| ebm | 4.358 | 2.087 | 6.259 | 0.259 | 0.399 |
| linear | 4.723 | 2.208 | 6.448 | 0.050 | 0.433 |
| xgb | 5.875 | 3.215 | 8.249 | 0.036 | 0.538 |
| rf | 6.327 | 3.653 | 8.441 | 0.000 | 0.579 |
| mlp | 12.331 | 5.777 | 18.886 | 0.000 | 1.129 |

`p_terbaik` = proporsi ulangan di mana model itu punya RMSE terendah. `p_lebih_buruk` di bawah = proporsi ulangan di mana model itu lebih buruk dari model terbaik; selisih yang CI 95%-nya melewati 0 tidak bisa dibedakan dari nol pada 12 bentuk.

| model | vs_terbaik | selisih_rmse | ci95_low | ci95_high | p_lebih_buruk |
|---|---|---|---|---|---|
| ridge | svr | 0.008 | -1.645 | 1.042 | 0.534 |
| ebm | svr | 0.110 | -1.759 | 1.632 | 0.559 |
| linear | svr | 0.475 | -0.353 | 1.269 | 0.867 |
| xgb | svr | 1.627 | -0.230 | 3.148 | 0.953 |
| rf | svr | 2.079 | 0.260 | 3.964 | 0.986 |
| mlp | svr | 8.083 | 2.535 | 13.835 | 1.000 |

## Y2

Model terbaik pada pooled RMSE LOSO (tanpa dummy): **ebm**.

### Jackknife: buang satu bentuk, hitung ulang peringkat

| model | rmse_pooled | peringkat | peringkat_min | peringkat_maks | n_jackknife_peringkat_sama |
|---|---|---|---|---|---|
| ebm | 4.256 | 1 | 1 | 2 | 11 |
| svr | 4.492 | 2 | 1 | 3 | 10 |
| ridge | 4.654 | 3 | 2 | 4 | 10 |
| linear | 5.304 | 4 | 3 | 4 | 11 |
| xgb | 6.130 | 5 | 5 | 6 | 10 |
| rf | 6.246 | 6 | 5 | 6 | 10 |
| mlp | 7.631 | 7 | 7 | 7 | 12 |

Pemimpin berganti bila bentuk berikut dibuang: RC=0.76 H=7 -> svr.

### Bootstrap klaster antar bentuk (5000 ulangan)

| model | rmse_pooled | ci95_low | ci95_high | p_terbaik | rasio_ke_dummy |
|---|---|---|---|---|---|
| ebm | 4.256 | 2.188 | 5.949 | 0.661 | 0.413 |
| svr | 4.492 | 2.741 | 6.081 | 0.227 | 0.436 |
| ridge | 4.654 | 2.613 | 6.435 | 0.079 | 0.452 |
| linear | 5.304 | 3.190 | 6.997 | 0.021 | 0.515 |
| xgb | 6.130 | 3.980 | 7.908 | 0.011 | 0.595 |
| rf | 6.246 | 4.104 | 8.134 | 0.000 | 0.606 |
| mlp | 7.631 | 5.668 | 9.228 | 0.000 | 0.740 |

`p_terbaik` = proporsi ulangan di mana model itu punya RMSE terendah. `p_lebih_buruk` di bawah = proporsi ulangan di mana model itu lebih buruk dari model terbaik; selisih yang CI 95%-nya melewati 0 tidak bisa dibedakan dari nol pada 12 bentuk.

| model | vs_terbaik | selisih_rmse | ci95_low | ci95_high | p_lebih_buruk |
|---|---|---|---|---|---|
| svr | ebm | 0.236 | -0.427 | 1.143 | 0.743 |
| ridge | ebm | 0.398 | -0.233 | 1.040 | 0.892 |
| linear | ebm | 1.048 | -0.105 | 3.007 | 0.939 |
| xgb | ebm | 1.874 | 0.162 | 4.031 | 0.986 |
| rf | ebm | 1.990 | 0.629 | 3.621 | 0.999 |
| mlp | ebm | 3.375 | 1.772 | 5.082 | 1.000 |
