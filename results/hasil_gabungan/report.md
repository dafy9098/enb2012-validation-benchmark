# Laporan benchmark ENB2012

Baris hasil valid: 688; baris error: 0.

## 1. Ringkasan metrik

`rmse_mean +- rmse_sd` = rata-rata dan SD antar fold; `pooled_*` = semua prediksi out-of-fold digabung (dirata-rata antar pengulangan).

### Y1 - holdout

| model | n_fold | rmse_mean | rmse_sd | mae_mean | r2_mean | r2_sd | pooled_rmse | pooled_r2 |
|---|---|---|---|---|---|---|---|---|
| xgb | 1 | 0.379 |  | 0.259 | 0.999 |  | 0.379 | 0.999 |
| mlp | 1 | 0.460 |  | 0.339 | 0.998 |  | 0.460 | 0.998 |
| rf | 1 | 0.529 |  | 0.365 | 0.997 |  | 0.529 | 0.997 |
| svr | 1 | 1.066 |  | 0.883 | 0.989 |  | 1.066 | 0.989 |
| ebm | 1 | 1.101 |  | 0.803 | 0.988 |  | 1.101 | 0.988 |
| linear | 1 | 2.872 |  | 2.059 | 0.921 |  | 2.872 | 0.921 |
| ridge | 1 | 2.874 |  | 2.062 | 0.921 |  | 2.874 | 0.921 |
| dummy | 1 | 10.238 |  | 9.272 | -0.006 |  | 10.238 | -0.006 |

### Y1 - randomcv

| model | n_fold | rmse_mean | rmse_sd | mae_mean | r2_mean | r2_sd | pooled_rmse | pooled_r2 |
|---|---|---|---|---|---|---|---|---|
| xgb | 30 | 0.320 | 0.082 | 0.209 | 0.999 | 0.001 | 0.330 | 0.999 |
| mlp | 30 | 0.443 | 0.112 | 0.317 | 0.998 | 0.001 | 0.456 | 0.998 |
| rf | 30 | 0.498 | 0.075 | 0.327 | 0.997 | 0.001 | 0.503 | 0.998 |
| svr | 30 | 1.026 | 0.121 | 0.874 | 0.989 | 0.003 | 1.033 | 0.990 |
| ebm | 30 | 1.041 | 0.119 | 0.791 | 0.989 | 0.003 | 1.047 | 0.989 |
| ridge | 30 | 2.811 | 0.315 | 2.039 | 0.921 | 0.015 | 2.828 | 0.921 |
| linear | 30 | 2.811 | 0.315 | 2.039 | 0.921 | 0.015 | 2.829 | 0.921 |
| dummy | 30 | 10.086 | 0.455 | 9.155 | -0.014 | 0.021 | 10.096 | -0.002 |

### Y1 - loso

| model | n_fold | rmse_mean | rmse_sd | mae_mean | r2_mean | r2_sd | pooled_rmse | pooled_r2 |
|---|---|---|---|---|---|---|---|---|
| svr | 12 | 3.352 | 2.726 | 3.251 | -0.741 | 2.090 | 4.248 | 0.823 |
| ridge | 12 | 3.258 | 2.860 | 3.042 | -0.790 | 2.664 | 4.256 | 0.822 |
| ebm | 12 | 3.283 | 2.994 | 3.087 | -0.932 | 2.999 | 4.358 | 0.813 |
| linear | 12 | 3.643 | 3.139 | 3.473 | -1.111 | 2.675 | 4.723 | 0.781 |
| xgb | 12 | 4.463 | 3.991 | 4.391 | -2.136 | 3.826 | 5.875 | 0.660 |
| rf | 12 | 4.856 | 4.236 | 4.764 | -3.773 | 7.800 | 6.327 | 0.606 |
| dummy | 12 | 10.331 | 3.693 | 9.937 | -16.052 | 11.677 | 10.919 | -0.173 |
| mlp | 12 | 8.541 | 9.289 | 8.481 | -10.684 | 20.297 | 12.331 | -0.495 |

### Y2 - holdout

| model | n_fold | rmse_mean | rmse_sd | mae_mean | r2_mean | r2_sd | pooled_rmse | pooled_r2 |
|---|---|---|---|---|---|---|---|---|
| mlp | 1 | 0.693 |  | 0.477 | 0.995 |  | 0.693 | 0.995 |
| xgb | 1 | 1.203 |  | 0.597 | 0.984 |  | 1.203 | 0.984 |
| svr | 1 | 1.549 |  | 1.156 | 0.974 |  | 1.549 | 0.974 |
| rf | 1 | 1.664 |  | 1.183 | 0.970 |  | 1.664 | 0.970 |
| ebm | 1 | 1.857 |  | 1.379 | 0.963 |  | 1.857 | 0.963 |
| linear | 1 | 3.120 |  | 2.181 | 0.895 |  | 3.120 | 0.895 |
| ridge | 1 | 3.122 |  | 2.179 | 0.895 |  | 3.122 | 0.895 |
| dummy | 1 | 9.666 |  | 8.742 | -0.008 |  | 9.666 | -0.008 |

### Y2 - randomcv

| model | n_fold | rmse_mean | rmse_sd | mae_mean | r2_mean | r2_sd | pooled_rmse | pooled_r2 |
|---|---|---|---|---|---|---|---|---|
| xgb | 30 | 0.677 | 0.154 | 0.451 | 0.995 | 0.003 | 0.693 | 0.995 |
| mlp | 30 | 0.710 | 0.146 | 0.508 | 0.994 | 0.003 | 0.724 | 0.994 |
| svr | 30 | 1.396 | 0.170 | 1.120 | 0.978 | 0.006 | 1.406 | 0.978 |
| rf | 30 | 1.509 | 0.123 | 1.051 | 0.974 | 0.004 | 1.514 | 0.975 |
| ebm | 30 | 1.780 | 0.122 | 1.318 | 0.964 | 0.005 | 1.784 | 0.965 |
| linear | 30 | 3.180 | 0.407 | 2.280 | 0.886 | 0.024 | 3.205 | 0.886 |
| ridge | 30 | 3.180 | 0.407 | 2.280 | 0.886 | 0.024 | 3.205 | 0.886 |
| dummy | 30 | 9.508 | 0.504 | 8.589 | -0.016 | 0.024 | 9.521 | -0.003 |

### Y2 - loso

| model | n_fold | rmse_mean | rmse_sd | mae_mean | r2_mean | r2_sd | pooled_rmse | pooled_r2 |
|---|---|---|---|---|---|---|---|---|
| ebm | 12 | 3.189 | 2.943 | 2.894 | -1.700 | 4.370 | 4.256 | 0.800 |
| svr | 12 | 3.600 | 2.806 | 3.332 | -2.062 | 3.572 | 4.492 | 0.777 |
| ridge | 12 | 3.648 | 3.019 | 3.388 | -2.267 | 4.454 | 4.654 | 0.760 |
| linear | 12 | 4.202 | 3.381 | 3.926 | -3.684 | 5.665 | 5.304 | 0.689 |
| xgb | 12 | 5.090 | 3.568 | 4.902 | -5.543 | 6.450 | 6.130 | 0.584 |
| rf | 12 | 5.193 | 3.625 | 4.995 | -6.529 | 9.986 | 6.246 | 0.568 |
| mlp | 12 | 6.501 | 4.173 | 6.313 | -11.581 | 21.463 | 7.631 | 0.356 |
| dummy | 12 | 9.709 | 3.611 | 9.344 | -24.389 | 20.578 | 10.306 | -0.175 |

## 2. Generalization gap (pooled RMSE loso / randomcv)

Nilai > 1 berarti model lebih buruk pada bentuk yang belum terlihat.

| target | model | holdout | randomcv | loso | gap_loso_over_randomcv |
|---|---|---|---|---|---|
| Y1 | dummy | 10.238 | 10.096 | 10.919 | 1.082 |
| Y1 | ebm | 1.101 | 1.047 | 4.358 | 4.162 |
| Y1 | linear | 2.872 | 2.829 | 4.723 | 1.670 |
| Y1 | mlp | 0.460 | 0.456 | 12.331 | 27.065 |
| Y1 | rf | 0.529 | 0.503 | 6.327 | 12.569 |
| Y1 | ridge | 2.874 | 2.828 | 4.256 | 1.505 |
| Y1 | svr | 1.066 | 1.033 | 4.248 | 4.114 |
| Y1 | xgb | 0.379 | 0.330 | 5.875 | 17.823 |
| Y2 | dummy | 9.666 | 9.521 | 10.306 | 1.083 |
| Y2 | ebm | 1.857 | 1.784 | 4.256 | 2.386 |
| Y2 | linear | 3.120 | 3.205 | 5.304 | 1.655 |
| Y2 | mlp | 0.693 | 0.724 | 7.631 | 10.535 |
| Y2 | rf | 1.664 | 1.514 | 6.246 | 4.126 |
| Y2 | ridge | 3.122 | 3.205 | 4.654 | 1.452 |
| Y2 | svr | 1.549 | 1.406 | 4.492 | 3.196 |
| Y2 | xgb | 1.203 | 0.693 | 6.130 | 8.852 |

## 3. Kesepakatan peringkat model antar skema (Kendall tau pada pooled RMSE)

tau = 1 berarti peringkat identik. Dengan sedikit model, p-value kasar.

| target | scheme_a | scheme_b | n_models | kendall_tau | p_value | best_a | best_b |
|---|---|---|---|---|---|---|---|
| Y1 | holdout | randomcv | 8 | 0.929 | <0.001 | xgb | xgb |
| Y2 | holdout | randomcv | 8 | 0.929 | <0.001 | mlp | xgb |
| Y1 | holdout | loso | 8 | -0.143 | 0.720 | xgb | svr |
| Y2 | holdout | loso | 8 | -0.071 | 0.905 | mlp | ebm |
| Y1 | randomcv | loso | 8 | -0.071 | 0.905 | xgb | svr |
| Y2 | randomcv | loso | 8 | 0.000 | 1.000 | xgb | ebm |

## 4. Uji Friedman antar model (RMSE per fold)

| scheme | target | n_blocks | n_models | chi2 | p_value | best_by_rank | catatan |
|---|---|---|---|---|---|---|---|
| randomcv | Y1 | 30 | 7 | 171.414 | <0.001 | xgb | indikatif (blok tidak independen) |
| randomcv | Y2 | 30 | 7 | 171.786 | <0.001 | xgb | indikatif (blok tidak independen) |
| loso | Y1 | 12 | 7 | 5.786 | 0.448 | svr |  |
| loso | Y2 | 12 | 7 | 8.643 | 0.195 | svr |  |

Rata-rata peringkat (1 = terbaik):

- randomcv / Y1: xgb=1.07; mlp=2.07; rf=2.87; svr=4.37; ebm=4.63; linear=6.47; ridge=6.53
- randomcv / Y2: xgb=1.30; mlp=1.70; svr=3.23; rf=3.77; ebm=5.00; linear=6.50; ridge=6.50
- loso / Y1: svr=3.25; ridge=3.67; linear=3.92; xgb=3.92; ebm=4.00; rf=4.00; mlp=5.25
- loso / Y2: svr=3.25; ebm=3.33; ridge=3.50; xgb=4.08; linear=4.17; rf=4.25; mlp=5.42

## 5. Model terbaik vs kedua terbaik (menurut rata-rata peringkat)

| scheme | target | terbaik | kedua | test | p_holm | signifikan_005 |
|---|---|---|---|---|---|---|
| loso | Y1 | svr | ridge | Wilcoxon | 1.000 | tidak |
| loso | Y2 | svr | ebm | Wilcoxon | 1.000 | tidak |
| randomcv | Y1 | xgb | mlp | Nadeau-Bengio t (pada MSE) | 0.090 | tidak |
| randomcv | Y2 | xgb | mlp | Nadeau-Bengio t (pada MSE) | 1.000 | tidak |

Pasangan signifikan setelah koreksi Holm (p < 0.05): 35 dari 84. Daftar lengkap di `pairwise.csv`.

## 6. RMSE per bentuk bangunan yang ditahan (loso)

RC = relative compactness (X1), H = tinggi (X5). Bentuk ekstrem menguji ekstrapolasi.

### Y1

| bentuk | dummy | ebm | linear | mlp | rf | ridge | svr | xgb |
|---|---|---|---|---|---|---|---|---|
| RC=0.62 H=3.5 | 9.018 | 2.535 | 2.884 | 11.310 | 2.374 | 3.610 | 4.274 | 2.474 |
| RC=0.64 H=3.5 | 6.554 | 3.260 | 2.772 | 4.631 | 2.354 | 1.647 | 3.045 | 1.945 |
| RC=0.66 H=3.5 | 10.559 | 0.922 | 1.799 | 2.983 | 2.384 | 1.993 | 0.997 | 2.649 |
| RC=0.69 H=3.5 | 10.993 | 1.036 | 1.166 | 0.490 | 0.392 | 1.293 | 0.752 | 0.288 |
| RC=0.71 H=3.5 | 11.382 | 1.193 | 1.190 | 0.565 | 0.577 | 1.021 | 0.766 | 0.573 |
| RC=0.74 H=3.5 | 11.578 | 1.302 | 2.013 | 1.084 | 11.127 | 1.705 | 1.165 | 5.967 |
| RC=0.76 H=7.0 | 15.147 | 1.493 | 8.636 | 35.036 | 8.156 | 1.846 | 7.937 | 13.542 |
| RC=0.79 H=7.0 | 18.095 | 9.493 | 9.312 | 10.916 | 12.757 | 10.161 | 8.629 | 7.445 |
| RC=0.82 H=7.0 | 4.779 | 9.274 | 8.326 | 8.295 | 8.609 | 6.692 | 5.080 | 9.559 |
| RC=0.86 H=7.0 | 7.586 | 2.106 | 1.356 | 9.307 | 1.289 | 1.200 | 1.657 | 1.545 |
| RC=0.9 H=7.0 | 10.908 | 3.228 | 2.248 | 7.761 | 4.344 | 1.998 | 1.964 | 3.587 |
| RC=0.98 H=7.0 | 7.373 | 3.550 | 2.018 | 10.111 | 3.913 | 5.928 | 3.954 | 3.985 |

### Y2

| bentuk | dummy | ebm | linear | mlp | rf | ridge | svr | xgb |
|---|---|---|---|---|---|---|---|---|
| RC=0.62 H=3.5 | 10.285 | 5.202 | 5.462 | 11.975 | 4.976 | 5.409 | 3.565 | 5.093 |
| RC=0.64 H=3.5 | 4.958 | 1.408 | 4.497 | 7.623 | 4.992 | 3.122 | 4.636 | 4.630 |
| RC=0.66 H=3.5 | 9.667 | 0.651 | 1.192 | 3.176 | 2.715 | 1.423 | 1.485 | 3.114 |
| RC=0.69 H=3.5 | 10.290 | 0.855 | 1.005 | 0.474 | 0.402 | 1.197 | 0.736 | 0.645 |
| RC=0.71 H=3.5 | 10.527 | 0.840 | 0.964 | 0.530 | 0.593 | 0.764 | 0.782 | 0.463 |
| RC=0.74 H=3.5 | 10.793 | 1.227 | 1.155 | 1.217 | 9.818 | 1.132 | 0.511 | 5.428 |
| RC=0.76 H=7.0 | 13.212 | 1.168 | 10.109 | 6.383 | 7.351 | 1.525 | 5.162 | 11.427 |
| RC=0.79 H=7.0 | 17.633 | 9.699 | 9.581 | 10.965 | 12.532 | 10.683 | 9.976 | 8.564 |
| RC=0.82 H=7.0 | 4.606 | 7.551 | 8.053 | 7.704 | 7.386 | 6.395 | 7.002 | 10.783 |
| RC=0.86 H=7.0 | 7.710 | 3.129 | 2.787 | 8.846 | 2.208 | 2.643 | 3.051 | 2.117 |
| RC=0.9 H=7.0 | 10.640 | 2.463 | 3.284 | 8.188 | 4.658 | 2.964 | 3.158 | 4.060 |
| RC=0.98 H=7.0 | 6.188 | 4.077 | 2.338 | 10.934 | 4.684 | 6.519 | 3.131 | 4.758 |

## 7. Margin terhadap baseline rata-rata (dummy)

`rmse_ratio_to_dummy` = pooled RMSE model / pooled RMSE prediksi rata-rata y latih. Mendekati 1 berarti model hampir tidak lebih baik dari menebak rata-rata.

| target | scheme | model | pooled_rmse | dummy_pooled_rmse | rmse_ratio_to_dummy |
|---|---|---|---|---|---|
| Y1 | holdout | xgb | 0.379 | 10.238 | 0.037 |
| Y1 | holdout | mlp | 0.460 | 10.238 | 0.045 |
| Y1 | holdout | rf | 0.529 | 10.238 | 0.052 |
| Y1 | holdout | svr | 1.066 | 10.238 | 0.104 |
| Y1 | holdout | ebm | 1.101 | 10.238 | 0.108 |
| Y1 | holdout | linear | 2.872 | 10.238 | 0.281 |
| Y1 | holdout | ridge | 2.874 | 10.238 | 0.281 |
| Y1 | randomcv | xgb | 0.330 | 10.096 | 0.033 |
| Y1 | randomcv | mlp | 0.456 | 10.096 | 0.045 |
| Y1 | randomcv | rf | 0.503 | 10.096 | 0.050 |
| Y1 | randomcv | svr | 1.033 | 10.096 | 0.102 |
| Y1 | randomcv | ebm | 1.047 | 10.096 | 0.104 |
| Y1 | randomcv | ridge | 2.828 | 10.096 | 0.280 |
| Y1 | randomcv | linear | 2.829 | 10.096 | 0.280 |
| Y1 | loso | svr | 4.248 | 10.919 | 0.389 |
| Y1 | loso | ridge | 4.256 | 10.919 | 0.390 |
| Y1 | loso | ebm | 4.358 | 10.919 | 0.399 |
| Y1 | loso | linear | 4.723 | 10.919 | 0.433 |
| Y1 | loso | xgb | 5.875 | 10.919 | 0.538 |
| Y1 | loso | rf | 6.327 | 10.919 | 0.579 |
| Y1 | loso | mlp | 12.331 | 10.919 | 1.129 |
| Y2 | holdout | mlp | 0.693 | 9.666 | 0.072 |
| Y2 | holdout | xgb | 1.203 | 9.666 | 0.124 |
| Y2 | holdout | svr | 1.549 | 9.666 | 0.160 |
| Y2 | holdout | rf | 1.664 | 9.666 | 0.172 |
| Y2 | holdout | ebm | 1.857 | 9.666 | 0.192 |
| Y2 | holdout | linear | 3.120 | 9.666 | 0.323 |
| Y2 | holdout | ridge | 3.122 | 9.666 | 0.323 |
| Y2 | randomcv | xgb | 0.693 | 9.521 | 0.073 |
| Y2 | randomcv | mlp | 0.724 | 9.521 | 0.076 |
| Y2 | randomcv | svr | 1.406 | 9.521 | 0.148 |
| Y2 | randomcv | rf | 1.514 | 9.521 | 0.159 |
| Y2 | randomcv | ebm | 1.784 | 9.521 | 0.187 |
| Y2 | randomcv | linear | 3.205 | 9.521 | 0.337 |
| Y2 | randomcv | ridge | 3.205 | 9.521 | 0.337 |
| Y2 | loso | ebm | 4.256 | 10.306 | 0.413 |
| Y2 | loso | svr | 4.492 | 10.306 | 0.436 |
| Y2 | loso | ridge | 4.654 | 10.306 | 0.452 |
| Y2 | loso | linear | 5.304 | 10.306 | 0.515 |
| Y2 | loso | xgb | 6.130 | 10.306 | 0.595 |
| Y2 | loso | rf | 6.246 | 10.306 | 0.606 |
| Y2 | loso | mlp | 7.631 | 10.306 | 0.740 |

## 8. Metrik latih di samping uji

Rasio uji/latih jauh di atas 1 menandakan overfitting atau pergeseran distribusi (pada loso, pergeseran bentuk).

| scheme | target | model | rmse_train | rmse_uji | r2_train | r2_uji | rasio_uji_per_latih |
|---|---|---|---|---|---|---|---|
| holdout | Y1 | dummy | 10.046 | 10.238 | 0.000 | -0.006 | 1.019 |
| holdout | Y1 | ebm | 0.991 | 1.101 | 0.990 | 0.988 | 1.111 |
| holdout | Y1 | linear | 2.767 | 2.872 | 0.924 | 0.921 | 1.038 |
| holdout | Y1 | mlp | 0.320 | 0.460 | 0.999 | 0.998 | 1.435 |
| holdout | Y1 | rf | 0.186 | 0.529 | 1.000 | 0.997 | 2.842 |
| holdout | Y1 | ridge | 2.767 | 2.874 | 0.924 | 0.921 | 1.039 |
| holdout | Y1 | svr | 0.725 | 1.066 | 0.995 | 0.989 | 1.469 |
| holdout | Y1 | xgb | 0.026 | 0.379 | 1.000 | 0.999 | 14.404 |
| randomcv | Y1 | dummy | 10.083 | 10.086 | 0.000 | -0.014 | 1.000 |
| randomcv | Y1 | ebm | 1.008 | 1.041 | 0.990 | 0.989 | 1.033 |
| randomcv | Y1 | linear | 2.775 | 2.811 | 0.924 | 0.921 | 1.013 |
| randomcv | Y1 | mlp | 0.348 | 0.443 | 0.999 | 0.998 | 1.275 |
| randomcv | Y1 | rf | 0.183 | 0.498 | 1.000 | 0.997 | 2.727 |
| randomcv | Y1 | ridge | 2.776 | 2.811 | 0.924 | 0.921 | 1.013 |
| randomcv | Y1 | svr | 0.722 | 1.026 | 0.995 | 0.989 | 1.422 |
| randomcv | Y1 | xgb | 0.053 | 0.320 | 1.000 | 0.999 | 6.080 |
| loso | Y1 | dummy | 10.040 | 10.331 | 0.000 | -16.052 | 1.029 |
| loso | Y1 | ebm | 1.008 | 3.283 | 0.990 | -0.932 | 3.257 |
| loso | Y1 | linear | 2.688 | 3.643 | 0.927 | -1.111 | 1.356 |
| loso | Y1 | mlp | 0.400 | 8.541 | 0.998 | -10.684 | 21.368 |
| loso | Y1 | rf | 0.478 | 4.856 | 0.997 | -3.773 | 10.169 |
| loso | Y1 | ridge | 2.972 | 3.258 | 0.911 | -0.790 | 1.096 |
| loso | Y1 | svr | 2.646 | 3.352 | 0.930 | -0.741 | 1.267 |
| loso | Y1 | xgb | 0.417 | 4.463 | 0.998 | -2.136 | 10.716 |
| holdout | Y2 | dummy | 9.469 | 9.666 | 0.000 | -0.008 | 1.021 |
| holdout | Y2 | ebm | 1.683 | 1.857 | 0.968 | 0.963 | 1.104 |
| holdout | Y2 | linear | 3.165 | 3.120 | 0.888 | 0.895 | 0.986 |
| holdout | Y2 | mlp | 0.386 | 0.693 | 0.998 | 0.995 | 1.797 |
| holdout | Y2 | rf | 0.575 | 1.664 | 0.996 | 0.970 | 2.891 |
| holdout | Y2 | ridge | 3.166 | 3.122 | 0.888 | 0.895 | 0.986 |
| holdout | Y2 | svr | 0.692 | 1.549 | 0.995 | 0.974 | 2.237 |
| holdout | Y2 | xgb | 0.072 | 1.203 | 1.000 | 0.984 | 16.640 |
| randomcv | Y2 | dummy | 9.506 | 9.508 | 0.000 | -0.016 | 1.000 |
| randomcv | Y2 | ebm | 1.715 | 1.780 | 0.967 | 0.964 | 1.038 |
| randomcv | Y2 | linear | 3.144 | 3.180 | 0.891 | 0.886 | 1.011 |
| randomcv | Y2 | mlp | 0.431 | 0.710 | 0.998 | 0.994 | 1.649 |
| randomcv | Y2 | rf | 0.570 | 1.509 | 0.996 | 0.974 | 2.646 |
| randomcv | Y2 | ridge | 3.144 | 3.180 | 0.891 | 0.886 | 1.011 |
| randomcv | Y2 | svr | 0.702 | 1.396 | 0.995 | 0.978 | 1.989 |
| randomcv | Y2 | xgb | 0.074 | 0.677 | 1.000 | 0.995 | 9.120 |
| loso | Y2 | dummy | 9.465 | 9.709 | 0.000 | -24.389 | 1.026 |
| loso | Y2 | ebm | 1.716 | 3.189 | 0.967 | -1.700 | 1.858 |
| loso | Y2 | linear | 3.063 | 4.202 | 0.895 | -3.684 | 1.372 |
| loso | Y2 | mlp | 0.394 | 6.501 | 0.998 | -11.581 | 16.519 |
| loso | Y2 | rf | 0.810 | 5.193 | 0.990 | -6.529 | 6.412 |
| loso | Y2 | ridge | 3.322 | 3.648 | 0.876 | -2.267 | 1.098 |
| loso | Y2 | svr | 3.297 | 3.600 | 0.876 | -2.062 | 1.092 |
| loso | Y2 | xgb | 1.034 | 5.090 | 0.987 | -5.543 | 4.921 |

## 9. Sebaran antar-seed untuk model neural (rata-rata antar fold)

`rmse_ensemble` adalah RMSE model akhir yang merata-ratakan semua seed. `rmse_per_seed_mean` dan `sd_antar_seed` menunjukkan satu seed sendirian. Laporkan mean +- SD ini, jangan seed terbaik.

| scheme | target | model | n_seeds | rmse_ensemble | rmse_per_seed_mean | sd_antar_seed | min_seed | max_seed |
|---|---|---|---|---|---|---|---|---|
| holdout | Y1 | mlp | 5 | 0.460 | 0.540 | 0.067 | 0.447 | 0.615 |
| holdout | Y2 | mlp | 5 | 0.693 | 0.869 | 0.152 | 0.692 | 1.048 |
| loso | Y1 | mlp | 5 | 8.541 | 8.746 | 1.785 | 6.265 | 10.639 |
| loso | Y2 | mlp | 5 | 6.501 | 6.669 | 1.619 | 5.207 | 8.994 |
| randomcv | Y1 | mlp | 5 | 0.443 | 0.520 | 0.123 | 0.442 | 0.727 |
| randomcv | Y2 | mlp | 5 | 0.710 | 0.853 | 0.237 | 0.674 | 1.233 |

## 10. Cek optimum di tepi rentang pencarian

Persentase fold yang memilih nilai di 5% terluar rentang. Jika sering (>= 30%), perlebar rentang dan cari ulang. Parameter kategorikal dilewati. Batas alami yang tidak bisa diperlebar (mis. `max_leaves`=2, `min_samples_leaf`=1) berarti model sederhana dipilih, bukan rentang yang terlalu sempit.

| model | parameter | rentang | n | pct_di_tepi_bawah | pct_di_tepi_atas | perlu_perlebar_rentang |
|---|---|---|---|---|---|---|
| ebm | learning_rate | 0.005..0.1 (log) | 86 | 34.9 | 0.0 | ya |
| ebm | max_leaves | 2..5 | 86 | 41.9 | 18.6 | ya |
| ebm | min_samples_leaf | 2..11 | 86 | 25.6 | 7.0 | tidak |
| mlp | base__regressor__alpha | 1e-06..0.1 (log) | 86 | 0.0 | 0.0 | tidak |
| mlp | base__regressor__learning_rate_init | 0.001..0.03 (log) | 86 | 0.0 | 53.5 | ya |
| rf | max_depth | 4..29 | 86 | 0.0 | 0.0 | tidak |
| rf | min_samples_leaf | 1..7 | 86 | 87.2 | 0.0 | ya |
| rf | max_features | 0.3..1 | 86 | 53.5 | 36.0 | ya |
| ridge | alpha | 0.0001..100 (log) | 86 | 3.5 | 23.3 | tidak |
| svr | regressor__C | 0.1..1e+03 (log) | 86 | 3.5 | 0.0 | tidak |
| svr | regressor__gamma | 0.001..1 (log) | 86 | 8.1 | 0.0 | tidak |
| svr | regressor__epsilon | 0.001..0.1 (log) | 86 | 3.5 | 72.1 | ya |
| xgb | n_estimators | 100..599 | 86 | 0.0 | 0.0 | tidak |
| xgb | learning_rate | 0.02..0.3 (log) | 86 | 0.0 | 0.0 | tidak |
| xgb | max_depth | 2..7 | 86 | 10.5 | 22.1 | tidak |
| xgb | subsample | 0.6..1 | 86 | 0.0 | 0.0 | tidak |
| xgb | colsample_bytree | 0.6..1 | 86 | 17.4 | 0.0 | tidak |
| xgb | reg_lambda | 0.01..10 (log) | 86 | 0.0 | 0.0 | tidak |
| xgb | min_child_weight | 1..5 | 86 | 46.5 | 0.0 | ya |

## 11. RMSE holdout dengan interval kepercayaan bootstrap 95%

Hanya satu split dengan sekitar 154 kasus uji, jadi selisih yang lebih kecil dari lebar interval bukan bukti satu model lebih baik. Interval ini hanya memuat variasi sampel uji, bukan variasi pemilihan data latih.

| target | model | n_uji | rmse | ci95_low | ci95_high |
|---|---|---|---|---|---|
| Y1 | xgb | 154 | 0.379 | 0.313 | 0.444 |
| Y1 | mlp | 154 | 0.460 | 0.396 | 0.526 |
| Y1 | rf | 154 | 0.529 | 0.461 | 0.587 |
| Y1 | svr | 154 | 1.066 | 0.943 | 1.204 |
| Y1 | ebm | 154 | 1.101 | 0.931 | 1.271 |
| Y1 | linear | 154 | 2.872 | 2.470 | 3.251 |
| Y1 | ridge | 154 | 2.874 | 2.478 | 3.245 |
| Y1 | dummy | 154 | 10.238 | 9.577 | 10.894 |
| Y2 | mlp | 154 | 0.693 | 0.572 | 0.813 |
| Y2 | xgb | 154 | 1.203 | 0.749 | 1.621 |
| Y2 | svr | 154 | 1.549 | 1.302 | 1.803 |
| Y2 | rf | 154 | 1.664 | 1.420 | 1.909 |
| Y2 | ebm | 154 | 1.857 | 1.614 | 2.079 |
| Y2 | linear | 154 | 3.120 | 2.570 | 3.629 |
| Y2 | ridge | 154 | 3.122 | 2.574 | 3.671 |
| Y2 | dummy | 154 | 9.666 | 8.997 | 10.406 |

## 12. Efisiensi (median per fold luar, detik)

`tuning_s` mencakup seluruh pencarian hyperparameter; `fit_akhir_s` hanya satu fit akhir; `predict_s` untuk seluruh data uji fold. Waktu bergantung pada mesin dan n_jobs.

| model | family | tuned | n_iter | tuning_s | fit_akhir_s | predict_s |
|---|---|---|---|---|---|---|
| dummy | trivial (rata-rata y) | False | 0 | 0.0000 | 0.0092 | 0.0051 |
| ebm | additive (embedded, EBM) | True | 20 | 286.0111 | 3.1291 | 0.0015 |
| linear | linear | False | 0 | 0.0000 | 0.0101 | 0.0052 |
| mlp | neural net (MLP) | True | 20 | 96.6616 | 3.3091 | 0.0095 |
| rf | bagging | True | 20 | 79.7878 | 0.9418 | 0.0518 |
| ridge | linear (L2) | True | 20 | 1.8899 | 0.0099 | 0.0052 |
| svr | kernel | True | 20 | 10.7526 | 0.0994 | 0.0091 |
| xgb | boosting | True | 20 | 14.6981 | 0.1561 | 0.0076 |
