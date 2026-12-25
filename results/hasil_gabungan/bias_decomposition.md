# Dekomposisi galat LOSO: offset bentuk vs sebaran di dalam bentuk

Eksploratif dan pasca-hoc (dibuat setelah hasil utama terlihat). RMSE pooled^2 = rata-rata dari bias_g^2 + var_g atas 12 bentuk yang ditahan. `bagian_offset` = porsi galat kuadrat yang berupa pergeseran tingkat seluruh bentuk. `rmse_dalam_bentuk` = akar rata-rata var_g, yaitu galat bila tingkat tiap bentuk sudah benar (diagnosis, bukan hasil yang bisa dicapai tanpa mengetahui tingkat itu).

## Y1

| model | rmse_pooled | bagian_offset | rmse_dalam_bentuk |
|---|---|---|---|
| svr | 4.248 | 96.9% | 0.752 |
| ridge | 4.256 | 92.4% | 1.171 |
| ebm | 4.358 | 93.8% | 1.085 |
| linear | 4.723 | 94.7% | 1.086 |
| xgb | 5.875 | 98.4% | 0.732 |
| rf | 6.327 | 98.1% | 0.870 |
| dummy | 10.919 | 92.2% | 3.053 |
| mlp | 12.331 | 99.6% | 0.731 |

## Y2

| model | rmse_pooled | bagian_offset | rmse_dalam_bentuk |
|---|---|---|---|
| ebm | 4.256 | 83.2% | 1.743 |
| svr | 4.492 | 86.3% | 1.663 |
| ridge | 4.654 | 85.8% | 1.754 |
| linear | 5.304 | 89.2% | 1.745 |
| xgb | 6.130 | 94.4% | 1.457 |
| rf | 6.246 | 94.1% | 1.515 |
| mlp | 7.631 | 95.1% | 1.692 |
| dummy | 10.306 | 93.3% | 2.660 |
