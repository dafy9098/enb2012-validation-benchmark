# Cek sanity

Baris: 768; grup bentuk: 12.

## 1. Overlap bentuk bangunan antara latih dan uji

Pada split acak hampir semua baris uji punya 'saudara' (bentuk sama, beda orientasi atau kaca) di data latih, jadi skor acak mengukur interpolasi di dalam grid. Pada LOSO harus 0.

| skema | bentuk_di_uji | bentuk_di_latih_dan_uji | pct_baris_uji_punya_saudara_di_latih | median_saudara_di_latih |
|---|---|---|---|---|
| holdout 80:20 acak | 12 | 12 | 100.0 | 50.0 |
| 10-fold acak (fold pertama) | 12 | 12 | 100.0 | 56.0 |
| LOSO (fold pertama) | 1 | 0 | 0.0 | 0.0 |

## 2. Label diacak

R2 dengan label diacak harus sekitar 0 atau negatif. Nilai positif yang jelas berarti ada kebocoran di pipeline. `label_asli` ditampilkan sebagai pembanding.

| target | model | skema | r2_pooled_label_asli | r2_pooled_label_diacak_mean | r2_pooled_label_diacak_max |
|---|---|---|---|---|---|
| Y1 | linear | 10-fold acak | 0.921 | -0.016 | -0.005 |
| Y1 | linear | LOSO | 0.781 | -0.067 | -0.023 |
| Y1 | rf | 10-fold acak | 0.998 | -0.144 | -0.112 |
| Y1 | rf | LOSO | 0.548 | -0.275 | -0.252 |
| Y2 | linear | 10-fold acak | 0.887 | -0.018 | -0.010 |
| Y2 | linear | LOSO | 0.689 | -0.046 | -0.011 |
| Y2 | rf | 10-fold acak | 0.964 | -0.157 | -0.144 |
| Y2 | rf | LOSO | 0.531 | -0.312 | -0.293 |

## 3. Duplikat

| baris | duplikat_penuh | baris_dengan_fitur_kembar | grup_fitur_kembar_dengan_target_berbeda |
|---|---|---|---|
| 768 | 0 | 0 | 0 |

## Cek manual yang tersisa

- Audit fitur teratas: apakah ada fitur yang tidak diketahui saat prediksi? (di ENB2012 semua fitur adalah parameter desain, jadi seharusnya tidak ada.)
- Margin terhadap baseline rata-rata dan CI: lihat `report.md` dari analyze.py bagian 7 dan 11.
