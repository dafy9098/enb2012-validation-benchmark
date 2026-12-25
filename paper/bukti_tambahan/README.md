# Bukti tambahan (E1 dan E2)

Dua analisis tambahan yang dipakai Bagian 4.6 dan Bagian 7.3 laporan. Keduanya hanya membaca repositori utama (`enb2012-validation-benchmark`); tidak ada yang mengubahnya. Keduanya bisa dibuang dari laporan tanpa memengaruhi hasil utama.

## E1. Uji saudara (eksploratif)

Pertanyaan: berapa baris "saudara" (baris dari bentuk yang sama) di data latih yang dibutuhkan model agar galatnya turun?

- Skrip: `skrip/e1_saudara.py`. Hasil: `e1_saudara.csv`. Log pemeriksaan diri: `e1_cek_diri.log`.
- Perintah (dari folder ini, dengan versi pustaka di `requirements.txt` repo utama):

```bash
python3 -I skrip/e1_saudara.py --repo /jalur/ke/enb2012-validation-benchmark \
    --data ENB2012_data.csv --out e1_saudara.csv
```

- Cakupan: model linear, ridge, SVR, XGBoost; 2 ulangan; 16 baris uji acak per bentuk; m = 0, 2, 6, 12, 24, 48 baris saudara ditambahkan ke data latih. Hyperparameter dipakai dari hasil nested CV LOSO studi utama (tanpa tuning ulang).
- Pemeriksaan diri: pada m = 0, prediksi harus sama dengan prediksi LOSO studi utama. Selisih maksimum ada di `e1_cek_diri.log` (di bawah 1e-12 untuk model linear, ridge, dan SVR; sekitar 2e-6 untuk XGBoost karena `preds.csv` menyimpan prediksi XGBoost sebagai float32).
- Status: eksploratif; empat model, dua ulangan.

## E2. Pemeriksaan ulang di mesin lain (sebagian)

Pertanyaan: apakah orang lain memperoleh angka yang sama bila menjalankan ulang dengan versi pustaka yang dipatok?

- Berkas data disiapkan oleh `skrip/e2_siapkan_data.py` dari salinan GitHub `elchuzade/energy_efficiency_dataset` (`energy.xlsx`). Salinan itu bukan berkas yang dipakai hasil utama. Satu sel berbeda: baris berindeks 30, Y1 = 6,366 di salinan GitHub dan 6,37 pada hasil utama; skrip menyamakannya sebelum run ulang dan mencetak SHA-256 sumber dan keluaran.

```bash
python3 -I skrip/e2_siapkan_data.py --repo /jalur/ke/enb2012-validation-benchmark \
    --sumber energy.xlsx --keluar enb2012_patched.csv
```

- Run ulang memakai `benchmark.py` repo utama di lingkungan virtual baru dengan versi persis `requirements.txt` (numpy 2.1.3, pandas 2.3.3, scikit-learn 1.6.1, XGBoost 3.4.1, interpret 0.7.8). Pengaturan yang tercatat di `e2_hasil/meta.json`: model dummy, linear, ridge, svr, xgb; skema holdout dan loso; 20 percobaan tuning x 5 lipatan dalam; seed 42; 2 CPU. Perintah yang setara dengan pengaturan itu:

```bash
python benchmark.py --data enb2012_patched.csv --models dummy,linear,ridge,svr,xgb \
    --schemes holdout,loso --n-iter 20 --inner 5 --seed 42 --seed-split 42 \
    --n-jobs 2 --out repro_out
```

- Hasil (`e2_hasil/`): 130 tugas tanpa galat (`status.json`), 13 split identik dengan hasil utama (`splits.json`), 9.220 prediksi dapat dipasangkan satu-satu, hyperparameter terpilih identik pada 78 dari 78 tugas, selisih prediksi terbesar sekitar 6e-13.
- Batas: baru lima dari delapan model; RCV, RF, MLP, dan EBM tidak dijalankan ulang. Sel Y1 baris 30 harus dicek ke berkas UCI asli (butir `[ISI]` di laporan).
- Mesin kedua: Python 3.13, 2 CPU, Linux x86_64 (`e2_hasil/meta.json`). Hasil utama dijalankan di Kaggle.
