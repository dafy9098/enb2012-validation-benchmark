# Perangkat, versi, dan pengaturan run

Perangkat, versi, seed, dan anggaran tuning sama di semua folder yang diperiksa. Catatan: bila sebuah folder adalah hasil gabungan beberapa run (mis. keluaran notebook P5), `meta.json`-nya hanya memuat meta satu run; versi library run lain di dalamnya tidak tercatat terpisah.

## Ringkasan (run pertama)

| item | nilai |
|---|---|
| python | 3.13.16 |
| platform | Linux-6.18.55+-x86_64-with-glibc2.39 |
| processor | x86_64 |
| cpu_count | 4 |
| sklearn | 1.6.1 |
| numpy | 2.1.3 |
| pandas | 2.3.3 |
| xgboost | 3.4.1 |
| interpret | 0.7.8 |
| torch | 2.11.0+cu130 |
| tabpfn |  |
| n_jobs | 4 |
| seed | 42 |
| seed_split | 42 |
| n_iter | 20 |
| inner | 5 |
| k | 10 |
| repeats | 3 |
| final_seeds | 5 |
| data_rows | 768 |
| n_shape_groups | 12 |

## Per run

Kolom `models`, `schemes`, dan `n_baris` dibaca dari `results.csv` tiap folder (n_baris termasuk baris ganda yang dibuang saat penggabungan).

| run | models | schemes | n_baris | n_jobs | cpu_count | splits_sha256 |
|---|---|---|---|---|---|---|
| hasil_a | dummy,linear,mlp,rf,ridge,svr,xgb | holdout,loso | 182 | 4 | 4 | 36484649cf351674 |
| hasil_b1 | dummy,linear,ridge,svr,xgb | randomcv | 300 | 4 | 4 | 2f55c93c60e85ce2 |
| hasil_p1p4 | dummy,ebm,mlp,rf | holdout,loso,randomcv | 292 | 4 | 4 | 71efcfa1a1747ca0 |

## Cara mereproduksi

1. Pasang versi di atas (lihat `requirements.txt`).
2. Jalankan `run.py` dengan `--seed` dan `--seed-split` yang sama dan anggaran tuning yang sama.
3. Bandingkan `splits_sha256` dan `results.csv`. Pada mesin dan versi yang sama, hasil tidak bergantung pada `--n-jobs` (diuji pada data sintetis: selisih 0). Antar mesin/versi, selisih numerik kecil mungkin muncul dan belum diuji.
