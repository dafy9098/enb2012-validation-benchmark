# Asal-usul hasil (19 Des 2026)

| Folder | Asal |
|---|---|
| `hasil_a` | Keluaran Run A dari Kaggle (notebook dasar; 7 model; holdout dan LOSO). Disalin apa adanya. |
| `hasil_b1` | Keluaran Run B1 dari Kaggle (5 model; randomcv). Disalin apa adanya. |
| `hasil_p1p4` | Keluaran notebook P5 di Kaggle yang menggabungkan P1 sampai P4 (`hasil_b2_rf`, `hasil_b2_mlp`, `hasil_c1`, `hasil_c2`). Folder aslinya bernama `hasil_gabungan`; diganti nama supaya tidak bentrok dengan gabungan akhir. Keluaran P1 sampai P4 satu per satu tidak diunduh, hanya gabungan P5 ini. `meta.json`-nya hanya membawa meta satu run P (P1: `models` = dummy,rf), bukan semua isi folder; model dan skema sebenarnya ada di `results.csv` (lihat `tables/reproducibility.md`). |
| `hasil_gabungan` | Gabungan akhir (688 baris) yang dihasilkan `merge_runs.py` dari tiga folder di atas, plus `report.md` dan semua CSV analisis. Dibuat ulang oleh perintah di README. |
| `sanity_report.md` | Keluaran cek sanity dari run Kaggle (hanya bergantung pada data, bukan model). |
| `provenance/` | `benchmark.py` yang dipakai Run A dan B1 (byte-identik antara keduanya) dan `diff` terhadap `benchmark.py` repo (dipakai P1 sampai P4). Selisihnya hanya tambahan resume, `--max-minutes`, dan `status.json`; tidak ada perubahan model, ruang pencarian, skor, atau CV. |

## Hal yang perlu diketahui saat membaca `hasil_gabungan/meta.json`

- Berkas itu disalin dari folder pertama yang ditemukan (`hasil_a`), jadi kolom `models`, `n_tasks`, dan `args.out` di dalamnya milik Run A saja dan tidak menggambarkan gabungan. Model dan jumlah baris gabungan ada di `results.csv`; rincian per run di `tables/reproducibility.md`.
- `merged_from` berisi jalur folder masukan relatif terhadap skrip saat penggabungan dijalankan dengan `merge_runs.py` (di Kaggle, notebook P5 menulis jalur `/kaggle/input/...`).
- Beberapa `meta.json` memuat jalur dataset Kaggle (`args.data`, `args.out`) yang menyertakan nama akun pemilik dataset. Bila repo dibuat publik dan itu tidak diinginkan, ganti nama itu di salinan; angka tidak terpengaruh.
- 86 baris `dummy` ganda dibuang saat penggabungan (yang pertama dipertahankan). Baris ganda itu identik antar run (RMSE, MAE, R² selisih 0; indeks latih/uji 43 split sama); lihat `verifikasi_gabungan.txt`, keluaran `verify_results.py`.
