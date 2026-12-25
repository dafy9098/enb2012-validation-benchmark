# Benchmark ENB2012: peringkat model di bawah split acak vs leave-one-shape-out

Paket ini membandingkan model regresi (baseline rata-rata, linear, Ridge, SVR, RF, XGBoost, MLP, EBM; opsional NAM, TabPFN, EBM+interaksi) pada UCI Energy Efficiency (ENB2012) untuk Y1 (Heating Load) dan Y2 (Cooling Load), dengan tiga skema validasi dan uji statistik. Detail model dan aturan tuning ada di `MODELS_AND_TUNING.md`.

## Hasil singkat (19 Des 2026)

688 baris hasil (8 model x 2 target x 3 skema, 0 error), semua run di Kaggle. Rincian, aturan keputusan, dan keterbatasan: `docs/04_hasil_final.md`.

- Skor di split acak tidak memprediksi performa pada bentuk bangunan baru: RMSE pooled model terbaik di randomcv (xgb) naik 17,8 kali (Y1) dan 8,85 kali (Y2) pada LOSO (leave-one-shape-out).
- Peringkat model berubah: pemenang randomcv xgb, pemenang LOSO svr (Y1) dan ebm (Y2); Kendall tau tanpa dummy -0,33 di kedua target.
- Pada LOSO tidak ada pasangan model yang berbeda nyata (0 dari 42 pasangan, Wilcoxon + Holm), dan pemimpin berganti bila satu bentuk dibuang.
- Galat LOSO hampir seluruhnya berupa pergeseran tingkat satu bentuk penuh (83% sampai 99,6% galat kuadrat; analisis eksploratif pasca-hoc).

![RMSE randomcv vs LOSO](figures/fig1_randomcv_vs_loso.png)

## Struktur repo

| Folder atau berkas | Isi |
|---|---|
| `benchmark.py`, `analyze.py`, `run.py`, `sanity_checks.py` | eksperimen, analisis dan laporan, pembungkus, cek sanity |
| `merge_runs.py`, `verify_results.py`, `make_tables.py`, `sensitivity.py`, `bias_decomposition.py`, `make_figures.py`, `make_doc04.py` | gabung hasil mentah, pemeriksaan independen hasil gabungan, tabel laporan, jackknife dan bootstrap, dekomposisi galat, gambar, penyusun angka di `docs/04_hasil_final.md` |
| `notebooks/` | notebook Kaggle (`enb_benchmark_kaggle.ipynb`) dan preset P1 sampai P5 di `notebooks/presets/` |
| `results/hasil_a`, `hasil_b1`, `hasil_p1p4` | keluaran mentah tiap run (`results.csv`, `preds.csv`, `meta.json`, `splits.json`, `groups.csv`) |
| `results/hasil_gabungan` | hasil gabungan 688 baris, `report.md`, dan semua CSV analisis |
| `tables/`, `figures/` | tabel laporan (tuning, tangga model, reproduksibilitas) dan gambar |
| `docs/` | 01 research gap dan klaim, 02 protokol dan kepatuhan, 03 log pencarian, 04 hasil final |
| `paper/` | laporan LaTeX (templat Elsevier), tabel otomatis dari CSV, skrip pemeriksa angka, dan bukti tambahan E1 dan E2; lihat `paper/README_LAPORAN.md` |

Skrip `.py` adalah sumber utama eksperimen dan analisis. Notebook di `notebooks/` adalah catatan konfigurasi dan run di Kaggle.

## Mereproduksi hasil dari keluaran mentah (tanpa Kaggle)

Dataset tidak disertakan; unduh dari UCI (id 242) bila ingin menjalankan ulang eksperimen. Untuk mereproduksi laporan dan gambar dari hasil yang ada:

    pip install -r requirements.txt
    python merge_runs.py results
    python verify_results.py results
    python make_tables.py --results results/hasil_gabungan --runs results --out tables
    python sensitivity.py results/hasil_gabungan --boot 5000
    python bias_decomposition.py results/hasil_gabungan
    python make_figures.py --results results/hasil_gabungan --out figures

Angka eksperimen (`results.csv`, `preds.csv`) berasal dari Kaggle dengan versi library di `requirements.txt` (Python 3.13.16, scikit-learn 1.6.1, numpy 2.1.3, pandas 2.3.3, xgboost 3.4.1, interpret 0.7.8, 4 core). Menjalankan ulang eksperimen di mesin atau versi lain bisa memberi selisih numerik kecil; belum diuji.

## Menjalankan

```bash
pip install -r requirements.txt
# letakkan ENB2012_data.xlsx (https://archive.ics.uci.edu/dataset/242) di folder ini

python run.py --data ENB2012_data.xlsx --preset quick --out uji     # cek kode jalan (menit)
python run.py --data ENB2012_data.xlsx --preset hemat --out hasil   # holdout + loso
python run.py --data ENB2012_data.xlsx --preset full  --out hasil   # semua skema (lama)
```

Untuk Kaggle, pakai `notebooks/enb_benchmark_kaggle.ipynb`: isinya sama (skrip ditulis lewat sel `%%writefile`), ditambah sel konfigurasi dan sel untuk menggabungkan hasil beberapa commit.

`run.py` menjalankan tiga langkah: `benchmark.py` (eksperimen), `sanity_checks.py` (cek sanity), `analyze.py` (tabel dan uji statistik). Tambahkan `--resume` bila terputus dan `--models linear,ridge,...` untuk memilih model. Pastikan skrip melaporkan **768 baris dan 12 grup bentuk**.

Keluaran di folder `--out`: `report.md` (semua tabel), `sanity_report.md`, CSV pendukung, `splits.json` (indeks latih/uji tiap fold), `meta.json` (argumen, versi library, perangkat keras).

## Protokol yang ditetapkan sebelum eksperimen (isi, lalu jangan diubah tanpa mencatat alasannya)

Tanggal ditetapkan: ____________ **[ISI oleh tim, apa adanya: tanggal sebenarnya tabel ini diisi. Run A dan B1 sudah selesai sebelum repo ini disusun; bila tabel diisi setelahnya, tulis "protokol difinalkan setelah Run A". Lihat `docs/02_protokol_kepatuhan.md` §7.]**

| Keputusan | Isi |
|---|---|
| Pertanyaan prediktif | Memprediksi Y1 dan Y2 dari X1..X8 untuk bentuk bangunan yang belum terlihat |
| Metrik utama | RMSE (kWh/m2), pooled dan per fold. Pendamping: MAE, R2 |
| Baseline | Prediksi rata-rata y latih (`dummy`), lalu linear dan Ridge |
| Skema validasi | holdout 80:20 (seed 42), RepeatedKFold 10x3, leave-one-shape-out (12 bentuk) |
| Tuning | RandomizedSearchCV, 20 percobaan, 5 fold CV dalam, nested, sama untuk semua model yang punya hyperparameter |
| Uji statistik | Friedman; Nadeau-Bengio (randomcv) dan Wilcoxon (loso), koreksi Holm |
| Hipotesis (dugaan yang diuji, bukan hasil) | Peringkat model di randomcv tidak bertahan di LOSO; model berbasis pohon turun paling banyak. Hasil dan aturan keputusan: `docs/04_hasil_final.md` |
| Penyimpangan dari protokol | Catat di sini beserta alasannya: |

## Pemetaan ke daftar periksa dosen (slide 86)

| Poin | Di mana |
|---|---|
| Baseline sederhana di tabel | `dummy`, bagian 7 laporan (margin terhadap baseline) |
| Anggaran tuning sama | `--n-iter`, `results.csv` kolom `tuned`, `n_iter`; `edge_check.csv` untuk rentang |
| Semua langkah belajar di dalam fold | `Pipeline` per model; tuning dan seed di dalam fold luar |
| Split sesuai struktur data | LOSO (split berkelompok) untuk 12 bentuk; `splits.json` |
| Tanpa duplikat dan fitur terlarang | `sanity_checks.py` bagian 3; semua fitur adalah parameter desain |
| Metrik utama ditetapkan lebih dulu | tabel di atas |
| Ketidakpastian dan uji untuk perbandingan kunci | `friedman.csv`, `pairwise.csv`, `holdout_bootstrap_ci.csv`, sebaran seed neural |
| Kode, lingkungan, seed | repo ini, `requirements.txt`, `meta.json`, seed di `--seed` dan `--seed-split` |
| Angka sama di abstrak, teks, tabel | tabel dihasilkan dari kode (`report.md`); salin dari sana |
| Keterbatasan dan kegagalan dilaporkan | lihat bagian keterbatasan di `MODELS_AND_TUNING.md`; laporkan juga model yang gagal (kolom `error` di `results.csv`) |
| Penggunaan AI diverifikasi, dicatat, diungkapkan | lihat bagian di bawah |

## Catatan penggunaan AI (isi sendiri)

Kode di folder ini ditulis dengan bantuan AI (Claude), begitu juga ringkasan literatur awal. Sebelum dipakai di laporan: baca kode baris per baris, jalankan sendiri, buka setiap referensi dan cek DOI-nya. Catat penggunaan AI dengan format di slide 79 dosen dan tulis pernyataan pengungkapan sesuai aturan ITS dan dosen pembimbing. Log yang lebih rinci ada di `docs/02_protokol_kepatuhan.md` bagian 8.1.

| Tanggal | Alat | Tujuan | Dipertahankan atau diubah | Diverifikasi oleh dan cara |
|---|---|---|---|---|
| | Claude | draf `benchmark.py`, `analyze.py`, `sanity_checks.py` | | |
| | Claude | peta literatur dan research gap | | |

## Keterbatasan yang sudah diketahui

- Dengan 12 bentuk, LOSO hanya punya 12 fold: daya uji rendah, p besar berarti "tidak terbukti beda".
- R2 per fold pada LOSO bisa sangat rendah atau negatif karena variasi target dalam satu bentuk kecil. Laporkan juga RMSE per bentuk dan R2 pooled.
- ENB2012 adalah data simulasi, bukan bangunan nyata.
- Kode `nam` dan `tabpfn` ada di `benchmark.py` tetapi belum pernah dijalankan; tidak ada hasilnya di repo ini. `linear` dan `dummy` tidak punya hyperparameter yang dicari (tidak dituning).
- Sebaran antar-seed hanya dilaporkan untuk model neural (`mlp`, `nam`); model akhir mereka adalah rata-rata beberapa seed.
- Belum ada: LightGBM/CatBoost, KAN, multi-output, analisis stabilitas XAI (permutation, SHAP, bentuk fungsi EBM/NAM lintas fold).

## Menyimpan progres dan melanjutkan (`--max-minutes`, `--resume`, `status.json`)

- Hasil ditulis **per tugas** (skema, fold, target, model) ke `results.csv` dan `preds.csv`.
- `--max-minutes N` menghentikan pengiriman tugas baru setelah N menit tanpa error; tugas yang sedang berjalan diselesaikan, lalu `status.json` ditulis (`complete`, `remaining`, `errors`, `stopped_by_time`).
- `--resume` melewati tugas yang sudah selesai (baris yang error dicoba ulang). Resume **ditolak** bila `n_iter`, `inner`, `k`, `repeats`, `final_seeds`, `seed`, `seed_split`, atau `no_tune` berbeda dari `meta.json` run sebelumnya.
- Diuji di data sintetis: berhenti di 36/224 tugas, lanjut sampai 224/224 tanpa baris ganda. Belum diuji di Kaggle.

## Dokumen laporan dan alat bantu (ditambahkan 15 Des 2026)

| Berkas | Isi |
|---|---|
| `docs/01_research_gap_dan_klaim.md` | lima jenis gap dengan *so-what test*, rantai gap → klaim (H1-H5), aturan keputusan, tabel penelitian terdahulu |
| `docs/02_protokol_kepatuhan.md` | peran data, pipeline, tangga model, ruang pencarian dan pengaturan tetap, kebocoran, reproduksibilitas, pra-spesifikasi vs post-hoc, penggunaan AI |
| `docs/03_search_log.md` | log pencarian literatur dan keterbatasannya, plus tabel log untuk tim |
| `figures/pipeline.svg`, `pipeline.png`, `make_pipeline_figure.py` | diagram pipeline |
| `make_tables.py` | tabel tuning (rentang dan nilai terpilih), tangga model, ringkasan reproduksibilitas dari `results.csv` dan `meta.json` |
| `sensitivity.py` | jackknife dan bootstrap antar bentuk untuk hasil LOSO (tanpa melatih ulang) |
| `docs/04_hasil_final.md` | hasil final, penerapan aturan keputusan H1-H5, analisis eksploratif pasca-hoc, keterbatasan, koreksi (ditambahkan 19 Des 2026) |
| `bias_decomposition.py` | dekomposisi galat LOSO: pergeseran tingkat bentuk vs sebaran di dalam bentuk (eksploratif) |
| `verify_results.py` | menghitung ulang RMSE/MAE/R² per fold dan pooled dari `preds.csv`, memeriksa cakupan, duplikat, dan konsistensi antar run; keluaran tersimpan di `results/verifikasi_gabungan.txt` |
| `make_doc04.py` | menyusun `docs/04_hasil_final.md` dari CSV (angka dihitung, bukan diketik). Menolak menimpa berkas yang sudah ada tanpa `--timpa`, supaya hasil edit tangan tidak hilang |
| `make_figures.py` | tiga gambar hasil (`figures/fig1` sampai `fig3`) dari `summary.csv` dan `per_shape_loso.csv` |
| `merge_runs.py` | menggabung folder `hasil_*` di luar Kaggle dengan sel gabung yang sama seperti notebook P5 |

Urutan setelah semua run selesai dan digabung (`hasil_gabungan/`):

    python analyze.py results/hasil_gabungan
    python make_tables.py --results results/hasil_gabungan --runs results --out tables --data ENB2012_data.csv
    python sensitivity.py results/hasil_gabungan --boot 5000
    python bias_decomposition.py results/hasil_gabungan
    python make_figures.py --results results/hasil_gabungan --out figures
    python make_doc04.py results/hasil_gabungan docs/04_hasil_final.md results/sanity_report.md

(`--data` menambahkan SHA-256 berkas data ke `tables/reproducibility.md`; pakai bila berkas data ada di folder ini. `make_doc04.py` berhenti bila `docs/04_hasil_final.md` sudah ada, supaya edit tangan tidak tertimpa: tulis ke nama lain atau tambahkan `--timpa`.)

Catatan: dokumen di `docs/` dibuat dengan bantuan AI dan berisi bagian bertanda **[ISI]**. `01` dan `02` memuat sebagian angka sementara (koreksinya ada di catatan akhir `01` dan di `04` bagian 5); angka final ada di `04` dan `results/hasil_gabungan/`. Edit, verifikasi, dan catat di log penggunaan AI sebelum dipakai di laporan.

## Notebook Kaggle siap pakai (ditambahkan 16 Des 2026)

`notebooks/enb_benchmark_kaggle.ipynb` adalah satu notebook yang sama untuk semua run; yang berbeda hanya sel konfigurasi (dan baris pembuka sel 0). Folder `notebooks/presets/` berisi salinan dengan konfigurasi sudah terisi:

| Berkas | `MODELS` | `SCHEMES` | `OUT` |
|---|---|---|---|
| `P1_rf_randomcv.ipynb` | `dummy,rf` | `randomcv` | `hasil_b2_rf` |
| `P2_mlp_randomcv.ipynb` | `dummy,mlp` | `randomcv` | `hasil_b2_mlp` |
| `P3_ebm_holdout_loso.ipynb` | `dummy,ebm` | `holdout,loso` | `hasil_c1` |
| `P4_ebm_randomcv.ipynb` | `dummy,ebm` | `randomcv` | `hasil_c2` |
| `P5_gabung_laporan.ipynb` | (tidak dipakai, `RUN = False`) | - | `hasil_gabungan` |

Istilah lama: B2 = P1 + P2, C1 = P3, C2 = P4. Run A (`holdout,loso`) dan B1 (`randomcv`) sudah selesai sebelumnya, dengan `benchmark.py` versi awal (tanpa `--max-minutes` dan penjaga `--resume`); salinan dan diff-nya ada di `results/provenance/`.

Sel gabung membandingkan pengaturan antar folder hanya untuk kunci yang relevan: `k` dan `repeats` dibandingkan hanya untuk folder yang berisi `randomcv`, `seed_split` untuk folder yang berisi `holdout` atau `randomcv`. Alasannya, preset `hemat` menulis `repeats=1` walau hanya menjalankan holdout dan LOSO; versi sel gabung sebelumnya menolak kombinasi seperti itu. Berkas `meta.json`, `splits.json` yang hilang pada folder lama hanya memberi peringatan; `groups.csv` tetap wajib ada di salah satu folder.

Uji lokal (data sintetis, `--quick`): P1-P4 dijalankan lewat notebook sampai laporan tanpa error, P5 menggabungkan keempat keluarannya, dan delapan kasus guard (pengaturan sama, berbeda, berkas hilang) berperilaku sesuai rancangan. Setelah itu P1 sampai P4 dijalankan penuh di Kaggle oleh tim dan P5 menggabungkan keluarannya (292 baris, 0 error); lihat `docs/04_hasil_final.md` bagian 6. Teks perkiraan waktu di sel 0 dikoreksi sesudahnya (EBM: P3 sekitar 30 menit, P4 sekitar 75 menit); sel kode tidak berubah.

## Laporan (`paper/`) (ditambahkan 25 Des 2026)

`paper/` berisi laporan dalam LaTeX dengan templat Elsevier `elsarticle`. Tabel dibuat otomatis dari CSV di `results/hasil_gabungan/`, dan angka di teks dicocokkan dengan CSV oleh skrip pemeriksa. Perintah dijalankan dari folder `paper/`:

    python3 -I skrip/buat_tabel.py      # membuat ulang tabel/*.tex dari CSV
    python3 -I skrip/cek_angka.py       # mencocokkan angka di teks dengan CSV
    pdflatex main && bibtex main && pdflatex main && pdflatex main

Laporan masih draf kerja: bagian bertanda `[ISI: ...]` harus diisi tim dan bahasanya harus disunting sebelum dikumpulkan. Daftar yang harus dikerjakan ada di `paper/README_LAPORAN.md`. File PDF tidak disimpan di repo selama masih draf.

