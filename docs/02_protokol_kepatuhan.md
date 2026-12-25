# Protokol eksperimen dan kepatuhan terhadap panduan dosen

**Status:** draf 15 Des 2026, diperbarui 19 Des 2026 (hasil final, lingkungan Kaggle, log AI), dibuat dengan bantuan AI. Edit bahasanya dan verifikasi setiap angka ke `results.csv` sebelum masuk laporan. Bagian bertanda **[ISI]** harus diisi anggota tim.

---

## 1. Peta kepatuhan

| Butir panduan | Status | Di mana | Yang masih harus dilakukan |
|---|---|---|---|
| 5 jenis gap, *so-what test*, rantai gap → klaim | Draf siap | `01_research_gap_dan_klaim.md` §2–3 | Edit bahasa; ganti bukti sementara dengan hasil final |
| Tabel metode dan penelitian terdahulu | 10 studi eksperimen, 1 review, 1 panduan dokumentasi, semuanya lewat ringkasan alat fetch; Tsanas & Xifara 2012 belum dibaca | `01` §4 | Buka dan baca PDF tiap studi |
| Pipeline informatif dan visual | Siap | `figures/pipeline.svg`, `pipeline.png` | Cocokkan sekali lagi dengan kode di repo |
| Tangga model (*climb the ladder*) | Ada | §4 di bawah, `tables/model_ladder.md` | – |
| Tabel tuning: model, hyperparameter, rentang, nilai terpilih | Skrip siap, sudah diuji pada data asli B1 | `make_tables.py` → `tables/tuning_table.md` | Jalankan sekali setelah semua run digabung |
| Tiga peran data + 4 langkah | Dijelaskan | §2 | – |
| Kebocoran data per dataset | Dijelaskan | §5, `sanity_report.md` | – |
| Perangkat keras, versi, pengaturan run | Skrip siap; tes determinisme sudah | §6, `tables/reproducibility.md` | Isi dari `meta.json` Kaggle |
| Penggunaan AI | Template dan log awal | §8 | Isi nama, edit, verifikasi |
| Ablasi, sensitivitas, stress test | Stress test = LOSO; `sensitivity.py` siap | §9 | Jalankan setelah merge |

---

## 2. Tiga peran data dan empat langkah

Satu data tidak boleh memainkan dua peran sekaligus: **latih** untuk fit, **validasi** untuk memilih, **uji** untuk estimasi akhir, dipakai **sekali**.

| Skema | Latih (model belajar) | Validasi (memilih hyperparameter) | Uji (estimasi, sekali) |
|---|---|---|---|
| Holdout 80:20 acak (seed 42) | 614 baris | KFold(5) acak di dalam 614 baris itu | 154 baris |
| Random CV 10-fold × 3 ulangan | ≈ 691 baris per fold | KFold(5) acak di dalam data latih fold | ≈ 77 baris per fold, 30 fold |
| LOSO (leave-one-shape-out) | 11 bentuk (704 baris) | GroupKFold(5) atas 11 bentuk itu | 1 bentuk (64 baris) per fold, 12 fold |

| Langkah dari dosen | Yang kami lakukan |
|---|---|
| 1. Bekukan split dulu | Indeks latih/uji setiap fold disimpan di `splits.json`; seed 42; hash SHA-256 ada di `tables/reproducibility.md`. Split dibuat sebelum model apa pun dilatih. |
| 2. Data kecil: cross-validate | ENB2012 hanya 768 baris, jadi evaluasi utama memakai nested CV (random 10×3 dan LOSO). Holdout 80:20 dipertahankan hanya agar sebanding dengan proposal dan literatur; karena uji hanya 154 baris, hasilnya dilengkapi CI bootstrap (report §11). |
| 3. Data besar: hold-out | Tidak berlaku. |
| 4. Setelah uji: boleh fit ulang semua data untuk deployment, lalu laporkan hasil uji | Tidak ada deployment, jadi tidak dilakukan. Bila nanti perlu, fit ulang di 768 baris dengan hyperparameter modus dari fold luar, dan **tetap laporkan skor uji nested**, bukan skor model fit-ulang. |

---

## 3. Pipeline

![Pipeline](../figures/pipeline.png)

Ringkas dalam teks: data dibaca apa adanya → split dibekukan (tiga skema) → untuk setiap fold luar: CV dalam di data latih memilih hyperparameter lewat `RandomizedSearchCV` (20 percobaan, skor RMSE) → model dilatih ulang pada seluruh data latih luar → prediksi data uji **sekali** → metrik per fold dan pooled → statistik → laporan. Praproses (StandardScaler untuk X1–X5, X7; one-hot untuk X6, X8) ada di dalam pipeline sehingga hanya dipelajari dari data latih. Semua kode, indeks split, dan metadata run disimpan.

---

## 4. Tangga model dan anggaran tuning

Setiap tingkat punya wakil, dianalisis dengan cara yang sama.

| Tingkat | Model | Peran | Dituning | Hyperparameter yang dicari |
|---|---|---|---|---|
| 0 | `dummy` | baseline trivial (rata-rata y latih) | tidak | – |
| 1 | `linear` | klasik: OLS | tidak | – |
| 1 | `ridge` | klasik terregularisasi (L2) | ya | 1 |
| 2 | `svr` | kernel RBF | ya | 3 |
| 3 | `rf` | pohon: bagging | ya | 3 |
| 4 | `xgb` | pohon: boosting | ya | 7 |
| 5 | `mlp` | jaringan saraf ("model besar" kata dosen); model akhir = rata-rata 5 seed | ya | 4 |
| 6 | `ebm` | glass-box (embedded) | ya | 3 |

`nam`, `tabpfn`, dan `ebm_ga2m` tersedia di kode tetapi **tidak dipakai** dalam run yang dilaporkan; kode `nam` dan `tabpfn` belum pernah dijalankan oleh penulisnya. Catatan: `ebm` di tangga ini adalah EBM **tanpa interaksi** (`interactions=0`).

### 4.1 Ruang pencarian (dibangkitkan dari kode, `build_models`)

Metode: `RandomizedSearchCV`, **20 percobaan**, skor = RMSE validasi rata-rata antar 5 fold dalam, seed 42, sama untuk semua model yang dituning. Karena seed tetap, daftar 20 kandidat sama di semua fold luar untuk model yang sama.

| model | hyperparameter | distribusi | rentang / pilihan |
|---|---|---|---|
| ridge | `alpha` | log-uniform | 0,0001 .. 100 |
| svr | `C` | log-uniform | 0,1 .. 1000 |
| svr | `gamma` | log-uniform | 0,001 .. 1 |
| svr | `epsilon` | log-uniform | 0,001 .. 0,1 |
| rf | `max_depth` | bilangan bulat seragam | 4 .. 29 |
| rf | `min_samples_leaf` | bilangan bulat seragam | 1 .. 7 |
| rf | `max_features` | uniform | 0,3 .. 1 |
| xgb | `n_estimators` | bilangan bulat seragam | 100 .. 599 |
| xgb | `learning_rate` | log-uniform | 0,02 .. 0,3 |
| xgb | `max_depth` | bilangan bulat seragam | 2 .. 7 |
| xgb | `subsample` | uniform | 0,6 .. 1 |
| xgb | `colsample_bytree` | uniform | 0,6 .. 1 |
| xgb | `reg_lambda` | log-uniform | 0,01 .. 10 |
| xgb | `min_child_weight` | bilangan bulat seragam | 1 .. 5 |
| mlp | `hidden_layer_sizes` | kategorikal | (32), (64), (128), (64,32), (32,32), (128,64) |
| mlp | `alpha` | log-uniform | 1e-6 .. 0,1 |
| mlp | `learning_rate_init` | log-uniform | 0,001 .. 0,03 |
| mlp | `activation` | kategorikal | relu, tanh |
| ebm | `learning_rate` | log-uniform | 0,005 .. 0,1 |
| ebm | `max_leaves` | bilangan bulat seragam | 2 .. 5 |
| ebm | `min_samples_leaf` | bilangan bulat seragam | 2 .. 11 |

Kolom **nilai terpilih** (median [min–maks] antar fold) dihasilkan `make_tables.py` dari `results.csv` setelah semua run digabung, di `tables/tuning_table.md`. Skrip ini sudah dijalankan pada data asli B1 tanpa error, dan nilai terpilihnya konsisten dengan cek tepi rentang di report.

**Pengaturan tetap (tidak dicari)**, bagian dari protokol dan harus dilaporkan:

| model | pengaturan tetap |
|---|---|
| semua selain `ebm` | praproses di dalam pipeline: `StandardScaler` untuk X1–X5 dan X7; one-hot untuk X6 (kategori 2–5) dan X8 (kategori 0–5), `handle_unknown="ignore"` |
| `dummy` | `DummyRegressor(strategy="mean")` |
| `linear` | `LinearRegression()` |
| `ridge` | `Ridge()` dengan pengaturan bawaan, kecuali `alpha` yang dicari |
| `svr` | kernel RBF; target distandardisasi (`TransformedTargetRegressor` + `StandardScaler`) |
| `rf` | `n_estimators=300` |
| `xgb` | `tree_method="hist"`, `n_jobs=1` per model |
| `mlp` | `max_iter=1000`, `early_stopping=True`, `validation_fraction=0.15`, `n_iter_no_change=20`; target distandardisasi; tuning dengan 1 seed, model akhir = rata-rata 5 seed |
| `ebm` | `interactions=0`, `outer_bags=4`, `max_rounds=3000`; fitur mentah tanpa praproses, X6 dan X8 bertipe nominal |

### 4.2 Hal yang harus ditulis jujur tentang anggaran tuning

- **Percobaan sama tidak berarti usaha sama.** XGBoost mencari 7 hyperparameter dalam 20 percobaan, Ridge hanya 1. Ruang XGB jauh lebih jarang terisi.
- **Kandidat sama di semua fold membuat pilihan hampir konstan.** Contoh nyata dari B1 (random CV): SVR memilih kombinasi yang sama (C = 625, γ = 0,266, ε = 0,0854) pada **60 dari 60** fit. Artinya satu dari 20 kandidat selalu menang; "tuning" di sini memilih di antara 20 titik, bukan menghaluskan.
- **Beberapa optimum menyentuh tepi rentang** (report §10; definisi: nilai terpilih jatuh di 5% terluar rentang). Panduan dosen: perlebar rentang dan cari ulang. **Belum dilakukan.** Tulis sebagai keterbatasan, atau lakukan analisis sensitivitas (§9).

| model | parameter | rentang | Run A (holdout + LOSO, 26 fit) | B1 (random CV, 60 fit) | catatan |
|---|---|---|---|---|---|
| svr | `epsilon` | 0,001 .. 0,1 (log) | 11,5% bawah, 7,7% atas | **100% tepi atas** (terpilih 0,0854) | |
| ridge | `alpha` | 1e-4 .. 100 (log) | **76,9% tepi atas** | 5,0% tepi bawah | arah bergantung skema |
| xgb | `max_depth` | 2 .. 7 | **34,6% tepi bawah** | **30,0% tepi atas** | arah berlawanan antar skema |
| xgb | `colsample_bytree` | 0,6 .. 1 | **57,7% tepi bawah** | 0% | |
| rf | `max_features` | 0,3 .. 1 | **61,5% tepi bawah** | belum dijalankan | |
| mlp | `learning_rate_init` | 0,001 .. 0,03 (log) | **50,0% tepi atas** | belum dijalankan | |
| rf | `min_samples_leaf` | 1 .. 7 | 57,7% tepi bawah | belum dijalankan | batas alami = 1, bukan masalah rentang |
| xgb | `min_child_weight` | 1 .. 5 | 34,6% tepi bawah | 51,7% tepi bawah | batas alami = 1 |

Pengamatan: kedalaman optimal XGB condong ke pohon dangkal pada Run A (didominasi LOSO) dan ke pohon dalam pada random CV. Itu sejalan dengan dugaan bahwa split acak menguntungkan model yang menghafal, tetapi ini pengamatan, bukan bukti. Pelebaran rentang adalah perubahan protokol: model yang terdampak harus diulang di **semua** skema dan kedua versi dilaporkan.

- **MLP:** tuning di CV dalam memakai satu seed; model akhir adalah rata-rata 5 seed. Laporkan rata-rata ± SD antar seed (report §9), jangan seed terbaik.
- `dummy` dan `linear` tidak dituning karena tidak punya hyperparameter yang dicari. Itu ditandai `tuned=False` di `results.csv`.

---

## 5. Kebocoran data

### 5.1 Deskripsi dataset (untuk bagian Metode)

Dataset **Energy Efficiency** (UCI, id 242; Tsanas & Xifara, 2012, *Energy and Buildings* 49) berisi **768 simulasi bangunan** dari **12 bentuk** dasar yang disimulasikan di Ecotect, dengan variasi luas kaca, distribusi kaca, dan orientasi. Ada 8 fitur (X1 relative compactness, X2 surface area, X3 wall area, X4 roof area, X5 overall height, X6 orientation, X7 glazing area, X8 glazing area distribution) dan 2 target (Y1 heating load, Y2 cooling load). Halaman UCI mencatat tidak ada nilai hilang dan tidak memberi satuan variabel. Dari data yang kami pakai: 768 baris, **12 grup bentuk** (baris dengan X1–X5 yang sama), 0 baris duplikat penuh (`sanity_report.md`). Satu bentuk berisi 64 baris (768 ÷ 12) yang hanya berbeda pada orientasi dan konfigurasi kaca. Pembagian 4 orientasi × 16 konfigurasi kaca konsisten dengan angka 720 + 48 di salah satu paper (§4.2 di `01`) tetapi **belum dicek ke paper aslinya**.

### 5.2 Risiko dan pencegahannya

| Risiko kebocoran | Bagaimana dicegah atau dicek | Bukti |
|---|---|---|
| **Saudara** (bentuk sama, orientasi/kaca beda) di latih dan uji pada split acak | Tidak dihilangkan, tetapi **diukur dan dilaporkan**, lalu dibandingkan dengan LOSO | `sanity_report.md` §1: 100% baris uji punya saudara pada holdout dan 10-fold (median 50 dan 56 saudara); LOSO: 0% |
| **Nilai target berulang** (768 baris, tetapi hanya 586 nilai Y1 dan 636 nilai Y2 unik) | Tidak dicegah, hanya **diukur**. Pada split acak, baris yang berbeda fitur tetapi bertarget sama bisa jatuh di latih dan uji. Penyebabnya belum diperiksa (dugaan: konfigurasi fisik setara, mis. tanpa kaca) | `y_true` di `preds.csv`; cek dengan `groupby` fitur pada data asli |
| Praproses (scaler, one-hot) dilatih di seluruh data | Praproses ada **di dalam** `Pipeline`, dipelajari ulang di tiap data latih | `build_models` di `benchmark.py` |
| Tuning memakai data uji | `RandomizedSearchCV` hanya melihat data latih luar. Pada LOSO, CV dalam berbasis grup sehingga bentuk yang sama tidak ada di latih dan validasi | `run_task`, `inner_cv` |
| Target lain jadi fitur | Y1 dan Y2 dimodelkan terpisah; fitur hanya X1–X8 | `run_task` |
| Duplikat atau fitur kembar | Dicek | `sanity_report.md` §3: 0 duplikat penuh, 0 fitur kembar |
| Pipeline membocorkan label | Label diacak; R² harus ≤ 0 | `sanity_report.md` §2: R² label-acak negatif (rata-rata −0,02 sampai −0,31; diuji pada `linear` dan `rf`, 10-fold dan LOSO) |
| Early stopping MLP memakai 15% baris acak dari data latih | Hanya menentukan kapan berhenti dan tidak menyentuh data uji. Pada LOSO, baris acak itu bisa satu bentuk dengan baris latih. Dicatat sebagai keterbatasan kecil | `make_mlp` |
| Memilih analisis setelah melihat hasil | Semua run dilaporkan (termasuk commit yang errornya hanya di sel tampilan); metrik utama ditetapkan di §7 | §7 |
| Mesin berbeda antar run | Semua run di Kaggle; versi dan perangkat dicatat per run | `tables/reproducibility.md` |
| Ukuran sampel efektif untuk bentuk hanya 12 | Uji berpasangan pada LOSO memakai 12 blok; uji pada split acak ditandai indikatif | report §4–5 |

---

## 6. Reproduksibilitas

**Yang harus dilaporkan** (semua tersedia dari `meta.json` setiap run dan dirangkum `make_tables.py` di `tables/reproducibility.md`): versi Python dan library, platform dan CPU, jumlah core, seed (`--seed`, `--seed-split`), anggaran tuning (`--n-iter`, `--inner`), ukuran CV (`--k`, `--repeats`), jumlah seed model akhir, daftar model dan skema per run, hash SHA-256 `splits.json` dan berkas data.

**Yang sudah diketahui:**
- Lingkungan: Kaggle, Linux-6.18.55+-x86_64-with-glibc2.39, Python 3.13.16, 4 core (`n_jobs=4`). Versi dari `meta.json` (Run A, B1, dan keluaran gabungan P1–P4): scikit-learn 1.6.1, numpy 2.1.3, pandas 2.3.3, xgboost 3.4.1, interpret 0.7.8; torch 2.11.0+cu130 terpasang tetapi tidak dipakai model yang dijalankan. Versi scipy dan matplotlib tidak dicatat (tidak memengaruhi model). Versi library run P2, P3, P4 tidak diperiksa satu per satu karena hanya keluaran gabungan P5 yang diunduh; pengaturannya (`n_iter`, `inner`, `final_seeds`, `seed`, `seed_split`, `k`, `repeats`) dicocokkan otomatis oleh sel gabung (lihat `04` §6).
- Seed 42 untuk split dan pencarian; 20 percobaan, 5 fold dalam; 10-fold × 3 ulangan; 5 seed model akhir.
- Versi kode: Run A dan B1 dijalankan dengan `benchmark.py` versi awal (sha256 `01eb3a0d8635`), P1 sampai P4 dengan versi di repo ini (`98abaf4f4484`). Selisihnya hanya penambahan `--max-minutes`, `status.json`, dan penolakan `--resume` bila pengaturan berbeda; model, ruang pencarian, skor, dan CV sama. Salinan dan diff ada di `results/provenance/`; rincian di `04` §6 dan `results/MERGE_NOTES.md`.
- Berkas data: dibaca dari dataset Kaggle (`args.data` di `meta.json`). **[ISI oleh tim: SHA-256 `ENB2012_data.csv` dan sumber aslinya (UCI id 242 atau salinan Kaggle). Cara: `sha256sum ENB2012_data.csv` (Linux, Mac), `Get-FileHash ENB2012_data.csv -Algorithm SHA256` (Windows PowerShell), atau `python make_tables.py ... --data ENB2012_data.csv`, yang menulis hash ke `tables/reproducibility.md`.]**
- Sidik jari data, dihitung dari `y_true` di `preds.csv` B1: 768 baris; Y1 punya 586 nilai unik (rata-rata 22,307; min 6,01; maks 43,10); Y2 punya 636 nilai unik (rata-rata 24,588; min 10,90; maks 48,03). Orang lain bisa mencocokkan ini dengan salinan datanya. Jumlah nilai unik yang sama dilaporkan di arXiv:2509.21711 (§5.1; dari hasil pencarian, belum dibaca penuh).

**Tes determinisme (data sintetis, mesin pengembangan dengan 2 core):** menjalankan dengan `--n-jobs 1` dan `--n-jobs 2`, lalu mengulang, menghasilkan RMSE, MAE, R² dan hyperparameter terpilih yang **identik** (selisih maksimum 0). Jadi pada mesin dan versi yang sama, hasil tidak bergantung pada jumlah proses paralel. **Belum diuji:** mesin atau versi library berbeda, yang bisa memberi selisih numerik kecil.

**Verifikasi berkas B1 (data asli):** `results.csv` 300 baris, 0 error, 0 duplikat; `preds.csv` 23.040 baris dengan setiap model dan target menutupi 768 baris tepat sekali per ulangan; RMSE per fold dari `preds.csv` cocok dengan `results.csv` (selisih ≤ 1,2e-7); pooled RMSE yang dihitung ulang cocok dengan `report.md` pada 3 desimal.

**Verifikasi hasil gabungan (19 Des 2026):** dijalankan oleh `verify_results.py` (hitung ulang dari `preds.csv`, `splits.json`, `results.csv`; keluaran lengkap di `results/verifikasi_gabungan.txt`; tim bisa menjalankannya sendiri dengan `python verify_results.py results`). `results.csv` 688 baris (16 holdout, 192 LOSO, 480 randomcv), 0 error, 0 kunci ganda; cakupan 1 / 12 / 30 fold untuk ke-8 model; 774 baris mentah dikurangi 86 ganda = 688. `preds.csv` 51.616 baris tanpa duplikat; tiap (skema, ulangan, target, model) menutupi 154 (holdout) atau 768 (LOSO, randomcv) baris tepat sekali. RMSE, MAE, dan R² per fold dihitung ulang dari `preds.csv` dan cocok dengan `results.csv` pada 688 dari 688 baris (selisih maksimum 1,2e-7 untuk RMSE, 1,3e-7 untuk MAE, 2,0e-7 untuk R²). Pooled RMSE dan R² di `summary.csv` = semua prediksi out-of-fold digabung; untuk randomcv dihitung per ulangan lalu dirata-rata atas 3 ulangan (selisih maksimum 1,8e-15). Konsistensi antar sesi Kaggle: 86 fold `dummy` yang ada di dua folder (Run A atau B1 vs gabungan P1–P4) memberi RMSE, MAE, R² identik (selisih 0), prediksi berbeda paling banyak 4e-15, dan indeks latih/uji 43 split yang sama identik. Jadi pembagian data (seed 42) terbukti sama lintas sesi. 86 baris dummy ganda dibuang saat penggabungan.

**Acuan domain.** Hong & Li (2026), *Good practices for documenting AI-based studies on energy and buildings* (*Energy & Buildings* 355:117043), meminta rasio split, ruang pencarian, metode tuning, seed, dan kode didokumentasikan (menurut ringkasan alat fetch; cek di PDF). Daftar di atas disusun agar memenuhi butir-butir itu.

**Cara mereproduksi:** pasang versi di `requirements.txt`, jalankan `run.py` dengan seed dan anggaran yang sama (perintah tiap run ada di README dan di sel konfigurasi notebook), lalu bandingkan `splits_sha256` dan `results.csv`.

---

## 7. Pra-spesifikasi vs post-hoc

Dosen meminta metrik utama ditetapkan di muka. Supaya jujur, pisahkan apa yang diputuskan sebelum dan sesudah hasil terlihat.

| Keputusan | Kapan | Catatan |
|---|---|---|
| Model, skema validasi, anggaran tuning (20 × 5), metrik RMSE/MAE/R² | Ditulis di kode dan README **sebelum** Run A | **[ISI oleh tim, jujur: apakah tabel protokol di README sudah diisi dan diberi tanggal sebelum Run A? Bukti: riwayat commit atau tanggal berkas. Jika belum, tulis "protokol difinalkan setelah Run A".]** |
| **Metrik utama = pooled RMSE per target** | Ditetapkan eksplisit 15 Des 2026 | Report sudah mengurutkan menurut pooled RMSE, tetapi penetapan tertulis baru hari ini |
| Hipotesis H1–H5 | Disusun **setelah** melihat Run A (holdout, LOSO) dan B1 (randomcv) | Untuk model yang sudah terlihat, bersifat eksploratif. Aturan keputusan untuk hasil B2/C ada di `01` §3.2 |
| Jackknife dan bootstrap antar bentuk | Ditambahkan **setelah** melihat bahwa galat LOSO didominasi beberapa bentuk | Eksploratif |
| Pelebaran rentang pencarian | Belum dilakukan | Bila dilakukan, itu perubahan post-hoc: laporkan kedua versi |
| Perbaikan sel tampilan notebook (`--skip-sanity`) | Setelah commit B1 error | Tidak mengubah hasil; commit gagal dilaporkan |
| Aturan keputusan H1–H5 (`01` §3.2) | 15 Des 2026, setelah Run A dan B1, sebelum hasil RF, MLP, EBM terlihat | Diterapkan apa adanya di `04` §2. Bukti waktu: tanggal commit `01` **[ISI oleh tim]** |
| Dekomposisi galat LOSO (pergeseran tingkat vs dalam bentuk), tabel rata-rata beban per bentuk, τ antar skema tanpa dummy | 19 Des 2026, setelah semua hasil terlihat | Eksploratif pasca-hoc; ada di `04` §3, bukan bagian aturan §3.2 |
| Gambar 1–3 (`figures/fig1`–`fig3`) | 19 Des 2026, setelah semua hasil terlihat | Gambar dihasilkan dari CSV oleh `make_figures.py`; tidak ada angka yang diketik |

---

## 8. Penggunaan AI

Aturan dosen: keluaran AI **tidak diterima apa adanya**; bahasa diedit agar lebih natural dan semua isi diverifikasi ulang. Dokumen di folder ini boleh diunggah ke AI untuk dipoles, tetapi setiap perubahan dicatat.

### 8.1 Log (sesuaikan dengan format log dosen)

| Tanggal | Alat | Tugas | Keluaran | Verifikasi (siapa, apa) | Diubah? |
|---|---|---|---|---|---|
| Des 2026 | Claude (riset) | Mencari research gap dan literatur | Tabel literatur awal | Sebagian diperiksa ke sumber pada 15 Des (`03_search_log.md`). Klaim Al-Azazi/Sci Rep **tidak terverifikasi dan dicabut**. **[ISI: nama yang membaca PDF]** | **[ISI]** |
| Des 2026 | Claude (kode) | Menulis `benchmark.py`, `analyze.py`, `sanity_checks.py`, `run.py`, notebook Kaggle, `make_tables.py`, `sensitivity.py` | Kode dan notebook | Diuji pada data sintetis (tes determinisme, resume, merge); Run A dan B1 pada data asli 0 error; B1 dicocokkan ulang dengan `preds.csv`. **[ISI: nama yang membaca kode]** | **[ISI]** |
| 14–15 Des 2026 | Claude | Menafsirkan hasil Run A dan B1 | Penjelasan perilaku model | Penjelasan "pohon tidak bisa mengekstrapolasi" ternyata **hipotesis**, tidak didukung tabel per-bentuk; dikoreksi di `01` §2 | – |
| 15 Des 2026 | Claude | Menyusun draf gap, klaim, protokol, gambar pipeline | Dokumen di folder ini | **[ISI: angka dicek ke `results.csv`? sitasi dicek ke PDF? bahasa diedit oleh siapa?]** | **[ISI]** |
| 15 Des 2026 | Claude | Pencarian literatur ulang (7 kueri tercatat) dan pembukaan 4 halaman tambahan | Entri baru di `01` §4 dan `03_search_log.md` | **[ISI: PDF dibaca oleh siapa]** | **[ISI]** |
| 16 Des 2026 | Claude (kode) | Notebook Kaggle preset P1–P5, sel gabung dengan pemeriksaan pengaturan, perkiraan waktu | `notebooks/presets/` | Diuji pada data sintetis (4 notebook sampai laporan, 8 kasus guard); P1–P4 kemudian dijalankan tim di Kaggle tanpa error. Perkiraan waktu EBM salah (terlalu rendah) dan dikoreksi 19 Des. **[ISI: nama yang membaca kode]** | **[ISI]** |
| 19 Des 2026 | Claude | Menggabung Run A, B1, P1–P4 (688 baris), memeriksa ulang dari `preds.csv`, menjalankan `make_tables.py` dan `sensitivity.py` | `results/hasil_gabungan/` | Dicocokkan ulang secara independen dari `preds.csv` oleh `verify_results.py` (lihat §6). **[ISI: siapa menjalankan ulang `merge_runs.py` dan `verify_results.py` dan mencocokkan angka]** | **[ISI]** |
| 19 Des 2026 | Claude | Menulis `04_hasil_final.md`, `bias_decomposition.py`, `make_figures.py`, tiga gambar, pembaruan `01`/`02`/README | `docs/04`, `figures/` | Angka di `04` dihitung dari CSV oleh `make_doc04.py`, kalimat sorotan dicek terhadap data sebelum ditulis. Penafsiran (bagian 3) adalah hipotesis. **[ISI: angka dicek ke `results.csv`? bahasa diedit oleh siapa?]** | **[ISI]** |

### 8.2 Daftar periksa sebelum teks AI masuk laporan

1. Setiap angka dicocokkan ke `results.csv` atau `report.md`.
2. Setiap sitasi dibuka dan dibaca di PDF; yang tidak bisa dibuka dibuang.
3. Kalimat generik diganti dengan kalimat spesifik tim, dengan suara sendiri.
4. Klaim yang lebih kuat daripada buktinya dilemahkan (lihat aturan keputusan di `01` §3.2).
5. Perubahan dicatat di log §8.1.

---

## 9. Ablasi, sensitivitas, dan stress test (nilai tambah)

| Jenis | Apa | Status | Biaya | Cara |
|---|---|---|---|---|
| Stress test | LOSO (bentuk tak terlihat) + tabel RMSE per bentuk | **Sudah** (report §6) | – | – |
| Sensitivitas: pelepasan bentuk | Jackknife (buang satu bentuk) dan bootstrap antar 12 bentuk atas hasil LOSO | **Sudah** (`sensitivity_report.md`; ringkasan di `04` §2.5) | Detik; tanpa melatih ulang | `python sensitivity.py results/hasil_gabungan` |
| Sensitivitas: seed | SD antar 5 seed MLP | **Sudah** (report §9) | – | – |
| Sensitivitas: rentang pencarian | Perlebar SVR `epsilon`, XGB `max_depth`, Ridge `alpha`, RF `max_features`, MLP `learning_rate_init`; ulang model cepat di 3 skema; laporkan dua versi | Belum | Model cepat: puluhan menit (perkiraan kasar) | Ubah `build_models`, ulang model itu di semua skema |
| Ablasi: regularisasi | `linear` vs `ridge` | **Sudah ada** di hasil (hampir identik di randomcv; ridge lebih baik di LOSO: 4,256 vs 4,723 untuk Y1 dan 4,654 vs 5,304 untuk Y2, tidak signifikan) | – | Bahas di hasil |
| Ablasi: interaksi | `ebm` vs `ebm_ga2m` | Belum | Bergantung waktu EBM | `--models dummy,ebm,ebm_ga2m` |
| Sensitivitas anggaran tuning | `n_iter` 10 / 20 / 40 untuk satu model | Belum | Mahal | Opsional |
