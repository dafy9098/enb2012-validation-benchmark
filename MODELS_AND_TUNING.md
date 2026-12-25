# Benchmark lintas keluarga model pada ENB2012: daftar model dan protokol tuning

Dokumen ini menjelaskan isi `benchmark.py` dan `analyze.py`: model apa saja, hyperparameter apa yang dituning, dan aturan keadilan tuning yang dipakai.

## 1. Pertanyaan yang dijawab

Apakah peringkat model (dan selisih antar model) pada split acak tetap bertahan ketika model harus memprediksi **bentuk bangunan yang belum pernah dilihat** (leave-one-shape-out, LOSO)? Dihitung terpisah untuk Y1 (Heating Load) dan Y2 (Cooling Load).

Tiga skema validasi:

| Skema | Isi | Fungsi |
|---|---|---|
| `holdout` | satu split acak 80:20 (614 latih / 154 uji), `random_state` tetap | sebanding dengan proposal dan literatur |
| `randomcv` | RepeatedKFold, 10 fold x 3 pengulangan (30 fold luar) | dasar uji Nadeau-Bengio |
| `loso` | 12 fold, tiap fold menahan satu bentuk (grup = tuple X1..X5) | uji generalisasi ke bentuk baru |

## 2. Daftar model

| Kode | Keluarga | Hyperparameter yang dituning (rentang) | Prapemrosesan |
|---|---|---|---|
| `dummy` | trivial | tidak ada (selalu memprediksi rata-rata y latih; anak tangga paling bawah) | sama |
| `linear` | linear | tidak ada (baseline) | one-hot X6, X8 + StandardScaler |
| `ridge` | linear + L2 | `alpha` log-uniform 1e-4..1e2 | sama |
| `svr` | kernel RBF | `C` 1e-1..1e3, `gamma` 1e-3..1, `epsilon` 1e-3..1e-1 (log-uniform; target di-standardisasi) | sama |
| `rf` | bagging | `max_depth` 4..29, `min_samples_leaf` 1..7, `max_features` 0.3..1.0; 300 pohon | sama |
| `xgb` | boosting | `n_estimators` 100..599, `learning_rate` 0.02..0.3, `max_depth` 2..7, `subsample` 0.6..1, `colsample_bytree` 0.6..1, `reg_lambda` 0.01..10, `min_child_weight` 1..5 | sama |
| `mlp` | neural net | `hidden_layer_sizes` {(32), (64), (128), (64,32), (32,32), (128,64)}, `alpha` 1e-6..1e-1, `learning_rate_init` 1e-3..3e-2, `activation` {relu, tanh}; target di-standardisasi, early stopping | sama |
| `ebm` | additive, embedded (EBM tanpa interaksi) | `learning_rate` 0.005..0.1, `max_leaves` 2..5, `min_samples_leaf` 2..11; `outer_bags`=4, `max_rounds`=3000 | fitur mentah (X6, X8 nominal) |
| `nam` (opsional) | Neural Additive Model, embedded | `hidden` 8..64, `n_layers` 1..2, `dropout` 0..0.2, `lr` 1e-3..1e-2, `weight_decay` 1e-6..1e-2 | one-hot + StandardScaler; satu sub-jaringan per fitur asli |
| `tabpfn` (opsional) | tabular foundation model | tidak dituning (default) | fitur mentah |
| `ebm_ga2m` (opsional) | EBM + 8 interaksi berpasangan | sama dengan `ebm` | fitur mentah |

Tambah model lewat `--models`, misalnya `--models linear,ridge,svr,rf,xgb,mlp,ebm,nam,tabpfn`.

## 3. Aturan keadilan tuning

1. **Anggaran sama.** Semua model yang punya hyperparameter mendapat `RandomizedSearchCV` dengan `n_iter=20` percobaan (`--n-iter`), CV dalam yang sama (5 fold), dan metrik pemilihan yang sama (RMSE).
2. **Nested CV.** Pencarian hyperparameter dijalankan ulang di dalam setiap fold luar, hanya pada data latih fold itu. Data uji fold luar tidak pernah dipakai untuk memilih apa pun.
3. **CV dalam mengikuti skema luar.** Pada `loso`, CV dalam memakai `GroupKFold` berbasis bentuk. Pada skema acak, CV dalam memakai `KFold` acak.
4. **Model tanpa tuning dilaporkan apa adanya.** `dummy` dan `linear` tidak punya hyperparameter, `tabpfn` dipakai dengan pengaturan bawaan. Kolom `tuned` dan `n_iter` di `results.csv` mencatat ini. Sebutkan di laporan bahwa kedua model itu tidak mendapat anggaran tuning.
5. **Seed.** Seed pengambil sampel tuning, split, dan model tetap (`--seed`, `--seed-split`). Untuk `mlp`/`nam`, tuning memakai 1 seed, lalu model akhir dirata-rata dari 5 seed (`--final-seeds`). Perlakuan ini sama untuk keduanya. RMSE tiap seed juga dicatat (`seed_rmse_*` di `results.csv`), dan `analyze.py` melaporkan mean +- SD antar-seed (bagian 9), sesuai anjuran untuk tidak melaporkan seed terbaik.
6. **Satu catatan penyimpangan dari proposal.** Proposal menyebut pipeline yang sama untuk semua algoritma. Di sini `ebm` dan `tabpfn` menerima fitur mentah karena EBM butuh nama fitur dan tipe nominal untuk X6/X8, dan TabPFN memproses fiturnya sendiri. Semua model lain memakai one-hot + StandardScaler yang sama.

## 4. Cara menjalankan

```bash
pip install numpy pandas scipy scikit-learn joblib openpyxl xgboost interpret   # + torch, tabpfn untuk nam/tabpfn

python benchmark.py --data ENB2012_data.xlsx --out hasil
python analyze.py hasil          # menulis hasil/report.md dan CSV pendukung
```

- `--resume` melanjutkan dari `results.csv` bila proses terputus.
- Beban komputasi besar. Hitungan kasar: 7 model x 2 target x (1 + 30 + 12 fold) tugas, tiap tugas menjalankan 20 x 5 fit untuk tuning. Ukur dulu dengan `--quick`, lalu mulai dari `--schemes holdout,loso --repeats 1` dan tambah `randomcv` bila waktu cukup.
- Untuk menyusutkan beban dengan tetap adil: kurangi `--n-iter` dan `--inner` untuk **semua** model sekaligus, jangan hanya untuk model yang lambat.

## 5. Keluaran analisis (`analyze.py`)

- Metrik per skema dan target: rata-rata +- SD antar fold, serta RMSE/R2 pooled.
- **Generalization gap**: RMSE pooled `loso` / `randomcv`, per model dan target.
- **Kendall tau** antar peringkat model di tiap pasangan skema.
- **Uji statistik**: Friedman + rata-rata peringkat. Pasangan model diuji dengan Wilcoxon (loso) atau Nadeau-Bengio corrected t-test pada MSE per fold (randomcv), keduanya dengan koreksi Holm. Juga disajikan perbandingan model terbaik vs kedua.
- RMSE **per bentuk** yang ditahan, plus efisiensi (waktu tuning, fit akhir, prediksi).
- **Margin terhadap baseline rata-rata**, **metrik latih di samping uji**, **sebaran antar-seed** model neural, **cek optimum di tepi rentang pencarian**, dan **CI bootstrap 95%** untuk RMSE holdout (hanya ~154 kasus uji).
- `sanity_checks.py` terpisah: overlap bentuk antara latih dan uji, label diacak, dan duplikat.

## 6. Status verifikasi

Yang sudah dicoba: seluruh alur dijalankan pada data **sintetis** berstruktur ENB2012 (8 model termasuk `dummy`, 3 skema, 256 tugas, tanpa error) lewat `run.py --preset quick`, termasuk `sanity_checks.py` dan semua tabel baru di `analyze.py`. Sebelumnya juga dicek `--resume`, bahwa grup train/uji terpisah di semua fold LOSO dan CV dalam, dan bahwa `ebm_ga2m` jalan. Hasil dari data sintetis tidak bermakna dan tidak boleh dikutip.

Yang **belum** dicoba:
- Data ENB2012 asli. Nama kolom dibaca berdasarkan urutan (X1..X8, Y1, Y2), jadi cek dulu bahwa file kalian berurutan seperti itu dan menghasilkan 768 baris dan 12 grup bentuk (skrip memberi peringatan bila tidak).
- `nam` dan `tabpfn`: torch dan tabpfn tidak bisa dipasang di lingkungan saya, jadi kode `NAMRegressor` belum pernah dijalankan. Anggap sebagai draf yang mungkin perlu perbaikan kecil. TabPFN juga mengunduh bobot model, cek lisensinya sebelum dipakai.

## 7. Batasan yang perlu ditulis di laporan

- LOSO hanya punya 12 fold, jadi uji Friedman/Wilcoxon berdaya rendah. p besar berarti "tidak terbukti beda", bukan "sama".
- R2 per fold pada LOSO bisa sangat rendah atau negatif karena variasi target dalam satu bentuk kecil. Laporkan juga RMSE per bentuk dan R2 pooled.
- Bentuk ekstrem (kekompakan terkecil atau terbesar) menguji ekstrapolasi. Model pohon tidak bisa keluar dari rentang target latih.
- ENB2012 adalah data simulasi, bukan bangunan nyata.
- Belum termasuk: LightGBM/CatBoost, KAN, multi-output, dan analisis stabilitas XAI (permutation, SHAP, bentuk fungsi EBM/NAM lintas fold LOSO). KAN sudah pernah dibandingkan dengan MLP untuk heating load di dataset ini, jadi kalau ditambahkan, kebaruannya bukan di sana.

## 8. Catatan novelty

Kebaruan klaim bergantung pada kombinasi model x protokol, bukan pada satu model. Sebelum menulisnya di proposal, cek ulang di Google Scholar/Scopus, terutama untuk NAM, EBM, TabPFN/TabICL, dan "leave-one-group-out" pada dataset ini.
