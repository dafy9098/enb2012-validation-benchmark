# 04. Hasil final dan penerapan aturan keputusan

**Status:** draf 19 Des 2026, dibuat dengan bantuan AI. Edit bahasanya dan verifikasi setiap angka ke `results/hasil_gabungan/` sebelum masuk laporan (aturan dosen). Setiap tabel menyebut berkas sumbernya.

**Isi.** Hasil gabungan semua run (Run A, B1, P1 sampai P4): 688 baris hasil (16 holdout, 192 LOSO, 480 randomcv), 8 model, dua target, 0 error. Aturan keputusan di `01` §3.2 ditulis 15 Des 2026, setelah Run A dan B1 terlihat dan sebelum hasil RF, MLP, dan EBM terlihat. Aturan itu diterapkan apa adanya di §2. Analisis yang dibuat setelah hasil terlihat dipisahkan di §3 dan tidak boleh disebut pra-spesifikasi.

---

## 1. Hasil utama: RMSE pooled per skema

Sumber: `summary.csv` dan `generalization_gap.csv`. Pooled RMSE = semua prediksi out-of-fold digabung (untuk randomcv: dihitung per pengulangan, lalu dirata-rata atas 3 pengulangan; dicek ulang dari `preds.csv`). Gap = LOSO ÷ randomcv. Tebal = terendah di kolom itu (tanpa dummy). Baris diurutkan dari RMSE randomcv terkecil.

**Y1 (beban pemanas)**

| model | holdout | randomcv | LOSO | LOSO ÷ randomcv | R² pooled randomcv → LOSO |
|---|---|---|---|---|---|
| xgb | **0,379** | **0,330** | 5,875 | 17,82 | 0,999 → 0,660 |
| mlp | 0,460 | 0,456 | 12,331 | 27,07 | 0,998 → −0,495 |
| rf | 0,529 | 0,503 | 6,327 | 12,57 | 0,998 → 0,606 |
| svr | 1,066 | 1,033 | **4,248** | 4,11 | 0,990 → 0,823 |
| ebm | 1,101 | 1,047 | 4,358 | 4,16 | 0,989 → 0,813 |
| ridge | 2,874 | 2,828 | 4,256 | 1,50 | 0,921 → 0,822 |
| linear | 2,872 | 2,829 | 4,723 | 1,67 | 0,921 → 0,781 |
| dummy | 10,238 | 10,096 | 10,919 | 1,08 | −0,002 → −0,173 |

**Y2 (beban pendingin)**

| model | holdout | randomcv | LOSO | LOSO ÷ randomcv | R² pooled randomcv → LOSO |
|---|---|---|---|---|---|
| xgb | 1,203 | **0,693** | 6,130 | 8,85 | 0,995 → 0,584 |
| mlp | **0,693** | 0,724 | 7,631 | 10,54 | 0,994 → 0,356 |
| svr | 1,549 | 1,406 | 4,492 | 3,20 | 0,978 → 0,777 |
| rf | 1,664 | 1,514 | 6,246 | 4,13 | 0,975 → 0,568 |
| ebm | 1,857 | 1,784 | **4,256** | 2,39 | 0,965 → 0,800 |
| linear | 3,120 | 3,205 | 5,304 | 1,66 | 0,886 → 0,689 |
| ridge | 3,122 | 3,205 | 4,654 | 1,45 | 0,886 → 0,760 |
| dummy | 9,666 | 9,521 | 10,306 | 1,08 | −0,003 → −0,175 |

Gambar: `figures/fig1_randomcv_vs_loso.png` (RMSE randomcv → LOSO per model, skala log), `figures/fig2_peringkat.png` (peringkat), `figures/fig3_rmse_per_bentuk.png` (RMSE per bentuk yang ditahan).

---

## 2. Aturan keputusan `01` §3.2 diterapkan

| Hipotesis | Aturan | Hasil | Boleh ditulis |
|---|---|---|---|
| H1 | Model dengan RMSE randomcv terendah punya LOSO ÷ randomcv ≥ 3 di kedua target | xgb: 17,8 (Y1) dan 8,85 (Y2) | **Terpenuhi.** Pada ENB2012, skor split acak bukan indikator performa pada bentuk bangunan baru. |
| H2 | Pemenang randomcv ≠ pemenang LOSO **dan** Kendall τ(randomcv, LOSO, tanpa dummy) < 0,5 di kedua target | Pemenang randomcv: xgb. Pemenang LOSO: svr (Y1) dan ebm (Y2). τ = −0,33 (Y1) dan −0,33 (Y2) | **Terpenuhi.** Peringkat model berubah. Jangan tulis "terbalik". |
| H3 | "A lebih baik dari B" hanya bila Wilcoxon/Holm p < 0,05 | 0 dari 42 pasangan signifikan. Friedman LOSO: p = 0,448 (Y1), 0,195 (Y2) | **Tidak ada pemenang.** Pada LOSO model tidak dapat dibedakan pada 12 bentuk. |
| H4 | Sebut galat LOSO terbaik dan kisaran antar-bentuk; tanpa klaim superioritas bila CI bootstrap tumpang tindih | svr Y1 4,248; ebm Y2 4,256; sekitar 39% dan 41% dari galat dummy; CI model teratas tumpang tindih | **Terpenuhi sebagai laporan galat**, tanpa klaim model terbaik. |
| H5 | "Didominasi beberapa bentuk" bila pemimpin berganti pada jackknife atau CI antar-bentuk sangat lebar | Pemimpin berganti pada 6 dari 12 pembuangan bentuk (Y1) dan 1 dari 12 (Y2); CI lebar (§2.5) | **Terpenuhi.** Galat LOSO didominasi beberapa bentuk. Mekanisme tetap hipotesis. |

### 2.1 H1: skor split acak vs bentuk baru

Model dengan RMSE randomcv terendah adalah xgb untuk Y1 (0,330) dan xgb untuk Y2 (0,693). RMSE-nya naik 17,8 kali (Y1) dan 8,85 kali (Y2) pada LOSO, jauh di atas ambang 3. Ketujuh model non-dummy mengalami kenaikan (1,45 sampai 27,1 kali); model linear paling kecil (ridge 1,50 dan 1,45), sedangkan model dengan galat randomcv terendah (xgb, mlp, rf) cenderung paling besar. Dummy hampir tidak berubah (1,08), sebagaimana mestinya.

Jangan tulis bahwa split acak "salah". Ia menjawab pertanyaan lain: seberapa baik model menginterpolasi di antara variasi bentuk yang sudah pernah terlihat.

### 2.2 H2: peringkat berubah

Pemenang randomcv adalah xgb di kedua target. Menurut RMSE pooled, pemenang LOSO adalah svr (Y1) dan ebm (Y2); menurut rata-rata peringkat Friedman, svr (Y1) dan svr (Y2). Pemenang LOSO berbeda dari xgb dengan kedua metrik, tetapi pemenang Y2 bergantung metrik, jadi tulis metrik yang dipakai. Kendall τ antara peringkat randomcv dan LOSO, tujuh model tanpa dummy, dihitung dari RMSE pooled pada presisi penuh: Y1 = −0,33 (p = 0,38), Y2 = −0,33 (p = 0,38). Keduanya di bawah 0,5, jadi H2 terpenuhi.

Kata "terbalik" tidak didukung: τ sekitar −0,33 dengan p ≈ 0,38 tidak berbeda nyata dari 0 pada tujuh model. Tulis "peringkat berubah". `rank_agreement.csv` memakai delapan model termasuk dummy (τ = −0,07 dan 0,00); aturan §3.2 menyebut "tanpa dummy", jadi pakai angka di atas.

### 2.3 H3: tidak ada model yang terbukti lebih baik pada LOSO

Uji Friedman pada LOSO (tujuh model, 12 bentuk sebagai blok): Y1 p = 0,448, Y2 p = 0,195. Uji berpasangan Wilcoxon dengan koreksi Holm: 0 dari 42 pasangan (21 per target) signifikan. P Holm terkecil adalah 0,051 (mlp vs svr, Y2). Rata-rata peringkat LOSO (1 = terbaik): Y1: svr 3,25, ridge 3,67, linear 3,92, xgb 3,92, ebm 4,00, rf 4,00, mlp 5,25; Y2: svr 3,25, ebm 3,33, ridge 3,50, xgb 4,08, linear 4,17, rf 4,25, mlp 5,42.

Pada randomcv keadaannya berbeda: Friedman p < 0,001 pada kedua target, dan 35 dari 42 pasangan signifikan. Laporan menandai uji randomcv sebagai **indikatif** karena fold tumpang tindih (Nadeau–Bengio mengoreksi sebagian saja).

Klaim yang aman: "Pada LOSO, perbedaan antar model tidak dapat dibedakan dengan 12 bentuk." Jangan tulis bahwa svr, ridge, atau ebm lebih baik dari xgb, rf, atau mlp sebagai kesimpulan. Dengan 12 blok, uji Wilcoxon hanya bisa mendeteksi selisih yang konsisten di hampir semua bentuk, dan Holm atas 21 pasangan memperberat itu; "tidak signifikan" di sini berarti "tidak cukup bukti", bukan "sama".

Petunjuk arah, eksploratif (bukan klaim): bootstrap antar-bentuk menghasilkan CI selisih RMSE pooled terhadap model terbaik yang tidak mencakup 0 untuk Y1: mlp [2,54; 13,84], rf [0,26; 3,96]; Y2: xgb [0,16; 4,03], mlp [1,77; 5,08], rf [0,63; 3,62]. Interval ini tidak dikoreksi untuk banyak perbandingan dan membandingkan terhadap model yang dipilih karena paling bagus pada sampel yang sama, jadi condong menjauhi 0. Pakai sebagai arah, bukan bukti.

### 2.4 H4: galat yang wajar pada bentuk baru, dan biayanya

| target | model terendah (pooled RMSE LOSO) | pooled RMSE | CI 95% bootstrap antar-bentuk | rasio ke dummy | RMSE per bentuk (min – maks) |
|---|---|---|---|---|---|
| Y1 | svr | 4,248 | 2,42 – 5,74 | 0,389 | 0,75 (RC 0,69) – 8,63 (RC 0,79) |
| Y2 | ebm | 4,256 | 2,19 – 5,95 | 0,413 | 0,65 (RC 0,66) – 9,70 (RC 0,79) |

Sumber: `summary.csv`, `sens_bootstrap.csv`, `per_shape_loso.csv`. Galat terbaik pada bentuk baru sekitar 40% dari galat prediksi-rata-rata (draf klaim di `01` §3 menulis "sepertiga"; itu keliru, lihat §5). CI model teratas tumpang tindih (Y1: svr 2,42–5,74, ridge 2,24–6,05, ebm 2,09–6,26; Y2: ebm 2,19–5,95, svr 2,74–6,08, ridge 2,61–6,44), jadi tidak ada klaim superioritas.

Biaya: median waktu tuning per tugas di Kaggle (4 core, `tuning_s` di `efficiency.csv`): ebm 286,0 s, mlp 96,7 s, rf 79,8 s, xgb 14,7 s, svr 10,8 s, ridge 1,9 s. EBM sekitar 27 kali lebih lama dari SVR untuk dituning, dan pada LOSO tidak dapat dibedakan darinya. Angka waktu kasar karena EBM berjalan dengan `n_jobs=1` per model dan tugas dibagi ke 4 proses.

### 2.5 H5: dominasi beberapa bentuk, dan stabilitas peringkat

Sumber: `sensitivity_report.md`, `sens_jackknife.csv`, `sens_bootstrap.csv`, `per_shape_loso.csv`.

- **Jackknife (buang satu bentuk).** Y1: pemimpin (svr) berganti pada 6 dari 12 pembuangan (RC 0,98 (H 7,0) → ridge; RC 0,82 (H 7,0) → ebm; RC 0,79 (H 7,0) → ridge; RC 0,74 (H 3,5) → ridge; RC 0,69 (H 3,5) → ridge; RC 0,66 (H 3,5) → ridge). Y2: pemimpin (ebm) berganti pada 1 dari 12 (RC 0,76 (H 7,0) → svr).
- **Bootstrap antar-bentuk.** Peluang menjadi yang terbaik: svr 0,39 (Y1), ebm 0,66 (Y2). Lebar CI 95% pooled RMSE model terbaik: 3,3 (Y1) dan 3,8 (Y2), yaitu 78% dan 88% dari nilai RMSE-nya.
- **Konsentrasi galat.** Tabel di bawah memperlihatkan bagian galat kuadrat LOSO yang berasal dari dua bentuk saja, RC 0,79 dan RC 0,82 (keduanya H 7,0). Bila galat tersebar rata, bagian dua bentuk itu 16,7%.

| model | Y1 | Y2 |
|---|---|---|
| ebm | 77% | 70% |
| ridge | 68% | 60% |
| linear | 58% | 46% |
| rf | 49% | 45% |
| svr | 46% | 61% |
| xgb | 35% | 42% |
| dummy | 24% | 26% |
| mlp | 10% | 26% |

Kesimpulan H5 yang boleh ditulis: galat LOSO didominasi oleh beberapa bentuk dan peringkat model di LOSO sensitif terhadap pelepasan bentuk tertentu. Mekanismenya (mis. "pohon tidak bisa mengekstrapolasi") hanya boleh ditulis sebagai hipotesis; lihat §3.

---

## 3. Analisis eksploratif pasca-hoc

Bagian ini dibuat **setelah** hasil utama terlihat. Jangan sajikan sebagai pengujian hipotesis yang ditetapkan di muka.

### 3.1 Galat LOSO hampir seluruhnya berupa pergeseran tingkat satu bentuk

Untuk satu model, satu target, dan satu bentuk yang ditahan (64 baris), MSE = bias² + varians di dalam bentuk. Karena 12 bentuk sama besar, RMSE pooled² = rata-rata MSE antar bentuk. Sumber: `bias_decomposition.csv` (dihitung dari `preds.csv`, dicocokkan ke `summary.csv`).

| model | Y1: RMSE pooled | Y1: bagian galat² berupa pergeseran tingkat | Y1: RMSE di dalam bentuk | Y2: RMSE pooled | Y2: bagian pergeseran tingkat | Y2: RMSE di dalam bentuk |
|---|---|---|---|---|---|---|
| svr | 4,248 | 96,9% | 0,752 | 4,492 | 86,3% | 1,663 |
| ridge | 4,256 | 92,4% | 1,171 | 4,654 | 85,8% | 1,754 |
| ebm | 4,358 | 93,8% | 1,085 | 4,256 | 83,2% | 1,743 |
| linear | 4,723 | 94,7% | 1,086 | 5,304 | 89,2% | 1,745 |
| xgb | 5,875 | 98,4% | 0,732 | 6,130 | 94,4% | 1,457 |
| rf | 6,327 | 98,1% | 0,870 | 6,246 | 94,1% | 1,515 |
| mlp | 12,331 | 99,6% | 0,731 | 7,631 | 95,1% | 1,692 |
| dummy | 10,919 | 92,2% | 3,053 | 10,306 | 93,3% | 2,660 |

Untuk model non-dummy, 83% sampai 99,6% galat kuadrat LOSO adalah pergeseran tingkat seluruh bentuk, dan galat di dalam bentuk hanya 0,73 sampai 1,75. Jadi yang gagal dipindahkan ke bentuk baru adalah tingkat beban tiap bentuk, bukan efek fitur lain di dalam bentuk (orientasi, luas kaca, distribusi kaca).

Cara membacanya dengan hati-hati: ini dekomposisi aljabar galat, bukan penjelasan sebab. Pada split acak, baris satu bentuk muncul di latih dan uji (`sanity_report.md` §1: 100% baris uji punya baris dari bentuk yang sama di data latih, median 50 sampai 56 baris; pada LOSO 0%); X1 sampai X5 konstan dalam satu bentuk sehingga mengenali bentuk sama dengan mengetahui tingkatnya. Itu **hipotesis** yang konsisten dengan tabel ini untuk gap H1, tetapi belum diuji langsung (mis. dengan membuang X1 sampai X5 atau membangun split yang menahan sebagian variasi dalam bentuk).

Rata-rata beban tiap bentuk (dari `y_true` di `preds.csv`) menunjukkan hubungan RC terhadap tingkat tidak monoton:

| bentuk | RC 0,98 (H 7,0) | RC 0,90 (H 7,0) | RC 0,86 (H 7,0) | RC 0,82 (H 7,0) | RC 0,79 (H 7,0) | RC 0,76 (H 7,0) | RC 0,74 (H 3,5) | RC 0,71 (H 3,5) | RC 0,69 (H 3,5) | RC 0,66 (H 3,5) | RC 0,64 (H 3,5) | RC 0,62 (H 3,5) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rata-rata Y1 | 27,6 | 31,6 | 28,6 | 25,6 | 38,6 | 35,7 | 11,9 | 12,0 | 12,4 | 12,8 | 16,6 | 14,3 |
| rata-rata Y2 | 29,2 | 33,8 | 30,9 | 28,0 | 40,2 | 36,4 | 14,8 | 15,0 | 15,2 | 15,9 | 20,2 | 15,2 |

RC 0,82 (rata-rata Y1 25,6) lebih rendah dari kedua tetangganya di H 7,0, RC 0,79 (38,6) dan RC 0,86 (28,6). Semua model non-dummy menaksir RC 0,82 terlalu tinggi (bias rata-rata +5,0 sampai +9,5 pada Y1, +6,2 sampai +10,8 pada Y2) dan RC 0,79 terlalu rendah (−7,4 sampai −12,7 pada Y1, −7,8 sampai −12,2 pada Y2). Pada RC 0,82 dummy lebih baik dari semua model: rata-rata bentuk itu hanya 3,5 dari rata-rata data latih pada Y1, yang terkecil dari 12 bentuk (berikutnya 5,8), sedangkan model yang mempelajari tren dari bentuk lain meleset lebih jauh. Karena RC 0,82 terletak **di antara** bentuk lain pada sumbu RC, penjelasan "ekstrapolasi" saja tidak cukup; dugaan yang lebih dekat ke data adalah 12 bentuk hanya memberi 12 titik tingkat dan fungsinya tidak mulus. Ini tetap hipotesis.

### 3.2 Holdout tunggal tidak memperlihatkan masalahnya

Kendall τ antar skema, tujuh model tanpa dummy, dari RMSE pooled: holdout vs randomcv = 0,90 (Y1) dan 0,90 (Y2); holdout vs LOSO = −0,43 dan −0,43 (p = 0,24); randomcv vs LOSO = −0,33 dan −0,33. Satu split acak 80:20 mengurutkan model hampir sama seperti 30 fold acak, jadi pergeseran peringkat baru terlihat bila validasi menahan seluruh bentuk. Dengan tujuh model, p-value τ kasar.

### 3.3 Bentuk yang sulit

`figures/fig3_rmse_per_bentuk.png` memuat RMSE tiap bentuk yang ditahan. Semua model non-dummy punya RMSE ≥ 5 pada RC 0,79 dan RC 0,82 (H 7,0), untuk kedua target. Bentuk lain yang sulit bergantung model: RC 0,76 (H 7,0) kecil untuk ebm dan ridge (Y1 1,49 dan 1,85) tetapi besar untuk xgb dan mlp (13,54 dan 35,04); RC 0,74 (H 3,5) besar untuk rf (11,13) dan sedang untuk xgb (5,97).

### 3.4 MLP

Pada LOSO Y1, MLP punya RMSE pooled 12,331, lebih buruk dari prediksi rata-rata (rasio 1,13); RC 0,76 saja (35,0) menyumbang 67% galat kuadratnya. Sebaran antar seed besar: pada RMSE rata-rata fold LOSO Y1, SD antar lima seed 1,79 (min 6,27, maks 10,64; `seed_spread.csv`). Model akhir adalah ensembel lima seed; tuning hanya memakai satu seed.

---

## 4. Keterbatasan

1. **Hanya 12 bentuk.** Ukuran sampel efektif untuk "bentuk baru" adalah 12, bukan 768. ENB2012 adalah data simulasi (Ecotect) dengan desain diskret: 12 bentuk × 64 variasi. Hasil tidak otomatis berlaku untuk bangunan nyata.
2. **Anggaran tuning kecil dan sama** untuk semua model (20 percobaan acak × 5 fold dalam). Rentang pencarian menyentuh tepi pada beberapa hyperparameter dan belum diperlebar (daftar di bawah). Pengaruhnya pada peringkat tidak diketahui; bila diperlebar, laporkan kedua versi.
   - ebm `learning_rate` (rentang 0.005..0.1 (log)): 34,9% di tepi bawah, 0,0% di tepi atas.
   - ebm `max_leaves` (rentang 2..5): 41,9% di tepi bawah, 18,6% di tepi atas.
   - mlp `base__regressor__learning_rate_init` (rentang 0.001..0.03 (log)): 0,0% di tepi bawah, 53,5% di tepi atas.
   - rf `min_samples_leaf` (rentang 1..7): 87,2% di tepi bawah, 0,0% di tepi atas.
   - rf `max_features` (rentang 0.3..1): 53,5% di tepi bawah, 36,0% di tepi atas.
   - svr `regressor__epsilon` (rentang 0.001..0.1 (log)): 3,5% di tepi bawah, 72,1% di tepi atas.
   - xgb `min_child_weight` (rentang 1..5): 46,5% di tepi bawah, 0,0% di tepi atas.
3. **Uji statistik.** Pada LOSO hanya ada 12 blok, jadi daya Wilcoxon rendah. Pada randomcv fold tumpang tindih, jadi p-value Nadeau–Bengio bersifat indikatif.
4. **Satu seed** untuk split dan pencarian (seed 42). Variasi antar seed split tidak dikuantifikasi; yang dikuantifikasi hanya seed model MLP.
5. **Pilihan model.** EBM dijalankan tanpa interaksi (`interactions=0`); `ebm_ga2m` tidak dijalankan. Early stopping MLP memakai 15% baris acak dari data latih sebagai validasi; pada LOSO baris itu berasal dari bentuk yang sama dengan baris latih lainnya, jadi early stopping tidak mengukur generalisasi ke bentuk baru (ia hanya menentukan kapan pelatihan berhenti).
6. **Metrik pemenang.** "Terbaik pada LOSO" bergantung metrik: menurut pooled RMSE svr (Y1) dan ebm (Y2); menurut rata-rata peringkat Friedman svr di kedua target. Sebut metrik yang dipakai.
7. **Linear vs ridge** hampir identik pada randomcv (selisih RMSE pooled < 0,001); urutan keduanya di sana tidak bermakna.
8. **Mesin.** Semua run dijalankan di Kaggle. Versi library tercatat sama pada Run A, B1, dan keluaran gabungan P1–P4; versi tiap run P1–P4 tidak diperiksa satu per satu (§6). Reproduksi di mesin atau versi lain belum diuji; selisih numerik kecil mungkin muncul.
9. **XAI embedded vs post-hoc tidak diuji.** Benchmark hanya memakai EBM sebagai model prediksi. Tulis sebagai pekerjaan lanjutan.

---

## 5. Koreksi terhadap draf sebelumnya

- `01` §3, draf klaim H4: "galat terbaik sekitar X (sepertiga baseline)". Yang benar sekitar 40% (rasio ke dummy 0,389 untuk Y1 dan 0,413 untuk Y2).
- `01` §3.1 (bukti sementara) memuat sel "(B2)" untuk rf dan mlp di randomcv dan τ untuk empat model. Tabel §1 di atas menggantikannya; τ tujuh model adalah −0,33 di kedua target.
- Pada analisis awal hanya P1–P4, τ Y2 tertulis −0,29. Itu berasal dari RMSE pooled yang dibulatkan ke tiga desimal sehingga linear dan ridge seri (3,205). Pada presisi penuh τ = −0,33 untuk Y1 dan Y2. Keputusan H2 tidak berubah.
- Perkiraan waktu EBM di notebook (P3 sekitar 10 menit, P4 20–30 menit) terlalu rendah. Dari durasi tugas yang tercatat di `results.csv`: P3 sekitar 30 menit dan P4 sekitar 75 menit (jumlah durasi tugas ÷ 4 core). Teks sel 0 di `notebooks/presets/` sudah dikoreksi; sel kode sama dengan versi notebook yang dikirim ke tim sebelum run.
- `01` §2 mencatat bahwa semua model kalah dari dummy pada RC 0,82. Itu benar; konteksnya di §3.1: dummy paling dekat ke rata-rata bentuk itu, jadi "kalah dari dummy" di sana tidak berarti model gagal secara umum.

---

## 6. Lingkungan dan reproduksi

Dicatat di `meta.json`. Versi dan perangkat identik pada run A, B1, dan keluaran gabungan P1–P4 (`meta.json` gabungan menyalin meta P1). Untuk P2, P3, P4 hanya pengaturan (`n_iter`, `inner`, `final_seeds`, `seed`, `seed_split`, `k`, `repeats`) yang dicocokkan otomatis oleh sel gabung; versi library tiap run P itu tidak diperiksa satu per satu karena hanya keluaran gabungan P5 yang diunduh. Ringkasan lengkap: `tables/reproducibility.md`.

| item | nilai |
|---|---|
| python | 3.13.16 |
| platform | Linux-6.18.55+-x86_64-with-glibc2.39 |
| cpu_count | 4 |
| sklearn | 1.6.1 |
| numpy | 2.1.3 |
| pandas | 2.3.3 |
| xgboost | 3.4.1 |
| interpret | 0.7.8 |
| torch | 2.11.0+cu130 (terpasang, tidak dipakai model yang dijalankan) |
| scipy, matplotlib | tidak dicatat di `meta.json`; tidak memengaruhi model, hanya analisis dan gambar |
| pengaturan | `n_iter`=20, `inner`=5, `k`=10, `repeats`=3, `final_seeds`=5, `seed`=42, `seed_split`=42, `n_jobs`=4 |

| run | notebook | OUT | model | skema |
|---|---|---|---|---|
| A | `enb_benchmark_kaggle.ipynb` (versi awal, `benchmark.py` lama) | `hasil_a` | dummy, linear, ridge, svr, rf, xgb, mlp | holdout, loso |
| B1 | `enb_benchmark_kaggle.ipynb` (versi awal, `benchmark.py` lama) | `hasil_b1` | dummy, linear, ridge, svr, xgb | randomcv |
| P1 | `P1_rf_randomcv` | `hasil_b2_rf` | dummy, rf | randomcv |
| P2 | `P2_mlp_randomcv` | `hasil_b2_mlp` | dummy, mlp | randomcv |
| P3 | `P3_ebm_holdout_loso` | `hasil_c1` | dummy, ebm | holdout, loso |
| P4 | `P4_ebm_randomcv` | `hasil_c2` | dummy, ebm | randomcv |
| P5 | `P5_gabung_laporan` | `hasil_gabungan` (gabungan P1–P4) | - | - |

Versi kode. Run A dan B1 memakai `benchmark.py` versi awal (sha256 `01eb3a0d8635`, 27130 byte; salinannya ada di `results/provenance/benchmark_runA_B1.py`, byte-identik antara A dan B1). Notebook P1 sampai P4 memuat `benchmark.py` versi repo ini (sha256 `98abaf4f4484`, 29050 byte). Selisihnya (`results/provenance/benchmark_diff_runA_B1_vs_repo.diff`) hanya penambahan: `--resume` yang menolak pengaturan berbeda, `--max-minutes`, dan `status.json`. Model, ruang pencarian, skor, dan CV tidak berubah. Folder keluaran P1 sampai P4 tidak menyimpan salinan skripnya, jadi versi yang berjalan di Kaggle untuk P1 sampai P4 disimpulkan dari notebook, bukan dari berkas keluaran.

Jumlah baris yang diamati: Run A 182, B1 300, gabungan P1–P4 292 (60 rf, 60 mlp, 86 ebm, 86 dummy); keluaran P5 disalin ke `results/hasil_p1p4`. Penggabungan akhir (688 baris) dijalankan di luar Kaggle oleh `merge_runs.py` dengan sel gabung yang sama seperti notebook P5, atas `hasil_a`, `hasil_b1`, dan `hasil_p1p4`. 86 baris dummy ganda dibuang (yang pertama dipertahankan). Baris ganda itu dibandingkan satu per satu: RMSE, MAE, dan R² dummy pada 86 fold yang ada di dua folder identik (selisih 0), prediksinya berbeda paling banyak 4e-15, dan indeks latih/uji 43 split (1 holdout, 12 LOSO, 30 randomcv) identik antara Run A atau B1 dan gabungan P1–P4. Jadi pembagian data (seed 42) sama lintas sesi Kaggle. Pemeriksaan ini dan pemeriksaan hasil gabungan lainnya ada di `verify_results.py`; keluarannya tersimpan di `results/verifikasi_gabungan.txt`.

**Data:** `ENB2012_data.csv` (UCI id 242). SHA-256 berkas dan sumbernya: **[ISI oleh tim: `sha256sum ENB2012_data.csv` (Linux, Mac) atau `Get-FileHash ENB2012_data.csv -Algorithm SHA256` (Windows PowerShell)]**. Sidik jari dari `y_true`: lihat `02` §6.

**Perintah:**

```
python merge_runs.py results                                   # menggabung results/hasil_a, hasil_b1, hasil_p1p4 -> results/hasil_gabungan + report.md
python verify_results.py results                                # pemeriksaan independen dari preds.csv; keluar kode 1 bila ada yang gagal
python make_tables.py --results results/hasil_gabungan --runs results --out tables
python sensitivity.py results/hasil_gabungan --boot 5000
python bias_decomposition.py results/hasil_gabungan
python make_figures.py --results results/hasil_gabungan --out figures
```

---

## 7. Yang masih harus dikerjakan tim

1. Baca PDF sumber yang akan dikutip (lihat `01` §4 dan `03_search_log.md`). Jangan mengutip klaim Al-Azazi/Sci Rep. Cek klaim Ansar & Ashraf di PDF.
2. Isi semua **[ISI]** yang tersisa di `02` (hash data, siapa memverifikasi, tanggal protokol).
3. Ubah bahasa dokumen ini dan `01`/`02` dengan suara sendiri; angka tetap dicocokkan ke `results/hasil_gabungan/`.
4. Catat penggunaan AI di `02` §8.1 (sudah ada baris untuk pekerjaan 16–19 Des).
5. Commit ke GitHub. Tanggal commit `01` menentukan apa yang boleh disebut pra-spesifikasi: bila `01` baru di-commit setelah hasil terlihat, tulis begitu di laporan.
