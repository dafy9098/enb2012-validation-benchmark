# Research gap, rantai klaim, dan penelitian terdahulu (ENB2012)

**Status:** draf 15 Des 2026. Dibuat dengan bantuan AI, jadi **wajib diedit dan diverifikasi manusia** sebelum masuk laporan (lihat `02_protokol_kepatuhan.md` bagian 8). Angka bukti di sini **sementara**: Run A (holdout + LOSO, 7 model) dan B1 (randomcv, 5 model). RF, MLP, dan EBM di `randomcv` belum masuk.

**Catatan 19 Des 2026:** semua hasil sudah ada. Hasil final, penerapan aturan §3.2, dan koreksi ada di `04_hasil_final.md`. Teks di bawah tidak diubah (termasuk aturan §3.2); pembaruan hanya ditambahkan di bagian paling akhir.

---

## 1. Masalah dalam satu paragraf

Dari studi ENB2012 yang kami baca, penilaian model memakai split acak atau tidak menyebut cara membaginya (dasar di bawah). Padahal 768 baris itu hanyalah 12 bentuk bangunan × 64 variasi, dan fitur X1–X5 tetap di dalam satu bentuk. Pada split acak, hampir setiap baris uji punya "saudara" di data latih, yaitu baris dengan bentuk yang sama (X1–X5 identik) yang hanya berbeda pada orientasi dan kaca (cek sanity pada data asli: 100% baris uji punya saudara, median 50–56 saudara). Skor acak jadi mengukur interpolasi di dalam grid, bukan kemampuan memprediksi bentuk baru. Hasilnya, XGBoost dan MLP mencapai R² 0,999 dan 0,998 pada holdout pemanasan, sehingga ruang untuk membedakan model hampir habis. Padahal pengguna surrogate di tahap desain awal justru bertanya tentang bentuk yang belum pernah dilihat model.

**Dasar untuk kalimat "umumnya menilai dengan split acak":** dari 10 studi eksperimen yang dibuka 15 Des 2026, 4 menyatakan split acak (Bui 2019, Keleş 2025, Wang dkk., Yosephine dkk. 2026), 6 tidak menyebut apakah acak atau berkelompok (Sajjad dkk. 2020, Chaganti 2022, Ansar & Ashraf 2025, Al-Azazi 2026, Atıcı & Tuna 2025, Dal 2026). **Tidak satu pun** menyatakan validasi per-bentuk. Lihat bagian 4. Tulis "dari studi yang kami baca", bukan "semua studi".

---

## 2. Lima jenis gap dan *so-what test*

| Jenis gap | Gap untuk ENB2012 | So-what 1: apa yang salah dengan pembuktian sekarang | So-what 2: dampak untuk riset berikutnya | Kami menutupnya? |
|---|---|---|---|---|
| **Metodologis** (inti) | Evaluasi memakai split acak yang mengukur interpolasi antar saudara. Anggaran tuning tidak setara atau tidak dilaporkan. Hasil tunggal tanpa variasi. | R² jenuh (≈0,999 pada XGB). Tuning bervariasi: default (Keleş), coba-coba (Bui), "dituning" tanpa metode (Sajjad), grid atau random search tanpa jumlah percobaan (Chaganti, Atıcı & Tuna, Dal), tidak dinyatakan (Yosephine dkk.), dan satu studi memilih hyperparameter pada RMSE data uji menurut teksnya (Ansar & Ashraf; **cek di PDF**). Panduan dokumentasi AI untuk energi-bangunan (Hong & Li 2026) memang meminta ruang pencarian, metode tuning, rasio split, dan seed dituliskan. | Klaim "model terbaik" antar paper tidak bisa dibandingkan. Protokol berkelompok dengan tuning setara bisa dipakai ulang pada dataset simulasi bergrup lain. | **Ya**, ini kontribusi utama |
| **Empiris** | Belum ada perbandingan satu tangga model (trivial → linear → kernel → pohon → boosting → jaringan saraf → glass-box) dengan anggaran tuning sama di bawah dua protokol pada dataset ini, menurut pencarian kami (bagian 4.3). Yang terdekat: Yosephine dkk. 2026 (4 model ringan, 10-fold acak, waktu komputasi, uji tingkat-fold; tuning tidak dinyatakan). | Perbandingan multi-model yang ada tanpa tuning atau dengan tuning tak setara, tanpa statistik. Pemenang bisa berbeda dalam satu paper (Keleş untuk Y2, menurut ringkasan fetch). | Bukti kapan kompleksitas model membantu pada data kecil bergrup. | **Ya, sebagai pendukung.** Jangan jadikan klaim "pertama": menurut panduan dosen itu gap yang lemah. |
| **Populasi** | ENB2012 = 12 bentuk simulasi satu alat (Ecotect). "Populasi" yang diuji hanya variasi dalam 12 bentuk itu. | Angka akurasi ditulis seolah berlaku untuk "bangunan residensial" umum. Sebuah review 2026 menyebut validasi lintas-iklim dan lintas-tipologi jarang ketat (dibaca sebagian halaman). | Perlu dataset dengan lebih banyak bentuk, lokasi, dan data pengukuran nyata. | **Sebagian.** LOSO menguji bentuk baru dalam simulator yang sama. Iklim lain dan bangunan nyata **tidak** diuji: tulis sebagai keterbatasan. |
| **Praktis** | Perancang memakai surrogate untuk menyaring desain baru; yang perlu diketahui adalah galat pada bentuk yang belum dilihat dan biaya komputasinya. | Metrik split acak tidak menjawab itu. Waktu tuning dan fit jarang dilaporkan. | Panduan memilih model dan pelaporan untuk surrogate desain awal. | **Sebagian.** Rekomendasi ditulis setelah hasil final; sebut galat LOSO dan waktu. |
| **Teoretis** | Mengapa peringkat berubah? Dua pembingkaian: (a) ukuran sampel efektif untuk generalisasi antar bentuk adalah 12, bukan 768 (data berkelompok); (b) hipotesis bias induktif di bawah pergeseran kovariat. | Uji yang memperlakukan fold/baris acak sebagai independen terlalu optimistis. Mekanisme jarang diuji. | Kerangka "data bergrup" untuk benchmark surrogate. | **Sebagian.** (a) bisa ditunjukkan dari data dan jackknife/bootstrap antar bentuk; (b) **belum terbukti**, tulis sebagai hipotesis. |

**Catatan jujur tentang mekanisme.** Penjelasan "pohon tidak bisa mengekstrapolasi" (sempat diajukan dalam diskusi) adalah hipotesis, bukan temuan. Tabel per-bentuk (report §6) menunjukkan galat terbesar bukan hanya di bentuk ekstrem: RC=0,74 (H=3,5) membuat RF error 11,1 dan XGB 6,0 padahal linear 2,0; RC=0,79–0,82 (H=7,0) membuat semua model non-dummy error sekitar 5–13; RC=0,76 (H=7,0) sangat bergantung model (Ridge 1,8, XGB 13,5, MLP 35). Pada RC=0,98 justru Ridge (5,9) lebih buruk dari RF (3,9). Semua angka ini untuk Y1. Pada RC=0,82 (H=7,0) semua model (RMSE 5,1–9,6 untuk Y1; 6,4–10,8 untuk Y2) kalah dari prediksi rata-rata (dummy: 4,8 dan 4,6). Polanya campuran.

---

## 3. Rantai: Gap → Pertanyaan/Hipotesis → Kontribusi → Bukti → Klaim

| ID | Gap | Pertanyaan / hipotesis | Kontribusi | Bukti (tabel atau gambar yang dihasilkan) | Klaim (draf, bersyarat) |
|---|---|---|---|---|---|
| **H1** | Metodologis | Apakah akurasi di split acak memprediksi akurasi pada bentuk baru? **H1:** tidak, galat LOSO jauh di atas galat acak, dan rasionya berbeda antar model. | Protokol 3 skema dalam satu pipeline nested + ukuran gap (rasio LOSO ÷ acak). | T1 metrik per skema, T2 rasio gap (report §2), T4 overlap (sanity §1), gambar F1 (RMSE acak vs LOSO per model; dibuat setelah merge). | "Pada ENB2012, skor split acak bukan indikator performa pada bentuk bangunan baru." |
| **H2** | Metodologis + empiris | Apakah peringkat model berubah antara split acak dan LOSO? **H2:** ya. | Ukuran stabilitas peringkat (Kendall τ) + uji statistik per skema. | T3 Kendall τ (report §3), T5 Friedman (§4), pairwise (§5). | "Model terbaik di split acak bukan yang terbaik pada bentuk baru." |
| **H3** | Empiris | Dengan anggaran tuning sama, keluarga model mana yang paling tahan terhadap bentuk baru? **H3:** model berbias sederhana atau terregularisasi tidak lebih buruk dari pohon/boosting/jaringan saraf pada LOSO. | Perbandingan tangga model dengan tuning setara dan seed tercatat. | T6 rasio uji/latih (§8), margin ke dummy (§7), per-seed MLP (§9). | "Pada LOSO, tidak ada model yang terbukti lebih baik dari yang lain (uji berpasangan), dan model fleksibel menunjukkan rasio uji/latih besar." |
| **H4** | Praktis | Berapa galat yang wajar diharapkan pada bentuk baru, dan berapa biayanya? | Tabel galat LOSO per model + waktu tuning/fit (report §12). | T7 efisiensi, T1. | "Untuk bentuk baru, galat terbaik sekitar X (sepertiga baseline), dengan biaya Y." (X dan Y menunggu hasil final) |
| **H5** | Teoretis | Seberapa dikuasai galat LOSO oleh beberapa bentuk, dan seberapa stabil peringkat bila satu bentuk dibuang? | Analisis jackknife dan bootstrap antar bentuk (`sensitivity.py`). | `sensitivity_report.md`, tabel per-bentuk (report §6). | "Peringkat LOSO sensitif terhadap pelepasan bentuk tertentu / stabil terhadapnya." (tergantung hasil) |

**Yang tidak didukung eksperimen saat ini: XAI embedded vs post-hoc.** Benchmark hanya memakai EBM sebagai model prediksi. Tidak ada ekstraksi penjelasan dan tidak ada uji stabilitas penjelasan. Jangan menulis klaim tentang XAI. Tulis sebagai pekerjaan lanjutan, kecuali kalian menambah analisis khusus.

### 3.1 Bukti sementara (pooled RMSE out-of-fold)

Sumber: report Run A (holdout, LOSO) dan B1 (randomcv). Rasio dihitung dari angka itu. Metrik utama: **pooled RMSE per target**.

**Y1 (beban pemanas)**

| model | holdout | randomcv | LOSO | LOSO ÷ randomcv | R² pooled randomcv → LOSO |
|---|---|---|---|---|---|
| xgb | 0,379 | 0,330 | 5,875 | **17,8** | 0,999 → 0,660 |
| svr | 1,066 | 1,033 | 4,248 | 4,1 | 0,990 → 0,823 |
| ridge | 2,874 | 2,828 | 4,256 | 1,5 | 0,921 → 0,822 |
| linear | 2,872 | 2,829 | 4,723 | 1,7 | 0,921 → 0,781 |
| rf | 0,529 | (B2) | 6,327 | – | – |
| mlp | 0,460 | (B2) | 12,331 | – | – |
| dummy | 10,238 | 10,096 | 10,919 | – | – |

**Y2 (beban pendingin)**

| model | holdout | randomcv | LOSO | LOSO ÷ randomcv | R² pooled randomcv → LOSO |
|---|---|---|---|---|---|
| xgb | 1,203 | 0,693 | 6,130 | **8,8** | 0,995 → 0,584 |
| svr | 1,549 | 1,406 | 4,492 | 3,2 | 0,978 → 0,777 |
| ridge | 3,122 | 3,205 | 4,654 | 1,5 | 0,886 → 0,760 |
| linear | 3,120 | 3,205 | 5,304 | 1,7 | 0,886 → 0,689 |
| rf | 1,664 | (B2) | 6,246 | – | – |
| mlp | 0,693 | (B2) | 7,631 | – | – |
| dummy | 9,666 | 9,521 | 10,306 | – | – |

**Pembacaan sementara (belum boleh dijadikan klaim):**
- XGB menang di 30 dari 30 fold acak (rata-rata peringkat 1,00 di antara 4 model), tetapi pada LOSO ia di bawah SVR, Ridge, dan linear.
- Kendall τ randomcv vs LOSO di antara 4 model: Y1 = 0,0 dan Y2 = −0,18 (dihitung dari angka di atas; ada ikatan linear = ridge di Y2). Holdout vs LOSO dari report Run A: −0,14 (Y1) dan −0,05 (Y2) dengan 7 model, p ≥ 0,77. Dengan model sesedikit ini p-value hanya kasar.
- Pada LOSO, perbedaan antar model **tidak signifikan** (Friedman p = 0,325 untuk Y1 dan 0,167 untuk Y2; hanya 1 dari 30 pasangan signifikan setelah Holm). Jadi klaim yang aman adalah "XGB tidak lagi unggul", bukan "SVR/Ridge unggul".
- Pada split acak, Friedman p < 0,001 dan XGB vs SVR p_holm < 0,001 (Nadeau–Bengio), dengan 10 dari 12 pasangan signifikan. Report menandainya **indikatif** karena fold tumpang tindih, bukan independen.
- MLP pada LOSO Y1 lebih buruk dari baseline rata-rata (rasio 1,13). `learning_rate_init` memilih batas atas di 50% fold, jadi bisa jadi rentang terlalu sempit.
- Rentang pencarian yang menyentuh tepi (SVR `epsilon`, XGB `max_depth`, Ridge `alpha`, dan lainnya) belum diperlebar. Tulis sebagai keterbatasan atau lakukan analisis sensitivitas.

### 3.2 Aturan keputusan untuk hasil yang belum dilihat

Ditulis 15 Des 2026, **setelah** Run A dan B1 terlihat dan **sebelum** hasil B2/C (RF, MLP, EBM di `randomcv`; EBM di semua skema) dilihat. Untuk model yang sudah terlihat, hipotesis di atas bersifat eksploratif. Untuk model yang belum terlihat, aturan ini yang berlaku:

- **H1:** boleh diklaim bila model dengan RMSE `randomcv` terendah punya rasio LOSO ÷ randomcv ≥ 3 pada kedua target. Bila tidak, tulis "gap kecil".
- **H2:** "peringkat berubah" bila pemenang `randomcv` ≠ pemenang LOSO **dan** Kendall τ(`randomcv`, LOSO, tanpa dummy) < 0,5 pada kedua target. Bila tidak, tulis "peringkat relatif stabil".
- **H3:** pernyataan "A lebih baik dari B" pada LOSO hanya bila Wilcoxon/Holm p < 0,05. Bila tidak, tulis "tidak dapat dibedakan pada 12 bentuk".
- **H4:** sebut galat LOSO terbaik dan kisaran antar-bentuknya; jangan klaim superioritas bila CI bootstrap antar-bentuk tumpang tindih.
- **H5:** klaim "didominasi beberapa bentuk" bila pemimpin berganti pada jackknife atau CI antar-bentuk sangat lebar. Mekanisme (ekstrapolasi) hanya boleh ditulis sebagai hipotesis.

### 3.3 Catatan waktu dan cek kewajaran

**Catatan waktu.** Agar klaim "aturan ditetapkan sebelum hasil dilihat" bisa dibuktikan, commit berkas ini ke GitHub **sebelum** membuka hasil B2/C. Riwayat commit menjadi buktinya.

**Cek kewajaran pipeline terhadap literatur (bukan bukti klaim).** Pada split acak, XGBoost kami mendapat RMSE pemanasan 0,379 (holdout; CI bootstrap 95% 0,314–0,444) dan 0,330 (random CV, pooled), serta pendinginan 1,203 (CI 0,745–1,613) dan 0,693. Studi lain pada ENB2012 melaporkan RMSE pemanasan sekitar 0,34 (Dal 2026, Gradient Boosting teroptimasi), 0,46 (Atıcı & Tuna 2025, SVR), 0,46 (Yosephine dkk. 2026, Random Forest), dan 0,38 (studi Bayesian-metaheuristic explainable tree; dari abstrak di hasil pencarian, belum dibuka). Angka kami berada di kisaran yang sama, jadi pipeline tidak tampak rusak. Tiga skema memakai kode yang sama dan hanya berbeda pada pembagian data, sehingga selisih skor acak vs LOSO paling mudah dijelaskan oleh protokol evaluasi (cek sanity: overlap bentuk di LOSO 0%). Perbandingan antar studi tidak apple-to-apple karena split dan tuning berbeda.

---

## 4. Penelitian terdahulu: tabel perbandingan metode

**Cara verifikasi.** Semua baris dibuka 15 Des 2026 lewat alat fetch yang **meringkas** halaman (bukan membaca PDF penuh). Sel "tidak dinyatakan" berarti tidak muncul pada bagian yang terbaca, bukan berarti paper itu tidak melakukannya. Beberapa halaman terbaca sebagian (Keleş: 100.000 dari sekitar 156.700 karakter; Abdel-Jaber & Chieffo: 100.000 dari sekitar 237.600) atau hanya halaman abstrak (Yosephine, Dal, Al-Azazi). Aturan dosen: **buka PDF masing-masing dan cek ulang sebelum dikutip.**

### 4.1 Tabel

| # | Studi | Model | Split / validasi | Tuning | Seed / statistik | XAI | Per-bentuk |
|---|---|---|---|---|---|---|---|
| 1 | Bui, Moayedi, Anastasios, Foong (2019), *Appl. Sci.* 9(17):3543 | ANN, GA-ANN, ICA-ANN | acak 614/154 ("randomly selected") | coba-coba | hasil tunggal; tanpa uji | tidak ada | tidak |
| 2 | Sajjad dkk. (2020), *Sensors* 20(22):6419 (PMC7696299) | SVR, RF, XGBoost, GBR, MLP, GRU | hold-out 80/20 (10% latih sebagai validasi); 10-fold juga disebut, uraiannya tidak konsisten; acak/berkelompok tidak dinyatakan | "dituning", metode dan anggaran tidak dinyatakan | tidak dinyatakan | tidak ada | tidak dinyatakan |
| 3 | Chaganti dkk. (2022), *Sensors* 22(19):7692 | ensemble 3RF vs KNN, LR, RF, GAM, MLP, dan model deep learning | 80/20 dan 10-fold CV; berkelompok tidak dinyatakan | grid search, anggaran tidak dinyatakan | uji signifikansi tidak dinyatakan | tidak ada metode bernama | tidak dinyatakan |
| 4 | Keleş dkk. (2025), *Sustainability* 17(23):10718 | LightGBM, CatBoost, XGBoost, DT, RF, ET, LR, SVR (+ seleksi fitur metaheuristik) | acak 80/20, seed tetap | **tidak dituning** (default) | run tunggal; tanpa uji | tidak ada | tidak |
| 5 | Ansar & Ashraf (2025), *Energy and AI* 20:100473 | KAN dan MLP | 80/20 (acak atau tidak, tidak dinyatakan); menurut teks, hyperparameter dipilih dengan RMSE terendah pada **data uji** | HyperOpt (TPE), jumlah percobaan tidak dinyatakan | tidak dinyatakan | tidak tercatat | tidak dinyatakan |
| 6 | Wang dkk., arXiv:2603.20634 (CFNN) | CFNN dan pembanding | 10 split acak 65:5:30 | tidak dinyatakan | 10 split; uji-t berpasangan + Bonferroni | SHAP global vs "hierarki fisik" (Spearman ρ 0,31–0,69 antar model) | tidak |
| 7 | Al-Azazi (2026), preprint Research Square rs-9024272, "Explainable multi-output ensemble learning for early-stage prediction of building heating and cooling loads" | Ridge, RF, Extra Trees | 5-fold CV + held-out test; acak/berkelompok tidak dinyatakan **di abstrak dan suplemen** | tidak dinyatakan | tidak dinyatakan | importansi permutasi, PDP, what-if | tidak terlihat di abstrak/suplemen; **teks utama belum dibaca** |
| 8 | Yosephine, Putri, Abdillah, Prasetyani (2026), *J. Computing and Smart Ecosystems* 2(1) (hanya halaman abstrak) | LR, Ridge, RF, Gradient Boosting | **10-fold CV dengan pengacakan**; hold-out tidak dinyatakan | tidak dinyatakan | seed/ulangan tidak dinyatakan; abstrak menyebut selisih RF vs GB pada pemanasan "tidak signifikan" dan GB lebih baik pada pendinginan pada RMSE tingkat-fold (nama uji tidak tertulis) | importansi permutasi; juga waktu latih, latensi prediksi, ukuran model | tidak dinyatakan |
| 9 | Atıcı & Tuna (2025), *Kırklareli Univ. J. Eng. Sci.* 11(2):283–303 | LR (diimplementasi sebagai Ridge α=1), DT, RF, SVR-RBF, KNN, MLP, DNN PyTorch | 80/20 sekali, `random_state=42`; acak/berkelompok tidak dinyatakan; 5-fold untuk tuning | GridSearchCV 5-fold (model klasik); anggaran tidak dinyatakan; teks dan Tabel 4 berbeda soal early stopping MLP | seed 42; uji statistik tidak dinyatakan | importansi permutasi (RF), "coefficient analysis" (SVR) | tidak; menyebut ekstrapolasi ke bangunan nyata perlu validasi pada data empiris |
| 10 | Dal (2026), *European J. Technique*, publikasi daring awal (hanya halaman abstrak; halaman mencatat 14 Nov 2026 sekaligus "Year 2025") | 14 algoritma (nama tidak tertulis di halaman) | split tidak dinyatakan; 10-fold untuk perbandingan awal, 5-fold saat tuning | RandomizedSearchCV, jumlah iterasi tidak dinyatakan | tidak dinyatakan | SHAP | tidak dinyatakan; klaim dibatasi pada konfigurasi simulasi yang diperiksa |
| R1 | Abdel-Jaber & Chieffo (2026), *CivilEng* 7(4):70 (review sistematis) | – | – | – | – | membahas post-hoc dan model interpretable inheren; EBM/NAM tidak ditemukan di bagian yang terbaca | menyebut validasi lintas-iklim dan lintas-tipologi jarang ketat |
| R2 | Hong & Li (2026), *Energy & Buildings* 355:117043, "Good practices for documenting AI-based studies on energy and buildings" (panduan, bukan eksperimen) | – | meminta rasio split dan peran data validasi didokumentasikan; k-fold CV; evaluasi pada bangunan yang belum terlihat "bila memungkinkan" | meminta ruang pencarian dan metode tuning dicatat | menyebut perubahan seed dapat menggeser skor secara besar | – | menyarankan, tanpa prosedur berkelompok; tidak menyebut ENB2012 |
| D1 | Tsanas & Xifara (2012), *Energy and Buildings* 49 | sumber data | **protokol asli belum dibaca**; halaman UCI: 12 bentuk (Ecotect), 768 instans, 8 fitur, 2 target, tanpa nilai hilang | – | – | – | – |
| **Kami** | – | dummy, linear, ridge, SVR, RF, XGBoost, MLP (rata-rata 5 seed), EBM | holdout 80:20, random CV 10×3, **LOSO 12 bentuk**; nested | RandomizedSearchCV 20 percobaan × 5-fold dalam, **sama untuk semua** | seed 42; Friedman, Wilcoxon/Holm, Nadeau–Bengio/Holm, Kendall τ, bootstrap | tidak diuji (EBM hanya sebagai model prediksi) | **ya** |

### 4.2 Catatan per studi (untuk dicek di PDF)

- **Bui 2019:** R² uji sekitar 0,90–0,93 menurut ringkasan. Implementasi MATLAB, kode tidak disebut.
- **Sajjad dkk. 2020:** jumlah sampel disebut 720 di satu tempat dan 768 di tempat lain. Selisih 48 = 12 bentuk × 4 orientasi, konsisten dengan desain 12 bentuk × 4 orientasi × 16 konfigurasi kaca (konfigurasi tanpa kaca = 48), tetapi **belum dicek ke paper asli**.
- **Chaganti 2022:** ringkasan fetch menandai beberapa angka di teks yang berbeda dari tabel. Periksa sendiri sebelum mengutip angka apa pun.
- **Keleş 2025:** ringkasan fetch menandai model terbaik untuk Y2 yang tidak konsisten antara hasil dan kesimpulan.
- **Ansar & Ashraf 2025:** metrik ditulis dalam "%" tanpa normalisasi yang jelas. **"Hyperparameter dipilih dengan RMSE terendah pada data uji" adalah klaim kebocoran yang kuat: kutip hanya setelah kalian menemukannya sendiri di PDF.**
- **Wang dkk.:** target (pemanas atau pendingin) tidak disebut di bagian yang terbaca.
- **Al-Azazi 2026:** abstrak melaporkan RMSE uji 0,60 (pemanas) dan 1,45 (pendingin), R² 0,996 dan 0,977. Klaim dari riset awal kami (venue Scientific Reports, validasi berkelompok, R² turun dari 0,986 ke 0,716) **tidak ditemukan** di abstrak, suplemen, maupun dua sesi pencarian (lihat `03_search_log.md`). **Jangan dipakai.**
- **Yosephine dkk. 2026:** menurut hasil pencarian, RF mencapai RMSE pemanasan 0,4624 (R² 0,9978). Cek di paper.
- **Atıcı & Tuna 2025:** SVR terbaik menurut ringkasan: RMSE pemanasan 0,46 (R² 0,99) dan pendinginan 1,53 (R² 0,97). Alat fetch mengembalikan salinan tersimpan, bukan halaman langsung.
- **Dal 2026:** Gradient Boosting teroptimasi menurut ringkasan: RMSE pemanasan 0,34048 (R² 0,99889), pendinginan 0,81253 (R² 0,99287). Alat fetch mengembalikan salinan tersimpan.
- **Hong & Li 2026:** isi di tabel adalah parafrase dari ringkasan fetch. Jangan dipakai sebagai kutipan langsung sebelum dicek ke PDF.
- **Pola umum:** RMSE pemanasan terbaik di studi 1–10 berkisar 0,34–0,46 pada split acak, sebanding dengan hasil kami pada split yang sama (§3.3). Pada bagian yang terbaca, tidak satu pun melaporkan galat pada bentuk yang tidak terlihat.

### 4.3 Klaim kebaruan yang aman

> "Menurut pencarian kami (dua sesi pencarian web dan 10 studi eksperimen ENB2012 yang dibuka pada 15 Des 2026; lihat `03_search_log.md`), tidak ada studi yang menyatakan validasi per-bentuk (leave-one-shape-out atau GroupKFold) untuk membandingkan beberapa keluarga model dengan anggaran tuning yang setara."

**Keterbatasan klaim itu:** pencarian hanya lewat web (bukan Scopus, Web of Science, atau IEEE Xplore); alat fetch meringkas halaman; beberapa halaman hanya terbaca sebagian atau hanya abstraknya; teks utama Al-Azazi dan Tsanas & Xifara belum dibaca. Sebelum kalimat ini masuk laporan: (1) baca 10 PDF itu sendiri, (2) ulangi pencarian di Google Scholar atau Scopus dengan kueri di `03_search_log.md` dan sinonimnya, (3) baca Tsanas & Xifara 2012.

### 4.4 Belum diverifikasi: jangan dikutip

Dari riset awal: Chou & Bui (2014), Roy (2018), Sadeghi (2020), Seyedzadeh (2019), Sadaghat (2024), artikel NHSJS 2026, tutorial TabICL, benchmark TabSTAR. Belum ada yang diperiksa ke sumbernya.

Terlihat hanya sebagai cuplikan hasil pencarian, belum dibuka: Anghelescu (2025, *Annals of the "Constantin Brancusi" University of Targu Jiu, Engineering Series* No. 3, Bagian I memakai ENB2012), studi Bayesian-metaheuristic explainable tree (Cardiff Met; abstrak melaporkan RMSE pemanasan 0,3797 untuk XGBoost), Jowett-Lockwood & Evins (2025, *Energy and Buildings* 335; generalisasi surrogate lintas geometri dan lokasi; tampaknya bukan ENB2012), makalah EC3/CIB W78 2023 tentang ekstrapolasi model energi tahap awal (datasetnya tampaknya bukan ENB2012; belum diperiksa), dan laporan KU Leuven tentang kasus desain yang belum terlihat (dataset belum diperiksa). Beberapa di antaranya berguna untuk gap populasi dan praktis. Dosen melarang mengutip paper yang belum dibaca atau yang disarankan AI: baca dulu.

---

## 5. Catatan pembaruan dan koreksi (ditambahkan 19 Des 2026)

Ditambahkan setelah semua hasil terlihat. Teks di atas, termasuk aturan keputusan §3.2, tidak diubah. Hasil final dan penerapan aturan: `04_hasil_final.md`.

- **§3, draf klaim H4:** "sepertiga baseline" keliru. Galat LOSO terbaik sekitar 40% dari galat prediksi-rata-rata (rasio 0,389 untuk Y1 dan 0,413 untuk Y2).
- **§3.1 (bukti sementara):** sel "(B2)" dan τ untuk empat model digantikan oleh tabel di `04` §1; τ(randomcv, LOSO) tujuh model tanpa dummy = −0,33 di kedua target.
- **§3.1, butir Kendall τ holdout vs LOSO:** −0,14 (Y1) dan −0,05 (Y2) berasal dari Run A saja (7 model termasuk dummy, tanpa EBM). Dengan semua model dan tanpa dummy (aturan §3.2): holdout vs LOSO = −0,43 di kedua target (p = 0,24), holdout vs randomcv = 0,90; lihat `04` §3.2.
- **§3.1, butir Friedman LOSO:** p = 0,325 (Y1) dan 0,167 (Y2) dan "1 dari 30 pasangan signifikan" adalah angka Run A saja (6 model non-dummy). Setelah EBM ditambahkan (7 model, 21 pasangan per target): Friedman p = 0,448 dan 0,195, dan 0 dari 42 pasangan signifikan setelah Holm. Perubahan jumlah perbandingan ikut mengubah koreksi Holm.
- **§3.1, butir MLP:** `learning_rate_init` memilih batas atas di 53,5% fold pada hasil gabungan (sebelumnya 50%).
- **§2 (mekanisme):** `04` §3.1 menambahkan dekomposisi galat (eksploratif, pasca-hoc): 83% sampai 99,6% galat kuadrat LOSO berupa pergeseran tingkat satu bentuk penuh. Mekanisme penyebabnya tetap hipotesis.
- **Waktu pra-spesifikasi (§3.3):** §3.3 meminta berkas ini di-commit ke GitHub sebelum hasil B2/C dibuka; riwayat commit menjadi buktinya. Hasil B2/C (RF, MLP, EBM) sekarang sudah terlihat dan aturan §3.2 sudah diterapkan di `04` §2 tanpa perubahan. Tanggal commit berkas ini: **[ISI oleh tim, dari riwayat GitHub; bila commit dilakukan setelah hasil dibuka, tulis begitu di laporan dan jangan sebut aturan itu pra-spesifikasi]**.
