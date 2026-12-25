# Log pencarian literatur (15 Des 2026)

**Status:** log ini mencatat apa yang dilakukan AI (Claude) pada 15 Des 2026. Ini **bukan** tinjauan sistematis dan bukan pengganti pencarian tim. Dosen meminta paper dibaca sendiri; gunakan log ini sebagai titik awal, lalu buat log milik tim di bagian 5.

## 1. Alat dan keterbatasan

- **WebSearch** (mode standard, hasil terbatas pada indeks web umum): bukan Scopus, Web of Science, IEEE Xplore, atau Google Scholar. Jumlah hasil total tidak tersedia, hanya 10 teratas per kueri.
- **WebFetch** membuka halaman lalu **diringkas model kecil** sesuai pertanyaan yang diajukan AI. Ringkasan bisa melewatkan atau salah menafsirkan detail. Dua hasil (Atıcı & Tuna; Dal) dikembalikan sebagai **salinan tersimpan**, bukan halaman langsung; satu di antaranya bertanggal 3 Des 2026 menurut catatan alat.
- Tidak ada penyaringan sistematis, tidak ada penelusuran sitasi (snowballing), dan tidak ada protokol inklusi/eksklusi tertulis.
- Teks lengkap Tsanas & Xifara (2012) berbayar dan tidak dibaca.

## 2. Sesi A (lebih awal 15 Des 2026): kueri tidak tersimpan

Teks kueri persis tidak tersimpan di catatan kerja AI. Jumlahnya sekitar 8 kueri web. Halaman yang berhasil dibuka (10):

| # | Halaman | Dipakai di `01` |
|---|---|---|
| 1 | Bui dkk. 2019, *Appl. Sci.* 9(17):3543 | baris 1 |
| 2 | Sajjad dkk. 2020, *Sensors* 20(22):6419 (PMC7696299) | baris 2 |
| 3 | Chaganti dkk. 2022, *Sensors* 22(19):7692 (PMC9571769; percobaan pertama kena redirect, dibuka ulang di URL PMC) | baris 3 |
| 4 | Keleş dkk. 2025, *Sustainability* 17(23):10718 (terbaca 100.000 dari sekitar 156.700 karakter) | baris 4 |
| 5 | Ansar & Ashraf 2025, *Energy and AI* 20:100473 | baris 5 |
| 6 | Wang dkk., arXiv:2603.20634 | baris 6 |
| 7 | Al-Azazi 2026, preprint Research Square rs-9024272 (halaman abstrak) | baris 7 |
| 8 | Suplemen preprint yang sama | baris 7 |
| 9 | Abdel-Jaber & Chieffo 2026, *CivilEng* 7(4):70 (terbaca 100.000 dari sekitar 237.600 karakter) | R1 |
| 10 | Halaman UCI dataset 242 | §5.1 di `02` |

Gagal dibuka: PDF Anghelescu 2025 (diblokir `robots`, ROBOTS_UNREACHABLE).

## 3. Sesi B (15 Des 2026): kueri tercatat persis

Semua WebSearch mode standard.

| ID | Kueri | Hasil yang relevan | Studi ENB2012 dengan validasi per-bentuk? |
|---|---|---|---|
| Q1 | `Energy Efficiency ENB2012 dataset leave-one-group-out cross-validation unseen building shape heating load machine learning` | Halaman UCI; Atıcı & Tuna 2025 (dibuka); Anghelescu 2025 Bagian I (cuplikan); arXiv:2611.22384 (single-index; memakai ENB2012 dengan split berulang yang tumpang tindih); arXiv:2509.21711 (surrogate BNN; memakai ENB2012; menyebut 586 nilai pemanasan dan 636 nilai pendinginan unik); makalah CIB W78 2023 tentang ekstrapolasi (dataset belum diperiksa; tampaknya bukan ENB2012); laporan KU Leuven tentang kasus desain yang belum terlihat (belum jelas datasetnya) | Tidak ditemukan |
| Q2 | `Tsanas Xifara 2012 accurate quantitative estimation of energy performance of residential buildings using statistical machine learning tools` | Halaman UCI (mencatat paper pengantar), Structurae, berita Oxford Maths; Ibrahim dkk. 2022 (*PeerJ CS*; dataset baru 3.840 rekaman Qassim). Teks paper asli tidak diperoleh | – |
| Q3 | `Al-Azazi energy efficiency building heating cooling load ridge random forest extra trees permutation importance 2026` | Halaman Sciety untuk preprint rs-9024272 (abstrak sama dengan yang dibuka di sesi A: RMSE uji 0,60 dan 1,45); Atıcı & Tuna; Chaganti; Keleş; Yosephine dkk. 2026; studi CatBoost hibrida (Coventry, cuplikan) | Tidak ditemukan. Tidak ada versi *Scientific Reports* |
| Q4 | `Explainable Boosting Machine energy efficiency dataset heating load cooling load 768 buildings` | Dal 2026 (SHAP); studi Bayesian-metaheuristic explainable tree (Cardiff Met, cuplikan abstrak); studi "AIX" (Loughborough, cuplikan); dataset Mendeley 15.360 skenario EnergyPlus kantor di Kerman (bukan ENB2012; membahas konsistensi penjelasan model dibanding simulator) | Tidak ditemukan. Tidak ada EBM pada ENB2012 |
| Q5 | `UCI energy efficiency dataset random split data leakage near-duplicate samples building shape grouped validation` | Halaman UCI dan OpenML (id 43962, 1472); Hong & Li 2026 (dibuka); arXiv:2608.06772 ArchEGraph (split per bangunan pada dataset besar, bukan ENB2012) | Tidak ditemukan. Tidak ada studi yang mengukur kebocoran "saudara" pada ENB2012 |
| Q6 | `neural additive model OR TabPFN energy efficiency heating load cooling load benchmark small tabular data` | Hanya hasil umum TabPFN dan aplikasi di topik lain (CFD-TabPFN-SHAP; peramalan beban pemanas distrik) | Tidak ditemukan. Tidak ada NAM atau TabPFN pada ENB2012 |
| Q7 | `energy efficiency ENB2012 Scientific Reports 2026 grouped validation unseen building geometries heating cooling load accuracy drops` | arXiv:2603.11121 (surrogate berinformasi cuaca ke lokasi baru, *Energy and Buildings* 359); Jowett-Lockwood & Evins 2025 (*Energy and Buildings* 335, generalisasi lintas geometri dan lokasi); Politecnico di Torino (lintas iklim); satu artikel *Scientific Reports* tentang GIS yang tidak relevan | Tidak ditemukan. Klaim awal "Al-Azazi, Sci Rep 2026, R² 0,986 → 0,716" **tidak terbukti** |

Halaman yang dibuka dari hasil sesi B (4):

| # | Halaman | Catatan |
|---|---|---|
| 11 | Yosephine dkk. 2026, *J. Computing and Smart Ecosystems* 2(1), DOI 10.26714/jcase.v2i1.1287 | halaman abstrak saja |
| 12 | Atıcı & Tuna 2025, *Kırklareli Univ. J. Eng. Sci.* 11(2):283–303 (PDF) | salinan tersimpan, bertanggal 3 Des 2026 menurut alat; ringkasan menyebut parafrase |
| 13 | Dal 2026, *European J. Technique* (halaman abstrak) | salinan tersimpan, tanggal ambil tidak diketahui; halaman mencatat 14 Nov 2026 dan juga "Year 2025" |
| 14 | Hong & Li 2026, *Energy & Buildings* 355:117043 (PDF dari LBL) | panduan dokumentasi, bukan eksperimen |

## 4. Kesimpulan yang boleh ditarik, dan yang tidak

**Boleh (dengan keterangan batas):** dari 10 studi eksperimen ENB2012 yang dibuka, tidak satu pun menyatakan validasi per-bentuk pada bagian yang terbaca, dan 7 kueri tercatat di atas tidak memunculkan studi seperti itu. Tidak ditemukan EBM, NAM, atau TabPFN pada ENB2012.

**Tidak boleh:** "tidak ada studi sama sekali". Pencarian ini lemah (satu mesin, ringkasan model kecil, tanpa Scopus atau Scholar). Ketiadaan hasil adalah bukti lemah.

**Dicabut:** klaim "Al-Azazi, *Scientific Reports* 2026, validasi berkelompok, R² 0,986 → 0,716". Tidak ada di halaman preprint, suplemen, maupun pencarian Q3 dan Q7.

## 5. Log milik tim (isi sendiri)

Dosen meminta paper dibaca dan diverifikasi manusia. Catat pencarian kalian di sini.

| Tanggal | Mesin / database | Kueri persis | Jumlah hasil | Disaring (judul/abstrak) | Dibaca penuh (PDF) | Pencari | Catatan |
|---|---|---|---|---|---|---|---|
| | Google Scholar | `"energy efficiency" ENB2012 "leave-one-group-out"` | | | | | |
| | Google Scholar | `"Tsanas" "Xifara" grouped cross-validation building shape` | | | | | |
| | Scopus | `TITLE-ABS-KEY("energy efficiency dataset" AND ("heating load") AND ("group" OR "unseen"))` | | | | | |
| | IEEE Xplore | | | | | | |

Tugas bacaan sebelum klaim kebaruan dipakai: (1) 10 studi di tabel `01` §4.1; (2) Tsanas & Xifara 2012 (protokol asli); (3) teks utama preprint Al-Azazi; (4) penelusuran sitasi dari daftar pustaka Dal, Atıcı & Tuna, dan Yosephine dkk.; (5) kandidat di `01` §4.4.
