# Pemeriksaan referensi dan sitasi laporan ENB2012

Tanggal pemeriksaan: 23 Desember 2026. Yang diperiksa: 21 entri di `refs.bib` yang dikutip laporan (13 studi, dataset, dan panduan tentang ENB2012 serta dokumentasi, ditambah 8 rujukan metode), dan klaim yang laporan bangun di atasnya (Tabel 1, pendahuluan, bagian 3.1, 5.4, 6).

## 1. Kesimpulan singkat

- Semua 21 entri ada di web dan metadatanya (judul, penulis, wadah terbit, volume, halaman, DOI) cocok, dengan beberapa koreksi kecil (bagian 3).
- Empat klaim di laporan salah atau terlalu kuat dan sudah dikoreksi: (1) "bangunan residensial" dikaitkan ke halaman UCI padahal kata itu hanya ada di judul artikel Tsanas dan Xifara; (2) baris Yosephine dkk. di Tabel 1 salah (mereka tidak melakukan pencarian tuning, dan memakai Friedman, Wilcoxon, dan Holm); (3) baris Al-Azazi di Tabel 1 hanya berisi "tidak dinyatakan", padahal halamannya memuat split, CV, dan tuning; (4) kalimat pembuka abstrak "hampir selalu" tidak didukung tabel kami sendiri (4 studi menyatakan acak, 6 tidak menyebut).
- Angka pustaka yang dipakai laporan (RMSE pemanasan 0,34 sampai 0,60, R² 0,99 sampai 0,999) cocok dengan keempat studi (bagian 5).
- Tidak satu pun studi yang bisa dibaca melaporkan validasi per bentuk. Satu studi (Yosephine dkk.) mengakui risikonya dan mengusulkan validasi berkelompok sebagai pekerjaan lanjutan; ini sekarang ditulis di laporan.
- Pemeriksaan ini dibaca lewat alat yang meringkas halaman web, bukan oleh manusia. Aturan dosen tetap berlaku: setiap PDF harus dibaca anggota tim sebelum dikutip (bagian 6).

## 2. Halaman yang kosong, error, atau tidak bisa dibuka

| # | Halaman | Yang terjadi | Akibat |
|---|---|---|---|
| 1 | `jurnalnew.unimus.ac.id/index.php/J-CaSE/article/view/1287/1551` (halaman PDF Yosephine dkk.) | **Nyaris kosong**: hanya judul dan tautan navigasi, tanpa teks artikel | Teks lengkap terbaca lewat tautan unduh `.../article/download/1287/1551/6259` (berhasil) |
| 2 | `doi.org/10.1016/j.enbuild.2012.03.003` (halaman penerbit Tsanas dan Xifara) | **Tidak dibuka**: alat menolak karena alamat itu tidak berasal dari hasil pencarian atau halaman yang sudah dibuka | Metadata dicek lewat Structurae (kolom penulis kosong, tahun tidak tampil), halaman UCI, dan OpenML. Isi artikel belum dibaca siapa pun |
| 3 | `www.ncbi.nlm.nih.gov/pmc/articles/PMC9571769/` (Chaganti dkk.) | **Dialihkan** (302) ke `pmc.ncbi.nlm.nih.gov` | Dibuka ulang di alamat baru, berhasil |
| 4 | MDPI Keleş dkk. dan PDF DergiPark Atıcı dan Tuna, panggilan pertama | Alat peringkas gagal ("mengutip terlalu panjang"). Bukan error situs | Diulang dengan pertanyaan lain, berhasil |
| 5 | `dergipark.org.tr/en/pub/ejt/article/2074512` (Dal) | Terbuka, tetapi **hanya abstrak**; tombol "PDF İndir" tidak menampilkan alamat | Teks lengkap Dal tidak terbaca: split dan jumlah iterasi tuning tidak bisa dicek |
| 6 | Halaman artikel J-CaSE | Terbuka, tetapi bagian Downloads berisi "Download data is not yet available" dan nomor halaman artikel tidak tercantum | Nomor halaman tidak dicantumkan di `refs.bib` |
| 7 | Hampir semua halaman | Alat memberi **salinan tersimpan** (tanggal ambil 16 Nov sampai 23 Des 2026), bukan halaman langsung hari ini | Isi bisa berbeda dari halaman yang Anda buka sekarang |
| 8 | PMC Chaganti dan MDPI Keleş | Alat hanya membaca 100.000 dari 133.487 dan 156.673 karakter | Bagian akhir (mis. hasil *deep learning* Chaganti) tidak diperiksa |
| 9 | Semua DOI | **Tidak diuji dengan mengikuti tautan doi.org** (kecuali Breiman dan Lou, yang tautan DOI-nya muncul dan terbuka lewat hasil pencarian); DOI dicocokkan dengan yang tertulis di halaman penerbit, PMC, atau PDF | Perlu satu klik per DOI oleh manusia |

Metadata yang saling bertentangan di sumbernya sendiri (bukan error situs):

- **J-CaSE (Yosephine dkk.)**: DOI di halaman jurnal `10.26714/jcase.v2i1.1287`, DOI di PDF `10.14710/JCASE.vol2.iss1.1287`. Tanggal di halaman: terbit 30 Jun 2026, metadata lain 30 Agu dan 22 Okt 2026. Nama jurnal "Ecosystems" (halaman) vs "Ecosystem" (PDF). Nomor halaman: kaki PDF menulis 93 sampai 103, kepalanya masih placeholder `PP-PP`, dan halaman jurnal tidak menyebutnya. Di `refs.bib` dipakai DOI halaman jurnal dan nomor halaman tidak dicantumkan.
- **DergiPark (Dal)**: kolom terbitan menulis "Year 2025", semua tanggal lain 2026 (diajukan 30 Okt, diterima 10 Nov, daring 14 Nov 2026). Dipakai 2026.
- **Chaganti dkk.**: abstrak R² 0,999 (pemanasan), Tabel 6 dan 9 menulis 0,998; pendinginan 0,997 di Tabel 4 tetapi 0,971 di teks Bagian 4.1. Laporan tidak mengutip angka itu.
- **Keleş dkk.**: hasil menyebut CatBoost terbaik untuk Y2 dengan seleksi fitur, kesimpulan menyebut XGBoost. Laporan tidak mengutip angka itu.
- **Sajjad dkk.**: uraian 10-fold tidak konsisten ("sepuluh bagian", lalu "sepuluh bagian latih"); jumlah sampel 768 dan 720 sama-sama muncul; metrik GRU pada skala ternormalisasi.
- **UCI**: halaman memakai kata "bentuk" untuk 12 bentuk dasar dan, di kalimat lain, untuk 768 konfigurasi.

## 3. Yang diubah akibat pemeriksaan

`refs.bib`:

- DOI kini tercantum untuk 16 dari 21 entri (14 di kolom `doi`; UCI dan Al-Azazi di kolom `note`). Tidak ada untuk Holm, Demšar, Pedregosa, Nori, dan Wang, yang tidak punya DOI yang terverifikasi hari ini.
- Bui dkk.: penulis ketiga ditulis `Anastasios, Dounis` mengikuti byline MDPI ("Dounis Anastasios"); urutan nama belum jelas, cek PDF.
- Wang dkk.: daftar lima penulis dilengkapi (sebelumnya "dan lainnya").
- Atıcı dan Tuna: nama depan Sinan dan Gürkan.
- Dal: nama jurnal dan keterangan "publikasi daring awal, 14 November 2026"; catatan lama "tahun 2025 tidak konsisten" diganti penjelasan label halaman.
- Al-Azazi: keterangan "belum ditelaah sejawat" dan DOI preprint.
- Pedregosa dkk.: 16 penulis ditulis lengkap. Demšar dan Pedregosa: nomor terbitan ditambahkan.
- **Dihapus** karena tidak dikutip dan tidak pernah diverifikasi: `roberts2017`, `bergstra2012`, `cawley2010`, `kapoor2023`. Bila tim ingin memakainya, baca dulu, lalu tambahkan lagi.
- Kolom `annote` (tidak tercetak) tiap entri diganti dengan hasil pemeriksaan ini.

Teks laporan:

- `3_metode.tex`: "768 simulasi bangunan residensial" diganti "768 sampel dan delapan fitur dari 12 bentuk bangunan berbeda yang disimulasikan di Ecotect"; judul artikel yang menyebut residensial ditulis sebagai judul. Ditambah satu klausa bahwa halaman UCI memakai kata "bentuk" untuk dua hal.
- `2_pustaka.tex`: baris Bui dan Keleş dilunakkan (tidak ada tulisan "hasil tunggal"; "tampaknya satu run"). Baris Al-Azazi dan Yosephine ditulis ulang. Paragraf pembuka, keterangan tabel, dan klaim kebaruan diperbarui, termasuk pengakuan Yosephine dkk. bahwa validasi berkelompok perlu dicoba (kebaruan laporan kini dinyatakan sebagai mengukurnya, bukan menyadarinya).
- `1_pendahuluan.tex`, `5_pembahasan.tex`: "model terbaiknya" ditambahkan pada rentang RMSE studi lain; satu kalimat tentang Yosephine dkk. ditambahkan.
- `main.tex` (abstrak): kalimat pembuka kini "studi yang kami baca menilai model dengan pembagian acak atau tidak menyebut jenis pembagiannya, dan tidak satu pun melaporkan validasi per bentuk".
- `6_keterbatasan.tex` dan `lampiran.tex`: keterbatasan kajian pustaka dan satu baris log penggunaan AI untuk pemeriksaan ini.

## 4. Hasil per entri

Sumber yang dibuka tertulis dengan alamat. "Teks lengkap" berarti alat membaca isi artikel, bukan hanya abstrak.

| Sitasi | Sumber yang dibuka | Metadata | Klaim di laporan dan hasilnya |
|---|---|---|---|
| tsanas2012 | structurae.net (literatur Tsanas dan Xifara), archive.ics.uci.edu/dataset/242, api.openml.org/index.php/d/43338. Halaman penerbit tidak terbuka | Cocok: Energy and Buildings 49, 560 sampai 567, DOI 10.1016/j.enbuild.2012.03.003, 2012 | Dipakai sebagai pembuat dataset (768, 8 fitur, 2 target); cocok dengan UCI. Isi artikel belum dibaca siapa pun |
| uci2012 | archive.ics.uci.edu/dataset/242/energy+efficiency | Cocok: DOI 10.24432/C51307, Tsanas dan Xifara, 29 Nov 2012 | 768 sampel, 8 fitur, 12 bentuk di Ecotect, tanpa nilai hilang, kolom satuan kosong: cocok. "Residensial": tidak ada di deskripsi (diperbaiki) |
| bui2019 | mdpi.com/2076-3417/9/17/3543/html (teks lengkap); halaman reprints MDPI | Cocok: Appl. Sci. 9(17), 3543, 29 Agu 2019, DOI 10.3390/app9173543 | Acak 614/154: cocok. Tuning coba-coba: cocok. "Hasil tunggal": tidak tertulis (diperbaiki). Tanpa uji statistik atau validasi per bentuk |
| sajjad2020 | ncbi.nlm.nih.gov/pmc/articles/PMC7696299 (teks lengkap) | Cocok: penulis, judul, DOI 10.3390/s20226419, 10 Nov 2020 | Holdout 80/20 dengan 10% validasi, 10-fold yang uraiannya tidak konsisten, tuning tidak diuraikan, pembanding SVR, RF, XGBoost, GBR, MLP: cocok |
| chaganti2022 | pmc.ncbi.nlm.nih.gov/articles/PMC9571769 (setelah redirect); salinan PDF di uvadoc.uva.es | Cocok: Sensors 22(19), 7692, 10 Okt 2022, DOI 10.3390/s22197692, tujuh penulis | 80/20 dan 10-fold, grid search tanpa jumlah percobaan, tanpa uji, pembanding KNN, LR, RF, GAM, MLP dan model deep learning: cocok |
| keles2025 | mdpi.com/2071-1050/17/23/10718 (teks lengkap sebagian) | Cocok: Sustainability 17(23), 10718, 30 Nov 2025, DOI 10.3390/su172310718 | Acak 80/20 dengan seed tetap, parameter bawaan, tanpa uji: cocok. "Satu run": disimpulkan (multi-seed disebut sebagai pekerjaan lanjutan), ditulis "tampaknya" |
| ansar2025 | discovery.ucl.ac.uk/10214981/1/Ashraf_1-s2.0-S2666546825000059-main.pdf | Cocok: Energy and AI 20, 100473, daring 16 Jan 2025, DOI 10.1016/j.egyai.2025.100473 | 80/20, HyperOpt (TPE) tanpa jumlah percobaan, tanpa uji: cocok. Temuan tambahan di bagian 6 (tidak dipakai di laporan) |
| wang2026cfnn | arxiv.org/html/2603.20634v1; halaman abstrak arXiv (dari pencarian) | Cocok: lima penulis, arXiv 2603.20634, diajukan 21 Mar 2026 | 10 split acak 65:5:30, uji-t berpasangan dengan Bonferroni, tuning tidak disebut: cocok. Target (pemanasan atau pendinginan) tidak disebut |
| alazazi2026 | researchsquare.com/article/rs-9024272/v1; sciety.org/articles/activity/10.21203/rs.3.rs-9024272/v1 | Cocok: satu penulis, versi 1, 12 Mar 2026, DOI 10.21203/rs.3.rs-9024272/v1; belum ditelaah sejawat; jurnal tujuan tidak disebut | Baris Tabel 1 sebelumnya "tidak dinyatakan"; kini 80/20 seed 42, 5-fold CV pada data latih, tanpa pencarian (RF 250 pohon, ET 400 pohon), tanpa uji formal. Klaim lama (Scientific Reports, validasi berkelompok) tetap tidak ditemukan |
| yosephine2026 | jurnalnew.unimus.ac.id/index.php/J-CaSE/article/view/1287; `.../view/1287/1551` (nyaris kosong); `.../download/1287/1551/6259` (PDF, berhasil) | Judul, empat penulis, Vol 2 No 1 (2026) cocok. DOI dan tanggal bertentangan (bagian 2) | **Diperbaiki.** 10-fold acak seed 42; tanpa pencarian tuning (Ridge alpha 1,0; RF 200 pohon; GB 100 estimator); Friedman, lalu Wilcoxon satu sisi dengan koreksi Holm pada RMSE per lipatan; keterbatasan menyebut risiko CV acak dan usulan validasi berkelompok |
| atici2025 | dergipark.org.tr/tr/download/article-file/5334147 (teks lengkap) | Cocok: Sinan Atıcı dan Gürkan Tuna, KLUJES 11(2), 283 sampai 303, DOI 10.34186/klujes.1804525, terbit 20 Des 2025 | 80/20 sekali (seed 42), GridSearchCV 5-fold, linear = Ridge, tanpa uji, catatan bangunan nyata: semua cocok |
| dal2026 | dergipark.org.tr/en/pub/ejt/article/2074512 (hanya abstrak) | Cocok: EJT, daring awal 14 Nov 2026, DOI 10.36222/ejt.2074512; label "Year 2025" di halaman keliru | 14 algoritma, 10-fold, RandomizedSearchCV 5-fold untuk enam algoritma, RMSE 0,34048 dan R² 0,99889: cocok. Split tidak terbaca |
| hong2026 | eta-publications.lbl.gov/sites/default/files/2026-06/1-s2.0-s0378778826001039-main.pdf | Cocok: Energy and Buildings 355, 117043, daring 20 Jan 2026, DOI 10.1016/j.enbuild.2026.117043 | Kalimat "banyak studi kurang mendokumentasikan data, algoritma, prosedur pelatihan, dan metode validasi" ada di pendahuluan dan diringkas di abstrak: cocok |
| nadeau2003 | mlanthology.org/mlj/2003/nadeau2003mlj-inference; papers.nips.cc/paper/1661 (versi awal) | Cocok: Machine Learning 52(3), 239 sampai 281, DOI 10.1023/A:1024068626366 | Dipakai untuk uji-t terkoreksi: abstrak menyebut dua estimator varians baru |
| demsar2006 | jmlr.org/papers/v7/demsar06a.html | Cocok: JMLR 7(1), 1 sampai 30 | Dipakai sebagai uraian umum perbandingan banyak model: abstrak merekomendasikan Wilcoxon dan Friedman |
| holm1979 | PDF salinan JSTOR (ime.usp.br) dan katalog (bibbase, gesis) | Cocok: Scand. J. Statist. 6(2), 65 sampai 70 | Prosedur Holm: cocok |
| chen2016 | arxiv.org/abs/1603.02754; researchr.org/publication/ChenG16-15 | Cocok: KDD 2016, 785 sampai 794, DOI 10.1145/2939672.2939785 | XGBoost: cocok |
| breiman2001 | dx.doi.org/10.1023/A%3A1010933404324 (terbuka); katalog | Cocok: Machine Learning 45(1), 5 sampai 32 | Random forest: cocok |
| lou2013 | dblp.uni-trier.de/rec/conf/kdd/LouCGH13; cs.cornell.edu/~yinlou/bibtexs/lou-kdd13.txt; microsoft.com/en-us/research/publication/accurate-intelligible-models-pairwise-interactions; oecd.ai/en/catalogue/tools/interpretml | Cocok: KDD 2013, 623 sampai 631, DOI 10.1145/2487575.2487579. Urutan penulis dblp dan Cornell: Lou, Caruana, Gehrke, Hooker; halaman Microsoft: Hooker sebelum Gehrke | EBM adalah GA2M yang dipercepat: cocok dengan deskripsi OECD.AI dan InterpretML |
| nori2019 | arxiv.org/abs/1909.09223v1 | Cocok: empat penulis, 19 Sep 2019 | InterpretML memuat implementasi EBM pertama: cocok |
| pedregosa2011 | jmlr.org/papers/v12/pedregosa11a.html dan berkas bib | Cocok: JMLR 12(85), 2825 sampai 2830, 16 penulis | Scikit-learn: cocok |

## 5. Angka pustaka yang dipakai laporan

Pendahuluan dan Bagian 5.4 menulis "RMSE pemanasan model terbaik antara 0,34 dan 0,60, R² antara 0,99 dan 0,999". Nilai tiap studi (pemanasan, model terbaik, data uji):

| Studi | RMSE | R² | Catatan |
|---|---|---|---|
| Dal (2026) | 0,34048 | 0,99889 | setelah tuning; dari abstrak |
| Atıcı dan Tuna (2025) | 0,46 | 0,99 | SVR; R² hanya dua desimal. Pendinginan: RMSE 1,53, R² 0,97 |
| Yosephine dkk. (2026) | 0,4624 | 0,9978 | RF, rerata 10 lipatan |
| Al-Azazi (2026) | 0,604 | 0,996 | Extra Trees; dibulatkan 0,60 |

Rentang itu cocok. Pemeriksa angka (`skrip/cek_angka.py`) kini memuat keempat nilai ini sebagai pengecek konsistensi teks; nilainya dari pemeriksaan web hari ini, bukan dari CSV.

## 6. Yang tetap harus dibaca manusia

Urutan menurut dampak ke laporan:

1. **Tsanas dan Xifara (2012)**: belum dibaca siapa pun (berbayar). Cek cara mereka mendefinisikan "bentuk", jumlah fitur, dan cara mereka mengevaluasi model.
2. **Setiap PDF di Tabel 1**. Baris yang paling bergantung pada pembacaan ulang: Yosephine dkk. (bagian keterbatasan; kutipan kami berupa parafrasa), Al-Azazi (teks utama preprint), Dal (hanya abstrak; ambil PDF dari tombol "PDF İndir" di DergiPark).
3. **Ansar dan Ashraf (2025), bagian HyperOpt pada metodologi**. Alat dua kali melaporkan bahwa hyperparameter KAN dan MLP dipilih dengan RMSE pada **data uji**, tanpa split validasi. Klaim ini serius, jadi **tidak saya tulis di laporan**. Bila terkonfirmasi di PDF, ia cocok untuk Tabel 1 dan Pembahasan.
4. Klik DOI J-CaSE (dua versi), nama penulis ketiga Bui dkk. ("Dounis Anastasios"), dan versi akhir arXiv 2603.20634.
5. Satu peluang yang terverifikasi di teks lengkap tetapi belum dipakai: Hong dan Li (2026) Bagian 3.4 menganjurkan evaluasi pada bangunan yang belum terlihat bila mungkin, dan Bagian 3.5 menganjurkan melaporkan seed. Bisa dikutip untuk motivasi LOSO setelah dibaca.

## 7. Catatan tambahan dan batas pemeriksaan

- Alat peringkas adalah model kecil yang membaca halaman lalu menjawab pertanyaan saya. Ia bisa salah membaca angka atau menghilangkan hal yang penting; kutipan di berkas ini adalah parafrasa dari jawabannya.
- Tidak ada akses ke Scopus, Web of Science, atau ScienceDirect. Karena itu pemeriksaan ini tidak menjawab apakah ada studi lain yang memakai validasi per bentuk (klaim kebaruan); itu bergantung pada pencarian di `docs/03_search_log.md` dan harus diulang manusia.
- Pencarian awal menunjukkan halaman OpenML dataset ini melaporkan 587 nilai Y1 yang unik, sedangkan berkas kami 586. Ini konsisten dengan satu sel Y1 yang berbeda dari salinan UCI (butir `[ISI]` di Bagian 7.2), tetapi tidak saya periksa langsung hari ini.
- Tabel 1 hanya berisi 10 studi yang dibuka pada 15 Des 2026; tidak ada studi baru yang ditambahkan hari ini.
