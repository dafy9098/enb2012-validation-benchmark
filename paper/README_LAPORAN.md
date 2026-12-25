# Laporan ENB2012 (templat Elsevier `elsarticle`)

Draf laporan proyek akhir Supervised Machine Learning, KELOMPOK 1. Draf ini disusun dengan bantuan AI (Claude) dan **belum disunting tim**. Aturan dosen: keluaran AI tidak boleh diterima apa adanya dan setiap pustaka harus dibaca manusia sebelum dikutip. Penanda di bawah menunjukkan bagian yang masih harus dikerjakan tim.

## Isi folder

| Berkas atau folder | Isi |
|---|---|
| `main.tex`, `bagian/` | Teks laporan (pendahuluan sampai kesimpulan, lampiran) |
| `refs.bib` | Daftar pustaka (21 entri yang dikutip). Kolom `annote` tidak tercetak dan memuat hasil pemeriksaan tiap entri |
| `tabel/` | Tabel yang dibuat otomatis dari CSV hasil (jangan diedit tangan; jalankan `skrip/buat_tabel.py`) |
| `figures/` | Gambar dari repositori utama |
| `skrip/` | `hitung.py` (angka dari CSV), `buat_tabel.py`, `cek_angka.py` (mencocokkan angka di teks dengan CSV) |
| `bukti_tambahan/` | Data dan skrip dua analisis tambahan (E1, E2); lihat `bukti_tambahan/README.md` |
| `pemeriksaan_referensi.md` | Hasil pemeriksaan referensi lewat web, 23 Des 2026, termasuk halaman yang kosong atau gagal dibuka |
| `cek_angka_hasil.txt` | Keluaran terakhir `cek_angka.py`: 120 pemeriksaan lulus, ditambah daftar kalimat berangka yang tidak tercakup (perlu dibaca manusia) |
| `main.pdf` | Hasil kompilasi (35 halaman). Tidak disimpan di repo selama draf; kompilasi sendiri, dan tambahkan versi final dengan `git add -f paper/main.pdf` |
| `elsarticle.cls`, `elsarticle-harv.bst` | Templat Elsevier |

## Kompilasi

```bash
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

BibTeX wajib dijalankan (sitasi memakai `elsarticle-harv.bst`). Bila log akhir masih memuat "Label(s) may have changed", jalankan `pdflatex main` sekali lagi. 

Di Overleaf: New Project, Upload Project, lalu pilih `paper.zip` ini. `main.tex` harus langsung berada di akar proyek, tidak di dalam sebuah folder (Overleaf menyarankan mengeluarkan berkas dari folder pembungkus karena itu bisa menyulitkan kompilasi). Pastikan Main document adalah `main.tex` dan kompilatornya pdfLaTeX; Overleaf menjalankan BibTeX sendiri. Alur ini saya uji dengan pdfLaTeX dan BibTeX di TeX Live 2023, belum langsung di Overleaf.

Untuk GitHub: folder ini dimaksudkan menjadi `paper/` di akar repositori utama (Bagian 7 laporan memakai `paper/skrip` dan `paper/bukti_tambahan`). Ekstrak zip ini ke folder bernama `paper`, lalu perintah `cd paper`, `python3 -I skrip/buat_tabel.py`, dan `python3 -I skrip/cek_angka.py` berjalan tanpa argumen tambahan.

Pemeriksa angka (dari folder `paper/` di dalam repositori utama, atau dengan `--repo`):

```bash
python3 -I skrip/buat_tabel.py
python3 -I skrip/cek_angka.py --repo /jalur/ke/enb2012-validation-benchmark
```

## Mengubah isi

- Teks laporan: `bagian/1_pendahuluan.tex` sampai `8_kesimpulan.tex`, dan `bagian/lampiran.tex`.
- Judul, penulis, abstrak, pernyataan penggunaan AI: `main.tex`.
- Pustaka: `refs.bib`. Tambahkan entri, lalu kutip di teks dengan `\citet{kunci}` (nama penulis jadi bagian kalimat) atau `\citep{kunci}` (dalam kurung).
- Tabel berisi angka: jangan diedit tangan. Tabel dibuat dari CSV hasil oleh `skrip/buat_tabel.py`; caption dan catatan tabelnya ada di `bagian/*.tex`.
- Setelah mengubah kalimat yang memuat angka hasil, jalankan `skrip/cek_angka.py` agar angka di teks tetap cocok dengan CSV.

## Penanda di dalam teks

- `\isi{...}` (merah, tebal, tampil sebagai **[ISI: ...]**): harus diisi atau dikonfirmasi tim. Hapus penandanya setelah diisi.
- `\vp{...}` (oranye): klaim yang bergantung pada pustaka yang belum dibaca manusia. Setelah PDF-nya dibaca dan klaimnya cocok, ganti `\vp{x}` menjadi `x`. Sitasi juga berwarna oranye selama belum ada yang membaca; ubah `citecolor` di `main.tex` bila sudah beres.
- Untuk mematikan warna sekaligus (versi akhir): ubah definisi `\isi` dan `\vp` di `main.tex`, setelah semua isian selesai.

## Yang harus diisi atau diputuskan tim

1. **Penulis**: empat nama di `main.tex` berasal dari catatan proyek; konfirmasi nama, urutan, NRP, dan unit (ada komentar `ISI` di blok `\author`).
2. **Pernyataan penggunaan AI** (`main.tex`): tulis dengan kalimat sendiri siapa yang meninjau dan menyunting bagian mana, dan siapa yang memeriksa sitasi di PDF.
3. **Log penggunaan AI** (Lampiran B, Tabel B.1): isi kolom "Disunting oleh" dan siapa yang membaca PDF atau kode.
4. **Bagian 3**: tanggal commit dokumen protokol (`docs/01`) dari riwayat GitHub; bila commit dibuat setelah hasil dibuka, tulis begitu.
5. **Bagian 7.3 dan 7.4**: URL GitHub, hash commit, dan DOI arsip; SHA-256 `ENB2012_data.csv` dan sumber aslinya; cek sel Y1 baris berindeks 30 (6,366 di salinan GitHub, 6,37 di berkas utama) pada berkas UCI asli.
6. **Pustaka**: baca tiap PDF di Tabel 1 (urutan prioritas ada di `pemeriksaan_referensi.md`, bagian 6), terutama Tsanas dan Xifara (2012) yang belum dibaca siapa pun, lalu ulangi pencarian klaim kebaruan di Google Scholar atau Scopus.
7. **Ucapan terima kasih**: isi atau hapus.

## Kaitan dengan panduan dosen

- *Kerja di GitHub, dapat diulang*: Bagian 7 (perintah, versi pustaka, perangkat keras, seed, indeks split di `splits.json`) dan pemeriksaan ulang sebagian di mesin lain (E2).
- *Keluaran AI tidak diterima apa adanya*: pernyataan penggunaan AI, log penggunaan AI, penanda `\isi` dan `\vp`, dan `cek_angka.py` untuk angka. Bahasa laporan masih draf dan harus disunting tim agar lebih natural.
- *Pustaka dibaca manusia*: `refs.bib` hanya memuat entri yang dikutip dan semuanya masih bertanda belum dibaca manusia.

## Catatan teknis

- Sitasi dalam teks memakai label dari BibTeX, sehingga tertulis "et al." dan "and" (bahasa Inggris) walau teks utama menulis "dkk." dan "dan". Bila mengganggu, ubah label di `main.bbl` setelah menjalankan BibTeX.
- Ukuran kertas bawaan templat adalah Letter (35 halaman). Untuk A4, tambahkan opsi `a4paper` pada baris `\documentclass` di `main.tex` (menjadi `[preprint,11pt,authoryear,a4paper]`) dan kompilasi ulang; hasilnya 32 halaman dan letak tabel bergeser, jadi periksa ulang tampilannya.
- Gambar dari repositori memakai titik desimal; teks dan tabel memakai koma.
- `figures/pipeline_potong.png` adalah gambar `pipeline.png` yang dipotong karena judul di gambar asli salah kata; ganti dengan versi yang sudah diperbaiki.
- E1 (uji saudara) dan E2 (pemeriksaan ulang di mesin lain) bisa dibuang dari laporan tanpa memengaruhi hasil utama.
- Hasil utama satu seed dan 12 bentuk; keterbatasan lengkap ada di Bagian 6.
