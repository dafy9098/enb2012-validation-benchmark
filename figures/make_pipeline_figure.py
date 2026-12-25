#!/usr/bin/env python3
"""Membuat figures/pipeline.svg (dan PNG bila rsvg-convert tersedia). Tidak butuh library tambahan."""
import shutil
import subprocess
from pathlib import Path
from xml.sax.saxutils import escape

OUT = Path(__file__).resolve().parent
W, H = 1500, 1056
INK, MUTE = "#111827", "#4b5563"
BLUE, BLUE_F = "#1d4ed8", "#dbeafe"
AMB, AMB_F = "#b45309", "#fef3c7"
GRN, GRN_F = "#15803d", "#dcfce7"
GRY, GRY_F = "#6b7280", "#f3f4f6"
RED, RED_F = "#b91c1c", "#fee2e2"
FONT = "DejaVu Sans, Arial, Helvetica, sans-serif"
el = []


def rect(x, y, w, h, fill, stroke, sw=1.5, rx=8, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    el.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" '
              f'stroke="{stroke}" stroke-width="{sw}"{d}/>')


def text(x, y, s, size=14.5, fill=INK, weight="normal", anchor="start", style="normal"):
    el.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" font-weight="{weight}" '
              f'text-anchor="{anchor}" font-style="{style}">{escape(s)}</text>')


def lines(x, y, rows, size=14.5, fill=INK, lh=21, weight="normal"):
    for i, r in enumerate(rows):
        text(x, y + i * lh, r, size, fill, weight)


def badge(x, y, n, fill):
    el.append(f'<circle cx="{x}" cy="{y}" r="15" fill="{fill}"/>')
    text(x, y + 5.5, str(n), 16, "#ffffff", "bold", "middle")


def arrow(x1, y1, x2, y2, color=GRY, sw=2.2):
    el.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{sw}" marker-end="url(#ah)"/>')


def panel(x, y, w, h, n, title, color):
    rect(x, y, w, h, "#ffffff", color, 2, 10)
    badge(x + 26, y + 28, n, color)
    text(x + 50, y + 34, title, 17, INK, "bold")


# ---------------------------------------------------------------- header
text(40, 42, "Pipeline eksperimen ENB2012: split dibekukan dulu, tuning terlihat, data uji dipakai sekali", 24, INK, "bold")
text(40, 68, "768 baris simulasi bangunan = 12 bentuk × 64 variasi. Setiap model melewati jalur yang sama dengan anggaran tuning yang sama.", 14.5, MUTE)
for x0, f, s, lab in [(40, BLUE_F, BLUE, "LATIH: model belajar dari sini"),
                      (330, AMB_F, AMB, "VALIDASI: memilih hyperparameter (di dalam data latih)"),
                      (800, GRN_F, GRN, "UJI: estimasi akhir, dipakai SEKALI")]:
    rect(x0, 84, 20, 20, f, s, 2, 4)
    text(x0 + 28, 100, lab, 14.5, INK)

R1 = 122  # baris 1: panel 1-3, tinggi 232
# ---------------------------------------------------------------- 1 data
panel(40, R1, 420, 232, 1, "DATA", GRY)
lines(62, R1 + 78, ["768 bangunan simulasi (Ecotect), 8 fitur X1–X8",
                    "Y1 (pemanas) dan Y2 (pendingin), model terpisah",
                    "X1–X5 tetap per bentuk: 12 bentuk × 64 variasi",
                    "grup = bentuk, dipakai pada LOSO"], 13.5, INK, 21)
for i in range(12):
    rect(62 + i * 31, R1 + 174, 25, 25, BLUE_F, BLUE, 1.2, 4)
    text(74.5 + i * 31, R1 + 191.5, str(i + 1), 11, BLUE, "bold", "middle")
text(62, R1 + 220, "12 bentuk (S1–S12), masing-masing 64 baris", 12.5, MUTE)

# ---------------------------------------------------------------- 2 split
panel(480, R1, 500, 232, 2, "BEKUKAN SPLIT dulu, sebelum model dilihat", GRY)
x0, bw = 502, 456


def strip(y, label, segs):
    text(x0, y - 8, label, 13.5, INK, "bold")
    cx = x0
    for w, kind, lab in segs:
        f, s = (GRN_F, GRN) if kind == "g" else (BLUE_F, BLUE)
        rect(cx, y, w, 24, f, s, 1.2, 3)
        if lab:
            text(cx + w / 2, y + 17, lab, 11.5, s, "bold", "middle")
        cx += w


strip(R1 + 78, "Holdout 80:20 acak (seed 42)", [(bw * 0.8, "b", "614 latih"), (bw * 0.2, "g", "154 uji")])
strip(R1 + 130, "Random CV: 10-fold × 3 ulangan (30 fold uji)",
      [(bw / 10, "b", "")] * 3 + [(bw / 10, "g", "uji")] + [(bw / 10, "b", "")] * 6)
strip(R1 + 182, "LOSO: tahan 1 dari 12 bentuk (12 fold uji)",
      [(bw / 12, "g", "S7") if i == 7 else (bw / 12, "b", f"S{i}") for i in range(1, 13)])
text(502, R1 + 224, "→ splits.json: indeks tersimpan, seed tetap", 13, MUTE)

# ---------------------------------------------------------------- 3 ladder
panel(1000, R1, 460, 232, 3, "TANGGA MODEL (jalur sama)", GRY)
chips = ["dummy", "linear", "ridge", "SVR (RBF)", "Rand. Forest", "XGBoost", "MLP (5 seed)", "EBM"]
for i, lab in enumerate(chips):
    col, row = i % 4, i // 4
    xx, yy = 1014 + col * 110, R1 + 56 + row * 38
    rect(xx, yy, 102, 28, GRY_F, GRY, 1.2, 6)
    text(xx + 51, yy + 19, lab, 12.3, INK, "normal", "middle")
lines(1014, R1 + 160, ["Praproses di dalam pipeline: StandardScaler dan",
                       "one-hot X6, X8, dipelajari hanya dari data latih.",
                       "Tuning: 20 percobaan × CV dalam 5-fold, skor RMSE,",
                       "sama untuk SEMUA model yang dituning."], 12.8, INK, 20)

# ---------------------------------------------------------------- 4 nested
R2 = 374
panel(40, R2, 1420, 316, 4, "SATU PUTARAN LUAR (contoh: LOSO)", GRY)
text(64, R2 + 62, "Luar: 12 bentuk (diulang untuk tiap fold, target, dan model)", 13.5, INK, "bold")
bx, bwid = 64, 62
for i in range(1, 13):
    f, s = (GRN_F, GRN) if i == 7 else (BLUE_F, BLUE)
    rect(bx + (i - 1) * bwid, R2 + 72, bwid - 4, 30, f, s, 1.4, 4)
    text(bx + (i - 1) * bwid + (bwid - 4) / 2, R2 + 92, f"S{i}", 12.5, s, "bold", "middle")
text(64, R2 + 124, "biru = data latih luar (11 bentuk)  |  hijau = data uji luar (1 bentuk, tidak disentuh sampai prediksi akhir)", 12.5, MUTE)

text(64, R2 + 158, "Dalam: CV 5-fold atas 11 bentuk latih (GroupKFold); kuning = validasi tiap putaran", 13.5, INK, "bold")
cols = [i for i in range(1, 13) if i != 7]
folds = [cols[0:3], cols[3:5], cols[5:7], cols[7:9], cols[9:11]]
for r, fset in enumerate(folds):
    yy = R2 + 172 + r * 22
    text(64, yy + 13, f"putaran {r + 1}", 11.5, MUTE)
    for j, c in enumerate(cols):
        f, s = (AMB_F, AMB) if c in fset else (BLUE_F, BLUE)
        rect(140 + j * 36, yy, 32, 18, f, s, 1.1, 3)
lines(560, R2 + 188, ["Pada split acak: CV dalam = KFold(5) acak",
                      "atas baris latih. Pada LOSO: tiap bentuk",
                      "hanya muncul di satu sisi, baik di CV dalam",
                      "maupun di uji luar."], 12.8, MUTE, 20)

fx, fw = 880, 560
rect(fx, R2 + 24, fw, 70, AMB_F, AMB, 2, 8)
lines(fx + 16, R2 + 48, ["Cari hyperparameter: RandomizedSearchCV, 20 kombinasi (seed 42),",
                         "skor = RMSE validasi rata-rata. Daftar kandidat sama di semua fold."], 13.2, INK, 21)
arrow(fx + fw / 2, R2 + 96, fx + fw / 2, R2 + 120)
rect(fx, R2 + 122, fw, 56, BLUE_F, BLUE, 2, 8)
lines(fx + 16, R2 + 146, ["Pilih kombinasi terbaik, lalu fit ulang di SEMUA data latih luar",
                          "(MLP: rata-rata 5 seed)."], 13.2, INK, 21)
arrow(fx + fw / 2, R2 + 180, fx + fw / 2, R2 + 204)
rect(fx, R2 + 206, fw, 56, GRN_F, GRN, 2, 8)
lines(fx + 16, R2 + 230, ["Prediksi data uji SEKALI: RMSE, MAE, R² (plus metrik latih",
                          "untuk melihat overfitting). Setelah itu fold ini selesai."], 13.2, INK, 21)
rect(fx, R2 + 272, fw, 32, RED_F, RED, 1.8, 8, "6 4")
text(fx + 14, R2 + 293, "Data uji TIDAK dipakai untuk memilih model, fitur, atau hyperparameter.", 12.8, RED, "bold")

# ---------------------------------------------------------------- 5 & 6
R3 = 710
panel(40, R3, 700, 176, 5, "AGREGASI DAN STATISTIK", GRY)
lines(62, R3 + 66, ["RMSE, MAE, R² per fold dan pooled dari semua prediksi uji",
                    "Friedman + Wilcoxon/Holm (LOSO); Nadeau–Bengio/Holm (random CV)",
                    "Kendall τ antar skema; rasio gap = RMSE LOSO ÷ RMSE acak",
                    "CI bootstrap (holdout); jackknife dan bootstrap antar bentuk",
                    "Model saraf: rata-rata ± SD antar seed, bukan seed terbaik"], 13.2, INK, 22)
panel(760, R3, 700, 176, 6, "BUKTI YANG DISIMPAN DAN KLAIM", GRY)
lines(782, R3 + 66, ["results.csv, preds.csv, splits.json, meta.json (versi, perangkat, seed)",
                     "Tabel tuning: model, hyperparameter, rentang, nilai terpilih",
                     "report.md: setiap klaim menunjuk ke tabel atau gambar di sini",
                     "Log penggunaan AI + verifikasi manual sebelum dikutip",
                     "Rantai: gap → pertanyaan → kontribusi → bukti → klaim"], 13.2, INK, 22)

# ---------------------------------------------------------------- guards
text(40, 916, "Penjaga kebocoran, dicek sebelum hasil dipercaya (sanity_report.md)", 16, INK, "bold")
for i, (t1, t2) in enumerate([("Overlap bentuk latih–uji", "split acak: 100% baris uji punya 'saudara'; LOSO: 0%"),
                              ("Label diacak", "R² harus ≤ 0; nilai positif = ada bocor di pipeline"),
                              ("Duplikat dan praproses", "duplikat penuh = 0; scaler dan tuning hanya melihat data latih")]):
    xx = 40 + i * 480
    rect(xx, 930, 460, 80, RED_F, RED, 1.6, 8)
    text(xx + 16, 956, t1, 14, RED, "bold")
    text(xx + 16, 980, t2, 12.5, INK)
text(40, 1038, "Gambar ini menjelaskan prosedur; angka hasilnya ada di report.md dan tabel terkait.", 12.5, MUTE, "normal", "start", "italic")

defs = ('<defs><marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
        f'<path d="M 0 0 L 10 5 L 0 10 z" fill="{GRY}"/></marker></defs>')
svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{FONT}">'
       f'{defs}<rect width="{W}" height="{H}" fill="#ffffff"/>' + "".join(el) + "</svg>")
(OUT / "pipeline.svg").write_text(svg, encoding="utf-8")
if shutil.which("rsvg-convert"):
    subprocess.run(["rsvg-convert", "-w", "2000", str(OUT / "pipeline.svg"), "-o", str(OUT / "pipeline.png")], check=True)
print("ditulis:", OUT / "pipeline.svg")
