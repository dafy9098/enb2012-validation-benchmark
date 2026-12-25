#!/usr/bin/env python3
"""Bangun docs/04_hasil_final.md dari CSV hasil gabungan (angka dihitung dari berkas, bukan diketik).

    python make_doc04.py results/hasil_gabungan docs/04_hasil_final.md results/sanity_report.md

Urutan: merge_runs.py, make_tables.py, sensitivity.py, bias_decomposition.py, lalu skrip ini (butuh keluaran semuanya).
Kalimat tafsiran ditulis di skrip ini; bagian yang memuat angka diisi dari CSV dan beberapa pernyataan dijaga `assert`.
Skrip menolak menimpa berkas yang sudah ada kecuali ada argumen keempat `--timpa`, supaya hasil edit tangan
(bahasa yang sudah dihaluskan tim) tidak hilang tanpa sengaja.
"""
import hashlib, json, os, re, sys
import numpy as np, pandas as pd
from scipy.stats import kendalltau

if len(sys.argv) < 4:
    sys.exit(__doc__)
R = sys.argv[1]            # folder hasil_gabungan
OUT = sys.argv[2]
SANITY = sys.argv[3]
if os.path.exists(OUT) and "--timpa" not in sys.argv[4:]:
    sys.exit(f"{OUT} sudah ada; tambahkan --timpa untuk menimpa (edit tangan akan hilang) atau tulis ke nama lain.")
def f(x, d=3): return f"{x:.{d}f}".replace(".", ",").replace("-", "−")
def pv(x): return "< 0,001" if x < 0.001 else f(x, 3)
def pct(x, d=0): return f"{100*x:.{d}f}%".replace(".", ",")
def rc(b): return b.split()[0].replace("RC=", "")
def rcc(b): return "RC " + f(float(b.split()[0][3:]), 2)
def bn(b):  # "RC=0.9 H=7.0" -> "RC 0,90 (H 7,0)"
    r, h = b.split(); return f"RC {float(r[3:]):.2f}".replace(".", ",") + f" (H {float(h[2:]):.1f})".replace(".", ",")

S = pd.read_csv(f"{R}/summary.csv")
PO = S.pivot_table(index=["target", "model"], columns="scheme", values="pooled_rmse")
R2 = S.pivot_table(index=["target", "model"], columns="scheme", values="pooled_r2")
PS = pd.read_csv(f"{R}/per_shape_loso.csv")
FR = pd.read_csv(f"{R}/friedman.csv")
PW = pd.read_csv(f"{R}/pairwise.csv")
EF = pd.read_csv(f"{R}/efficiency.csv").set_index("model")
JK = pd.read_csv(f"{R}/sens_jackknife.csv")
BS = pd.read_csv(f"{R}/sens_bootstrap.csv")
BD = pd.read_csv(f"{R}/bias_decomposition.csv")
SD = pd.read_csv(f"{R}/seed_spread.csv")
HB = pd.read_csv(f"{R}/holdout_bootstrap_ci.csv")
SENS = open(f"{R}/sensitivity_report.md", encoding="utf-8").read()
REP = open(f"{R}/report.md", encoding="utf-8").read()
META = json.load(open(f"{R}/meta.json"))
NR = pd.read_csv(f"{R}/results.csv")
MODELS = ["xgb", "mlp", "rf", "svr", "ebm", "ridge", "linear"]
T = ("Y1", "Y2")
TN = {"Y1": "Y1 (beban pemanas)", "Y2": "Y2 (beban pendingin)"}

# ---------- angka kunci ----------
ratio = {(t, m): PO.loc[(t, m), "loso"] / PO.loc[(t, m), "randomcv"] for t in T for m in MODELS + ["dummy"]}
win_rcv = {t: min(MODELS, key=lambda m: PO.loc[(t, m), "randomcv"]) for t in T}
win_loso = {t: min(MODELS, key=lambda m: PO.loc[(t, m), "loso"]) for t in T}
tau = {}
for t in T:
    d = PO.loc[t].loc[MODELS]
    tau[t] = {"rl": kendalltau(d.randomcv, d.loso), "hl": kendalltau(d.holdout, d.loso), "hr": kendalltau(d.holdout, d.randomcv)}
fl = FR[FR.scheme == "loso"].set_index("target")
frc = FR[FR.scheme == "randomcv"].set_index("target")
lo = PW[PW.scheme == "loso"]; rcv = PW[PW.scheme == "randomcv"]
n_lo, n_lo_sig = len(lo), int((lo.p_holm < 0.05).sum())
n_rc, n_rc_sig = len(rcv), int((rcv.p_holm < 0.05).sum())
minp = lo.sort_values("p_holm").iloc[0]
rank_mean = {t: dict(kv.split("=") for kv in fl.loc[t, "mean_ranks"].split("; ")) for t in T}
rank_best = {t: fl.loc[t, "best_by_rank"] for t in T}

# jackknife: pemimpin berganti
jk_changes = {}
for t in T:
    sec = SENS.split(f"## {t}")[1].split("## Y2")[0] if t == "Y1" else SENS.split("## Y2")[1]
    m = re.search(r"Pemimpin berganti bila bentuk berikut dibuang: (.+)", sec)
    jk_changes[t] = [x.strip().rstrip(".") for x in m.group(1).split(";")] if m else []
import re as _re
def _nice(x):
    m = _re.match(r"RC=([\d.]+) H=([\d.]+) -> (\w+)", x)
    return f"RC {float(m.group(1)):.2f}".replace(".", ",") + f" (H {float(m.group(2)):.1f})".replace(".", ",") + f" → {m.group(3)}" if m else x
jk_changes = {t: [_nice(x) for x in v] for t, v in jk_changes.items()}
# selisih vs terbaik (bootstrap) dari sensitivity_report.md
diffs = {}
for t in T:
    sec = SENS.split(f"## {t}")[1].split("## Y2")[0] if t == "Y1" else SENS.split("## Y2")[1]
    blk = sec.split("| model | vs_terbaik")[1].split("\n\n")[0]
    for line in blk.splitlines()[2:]:
        c = [x.strip() for x in line.strip("|").split("|")]
        diffs[(t, c[0])] = (float(c[2]), float(c[3]), float(c[4]))
bs = BS.set_index(["target", "model"])
shape_rng = {}
for t in T:
    m = win_loso[t]; col = PS[PS.target == t].set_index("bentuk")[m]
    shape_rng[t] = (m, col.min(), col.idxmin(), col.max(), col.idxmax())
HARD = ["RC=0.79 H=7.0", "RC=0.82 H=7.0"]
share = {}
for t in T:
    d = PS[PS.target == t].set_index("bentuk")
    for m in MODELS + ["dummy"]:
        sq = d[m] ** 2; share[(t, m)] = sq[HARD].sum() / sq.sum()
bd = BD.set_index(["target", "model"])
# rata-rata target per bentuk (dari y_true LOSO)
P = pd.read_csv(f"{R}/preds.csv"); G = pd.read_csv(f"{R}/groups.csv")
L = P[(P.scheme == "loso") & (P.model == "dummy")]
gname = {r.group: f"RC={r.X1:g} H={r.X5:.1f}" for r in G.itertuples()}
lvl = {t: {gname[k]: v for k, v in L[L.target == t].groupby("fold").y_true.mean().items()} for t in T}
shapes_order = [gname[k] for k in sorted(G.group)]
shapes_order = sorted(shapes_order, key=lambda b: (-float(b.split()[1][2:]), -float(b.split()[0][3:])))

# ---- angka tambahan dan pemeriksaan bahwa kalimat teks benar ----
bias = {}
for t in T:
    for m in MODELS + ["dummy"]:
        d = P[(P.scheme == "loso") & (P.target == t) & (P.model == m)]
        for k, g in d.groupby("fold"):
            bias[(t, m, gname[k])] = float((g.y_pred - g.y_true).mean())
B82, B79, B76 = "RC=0.82 H=7.0", "RC=0.79 H=7.0", "RC=0.76 H=7.0"
assert all(bias[(t, m, B82)] > 0 and bias[(t, m, B79)] < 0 for t in T for m in MODELS), "tanda bias RC 0,82/0,79 tidak seperti yang ditulis"
b82 = {t: (min(bias[(t, m, B82)] for m in MODELS), max(bias[(t, m, B82)] for m in MODELS)) for t in T}
b79 = {t: (min(abs(bias[(t, m, B79)]) for m in MODELS), max(abs(bias[(t, m, B79)]) for m in MODELS)) for t in T}
dshift = {t: sorted((abs(bias[(t, "dummy", b)]), b) for b in shapes_order) for t in T}
assert all(dshift[t][0][1] == B82 for t in T), "RC 0,82 bukan bentuk dengan pergeseran dummy terkecil"
for t in T:
    d = PS[PS.target == t].set_index("bentuk")
    assert d.loc[HARD, MODELS].min().min() >= 5.0, "ada model < 5 pada RC 0,79/0,82"
    assert d.loc[B82, "dummy"] < d.loc[B82, MODELS].min(), "dummy tidak terbaik pada RC 0,82"
assert all({m for m in sorted(MODELS, key=lambda m: -ratio[(t, m)])[:3]} == {"xgb", "mlp", "rf"} for t in T), "tiga rasio terbesar bukan xgb, mlp, rf"
d1 = PS[PS.target == "Y1"].set_index("bentuk")
mlp76 = d1.loc[B76, "mlp"] ** 2 / (d1["mlp"] ** 2).sum()
# overlap bentuk (sanity_report.md §1)
san = {}
for line in open(SANITY, encoding="utf-8"):
    c = [x.strip() for x in line.strip().strip("|").split("|")]
    if len(c) == 5 and (c[0].startswith("holdout") or c[0].startswith("10-fold") or c[0].startswith("LOSO")):
        san[c[0].split()[0]] = (float(c[3]), float(c[4]))
assert set(san) == {"holdout", "10-fold", "LOSO"}, san
# tepi rentang pencarian (report.md §10)
sec10 = REP.split("## 10.")[1].split("## 11.")[0]
edge = []
for line in sec10.splitlines():
    c = [x.strip() for x in line.strip("|").split("|")]
    if len(c) == 7 and c[-1] == "ya":
        edge.append((c[0], c[1], c[2], c[4], c[5]))
# efisiensi
tune = EF.tuning_s
# jumlah baris
n_rows = len(NR); sch_cnt = NR.groupby("scheme").size()
env = {k: META.get(k) for k in ("python", "platform", "cpu_count", "sklearn", "numpy", "pandas", "xgboost", "interpret", "torch")}
a = META["args"]

def order_by(t, col): return sorted(MODELS, key=lambda m: PO.loc[(t, m), col])

L_ = []
w = L_.append
w("# 04. Hasil final dan penerapan aturan keputusan")
w("")
w("**Status:** draf 19 Des 2026, dibuat dengan bantuan AI. Edit bahasanya dan verifikasi setiap angka ke `results/hasil_gabungan/` sebelum masuk laporan (aturan dosen). Setiap tabel menyebut berkas sumbernya.")
w("")
w(f"**Isi.** Hasil gabungan semua run (Run A, B1, P1 sampai P4): {n_rows} baris hasil ({sch_cnt['holdout']} holdout, {sch_cnt['loso']} LOSO, {sch_cnt['randomcv']} randomcv), 8 model, dua target, 0 error. "
  "Aturan keputusan di `01` §3.2 ditulis 15 Des 2026, setelah Run A dan B1 terlihat dan sebelum hasil RF, MLP, dan EBM terlihat. Aturan itu diterapkan apa adanya di §2. Analisis yang dibuat setelah hasil terlihat dipisahkan di §3 dan tidak boleh disebut pra-spesifikasi.")
w("")
w("---")
w("")
w("## 1. Hasil utama: RMSE pooled per skema")
w("")
w("Sumber: `summary.csv` dan `generalization_gap.csv`. Pooled RMSE = semua prediksi out-of-fold digabung (untuk randomcv: dihitung per pengulangan, lalu dirata-rata atas 3 pengulangan; dicek ulang dari `preds.csv`). Gap = LOSO ÷ randomcv. Tebal = terendah di kolom itu (tanpa dummy). Baris diurutkan dari RMSE randomcv terkecil.")
w("")
for t in T:
    w(f"**{TN[t]}**"); w("")
    w("| model | holdout | randomcv | LOSO | LOSO ÷ randomcv | R² pooled randomcv → LOSO |")
    w("|---|---|---|---|---|---|")
    bo = {c: min(MODELS, key=lambda m: PO.loc[(t, m), c]) for c in ("holdout", "randomcv", "loso")}
    for m in order_by(t, "randomcv") + ["dummy"]:
        cells = []
        for c in ("holdout", "randomcv", "loso"):
            s = f(PO.loc[(t, m), c]); cells.append(f"**{s}**" if bo[c] == m else s)
        w(f"| {m} | {cells[0]} | {cells[1]} | {cells[2]} | {f(ratio[(t, m)], 2)} | {f(R2.loc[(t, m), 'randomcv'], 3)} → {f(R2.loc[(t, m), 'loso'], 3)} |")
    w("")
w("Gambar: `figures/fig1_randomcv_vs_loso.png` (RMSE randomcv → LOSO per model, skala log), `figures/fig2_peringkat.png` (peringkat), `figures/fig3_rmse_per_bentuk.png` (RMSE per bentuk yang ditahan).")
w("")
w("---")
w("")
w("## 2. Aturan keputusan `01` §3.2 diterapkan")
w("")
w("| Hipotesis | Aturan | Hasil | Boleh ditulis |")
w("|---|---|---|---|")
w(f"| H1 | Model dengan RMSE randomcv terendah punya LOSO ÷ randomcv ≥ 3 di kedua target | {win_rcv['Y1']}: {f(ratio[('Y1', win_rcv['Y1'])],1)} (Y1) dan {f(ratio[('Y2', win_rcv['Y2'])],2)} (Y2) | **Terpenuhi.** Pada ENB2012, skor split acak bukan indikator performa pada bentuk bangunan baru. |")
w(f"| H2 | Pemenang randomcv ≠ pemenang LOSO **dan** Kendall τ(randomcv, LOSO, tanpa dummy) < 0,5 di kedua target | Pemenang randomcv: {win_rcv['Y1']}. Pemenang LOSO: {win_loso['Y1']} (Y1) dan {win_loso['Y2']} (Y2). τ = {f(tau['Y1']['rl'][0],2)} (Y1) dan {f(tau['Y2']['rl'][0],2)} (Y2) | **Terpenuhi.** Peringkat model berubah. Jangan tulis \"terbalik\". |")
w(f"| H3 | \"A lebih baik dari B\" hanya bila Wilcoxon/Holm p < 0,05 | {n_lo_sig} dari {n_lo} pasangan signifikan. Friedman LOSO: p = {f(fl.loc['Y1','p_value'])} (Y1), {f(fl.loc['Y2','p_value'])} (Y2) | **Tidak ada pemenang.** Pada LOSO model tidak dapat dibedakan pada 12 bentuk. |")
w(f"| H4 | Sebut galat LOSO terbaik dan kisaran antar-bentuk; tanpa klaim superioritas bila CI bootstrap tumpang tindih | {shape_rng['Y1'][0]} Y1 {f(PO.loc[('Y1', shape_rng['Y1'][0]), 'loso'])}; {shape_rng['Y2'][0]} Y2 {f(PO.loc[('Y2', shape_rng['Y2'][0]), 'loso'])}; sekitar {pct(bs.loc[('Y1', win_loso['Y1']), 'rasio_ke_dummy'])} dan {pct(bs.loc[('Y2', win_loso['Y2']), 'rasio_ke_dummy'])} dari galat dummy; CI model teratas tumpang tindih | **Terpenuhi sebagai laporan galat**, tanpa klaim model terbaik. |")
w(f"| H5 | \"Didominasi beberapa bentuk\" bila pemimpin berganti pada jackknife atau CI antar-bentuk sangat lebar | Pemimpin berganti pada {len(jk_changes['Y1'])} dari 12 pembuangan bentuk (Y1) dan {len(jk_changes['Y2'])} dari 12 (Y2); CI lebar (§2.5) | **Terpenuhi.** Galat LOSO didominasi beberapa bentuk. Mekanisme tetap hipotesis. |")
w("")
# H1
w("### 2.1 H1: skor split acak vs bentuk baru")
w("")
w(f"Model dengan RMSE randomcv terendah adalah {win_rcv['Y1']} untuk Y1 ({f(PO.loc[('Y1', win_rcv['Y1']), 'randomcv'])}) dan {win_rcv['Y2']} untuk Y2 ({f(PO.loc[('Y2', win_rcv['Y2']), 'randomcv'])}). "
  f"RMSE-nya naik {f(ratio[('Y1', win_rcv['Y1'])],1)} kali (Y1) dan {f(ratio[('Y2', win_rcv['Y2'])],2)} kali (Y2) pada LOSO, jauh di atas ambang 3. "
  f"Ketujuh model non-dummy mengalami kenaikan ({f(min(ratio[(t,m)] for t in T for m in MODELS),2)} sampai {f(max(ratio[(t,m)] for t in T for m in MODELS),1)} kali); "
  f"model linear paling kecil (ridge {f(ratio[('Y1','ridge')],2)} dan {f(ratio[('Y2','ridge')],2)}), sedangkan model dengan galat randomcv terendah (xgb, mlp, rf) cenderung paling besar. Dummy hampir tidak berubah ({f(ratio[('Y1','dummy')],2)}), sebagaimana mestinya.")
w("")
w("Jangan tulis bahwa split acak \"salah\". Ia menjawab pertanyaan lain: seberapa baik model menginterpolasi di antara variasi bentuk yang sudah pernah terlihat.")
w("")
# H2
w("### 2.2 H2: peringkat berubah")
w("")
w(f"Pemenang randomcv adalah {win_rcv['Y1']} di kedua target. Menurut RMSE pooled, pemenang LOSO adalah {win_loso['Y1']} (Y1) dan {win_loso['Y2']} (Y2); menurut rata-rata peringkat Friedman, {rank_best['Y1']} (Y1) dan {rank_best['Y2']} (Y2). Pemenang LOSO berbeda dari xgb dengan kedua metrik, tetapi pemenang Y2 bergantung metrik, jadi tulis metrik yang dipakai. "
  f"Kendall τ antara peringkat randomcv dan LOSO, tujuh model tanpa dummy, dihitung dari RMSE pooled pada presisi penuh: Y1 = {f(tau['Y1']['rl'][0],2)} (p = {f(tau['Y1']['rl'][1],2)}), Y2 = {f(tau['Y2']['rl'][0],2)} (p = {f(tau['Y2']['rl'][1],2)}). Keduanya di bawah 0,5, jadi H2 terpenuhi.")
w("")
w(f"Kata \"terbalik\" tidak didukung: τ sekitar −0,33 dengan p ≈ {f(tau['Y1']['rl'][1],2)} tidak berbeda nyata dari 0 pada tujuh model. Tulis \"peringkat berubah\". `rank_agreement.csv` memakai delapan model termasuk dummy (τ = −0,07 dan 0,00); aturan §3.2 menyebut \"tanpa dummy\", jadi pakai angka di atas.")
w("")
# H3
w("### 2.3 H3: tidak ada model yang terbukti lebih baik pada LOSO")
w("")
w(f"Uji Friedman pada LOSO (tujuh model, 12 bentuk sebagai blok): Y1 p = {f(fl.loc['Y1','p_value'])}, Y2 p = {f(fl.loc['Y2','p_value'])}. "
  f"Uji berpasangan Wilcoxon dengan koreksi Holm: {n_lo_sig} dari {n_lo} pasangan (21 per target) signifikan. P Holm terkecil adalah {f(minp.p_holm)} ({minp.model_a} vs {minp.model_b}, {minp.target}). "
  "Rata-rata peringkat LOSO (1 = terbaik): "
  + "; ".join(f"{t}: " + ", ".join(f"{m} {f(float(v),2)}" for m, v in rank_mean[t].items()) for t in T) + ".")
w("")
w(f"Pada randomcv keadaannya berbeda: Friedman p {pv(max(frc.loc['Y1','p_value'], frc.loc['Y2','p_value']))} pada kedua target, dan {n_rc_sig} dari {n_rc} pasangan signifikan. Laporan menandai uji randomcv sebagai **indikatif** karena fold tumpang tindih (Nadeau–Bengio mengoreksi sebagian saja).")
w("")
w("Klaim yang aman: \"Pada LOSO, perbedaan antar model tidak dapat dibedakan dengan 12 bentuk.\" Jangan tulis bahwa svr, ridge, atau ebm lebih baik dari xgb, rf, atau mlp sebagai kesimpulan. "
  "Dengan 12 blok, uji Wilcoxon hanya bisa mendeteksi selisih yang konsisten di hampir semua bentuk, dan Holm atas 21 pasangan memperberat itu; \"tidak signifikan\" di sini berarti \"tidak cukup bukti\", bukan \"sama\".")
w("")
w("Petunjuk arah, eksploratif (bukan klaim): bootstrap antar-bentuk menghasilkan CI selisih RMSE pooled terhadap model terbaik yang tidak mencakup 0 untuk "
  + "; ".join(f"{t}: " + ", ".join(f"{m} [{f(diffs[(t,m)][1],2)}; {f(diffs[(t,m)][2],2)}]" for m in MODELS if (t, m) in diffs and diffs[(t, m)][1] > 0) for t in T)
  + ". Interval ini tidak dikoreksi untuk banyak perbandingan dan membandingkan terhadap model yang dipilih karena paling bagus pada sampel yang sama, jadi condong menjauhi 0. Pakai sebagai arah, bukan bukti.")
w("")
# H4
w("### 2.4 H4: galat yang wajar pada bentuk baru, dan biayanya")
w("")
w("| target | model terendah (pooled RMSE LOSO) | pooled RMSE | CI 95% bootstrap antar-bentuk | rasio ke dummy | RMSE per bentuk (min – maks) |")
w("|---|---|---|---|---|---|")
for t in T:
    m, mn, bmn, mx, bmx = shape_rng[t]
    w(f"| {t} | {m} | {f(PO.loc[(t, m), 'loso'])} | {f(bs.loc[(t, m), 'ci95_low'],2)} – {f(bs.loc[(t, m), 'ci95_high'],2)} | {f(bs.loc[(t, m), 'rasio_ke_dummy'])} | {f(mn,2)} ({rcc(bmn)}) – {f(mx,2)} ({rcc(bmx)}) |")
w("")
w("Sumber: `summary.csv`, `sens_bootstrap.csv`, `per_shape_loso.csv`. Galat terbaik pada bentuk baru sekitar 40% dari galat prediksi-rata-rata (draf klaim di `01` §3 menulis \"sepertiga\"; itu keliru, lihat §5). "
  "CI model teratas tumpang tindih (Y1: " + ", ".join(f"{m} {f(bs.loc[('Y1', m), 'ci95_low'],2)}–{f(bs.loc[('Y1', m), 'ci95_high'],2)}" for m in ("svr", "ridge", "ebm")) + "; Y2: " + ", ".join(f"{m} {f(bs.loc[('Y2', m), 'ci95_low'],2)}–{f(bs.loc[('Y2', m), 'ci95_high'],2)}" for m in ("ebm", "svr", "ridge")) + "), jadi tidak ada klaim superioritas.")
w("")
w(f"Biaya: median waktu tuning per tugas di Kaggle (4 core, `tuning_s` di `efficiency.csv`): " + ", ".join(f"{m} {f(tune[m],1)} s" for m in ("ebm", "mlp", "rf", "xgb", "svr", "ridge")) + f". EBM sekitar {f(tune['ebm']/tune['svr'],0)} kali lebih lama dari SVR untuk dituning, dan pada LOSO tidak dapat dibedakan darinya. Angka waktu kasar karena EBM berjalan dengan `n_jobs=1` per model dan tugas dibagi ke 4 proses.")
w("")
# H5
w("### 2.5 H5: dominasi beberapa bentuk, dan stabilitas peringkat")
w("")
w("Sumber: `sensitivity_report.md`, `sens_jackknife.csv`, `sens_bootstrap.csv`, `per_shape_loso.csv`.")
w("")
w(f"- **Jackknife (buang satu bentuk).** Y1: pemimpin ({win_loso['Y1']}) berganti pada {len(jk_changes['Y1'])} dari 12 pembuangan ({'; '.join(jk_changes['Y1'])}). Y2: pemimpin ({win_loso['Y2']}) berganti pada {len(jk_changes['Y2'])} dari 12 ({'; '.join(jk_changes['Y2'])}).")
w(f"- **Bootstrap antar-bentuk.** Peluang menjadi yang terbaik: {win_loso['Y1']} {f(bs.loc[('Y1', win_loso['Y1']), 'p_terbaik'],2)} (Y1), {win_loso['Y2']} {f(bs.loc[('Y2', win_loso['Y2']), 'p_terbaik'],2)} (Y2). Lebar CI 95% pooled RMSE model terbaik: {f(bs.loc[('Y1', win_loso['Y1']), 'ci95_high']-bs.loc[('Y1', win_loso['Y1']), 'ci95_low'],1)} (Y1) dan {f(bs.loc[('Y2', win_loso['Y2']), 'ci95_high']-bs.loc[('Y2', win_loso['Y2']), 'ci95_low'],1)} (Y2), yaitu {pct((bs.loc[('Y1', win_loso['Y1']), 'ci95_high']-bs.loc[('Y1', win_loso['Y1']), 'ci95_low'])/bs.loc[('Y1', win_loso['Y1']), 'rmse_pooled'])} dan {pct((bs.loc[('Y2', win_loso['Y2']), 'ci95_high']-bs.loc[('Y2', win_loso['Y2']), 'ci95_low'])/bs.loc[('Y2', win_loso['Y2']), 'rmse_pooled'])} dari nilai RMSE-nya.")
w("- **Konsentrasi galat.** Tabel di bawah memperlihatkan bagian galat kuadrat LOSO yang berasal dari dua bentuk saja, RC 0,79 dan RC 0,82 (keduanya H 7,0). Bila galat tersebar rata, bagian dua bentuk itu 16,7%.")
w("")
w("| model | Y1 | Y2 |")
w("|---|---|---|")
for m in sorted(MODELS + ["dummy"], key=lambda m: -share[("Y1", m)]):
    w(f"| {m} | {pct(share[('Y1', m)])} | {pct(share[('Y2', m)])} |")
w("")
w("Kesimpulan H5 yang boleh ditulis: galat LOSO didominasi oleh beberapa bentuk dan peringkat model di LOSO sensitif terhadap pelepasan bentuk tertentu. Mekanismenya (mis. \"pohon tidak bisa mengekstrapolasi\") hanya boleh ditulis sebagai hipotesis; lihat §3.")
w("")
w("---")
w("")
w("## 3. Analisis eksploratif pasca-hoc")
w("")
w("Bagian ini dibuat **setelah** hasil utama terlihat. Jangan sajikan sebagai pengujian hipotesis yang ditetapkan di muka.")
w("")
w("### 3.1 Galat LOSO hampir seluruhnya berupa pergeseran tingkat satu bentuk")
w("")
w("Untuk satu model, satu target, dan satu bentuk yang ditahan (64 baris), MSE = bias² + varians di dalam bentuk. Karena 12 bentuk sama besar, RMSE pooled² = rata-rata MSE antar bentuk. Sumber: `bias_decomposition.csv` (dihitung dari `preds.csv`, dicocokkan ke `summary.csv`).")
w("")
w("| model | Y1: RMSE pooled | Y1: bagian galat² berupa pergeseran tingkat | Y1: RMSE di dalam bentuk | Y2: RMSE pooled | Y2: bagian pergeseran tingkat | Y2: RMSE di dalam bentuk |")
w("|---|---|---|---|---|---|---|")
for m in sorted(MODELS, key=lambda m: bd.loc[('Y1', m), 'rmse_pooled']) + ["dummy"]:
    c = [f(bd.loc[(t, m), 'rmse_pooled']) for t in T]; s = [pct(bd.loc[(t, m), 'bagian_offset'], 1) for t in T]; d = [f(bd.loc[(t, m), 'rmse_dalam_bentuk']) for t in T]
    w(f"| {m} | {c[0]} | {s[0]} | {d[0]} | {c[1]} | {s[1]} | {d[1]} |")
nd = bd.drop(index="dummy", level=1)
w("")
w(f"Untuk model non-dummy, {pct(nd.bagian_offset.min(),0)} sampai {pct(nd.bagian_offset.max(),1)} galat kuadrat LOSO adalah pergeseran tingkat seluruh bentuk, dan galat di dalam bentuk hanya {f(nd.rmse_dalam_bentuk.min(),2)} sampai {f(nd.rmse_dalam_bentuk.max(),2)}. "
  "Jadi yang gagal dipindahkan ke bentuk baru adalah tingkat beban tiap bentuk, bukan efek fitur lain di dalam bentuk (orientasi, luas kaca, distribusi kaca).")
w("")
w(f"Cara membacanya dengan hati-hati: ini dekomposisi aljabar galat, bukan penjelasan sebab. Pada split acak, baris satu bentuk muncul di latih dan uji (`sanity_report.md` §1: {pct(san['holdout'][0]/100)} baris uji punya baris dari bentuk yang sama di data latih, median {f(san['holdout'][1],0)} sampai {f(san['10-fold'][1],0)} baris; pada LOSO {pct(san['LOSO'][0]/100)}); X1 sampai X5 konstan dalam satu bentuk sehingga mengenali bentuk sama dengan mengetahui tingkatnya. Itu **hipotesis** yang konsisten dengan tabel ini untuk gap H1, tetapi belum diuji langsung (mis. dengan membuang X1 sampai X5 atau membangun split yang menahan sebagian variasi dalam bentuk).")
w("")
w("Rata-rata beban tiap bentuk (dari `y_true` di `preds.csv`) menunjukkan hubungan RC terhadap tingkat tidak monoton:")
w("")
w("| bentuk | " + " | ".join(bn(b) for b in shapes_order) + " |")
w("|---|" + "---|" * len(shapes_order))
for t in T:
    w(f"| rata-rata {t} | " + " | ".join(f(lvl[t][b], 1) for b in shapes_order) + " |")
w("")
w("RC 0,82 (rata-rata Y1 " + f(lvl['Y1']['RC=0.82 H=7.0'], 1) + ") lebih rendah dari kedua tetangganya di H 7,0, RC 0,79 (" + f(lvl['Y1']['RC=0.79 H=7.0'], 1) + ") dan RC 0,86 (" + f(lvl['Y1']['RC=0.86 H=7.0'], 1)
  + f"). Semua model non-dummy menaksir RC 0,82 terlalu tinggi (bias rata-rata +{f(b82['Y1'][0],1)} sampai +{f(b82['Y1'][1],1)} pada Y1, +{f(b82['Y2'][0],1)} sampai +{f(b82['Y2'][1],1)} pada Y2) dan RC 0,79 terlalu rendah (−{f(b79['Y1'][0],1)} sampai −{f(b79['Y1'][1],1)} pada Y1, −{f(b79['Y2'][0],1)} sampai −{f(b79['Y2'][1],1)} pada Y2). "
  f"Pada RC 0,82 dummy lebih baik dari semua model: rata-rata bentuk itu hanya {f(dshift['Y1'][0][0],1)} dari rata-rata data latih pada Y1, yang terkecil dari 12 bentuk (berikutnya {f(dshift['Y1'][1][0],1)}), sedangkan model yang mempelajari tren dari bentuk lain meleset lebih jauh. "
  "Karena RC 0,82 terletak **di antara** bentuk lain pada sumbu RC, penjelasan \"ekstrapolasi\" saja tidak cukup; dugaan yang lebih dekat ke data adalah 12 bentuk hanya memberi 12 titik tingkat dan fungsinya tidak mulus. Ini tetap hipotesis.")
w("")
w("### 3.2 Holdout tunggal tidak memperlihatkan masalahnya")
w("")
w(f"Kendall τ antar skema, tujuh model tanpa dummy, dari RMSE pooled: holdout vs randomcv = {f(tau['Y1']['hr'][0],2)} (Y1) dan {f(tau['Y2']['hr'][0],2)} (Y2); holdout vs LOSO = {f(tau['Y1']['hl'][0],2)} dan {f(tau['Y2']['hl'][0],2)} (p = {f(tau['Y1']['hl'][1],2)}); randomcv vs LOSO = {f(tau['Y1']['rl'][0],2)} dan {f(tau['Y2']['rl'][0],2)}. "
  "Satu split acak 80:20 mengurutkan model hampir sama seperti 30 fold acak, jadi pergeseran peringkat baru terlihat bila validasi menahan seluruh bentuk. Dengan tujuh model, p-value τ kasar.")
w("")
w("### 3.3 Bentuk yang sulit")
w("")
w("`figures/fig3_rmse_per_bentuk.png` memuat RMSE tiap bentuk yang ditahan. Semua model non-dummy punya RMSE ≥ 5 pada RC 0,79 dan RC 0,82 (H 7,0), untuk kedua target. Bentuk lain yang sulit bergantung model: RC 0,76 (H 7,0) kecil untuk ebm dan ridge "
  f"(Y1 {f(d1.loc[B76,'ebm'],2)} dan {f(d1.loc[B76,'ridge'],2)}) tetapi besar untuk xgb dan mlp ({f(d1.loc[B76,'xgb'],2)} dan {f(d1.loc[B76,'mlp'],2)}); RC 0,74 (H 3,5) besar untuk rf ({f(d1.loc['RC=0.74 H=3.5','rf'],2)}) dan sedang untuk xgb ({f(d1.loc['RC=0.74 H=3.5','xgb'],2)}).")
w("")
w("### 3.4 MLP")
w("")
sdm = SD[(SD.scheme == "loso") & (SD.target == "Y1")].iloc[0]
w(f"Pada LOSO Y1, MLP punya RMSE pooled {f(PO.loc[('Y1','mlp'),'loso'])}, lebih buruk dari prediksi rata-rata (rasio {f(bs.loc[('Y1','mlp'),'rasio_ke_dummy'],2)}); RC 0,76 saja ({f(d1.loc[B76,'mlp'],1)}) menyumbang {pct(mlp76)} galat kuadratnya. "
  f"Sebaran antar seed besar: pada RMSE rata-rata fold LOSO Y1, SD antar lima seed {f(sdm.sd_antar_seed,2)} (min {f(sdm.min_seed,2)}, maks {f(sdm.max_seed,2)}; `seed_spread.csv`). Model akhir adalah ensembel lima seed; tuning hanya memakai satu seed.")
w("")
w("---")
w("")
w("## 4. Keterbatasan")
w("")
w("1. **Hanya 12 bentuk.** Ukuran sampel efektif untuk \"bentuk baru\" adalah 12, bukan 768. ENB2012 adalah data simulasi (Ecotect) dengan desain diskret: 12 bentuk × 64 variasi. Hasil tidak otomatis berlaku untuk bangunan nyata.")
w("2. **Anggaran tuning kecil dan sama** untuk semua model (20 percobaan acak × 5 fold dalam). Rentang pencarian menyentuh tepi pada beberapa hyperparameter dan belum diperlebar (daftar di bawah). Pengaruhnya pada peringkat tidak diketahui; bila diperlebar, laporkan kedua versi.")
for m, p_, r_, lo_, hi_ in edge:
    w(f"   - {m} `{p_}` (rentang {r_}): {f(float(lo_),1)}% di tepi bawah, {f(float(hi_),1)}% di tepi atas.")
w("3. **Uji statistik.** Pada LOSO hanya ada 12 blok, jadi daya Wilcoxon rendah. Pada randomcv fold tumpang tindih, jadi p-value Nadeau–Bengio bersifat indikatif.")
w("4. **Satu seed** untuk split dan pencarian (seed 42). Variasi antar seed split tidak dikuantifikasi; yang dikuantifikasi hanya seed model MLP.")
w("5. **Pilihan model.** EBM dijalankan tanpa interaksi (`interactions=0`); `ebm_ga2m` tidak dijalankan. Early stopping MLP memakai 15% baris acak dari data latih sebagai validasi; pada LOSO baris itu berasal dari bentuk yang sama dengan baris latih lainnya, jadi early stopping tidak mengukur generalisasi ke bentuk baru (ia hanya menentukan kapan pelatihan berhenti).")
w(f"6. **Metrik pemenang.** \"Terbaik pada LOSO\" bergantung metrik: menurut pooled RMSE {win_loso['Y1']} (Y1) dan {win_loso['Y2']} (Y2); menurut rata-rata peringkat Friedman {rank_best['Y1']} di kedua target. Sebut metrik yang dipakai.")
w("7. **Linear vs ridge** hampir identik pada randomcv (selisih RMSE pooled < 0,001); urutan keduanya di sana tidak bermakna.")
w("8. **Mesin.** Semua run dijalankan di Kaggle. Versi library tercatat sama pada Run A, B1, dan keluaran gabungan P1–P4; versi tiap run P1–P4 tidak diperiksa satu per satu (§6). Reproduksi di mesin atau versi lain belum diuji; selisih numerik kecil mungkin muncul.")
w("9. **XAI embedded vs post-hoc tidak diuji.** Benchmark hanya memakai EBM sebagai model prediksi. Tulis sebagai pekerjaan lanjutan.")
w("")
w("---")
w("")
w("## 5. Koreksi terhadap draf sebelumnya")
w("")
w("- `01` §3, draf klaim H4: \"galat terbaik sekitar X (sepertiga baseline)\". Yang benar sekitar 40% (rasio ke dummy " + f"{f(bs.loc[('Y1', win_loso['Y1']), 'rasio_ke_dummy'],3)} untuk Y1 dan {f(bs.loc[('Y2', win_loso['Y2']), 'rasio_ke_dummy'],3)} untuk Y2).")
w("- `01` §3.1 (bukti sementara) memuat sel \"(B2)\" untuk rf dan mlp di randomcv dan τ untuk empat model. Tabel §1 di atas menggantikannya; τ tujuh model adalah −0,33 di kedua target.")
w("- Pada analisis awal hanya P1–P4, τ Y2 tertulis −0,29. Itu berasal dari RMSE pooled yang dibulatkan ke tiga desimal sehingga linear dan ridge seri (3,205). Pada presisi penuh τ = −0,33 untuk Y1 dan Y2. Keputusan H2 tidak berubah.")
w("- Perkiraan waktu EBM di notebook (P3 sekitar 10 menit, P4 20–30 menit) terlalu rendah. Dari durasi tugas yang tercatat di `results.csv`: P3 sekitar 30 menit dan P4 sekitar 75 menit (jumlah durasi tugas ÷ 4 core). Teks sel 0 di `notebooks/presets/` sudah dikoreksi; sel kode sama dengan versi notebook yang dikirim ke tim sebelum run.")
w("- `01` §2 mencatat bahwa semua model kalah dari dummy pada RC 0,82. Itu benar; konteksnya di §3.1: dummy paling dekat ke rata-rata bentuk itu, jadi \"kalah dari dummy\" di sana tidak berarti model gagal secara umum.")
w("")
w("---")
w("")
w("## 6. Lingkungan dan reproduksi")
w("")
w("Dicatat di `meta.json`. Versi dan perangkat identik pada run A, B1, dan keluaran gabungan P1–P4 (`meta.json` gabungan menyalin meta P1). Untuk P2, P3, P4 hanya pengaturan (`n_iter`, `inner`, `final_seeds`, `seed`, `seed_split`, `k`, `repeats`) yang dicocokkan otomatis oleh sel gabung; versi library tiap run P itu tidak diperiksa satu per satu karena hanya keluaran gabungan P5 yang diunduh. Ringkasan lengkap: `tables/reproducibility.md`.")
w("")
w("| item | nilai |")
w("|---|---|")
for k in ("python", "platform", "cpu_count", "sklearn", "numpy", "pandas", "xgboost", "interpret"):
    w(f"| {k} | {env[k]} |")
w(f"| torch | {env['torch']} (terpasang, tidak dipakai model yang dijalankan) |")
w(f"| scipy, matplotlib | tidak dicatat di `meta.json`; tidak memengaruhi model, hanya analisis dan gambar |")
w(f"| pengaturan | `n_iter`={a['n_iter']}, `inner`={a['inner']}, `k`={a['k']}, `repeats`={a['repeats']}, `final_seeds`={a['final_seeds']}, `seed`={a['seed']}, `seed_split`={a['seed_split']}, `n_jobs`={a['n_jobs']} |")
w("")
w("| run | notebook | OUT | model | skema |")
w("|---|---|---|---|---|")
w("| A | `enb_benchmark_kaggle.ipynb` (versi awal, `benchmark.py` lama) | `hasil_a` | dummy, linear, ridge, svr, rf, xgb, mlp | holdout, loso |")
w("| B1 | `enb_benchmark_kaggle.ipynb` (versi awal, `benchmark.py` lama) | `hasil_b1` | dummy, linear, ridge, svr, xgb | randomcv |")
w("| P1 | `P1_rf_randomcv` | `hasil_b2_rf` | dummy, rf | randomcv |")
w("| P2 | `P2_mlp_randomcv` | `hasil_b2_mlp` | dummy, mlp | randomcv |")
w("| P3 | `P3_ebm_holdout_loso` | `hasil_c1` | dummy, ebm | holdout, loso |")
w("| P4 | `P4_ebm_randomcv` | `hasil_c2` | dummy, ebm | randomcv |")
w("| P5 | `P5_gabung_laporan` | `hasil_gabungan` (gabungan P1–P4) | - | - |")
w("")
# versi kode: Run A/B1 vs repo (dihitung dari berkas, bila ada)
_here = os.path.dirname(os.path.abspath(__file__))
_prov = os.path.join(os.path.dirname(os.path.abspath(R)), "provenance", "benchmark_runA_B1.py")
_new = os.path.join(_here, "benchmark.py")
if os.path.exists(_prov) and os.path.exists(_new):
    _b_old, _b_new = open(_prov, "rb").read(), open(_new, "rb").read()
    w(f"Versi kode. Run A dan B1 memakai `benchmark.py` versi awal (sha256 `{hashlib.sha256(_b_old).hexdigest()[:12]}`, {len(_b_old)} byte; salinannya ada di `results/provenance/benchmark_runA_B1.py`, byte-identik antara A dan B1). Notebook P1 sampai P4 memuat `benchmark.py` versi repo ini (sha256 `{hashlib.sha256(_b_new).hexdigest()[:12]}`, {len(_b_new)} byte). Selisihnya (`results/provenance/benchmark_diff_runA_B1_vs_repo.diff`) hanya penambahan: `--resume` yang menolak pengaturan berbeda, `--max-minutes`, dan `status.json`. Model, ruang pencarian, skor, dan CV tidak berubah. Folder keluaran P1 sampai P4 tidak menyimpan salinan skripnya, jadi versi yang berjalan di Kaggle untuk P1 sampai P4 disimpulkan dari notebook, bukan dari berkas keluaran.")
    w("")
w("Jumlah baris yang diamati: Run A 182, B1 300, gabungan P1–P4 292 (60 rf, 60 mlp, 86 ebm, 86 dummy); keluaran P5 disalin ke `results/hasil_p1p4`. Penggabungan akhir (688 baris) dijalankan di luar Kaggle oleh `merge_runs.py` dengan sel gabung yang sama seperti notebook P5, atas `hasil_a`, `hasil_b1`, dan `hasil_p1p4`. 86 baris dummy ganda dibuang (yang pertama dipertahankan). Baris ganda itu dibandingkan satu per satu: RMSE, MAE, dan R² dummy pada 86 fold yang ada di dua folder identik (selisih 0), prediksinya berbeda paling banyak 4e-15, dan indeks latih/uji 43 split (1 holdout, 12 LOSO, 30 randomcv) identik antara Run A atau B1 dan gabungan P1–P4. Jadi pembagian data (seed 42) sama lintas sesi Kaggle. Pemeriksaan ini dan pemeriksaan hasil gabungan lainnya ada di `verify_results.py`; keluarannya tersimpan di `results/verifikasi_gabungan.txt`.")
w("")
w("**Data:** `ENB2012_data.csv` (UCI id 242). SHA-256 berkas dan sumbernya: **[ISI oleh tim: `sha256sum ENB2012_data.csv` (Linux, Mac) atau `Get-FileHash ENB2012_data.csv -Algorithm SHA256` (Windows PowerShell)]**. Sidik jari dari `y_true`: lihat `02` §6.")
w("")
w("**Perintah:**")
w("")
w("```")
w("python merge_runs.py results                                   # menggabung results/hasil_a, hasil_b1, hasil_p1p4 -> results/hasil_gabungan + report.md")
w("python verify_results.py results                                # pemeriksaan independen dari preds.csv; keluar kode 1 bila ada yang gagal")
w("python make_tables.py --results results/hasil_gabungan --runs results --out tables")
w("python sensitivity.py results/hasil_gabungan --boot 5000")
w("python bias_decomposition.py results/hasil_gabungan")
w("python make_figures.py --results results/hasil_gabungan --out figures")
w("```")
w("")
w("---")
w("")
w("## 7. Yang masih harus dikerjakan tim")
w("")
w("1. Baca PDF sumber yang akan dikutip (lihat `01` §4 dan `03_search_log.md`). Jangan mengutip klaim Al-Azazi/Sci Rep. Cek klaim Ansar & Ashraf di PDF.")
w("2. Isi semua **[ISI]** yang tersisa di `02` (hash data, siapa memverifikasi, tanggal protokol).")
w("3. Ubah bahasa dokumen ini dan `01`/`02` dengan suara sendiri; angka tetap dicocokkan ke `results/hasil_gabungan/`.")
w("4. Catat penggunaan AI di `02` §8.1 (sudah ada baris untuk pekerjaan 16–19 Des).")
w("5. Commit ke GitHub. Tanggal commit `01` menentukan apa yang boleh disebut pra-spesifikasi: bila `01` baru di-commit setelah hasil terlihat, tulis begitu di laporan.")
open(OUT, "w", encoding="utf-8").write("\n".join(L_) + "\n")
print("ditulis", OUT, len(L_), "baris")
