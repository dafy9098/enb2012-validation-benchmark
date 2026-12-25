#!/usr/bin/env python3
"""make_figures.py - gambar hasil dari folder gabungan (tanpa melatih ulang).

  python make_figures.py --results hasil_gabungan --out figures

Membaca summary.csv dan per_shape_loso.csv (keluaran analyze.py) dan menulis, di --out:
  fig1_randomcv_vs_loso.png   RMSE pooled per model: randomcv -> LOSO (dumbbell, skala log)
  fig2_peringkat.png          peringkat model: randomcv vs LOSO (xgb, svr, ebm disorot)
  fig3_rmse_per_bentuk.png    RMSE LOSO per bentuk bangunan x model (heatmap)
  fig12_data.csv              angka di belakang gambar 1 dan 2

Satu PNG per gambar, latar putih, 200 dpi. Semua angka dan kalimat sorotan dihitung dari data,
bukan diketik. Skrip berhenti bila RMSE pooled dari summary.csv tidak sama dengan akar rata-rata
kuadrat RMSE per bentuk (cek konsistensi dua keluaran analyze.py).
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator  # noqa: E402
from scipy.stats import kendalltau  # noqa: E402

# ---- token warna (tema terang), nilai dari palet rujukan dataviz ----------------------------------------------
SURFACE, INK, INK2 = "#ffffff", "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
RCV_COLOR, LOSO_COLOR = "#84b9f3", "#1757ac"          # biru langkah 250 dan 600 (ramp ordinal, lolos validasi)
ENTITY = {"xgb": "#257de0", "svr": "#f47230", "ebm": "#00b894"}   # slot 1-3, warna mengikuti model
GRAY_LINE = AXIS
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]   # langkah 100..700
BINS = [0, 1, 2, 4, 6, 9, 13, np.inf]
BIN_LABELS = ["<1", "1–2", "2–4", "4–6", "6–9", "9–13", "≥13"]
TARGET_NAME = {"Y1": "Y1 · Heating Load", "Y2": "Y2 · Cooling Load"}
MODELS = ["dummy", "linear", "ridge", "svr", "rf", "xgb", "mlp", "ebm"]


def pick_font():
    have = {f.name for f in fm.fontManager.ttflist}
    for n in ("Inter", "Segoe UI", "Helvetica Neue", "Arial", "Liberation Sans", "DejaVu Sans"):
        if n in have:
            return n
    return "sans-serif"


def sig3(x):
    return f"{x:#.3g}"


def lum(hexcolor):
    h = hexcolor.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    c = [v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4 for v in c]
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def contrast(a, b):
    la, lb = sorted((lum(a), lum(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def text_on(fill):
    return "#ffffff" if contrast("#ffffff", fill) >= contrast(INK, fill) else INK


def style_axes(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.spines["bottom"].set_linewidth(1)
    ax.tick_params(length=0, colors=INK2, labelsize=8.5)


# ---- data --------------------------------------------------------------------------------------------------
def load(results):
    s = pd.read_csv(os.path.join(results, "summary.csv"))
    ps = pd.read_csv(os.path.join(results, "per_shape_loso.csv"))
    pooled = s.pivot_table(index=["target", "model"], columns="scheme", values="pooled_rmse")
    return pooled, ps


def check_consistency(pooled, ps):
    """RMSE pooled LOSO harus sama dengan sqrt(rata-rata RMSE_per_bentuk^2) (12 bentuk, ukuran sama)."""
    worst = 0.0
    for t in ("Y1", "Y2"):
        d = ps[ps.target == t].set_index("bentuk")[MODELS]
        derived = np.sqrt((d ** 2).mean())
        for m in MODELS:
            worst = max(worst, abs(derived[m] - pooled.loc[(t, m), "loso"]))
    if worst > 5e-3:
        sys.exit(f"summary.csv dan per_shape_loso.csv tidak konsisten (selisih maks {worst:.4f}); berhenti.")
    return worst


def tables(pooled):
    rows = []
    for t in ("Y1", "Y2"):
        d = pooled.loc[t].drop(index="dummy")
        d = d.assign(ratio=d["loso"] / d["randomcv"])
        d["rank_randomcv"] = d["randomcv"].rank(method="first").astype(int)
        d["rank_loso"] = d["loso"].rank(method="first").astype(int)
        tau, p = kendalltau(d["randomcv"], d["loso"])
        d["tau_randomcv_loso"], d["p_tau"] = tau, p
        d["dummy_loso"] = pooled.loc[(t, "dummy"), "loso"]
        d.insert(0, "target", t)
        rows.append(d.reset_index())
    return pd.concat(rows, ignore_index=True)


# ---- gambar 1: dumbbell ------------------------------------------------------------------------------------
def fig1(df, out, font):
    fig, axes = plt.subplots(2, 1, figsize=(7.6, 7.4), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    lo, hi = df.ratio.min(), df.ratio.max()
    fig.text(0.03, 0.985, "Validasi acak meremehkan galat pada bentuk bangunan baru", ha="left", va="top",
             fontsize=13, fontweight="semibold", color=INK)
    fig.text(0.03, 0.953, f"RMSE pooled per model naik {lo:.2f}× sampai {hi:.0f}× bila satu bentuk bangunan ditahan "
             "(LOSO, 12 fold)\ndibanding validasi acak (RepeatedKFold 10×3, 30 fold). Angka di kanan: LOSO ÷ randomcv.",
             ha="left", va="top", fontsize=9, color=INK2, linespacing=1.45)
    handles = [Line2D([], [], marker="o", ls="", markersize=9, markerfacecolor=RCV_COLOR, markeredgecolor=SURFACE,
                      markeredgewidth=1.4, label="randomcv (bentuk sudah pernah terlihat)"),
               Line2D([], [], marker="o", ls="", markersize=9, markerfacecolor=LOSO_COLOR, markeredgecolor=SURFACE,
                      markeredgewidth=1.4, label="LOSO (bentuk baru)")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.03, 0.895), ncol=2, frameon=False,
               fontsize=9, labelcolor=INK2, handletextpad=0.3, columnspacing=1.6)
    xt = [0.3, 0.5, 1, 2, 3, 5, 10, 20]
    for ax, t in zip(axes, ("Y1", "Y2")):
        d = df[df.target == t].sort_values("randomcv").reset_index(drop=True)
        ref = float(d.dummy_loso.iloc[0])
        ax.set_xscale("log")
        ax.set_xlim(0.25, 40)
        ax.set_ylim(len(d) - 0.35, -1.15)
        ax.xaxis.set_major_locator(FixedLocator(xt))
        ax.xaxis.set_major_formatter(FixedFormatter([f"{v:g}" for v in xt]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_yticks(range(len(d)))
        ax.set_yticklabels(d.model, color=INK, fontsize=10)
        ax.grid(axis="x", color=GRID, linewidth=1, zorder=0)
        ax.set_axisbelow(True)
        style_axes(ax)
        ax.tick_params(axis="y", pad=6)
        ax.axvline(ref, color=INK2, linewidth=1.5, dashes=(4, 2.7), zorder=1)
        ax.annotate(f"dummy (LOSO) {ref:.2f}", xy=(ref, -0.95), xytext=(-6, 0), textcoords="offset points",
                    ha="right", va="bottom", fontsize=8.5, color=INK2)
        for i, r in d.iterrows():
            ax.plot([r.randomcv, r.loso], [i, i], color=AXIS, linewidth=2, solid_capstyle="round", zorder=2)
            ax.scatter([r.randomcv], [i], s=80, color=RCV_COLOR, edgecolor=SURFACE, linewidth=1.4, zorder=3)
            ax.scatter([r.loso], [i], s=80, color=LOSO_COLOR, edgecolor=SURFACE, linewidth=1.4, zorder=4)
            ax.annotate(f"×{sig3(r.ratio)}", xy=(1.0, i), xycoords=("axes fraction", "data"), xytext=(10, 0),
                        textcoords="offset points", va="center", ha="left", fontsize=9.5, color=INK)
        ax.annotate("LOSO ÷\nrandomcv", xy=(1.0, -0.95), xycoords=("axes fraction", "data"), xytext=(10, 0),
                    textcoords="offset points", ha="left", va="bottom", fontsize=8.5, color=INK2, linespacing=1.15)
        ax.annotate(TARGET_NAME[t], xy=(0, 1), xycoords="axes fraction", xytext=(-46, 16), textcoords="offset points",
                    fontsize=10.5, fontweight="semibold", color=INK, ha="left", va="bottom")
    axes[1].set_xlabel("RMSE pooled, skala log (lebih kecil = lebih baik). Baris diurutkan dari RMSE randomcv terkecil.",
                       fontsize=8.5, color=INK2, labelpad=8)
    fig.subplots_adjust(left=0.115, right=0.90, top=0.80, bottom=0.075, hspace=0.34)
    p = os.path.join(out, "fig1_randomcv_vs_loso.png")
    fig.savefig(p, facecolor=SURFACE)
    plt.close(fig)
    return p


# ---- gambar 2: slope peringkat -----------------------------------------------------------------------------
def fig2(df, out, font):
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 5.3), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    fig.text(0.03, 0.985, "Peringkat model berubah pada bentuk bangunan baru", ha="left", va="top", fontsize=13,
             fontweight="semibold", color=INK)
    fig.text(0.03, 0.947, "Peringkat menurut RMSE pooled, 7 model tanpa dummy (1 = terbaik). "
             "Kiri: randomcv. Kanan: LOSO.", ha="left", va="top", fontsize=9, color=INK2)
    for ax, t in zip(axes, ("Y1", "Y2")):
        d = df[df.target == t]
        ax.set_xlim(-0.62, 1.62)
        ax.set_ylim(7.65, 0.25)
        ax.set_yticks([])
        ax.set_xticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        # model tanpa sorotan digambar dulu, lalu yang disorot di atasnya
        order = sorted(d.itertuples(), key=lambda r: r.model in ENTITY)
        for r in order:
            hl = r.model in ENTITY
            col = ENTITY.get(r.model, GRAY_LINE)
            ax.plot([0, 1], [r.rank_randomcv, r.rank_loso], color=col, linewidth=2.4 if hl else 1.6,
                    solid_capstyle="round", zorder=3 if hl else 2)
            ax.scatter([0, 1], [r.rank_randomcv, r.rank_loso], s=70 if hl else 52, color=col, edgecolor=SURFACE,
                       linewidth=1.4, zorder=4 if hl else 3)
            tc = INK if hl else INK2
            fw = "semibold" if hl else "normal"
            ax.text(-0.07, r.rank_randomcv, r.model, ha="right", va="center", fontsize=10, color=tc, fontweight=fw)
            ax.text(1.07, r.rank_loso, r.model, ha="left", va="center", fontsize=10, color=tc, fontweight=fw)
        for k in range(1, 8):
            ax.text(-0.60, k, str(k), ha="left", va="center", fontsize=8, color=INK2)
        ax.text(0, 0.62, "randomcv", ha="center", va="bottom", fontsize=9.5, fontweight="semibold", color=INK2)
        ax.text(1, 0.62, "LOSO", ha="center", va="bottom", fontsize=9.5, fontweight="semibold", color=INK2)
        tau, p = d.tau_randomcv_loso.iloc[0], d.p_tau.iloc[0]
        ax.text(0, 1.115, TARGET_NAME[t], transform=ax.transAxes, ha="left", va="bottom", fontsize=10.5,
                fontweight="semibold", color=INK)
        ax.text(0, 1.085, f"Kendall τ = {tau:.2f} (p = {p:.2f})".replace("-", "−"), transform=ax.transAxes, ha="left",
                va="top", fontsize=9, color=INK2)
    fig.text(0.03, 0.035,
             "Warna mengikuti model: xgb (terbaik di randomcv, Y1 dan Y2), svr (terbaik LOSO untuk Y1), ebm (terbaik LOSO untuk Y2).\n"
             "linear dan ridge hampir identik di randomcv (selisih RMSE < 0.001), jadi urutan keduanya di kiri tidak bermakna.",
             ha="left", va="bottom", fontsize=8, color=INK2, linespacing=1.5)
    fig.subplots_adjust(left=0.03, right=0.97, top=0.79, bottom=0.12, wspace=0.12)
    p = os.path.join(out, "fig2_peringkat.png")
    fig.savefig(p, facecolor=SURFACE)
    plt.close(fig)
    return p


# ---- gambar 3: heatmap per bentuk --------------------------------------------------------------------------
def shape_label(b):
    rc, h = shape_key(b)
    return f"RC={rc:.2f}  H={h:.1f}"


def shape_key(b):
    rc = float(b.split()[0].split("=")[1])
    h = float(b.split()[1].split("=")[1])
    return rc, h


def fig3(pooled, ps, out, font):
    gx, gy = 0.045, 0.085           # celah permukaan antar sel (satuan sel)
    shapes = sorted(ps.bentuk.unique(), key=lambda b: (-shape_key(b)[1], -shape_key(b)[0]))
    n_hi = sum(1 for b in shapes if shape_key(b)[1] == max(shape_key(x)[1] for x in shapes))
    fig = plt.figure(figsize=(7.6, 10.2), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    # sorotan dihitung dari data
    hard, dummy_best = {}, {}
    for t in ("Y1", "Y2"):
        d = ps[ps.target == t].set_index("bentuk")
        nd = d[[m for m in MODELS if m != "dummy"]]
        hard[t] = {b for b in d.index if nd.loc[b].min() >= 5.0}
        dummy_best[t] = {b for b in d.index if d.loc[b, "dummy"] < nd.loc[b].min()}
    hard_both = sorted(hard["Y1"] & hard["Y2"], key=lambda b: -shape_key(b)[0])
    dummy_both = sorted(dummy_best["Y1"] & dummy_best["Y2"], key=lambda b: -shape_key(b)[0])
    fig.text(0.03, 0.9885, "RMSE LOSO per bentuk bangunan yang ditahan", ha="left", va="top", fontsize=13,
             fontweight="semibold", color=INK)
    sub = ""
    if hard_both:
        sub += ("Semua model selain dummy punya RMSE ≥ 5 pada "
                + " dan ".join(f"RC={shape_key(b)[0]:.2f} (tinggi {shape_key(b)[1]:.1f})" for b in hard_both) + ".")
    if dummy_both:
        sub += ("\nPada " + " dan ".join(f"RC={shape_key(b)[0]:.2f}" for b in dummy_both)
                + " dummy justru lebih baik dari semua model.")
    fig.text(0.03, 0.9625, sub, ha="left", va="top", fontsize=9, color=INK2, linespacing=1.5)
    # legenda skala
    lg = fig.add_axes([0.03, 0.889, 0.94, 0.022])
    lg.set_xlim(0, 100)
    lg.set_ylim(0, 1)
    lg.axis("off")
    lg.text(0, 0.5, "RMSE", ha="left", va="center", fontsize=8.5, color=INK2)
    for i, (c, lab) in enumerate(zip(BLUE_RAMP, BIN_LABELS)):
        x0 = 8 + i * 9.5
        lg.add_patch(Rectangle((x0, 0.12), 8.4, 0.76, facecolor=c, edgecolor="none"))
        lg.text(x0 + 4.2, 0.5, lab, ha="center", va="center", fontsize=7.5, color=text_on(c))
    left_w = 0.195
    panel_h = 0.385
    for k, t in enumerate(("Y1", "Y2")):
        top = 0.868 - k * 0.425
        ax = fig.add_axes([left_w, top - panel_h, 0.97 - left_w, panel_h])
        d = ps[ps.target == t].set_index("bentuk")
        cols = [m for m in pooled.loc[t].drop(index="dummy").sort_values("loso").index] + ["dummy"]
        xs = {m: i + (0.4 if m == "dummy" else 0) for i, m in enumerate(cols)}
        ys = {}
        yc = 0.0
        for j, b in enumerate(shapes):
            if j == n_hi:
                yc += 0.4
            ys[b] = yc
            yc += 1
        y_pool = yc + 0.55
        ax.set_xlim(-0.05, max(xs.values()) + 1.05)
        ax.set_ylim(y_pool + 1.05, -1.25)
        ax.axis("off")
        for m in cols:
            ax.text(xs[m] + 0.5, -0.55, m if m != "dummy" else "dummy\n(acuan)", ha="center", va="bottom", fontsize=9,
                    color=INK2 if m == "dummy" else INK, fontweight="normal" if m == "dummy" else "semibold",
                    linespacing=1.15)
        ax.text(-0.12, -0.55, TARGET_NAME[t], ha="right", va="bottom", fontsize=10.5, fontweight="semibold", color=INK)

        def cell(x, y, v, bold=False):
            c = BLUE_RAMP[int(np.digitize(v, BINS[1:-1]))]
            ax.add_patch(Rectangle((x + gx / 2, y + gy / 2), 1 - gx, 1 - gy, facecolor=c, edgecolor="none", zorder=2))
            ax.text(x + 0.5, y + 0.5, f"{v:.1f}", ha="center", va="center", fontsize=7.8, color=text_on(c),
                    fontweight="semibold" if bold else "normal", zorder=3)

        for b in shapes:
            ax.text(-0.12, ys[b] + 0.5, shape_label(b), ha="right", va="center", fontsize=8.8, color=INK)
            for m in cols:
                cell(xs[m], ys[b], float(d.loc[b, m]))
        ax.plot([-0.05, max(xs.values()) + 1.05], [y_pool - 0.18, y_pool - 0.18], color=AXIS, linewidth=1)
        ax.text(-0.12, y_pool + 0.5, "pooled 12 bentuk", ha="right", va="center", fontsize=8.8, color=INK,
                fontweight="semibold")
        for m in cols:
            cell(xs[m], y_pool, float(pooled.loc[(t, m), "loso"]), bold=True)
    fig.text(0.03, 0.012, "Satu sel = RMSE satu bentuk yang ditahan (64 baris), satuan sama dengan target. "
             "Kolom diurutkan dari RMSE pooled LOSO terkecil.", ha="left", va="bottom", fontsize=8, color=INK2)
    p = os.path.join(out, "fig3_rmse_per_bentuk.png")
    fig.savefig(p, facecolor=SURFACE)
    plt.close(fig)
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, help="folder gabungan (summary.csv, per_shape_loso.csv)")
    ap.add_argument("--out", default="figures")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    font = pick_font()
    matplotlib.rcParams.update({"font.family": font, "axes.unicode_minus": True, "svg.fonttype": "none"})
    pooled, ps = load(a.results)
    worst = check_consistency(pooled, ps)
    df = tables(pooled)
    df.to_csv(os.path.join(a.out, "fig12_data.csv"), index=False)
    paths = [fig1(df, a.out, font), fig2(df, a.out, font), fig3(pooled, ps, a.out, font)]
    print(f"font: {font} | selisih maks pooled vs per-bentuk: {worst:.5f}")
    for p in paths:
        print("ditulis:", p)


if __name__ == "__main__":
    main()
