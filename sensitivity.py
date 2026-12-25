#!/usr/bin/env python3
"""
sensitivity.py - analisis sensitivitas pada hasil LOSO, tanpa melatih ulang.

  python sensitivity.py hasil_gabungan [--boot 5000] [--seed 0]

Pada LOSO, satu fold = satu bentuk bangunan yang ditahan. Hanya ada 12 bentuk, jadi ukuran sampel efektif untuk
"generalisasi ke bentuk baru" adalah 12, bukan 768. Dua pertanyaan:
  1. Jackknife antar bentuk: apakah peringkat model berubah bila SATU bentuk dibuang?
  2. Bootstrap klaster antar bentuk (12 bentuk diambil ulang dengan pengembalian): seberapa lebar interval RMSE
     pooled tiap model, seberapa sering suatu model terbaik, dan apakah selisih terhadap model terbaik pasti > 0?
`dummy` ikut dihitung sebagai pembanding tetapi tidak ikut peringkat.
Keluaran: sensitivity_report.md, sens_jackknife.csv, sens_bootstrap.csv, sens_pairwise.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def md_table(df, digits=3):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for v in r:
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else f"{v:.{digits}f}")
            else:
                cells.append(str(v))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def ranks(vals):
    """Peringkat 1 = RMSE terkecil (vals: dict model -> rmse)."""
    order = sorted(vals, key=lambda m: vals[m])
    return {m: i + 1 for i, m in enumerate(order)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    d = Path(a.results)
    preds = pd.read_csv(d / "preds.csv")
    res = pd.read_csv(d / "results.csv")
    res = res[res["error"].isna() | (res["error"] == "")]
    lo = preds[preds.scheme == "loso"].copy()
    if lo.empty:
        print("Tidak ada skema loso di preds.csv; tidak ada yang dianalisis.")
        return
    lo["se"] = (lo.y_pred - lo.y_true) ** 2
    cell = lo.groupby(["target", "model", "fold"]).agg(sse=("se", "sum"), n=("se", "size")).reset_index()
    held = (res[res.scheme == "loso"][["fold", "held_group"]].drop_duplicates().set_index("fold")["held_group"].to_dict())
    groups = pd.read_csv(d / "groups.csv") if (d / "groups.csv").exists() else None

    def label(fold):
        g = held.get(fold)
        if groups is not None and g is not None and "X1" in groups.columns:
            r = groups[groups["group"] == g]
            if len(r):
                return f"RC={r.iloc[0].X1:g} H={r.iloc[0].X5:g}"
        return f"fold {fold}"

    rng = np.random.default_rng(a.seed)
    rep, jk_rows, bs_rows, pw_rows = [], [], [], []
    for target, t in cell.groupby("target"):
        folds = sorted(t.fold.unique())
        models = sorted(t.model.unique())
        ranked = [m for m in models if m != "dummy"]
        sse = t.pivot(index="fold", columns="model", values="sse").loc[folds, models]
        nn = t.pivot(index="fold", columns="model", values="n").loc[folds, models]
        n_f = nn[ranked[0]].to_numpy(float)

        def pooled(idx):
            idx = np.asarray(idx)
            return {m: float(np.sqrt(sse[m].to_numpy()[idx].sum() / n_f[idx].sum())) for m in models}

        all_idx = np.arange(len(folds))
        base = pooled(all_idx)
        rk_all = ranks({m: base[m] for m in ranked})
        leader = min(ranked, key=lambda m: base[m])

        # 1) jackknife antar bentuk
        jk_rank = {m: [] for m in ranked}
        flips = []
        for i in all_idx:
            sub = pooled(np.delete(all_idx, i))
            rk = ranks({m: sub[m] for m in ranked})
            for m in ranked:
                jk_rank[m].append(rk[m])
            new_leader = min(ranked, key=lambda m: sub[m])
            if new_leader != leader:
                flips.append((label(folds[i]), new_leader))
        for m in ranked:
            jk_rows.append(dict(target=target, model=m, rmse_pooled=base[m], peringkat=rk_all[m],
                                peringkat_min=min(jk_rank[m]), peringkat_maks=max(jk_rank[m]),
                                n_jackknife_peringkat_sama=int(sum(r == rk_all[m] for r in jk_rank[m]))))
        # 2) bootstrap klaster antar bentuk
        B = a.boot
        samp = rng.integers(0, len(folds), size=(B, len(folds)))
        S = {m: sse[m].to_numpy() for m in models}
        den = n_f[samp].sum(axis=1)
        boot = {m: np.sqrt(S[m][samp].sum(axis=1) / den) for m in models}
        mat = np.column_stack([boot[m] for m in ranked])
        best_idx = mat.argmin(axis=1)
        for j, m in enumerate(ranked):
            bs_rows.append(dict(target=target, model=m, rmse_pooled=base[m],
                                ci95_low=float(np.percentile(boot[m], 2.5)), ci95_high=float(np.percentile(boot[m], 97.5)),
                                p_terbaik=float(np.mean(best_idx == j)),
                                rasio_ke_dummy=base[m] / base["dummy"] if "dummy" in base else np.nan))
        for m in ranked:
            if m == leader:
                continue
            diff = boot[m] - boot[leader]
            pw_rows.append(dict(target=target, model=m, vs_terbaik=leader, selisih_rmse=base[m] - base[leader],
                                ci95_low=float(np.percentile(diff, 2.5)), ci95_high=float(np.percentile(diff, 97.5)),
                                p_lebih_buruk=float(np.mean(diff > 0))))
        rep.append((target, leader, flips))

    jk, bs, pw = pd.DataFrame(jk_rows), pd.DataFrame(bs_rows), pd.DataFrame(pw_rows)
    jk.to_csv(d / "sens_jackknife.csv", index=False)
    bs.to_csv(d / "sens_bootstrap.csv", index=False)
    pw.to_csv(d / "sens_pairwise.csv", index=False)

    out = ["# Analisis sensitivitas LOSO (tanpa melatih ulang)\n",
           "Unit analisis adalah **bentuk bangunan** (12 fold LOSO), bukan baris. Dengan hanya 12 bentuk, "
           "ketidakpastian antar-bentuk jauh lebih besar daripada yang tampak dari 768 baris. Hasil ini bersifat "
           "eksploratif dan tidak menggantikan uji Friedman/Wilcoxon di `report.md`.\n"]
    for target, leader, flips in rep:
        out.append(f"## {target}\n")
        out.append(f"Model terbaik pada pooled RMSE LOSO (tanpa dummy): **{leader}**.\n")
        out.append("### Jackknife: buang satu bentuk, hitung ulang peringkat\n")
        out.append(md_table(jk[jk.target == target].drop(columns="target").sort_values("peringkat")) + "\n")
        if flips:
            out.append("Pemimpin berganti bila bentuk berikut dibuang: " +
                       "; ".join(f"{s} -> {m}" for s, m in flips) + ".\n")
        else:
            out.append("Pemimpin tidak berganti pada satu pun pembuangan satu bentuk.\n")
        out.append(f"### Bootstrap klaster antar bentuk ({a.boot} ulangan)\n")
        out.append(md_table(bs[bs.target == target].drop(columns="target").sort_values("rmse_pooled")) + "\n")
        out.append("`p_terbaik` = proporsi ulangan di mana model itu punya RMSE terendah. "
                   "`p_lebih_buruk` di bawah = proporsi ulangan di mana model itu lebih buruk dari model terbaik; "
                   "selisih yang CI 95%-nya melewati 0 tidak bisa dibedakan dari nol pada 12 bentuk.\n")
        out.append(md_table(pw[pw.target == target].drop(columns="target").sort_values("selisih_rmse")) + "\n")
    (d / "sensitivity_report.md").write_text("\n".join(out))
    print("Selesai. Lihat", d / "sensitivity_report.md")


if __name__ == "__main__":
    main()
