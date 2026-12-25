#!/usr/bin/env python3
"""
sanity_checks.py - Cek sanity sebelum mempercayai hasil (slide "Sanity Checks Before You Believe It").

Tiga cek, semuanya murah:

1. Overlap bentuk: pada split acak, berapa bentuk bangunan yang muncul di data latih DAN uji, dan
   berapa "saudara" (baris latih dengan bentuk X1..X5 sama) yang dimiliki tiap baris uji? Pada LOSO
   harus 0. Ini bukti struktural bahwa split acak mengukur interpolasi di dalam grid.
2. Label diacak: latih ulang dengan y yang dipermutasi. Kinerja harus jatuh ke tingkat kebetulan
   (R2 sekitar 0 atau sedikit negatif). Jika tidak, ada kebocoran di pipeline.
3. Duplikat: jumlah baris duplikat penuh dan duplikat fitur dengan target berbeda.

Contoh:
  python sanity_checks.py --data ENB2012_data.xlsx --out hasil
  python sanity_checks.py --synthetic --out /tmp/uji      # hanya uji kode
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, LeaveOneGroupOut, train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark as bm  # noqa: E402


def make_pipe(est):
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    prep = ColumnTransformer([
        ("num", StandardScaler(), bm.NUM),
        ("cat", OneHotEncoder(categories=[[2, 3, 4, 5], [0, 1, 2, 3, 4, 5]], handle_unknown="ignore",
                              sparse_output=False), bm.CAT)])
    return Pipeline([("prep", prep), ("model", est)])


def overlap_check(df, groups, seed_split):
    rows = []
    idx = np.arange(len(df))
    tr, te = train_test_split(idx, test_size=0.2, random_state=seed_split)
    shape_key = df[bm.SHAPE_COLS].round(4).astype(str).agg("|".join, axis=1).to_numpy()

    def stats(name, tr, te):
        shared = len(set(groups[tr]) & set(groups[te]))
        counts = pd.Series(shape_key[tr]).value_counts()
        siblings = np.array([counts.get(k, 0) for k in shape_key[te]])
        rows.append(dict(skema=name, bentuk_di_uji=len(set(groups[te])), bentuk_di_latih_dan_uji=shared,
                         pct_baris_uji_punya_saudara_di_latih=100 * float((siblings > 0).mean()),
                         median_saudara_di_latih=float(np.median(siblings))))

    stats("holdout 80:20 acak", tr, te)
    kf = KFold(10, shuffle=True, random_state=seed_split)
    tr0, te0 = next(iter(kf.split(idx)))
    stats("10-fold acak (fold pertama)", tr0, te0)
    tr1, te1 = next(iter(LeaveOneGroupOut().split(idx, groups=groups)))
    stats("LOSO (fold pertama)", tr1, te1)
    return pd.DataFrame(rows)


def shuffled_label_check(df, groups, seed, n_perm=3):
    rng = np.random.default_rng(seed)
    X = df[bm.FEATURES]
    models = {"linear": LinearRegression(), "rf": RandomForestRegressor(n_estimators=100, random_state=seed, n_jobs=1)}
    rows = []
    for target in bm.TARGETS:
        y = df[target].to_numpy()
        for mname, est in models.items():
            for scheme in ("10-fold acak", "LOSO"):
                r2s_real, r2s_perm = [], []
                for perm_i in range(n_perm + 1):
                    yy = y if perm_i == 0 else rng.permutation(y)
                    splits = (KFold(10, shuffle=True, random_state=seed).split(X) if scheme == "10-fold acak"
                              else LeaveOneGroupOut().split(X, groups=groups))
                    pooled_t, pooled_p = [], []
                    for a, b in splits:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            m = make_pipe(clone(est)).fit(X.iloc[a], yy[a])
                        pooled_t.append(yy[b])
                        pooled_p.append(m.predict(X.iloc[b]))
                    r2 = r2_score(np.concatenate(pooled_t), np.concatenate(pooled_p))
                    (r2s_real if perm_i == 0 else r2s_perm).append(r2)
                rows.append(dict(target=target, model=mname, skema=scheme, r2_pooled_label_asli=r2s_real[0],
                                 r2_pooled_label_diacak_mean=float(np.mean(r2s_perm)),
                                 r2_pooled_label_diacak_max=float(np.max(r2s_perm))))
    return pd.DataFrame(rows)


def duplicate_check(df):
    feats = df[bm.FEATURES]
    full = int(df.duplicated().sum())
    dup_feat = int(feats.duplicated(keep=False).sum())
    conflict = int(df.groupby(bm.FEATURES)[bm.TARGETS].nunique().gt(1).any(axis=1).sum())
    return pd.DataFrame([dict(baris=len(df), duplikat_penuh=full, baris_dengan_fitur_kembar=dup_feat,
                              grup_fitur_kembar_dengan_target_berbeda=conflict)])


def bm_md(df, digits=3):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(f"{v:.{digits}f}" if isinstance(v, (float, np.floating)) else str(v)
                                      for v in r) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="hasil")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--n-perm", type=int, default=3, help="Jumlah permutasi label")
    args = ap.parse_args()

    if args.synthetic:
        df = bm.synthetic_data()
        print("[PERINGATAN] DATA SINTETIS: hasil tidak bermakna ilmiah.", file=sys.stderr)
    elif args.data:
        df = bm.load_data(args.data)
    else:
        sys.exit("Beri --data PATH atau --synthetic")
    groups, gtable = bm.make_groups(df)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ov = overlap_check(df, groups, args.seed)
    sh = shuffled_label_check(df, groups, args.seed, args.n_perm)
    dp = duplicate_check(df)

    rep = [f"# Cek sanity\n\nBaris: {len(df)}; grup bentuk: {len(gtable)}.\n",
           "## 1. Overlap bentuk bangunan antara latih dan uji\n\n"
           "Pada split acak hampir semua baris uji punya 'saudara' (bentuk sama, beda orientasi atau kaca) di data "
           "latih, jadi skor acak mengukur interpolasi di dalam grid. Pada LOSO harus 0.\n\n" + bm_md(ov, 1) + "\n",
           "## 2. Label diacak\n\n"
           "R2 dengan label diacak harus sekitar 0 atau negatif. Nilai positif yang jelas berarti ada kebocoran "
           "di pipeline. `label_asli` ditampilkan sebagai pembanding.\n\n" + bm_md(sh) + "\n",
           "## 3. Duplikat\n\n" + bm_md(dp, 0) + "\n",
           "## Cek manual yang tersisa\n\n"
           "- Audit fitur teratas: apakah ada fitur yang tidak diketahui saat prediksi? (di ENB2012 semua fitur "
           "adalah parameter desain, jadi seharusnya tidak ada.)\n"
           "- Margin terhadap baseline rata-rata dan CI: lihat `report.md` dari analyze.py bagian 7 dan 11.\n"]
    (out / "sanity_report.md").write_text("\n".join(rep))
    print("\n".join(rep))
    print(f"\nDitulis ke {out/'sanity_report.md'}")


if __name__ == "__main__":
    main()
