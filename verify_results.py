#!/usr/bin/env python3
"""verify_results.py - periksa hasil gabungan secara independen dari analyze.py.

  python verify_results.py results            # folder yang berisi hasil_gabungan/ dan folder hasil_* mentah
  python verify_results.py results > results/verifikasi_gabungan.txt

Yang diperiksa (semua dihitung ulang dari preds.csv, splits.json, dan results.csv, bukan dari report.md):
  1. results.csv gabungan: tanpa error, tanpa kunci ganda, cakupan fold per (skema, model), jumlah baris = jumlah baris
     mentah dikurangi baris ganda.
  2. preds.csv: tanpa baris ganda; tiap (skema, ulangan, target, model) menutupi baris uji tepat sekali (LOSO dan randomcv:
     semua baris data; holdout: baris uji fold itu); y_true sama di semua model.
  3. RMSE, MAE, dan R2 per fold dihitung ulang dari preds.csv dan dibandingkan dengan results.csv.
  4. RMSE dan R2 pooled dihitung ulang dan dibandingkan dengan summary.csv (randomcv: per ulangan lalu dirata-rata).
  5. Konsistensi antar run: baris yang ada di lebih dari satu folder mentah (mis. `dummy`) dibandingkan nilai dan prediksinya;
     indeks latih/uji split yang sama harus identik antar folder.
Keluar dengan kode 1 bila ada pemeriksaan yang gagal.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["scheme", "rep", "fold", "target", "model"]
TOL_FOLD = 1e-6      # RMSE/MAE/R2 per fold (results.csv ditulis dengan presisi penuh; selisih nyata ~1e-7 dari urutan penjumlahan)
TOL_POOL = 1e-9
failed = []


def check(ok, text):
    print(("[LULUS] " if ok else "[GAGAL] ") + text)
    if not ok:
        failed.append(text)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    root = Path(sys.argv[1])
    G = root / "hasil_gabungan"
    raw = sorted(p for p in root.glob("hasil_*") if p.is_dir() and p.name != "hasil_gabungan" and (p / "results.csv").exists())
    res = pd.read_csv(G / "results.csv")
    pr = pd.read_csv(G / "preds.csv")
    groups = pd.read_csv(G / "groups.csv")
    summ = pd.read_csv(G / "summary.csv")
    n_data = int(groups["n"].sum())
    print(f"Folder gabungan: {G} | folder mentah: {', '.join(p.name for p in raw) or '(tidak ada)'}")
    print(f"Baris data: {n_data}; bentuk: {len(groups)}\n")

    # 1. results.csv
    print("== 1. results.csv ==")
    n_err = int(res["error"].notna().sum()) if "error" in res.columns else 0
    check(n_err == 0, f"baris error di results.csv gabungan: {n_err}")
    check(int(res.duplicated(KEY).sum()) == 0, "tidak ada kunci (skema, ulangan, fold, target, model) ganda")
    exp = {"holdout": 1, "loso": len(groups), "randomcv": None}
    if raw:
        rep_max = max(int(pd.read_csv(p / "results.csv", usecols=["scheme", "rep", "fold"]).query("scheme == 'randomcv'")
                          .drop_duplicates(["rep", "fold"]).shape[0]) for p in raw)
        exp["randomcv"] = rep_max
    cov = res.groupby(["scheme", "model"]).apply(lambda g: g[["rep", "fold"]].drop_duplicates().shape[0]).unstack(0)
    print(cov.to_string())
    for s_, e_ in exp.items():
        if e_ is not None:
            check(bool((cov[s_] == e_).all()), f"cakupan {s_}: tiap model punya {e_} fold")
    if raw:
        n_raw = sum(len(pd.read_csv(p / "results.csv")) for p in raw)
        allraw = pd.concat([pd.read_csv(p / "results.csv") for p in raw], ignore_index=True)
        allraw = allraw[allraw["error"].isna()] if "error" in allraw.columns else allraw
        n_dup = int(allraw.duplicated(KEY).sum())
        print(f"   baris mentah per folder: " + ", ".join(f"{p.name}={len(pd.read_csv(p / 'results.csv'))}" for p in raw)
              + f"; ganda dibuang: {n_dup}")
        check(n_raw - n_dup == len(res), f"baris mentah {n_raw} - ganda {n_dup} = {n_raw - n_dup} sama dengan baris gabungan {len(res)}")

    # 2. preds.csv
    print("\n== 2. preds.csv ==")
    check(int(pr.duplicated(KEY + ["row"]).sum()) == 0, f"tidak ada baris prediksi ganda ({len(pr)} baris)")
    ct = pr.groupby(["scheme", "rep", "target", "model"])["row"].agg(["size", "nunique"])
    ok_unique = bool((ct["size"] == ct["nunique"]).all())
    check(ok_unique, "tiap (skema, ulangan, target, model): tiap baris data muncul paling banyak sekali")
    for s_ in ("loso", "randomcv"):
        sub = ct.loc[s_] if s_ in ct.index.get_level_values(0) else None
        if sub is not None:
            check(bool((sub["size"] == n_data).all()), f"{s_}: tiap (ulangan, target, model) menutupi {n_data} baris tepat sekali")
    if "holdout" in ct.index.get_level_values(0):
        n_te = int(res.query("scheme == 'holdout'")["n_test"].iloc[0])
        check(bool((ct.loc["holdout"]["size"] == n_te).all()), f"holdout: tiap (target, model) menutupi {n_te} baris uji")
    yt = pr.groupby(["scheme", "rep", "fold", "target", "row"])["y_true"].nunique()
    check(int(yt.max()) == 1, "y_true sama untuk semua model pada baris yang sama")

    # 3. metrik per fold
    print("\n== 3. RMSE, MAE, R2 per fold dari preds.csv vs results.csv ==")
    pr = pr.assign(err=pr["y_pred"] - pr["y_true"])
    g = pr.groupby(KEY)
    re_ = pd.DataFrame({"rmse_p": np.sqrt(g["err"].apply(lambda e: float((e ** 2).mean()))),
                        "mae_p": g["err"].apply(lambda e: float(e.abs().mean()))})
    sst = g["y_true"].apply(lambda y: float(((y - y.mean()) ** 2).sum()))
    sse = g["err"].apply(lambda e: float((e ** 2).sum()))
    re_["r2_p"] = 1 - sse / sst
    m = res.merge(re_.reset_index(), on=KEY, how="left")
    check(int(m["rmse_p"].isna().sum()) == 0, f"tiap baris results.csv punya prediksi ({len(m)} baris)")
    for c_p, c_r in (("rmse_p", "rmse"), ("mae_p", "mae"), ("r2_p", "r2")):
        d = float((m[c_p] - m[c_r]).abs().max())
        check(d < TOL_FOLD, f"{c_r}: {int((m[c_p] - m[c_r]).abs().lt(TOL_FOLD).sum())} dari {len(m)} baris cocok, selisih maksimum {d:.2e}")

    # 4. pooled
    print("\n== 4. RMSE dan R2 pooled vs summary.csv ==")
    rows = []
    for (s_, rp_, t_, md_), gg in pr.groupby(["scheme", "rep", "target", "model"]):
        e = gg["err"].to_numpy()
        y = gg["y_true"].to_numpy()
        rows.append((s_, rp_, t_, md_, float(np.sqrt((e ** 2).mean())), 1 - float((e ** 2).sum()) / float(((y - y.mean()) ** 2).sum())))
    pool = (pd.DataFrame(rows, columns=["scheme", "rep", "target", "model", "p_rmse", "p_r2"])
            .groupby(["scheme", "target", "model"], as_index=False)[["p_rmse", "p_r2"]].mean())
    mm = summ.merge(pool, on=["scheme", "target", "model"], how="left")
    check(int(mm["p_rmse"].isna().sum()) == 0, f"tiap baris summary.csv punya padanan ({len(mm)} baris)")
    d1 = float((mm["pooled_rmse"] - mm["p_rmse"]).abs().max())
    d2 = float((mm["pooled_r2"] - mm["p_r2"]).abs().max())
    check(d1 < TOL_POOL, f"pooled RMSE (randomcv: per ulangan lalu dirata-rata): selisih maksimum {d1:.2e}")
    check(d2 < TOL_POOL, f"pooled R2: selisih maksimum {d2:.2e}")
    # pooled LOSO = akar rata-rata MSE per bentuk (12 bentuk sama besar)
    lo = res[res.scheme == "loso"].groupby(["target", "model"])["rmse"].apply(lambda r: float(np.sqrt((r ** 2).mean())))
    sl = summ[summ.scheme == "loso"].set_index(["target", "model"])["pooled_rmse"]
    d3 = float((lo - sl.reindex(lo.index)).abs().max())
    check(d3 < TOL_FOLD, f"pooled RMSE LOSO = akar rata-rata RMSE^2 per bentuk (12 bentuk sama besar): selisih maksimum {d3:.2e}")

    # 5. konsistensi antar run
    print("\n== 5. Konsistensi antar folder mentah ==")
    if len(raw) < 2:
        print("   (kurang dari dua folder mentah; dilewati)")
    else:
        rr = {p.name: pd.read_csv(p / "results.csv") for p in raw}
        pp = {p.name: pd.read_csv(p / "preds.csv") for p in raw}
        sp = {p.name: {(s["scheme"], s["rep"], s["fold"]): s for s in json.load(open(p / "splits.json"))} for p in raw
              if (p / "splits.json").exists()}
        any_overlap = False
        names = [p.name for p in raw]
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                ov = rr[a].merge(rr[b], on=KEY, suffixes=("_a", "_b"))
                if len(ov):
                    any_overlap = True
                    dd = {c: float((ov[f"{c}_a"] - ov[f"{c}_b"]).abs().max()) for c in ("rmse", "mae", "r2")}
                    mods = ",".join(sorted(ov["model"].unique()))
                    po = pp[a].merge(pp[b], on=KEY + ["row"], suffixes=("_a", "_b"))
                    dp = float((po["y_pred_a"] - po["y_pred_b"]).abs().max())
                    dy = float((po["y_true_a"] - po["y_true_b"]).abs().max())
                    check(max(dd.values()) < TOL_FOLD and dp < 1e-9 and dy == 0,
                          f"{a} vs {b}: {len(ov)} fold sama ({mods}); selisih rmse/mae/r2 = {dd['rmse']:.1e}/{dd['mae']:.1e}/{dd['r2']:.1e}; "
                          f"selisih y_pred maks {dp:.1e}, y_true {dy:.1e} ({len(po)} prediksi)")
                if a in sp and b in sp:
                    both = set(sp[a]) & set(sp[b])
                    if both:
                        same = sum(sp[a][k] == sp[b][k] for k in both)
                        check(same == len(both), f"{a} vs {b}: indeks latih/uji identik pada {same} dari {len(both)} split yang sama")
        if not any_overlap:
            print("   (tidak ada baris yang sama di dua folder)")

    print()
    if failed:
        print(f"RINGKASAN: {len(failed)} pemeriksaan GAGAL")
        sys.exit(1)
    print("RINGKASAN: semua pemeriksaan lulus")


if __name__ == "__main__":
    main()
