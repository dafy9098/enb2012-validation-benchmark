#!/usr/bin/env python3
"""
analyze.py - Analisis hasil benchmark.py (ringkasan metrik + uji statistik).

Membaca results.csv, preds.csv, groups.csv dari folder hasil, lalu menulis:
  report.md            : ringkasan semua tabel (siap ditempel ke laporan)
  summary.csv          : rata-rata +- SD per fold dan metrik pooled per (skema, target, model)
  generalization_gap.csv : RMSE loso / RMSE randomcv per model dan target
  rank_agreement.csv   : Kendall tau antar peringkat model (antar skema)
  friedman.csv         : uji Friedman + rata-rata peringkat
  pairwise.csv         : uji berpasangan (Wilcoxon-Holm untuk loso, Nadeau-Bengio-Holm untuk randomcv)
  per_shape_loso.csv   : RMSE per bentuk bangunan yang ditahan
  efficiency.csv       : median waktu tuning, fit akhir, dan prediksi per model
  margin_vs_dummy.csv  : RMSE model relatif terhadap baseline rata-rata y
  train_vs_test.csv    : RMSE/R2 latih di samping uji
  seed_spread.csv      : mean +- SD antar-seed untuk mlp/nam
  edge_check.csv       : seberapa sering hyperparameter terpilih di tepi rentang
  holdout_bootstrap_ci.csv : CI bootstrap 95% untuk RMSE holdout

Catatan metodologi
------------------
* Pada loso, tiap fold = satu bentuk. Friedman memakai 12 fold sebagai blok, Wilcoxon
  berpasangan + koreksi Holm. Dengan 12 blok dayanya terbatas: p besar berarti "tidak
  terbukti beda", bukan "sama".
* Pada randomcv, fold-fold saling tumpang-tindih (set latih mirip), sehingga t-test
  biasa terlalu liberal. Dipakai corrected resampled t-test Nadeau & Bengio (2003)
  pada MSE per fold: var dikalikan (1/J + n_uji/n_latih). Friedman pada randomcv hanya
  indikatif karena blok tidak independen.
* R2 per fold pada loso bisa sangat rendah/negatif karena variasi target di dalam satu
  bentuk kecil. Karena itu dilaporkan juga RMSE/R2 pooled (semua prediksi out-of-fold
  digabung) dan RMSE per bentuk.

Contoh:  python analyze.py hasil
"""
import argparse
import warnings
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SCHEME_ORDER = ["holdout", "randomcv", "loso"]


def md_table(df, digits=3):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if not np.isfinite(v) else f"{v:.{digits}f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def fmt_p(p):
    if not np.isfinite(p):
        return ""
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def pooled_metrics(preds):
    rows = []
    for (scheme, rep, target, model), g in preds.groupby(["scheme", "rep", "target", "model"]):
        err = g.y_pred - g.y_true
        sse = float((err ** 2).sum())
        sst = float(((g.y_true - g.y_true.mean()) ** 2).sum())
        rows.append(dict(scheme=scheme, rep=rep, target=target, model=model,
                         pooled_rmse=np.sqrt(sse / len(g)), pooled_r2=1 - sse / sst if sst > 0 else np.nan))
    d = pd.DataFrame(rows)
    return d.groupby(["scheme", "target", "model"], as_index=False)[["pooled_rmse", "pooled_r2"]].mean()


def corrected_t(a, b, ratio):
    d = np.asarray(a) - np.asarray(b)
    J = len(d)
    v = d.var(ddof=1)
    if J < 3 or v == 0:
        return np.nan, 1.0 if v == 0 else np.nan
    t = d.mean() / np.sqrt((1.0 / J + ratio) * v)
    return t, 2 * stats.t.sf(abs(t), J - 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", help="Folder keluaran benchmark.py")
    args = ap.parse_args()
    d = Path(args.folder)

    res = pd.read_csv(d / "results.csv")
    preds = pd.read_csv(d / "preds.csv")
    groups = pd.read_csv(d / "groups.csv")
    n_err = int(res["error"].notna().sum())
    res = res[res["error"].isna()].copy()
    schemes = [s for s in SCHEME_ORDER if s in set(res.scheme)]
    report = [f"# Laporan benchmark ENB2012\n\nBaris hasil valid: {len(res)}; baris error: {n_err}.\n"]

    # ---- 1. ringkasan metrik ------------------------------------------------
    per_fold = (res.groupby(["scheme", "target", "model"])
                .agg(n_fold=("rmse", "size"), rmse_mean=("rmse", "mean"), rmse_sd=("rmse", "std"),
                     mae_mean=("mae", "mean"), r2_mean=("r2", "mean"), r2_sd=("r2", "std"))
                .reset_index())
    summary = per_fold.merge(pooled_metrics(preds), on=["scheme", "target", "model"], how="left")
    summary["scheme"] = pd.Categorical(summary["scheme"], SCHEME_ORDER, ordered=True)
    summary = summary.sort_values(["target", "scheme", "pooled_rmse"]).reset_index(drop=True)
    summary.to_csv(d / "summary.csv", index=False)
    report.append("## 1. Ringkasan metrik\n\n`rmse_mean +- rmse_sd` = rata-rata dan SD antar fold; "
                  "`pooled_*` = semua prediksi out-of-fold digabung (dirata-rata antar pengulangan).\n")
    for target in sorted(summary.target.unique()):
        for scheme in schemes:
            s = summary[(summary.target == target) & (summary.scheme == scheme)].drop(columns=["target", "scheme"])
            report.append(f"### {target} - {scheme}\n\n{md_table(s)}\n")

    # ---- 2. generalization gap + kesepakatan peringkat ----------------------
    pm = summary.pivot_table(index=["target", "model"], columns="scheme", values="pooled_rmse", observed=False)
    gap_rows, tau_rows = [], []
    if {"randomcv", "loso"} <= set(pm.columns):
        gap = pm.reset_index()
        gap["gap_loso_over_randomcv"] = gap["loso"] / gap["randomcv"]
        gap.to_csv(d / "generalization_gap.csv", index=False)
        report.append("## 2. Generalization gap (pooled RMSE loso / randomcv)\n\n"
                      "Nilai > 1 berarti model lebih buruk pada bentuk yang belum terlihat.\n\n"
                      f"{md_table(gap)}\n")
    for a, b in combinations([s for s in ["holdout", "randomcv", "loso"] if s in pm.columns], 2):
        for target, g in pm.groupby(level="target"):
            g = g.droplevel("target")[[a, b]].dropna()
            if len(g) >= 3:
                tau, p = stats.kendalltau(g[a], g[b])
                tau_rows.append(dict(target=target, scheme_a=a, scheme_b=b, n_models=len(g), kendall_tau=tau,
                                     p_value=p, best_a=g[a].idxmin(), best_b=g[b].idxmin()))
    if tau_rows:
        tau_df = pd.DataFrame(tau_rows)
        tau_df.to_csv(d / "rank_agreement.csv", index=False)
        t2 = tau_df.assign(p_value=tau_df.p_value.map(fmt_p))
        report.append("## 3. Kesepakatan peringkat model antar skema (Kendall tau pada pooled RMSE)\n\n"
                      "tau = 1 berarti peringkat identik. Dengan sedikit model, p-value kasar.\n\n"
                      f"{md_table(t2)}\n")

    # ---- 4. Friedman + 5. uji berpasangan -----------------------------------
    fr_rows, pw_rows = [], []
    for scheme in [s for s in schemes if s in ("randomcv", "loso")]:
        for target in sorted(res.target.unique()):
            sub = res[(res.scheme == scheme) & (res.target == target)]
            # baseline trivial (dummy) tidak ikut uji antar-model; ia dibahas di bagian margin
            sub = sub[sub.model != "dummy"]
            blocks = sub.pivot_table(index=["rep", "fold"], columns="model", values="rmse").dropna()
            mse_blocks = sub.assign(mse=sub.rmse ** 2).pivot_table(index=["rep", "fold"], columns="model",
                                                                   values="mse").dropna()
            ratio = float((sub.n_test / sub.n_train).mean())
            models = list(blocks.columns)
            if len(models) < 3 or len(blocks) < 3:
                continue
            ranks = blocks.rank(axis=1).mean().sort_values()
            chi, p = stats.friedmanchisquare(*[blocks[m].to_numpy() for m in models])
            fr_rows.append(dict(scheme=scheme, target=target, n_blocks=len(blocks), n_models=len(models),
                                chi2=chi, p_value=p, best_by_rank=ranks.index[0],
                                mean_ranks="; ".join(f"{m}={r:.2f}" for m, r in ranks.items()),
                                catatan="indikatif (blok tidak independen)" if scheme == "randomcv" else ""))
            rows = []
            for a, b in combinations(models, 2):
                diff = float((blocks[a] - blocks[b]).mean())
                if scheme == "loso":
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            stat, pv = stats.wilcoxon(blocks[a], blocks[b])
                    except ValueError:
                        stat, pv = np.nan, 1.0
                    test = "Wilcoxon"
                else:
                    stat, pv = corrected_t(mse_blocks[a], mse_blocks[b], ratio)
                    test = "Nadeau-Bengio t (pada MSE)"
                rows.append(dict(scheme=scheme, target=target, model_a=a, model_b=b, test=test,
                                 mean_rmse_diff_a_minus_b=diff, stat=stat, p_raw=pv))
            adj = holm([r["p_raw"] if np.isfinite(r["p_raw"]) else 1.0 for r in rows])
            for r, pa in zip(rows, adj):
                r["p_holm"] = pa
                pw_rows.append(r)
    if fr_rows:
        fr = pd.DataFrame(fr_rows)
        fr.to_csv(d / "friedman.csv", index=False)
        report.append("## 4. Uji Friedman antar model (RMSE per fold)\n\n"
                      f"{md_table(fr.assign(p_value=fr.p_value.map(fmt_p)).drop(columns=['mean_ranks']))}\n\n"
                      "Rata-rata peringkat (1 = terbaik):\n")
        for _, r in fr.iterrows():
            report.append(f"- {r.scheme} / {r.target}: {r.mean_ranks}")
        report.append("")
    if pw_rows:
        pw = pd.DataFrame(pw_rows)
        pw.to_csv(d / "pairwise.csv", index=False)
        # terbaik vs kedua terbaik per (skema, target)
        bvs = []
        for (scheme, target), g in pw.groupby(["scheme", "target"]):
            fr_row = fr[(fr.scheme == scheme) & (fr.target == target)].iloc[0]
            order = [kv.split("=")[0] for kv in fr_row.mean_ranks.split("; ")]
            m1, m2 = order[0], order[1]
            hit = g[((g.model_a == m1) & (g.model_b == m2)) | ((g.model_a == m2) & (g.model_b == m1))].iloc[0]
            bvs.append(dict(scheme=scheme, target=target, terbaik=m1, kedua=m2, test=hit["test"],
                            p_holm=fmt_p(hit.p_holm),
                            signifikan_005="ya" if hit.p_holm < 0.05 else "tidak"))
        report.append("## 5. Model terbaik vs kedua terbaik (menurut rata-rata peringkat)\n\n"
                      f"{md_table(pd.DataFrame(bvs))}\n")
        sig = pw[pw.p_holm < 0.05]
        report.append(f"Pasangan signifikan setelah koreksi Holm (p < 0.05): {len(sig)} dari {len(pw)}. "
                      "Daftar lengkap di `pairwise.csv`.\n")

    # ---- 6. per bentuk (loso) ------------------------------------------------
    if "loso" in set(res.scheme):
        lab = groups.assign(bentuk=lambda g: "RC=" + g.X1.astype(str) + " H=" + g.X5.astype(str))
        lab = lab.set_index("group")["bentuk"]
        sh = res[res.scheme == "loso"].assign(bentuk=lambda r: r.held_group.map(lab))
        parts = []
        for target in sorted(sh.target.unique()):
            piv = sh[sh.target == target].pivot_table(index="bentuk", columns="model", values="rmse")
            piv.insert(0, "target", target)
            parts.append(piv.reset_index())
        ps = pd.concat(parts)
        ps.to_csv(d / "per_shape_loso.csv", index=False)
        report.append("## 6. RMSE per bentuk bangunan yang ditahan (loso)\n\n"
                      "RC = relative compactness (X1), H = tinggi (X5). Bentuk ekstrem menguji ekstrapolasi.\n")
        for target in sorted(sh.target.unique()):
            report.append(f"### {target}\n\n{md_table(ps[ps.target == target].drop(columns='target'))}\n")

    # ---- 7. margin terhadap baseline rata-rata -------------------------------
    if "dummy" in set(summary.model):
        base = summary[summary.model == "dummy"].set_index(["scheme", "target"])["pooled_rmse"]
        mg = summary[summary.model != "dummy"].copy()
        mg["dummy_pooled_rmse"] = [base.get((s, t), np.nan) for s, t in zip(mg.scheme, mg.target)]
        mg["rmse_ratio_to_dummy"] = mg.pooled_rmse / mg.dummy_pooled_rmse
        mg = mg[["target", "scheme", "model", "pooled_rmse", "dummy_pooled_rmse", "rmse_ratio_to_dummy"]]
        mg.to_csv(d / "margin_vs_dummy.csv", index=False)
        report.append("## 7. Margin terhadap baseline rata-rata (dummy)\n\n"
                      "`rmse_ratio_to_dummy` = pooled RMSE model / pooled RMSE prediksi rata-rata y latih. "
                      "Mendekati 1 berarti model hampir tidak lebih baik dari menebak rata-rata.\n\n"
                      f"{md_table(mg)}\n")

    # ---- 8. latih vs uji -----------------------------------------------------
    if "rmse_train" in res.columns and res["rmse_train"].notna().any():
        tt = (res.groupby(["scheme", "target", "model"])
              .agg(rmse_train=("rmse_train", "mean"), rmse_uji=("rmse", "mean"),
                   r2_train=("r2_train", "mean"), r2_uji=("r2", "mean")).reset_index())
        tt["rasio_uji_per_latih"] = tt.rmse_uji / tt.rmse_train.replace(0, np.nan)
        tt["scheme"] = pd.Categorical(tt["scheme"], SCHEME_ORDER, ordered=True)
        tt = tt.sort_values(["target", "scheme", "model"])
        tt.to_csv(d / "train_vs_test.csv", index=False)
        report.append("## 8. Metrik latih di samping uji\n\n"
                      "Rasio uji/latih jauh di atas 1 menandakan overfitting atau pergeseran distribusi "
                      "(pada loso, pergeseran bentuk).\n\n"
                      f"{md_table(tt)}\n")

    # ---- 9. sebaran antar-seed (mlp, nam) ------------------------------------
    if "n_seeds" in res.columns and (res["n_seeds"] > 1).any():
        sd = (res[res.n_seeds > 1].groupby(["scheme", "target", "model"])
              .agg(n_seeds=("n_seeds", "first"), rmse_ensemble=("rmse", "mean"),
                   rmse_per_seed_mean=("seed_rmse_mean", "mean"), sd_antar_seed=("seed_rmse_sd", "mean"),
                   min_seed=("seed_rmse_min", "mean"), max_seed=("seed_rmse_max", "mean")).reset_index())
        sd.to_csv(d / "seed_spread.csv", index=False)
        report.append("## 9. Sebaran antar-seed untuk model neural (rata-rata antar fold)\n\n"
                      "`rmse_ensemble` adalah RMSE model akhir yang merata-ratakan semua seed. "
                      "`rmse_per_seed_mean` dan `sd_antar_seed` menunjukkan satu seed sendirian. "
                      "Laporkan mean +- SD ini, jangan seed terbaik.\n\n"
                      f"{md_table(sd)}\n")

    # ---- 10. optimum di tepi rentang pencarian -------------------------------
    try:
        import json as _json
        import argparse as _ap
        import sys as _sys
        _sys.path.insert(0, str(Path(__file__).resolve().parent))
        import benchmark as _bm
        spaces = {k: v["space"] for k, v in _bm.build_models(
            _ap.Namespace(quick=False, seed=42, final_seeds=5)).items()}
        rows = []
        tuned = res[res.best_params.notna() & (res.best_params != "{}")]
        for model, g in tuned.groupby("model"):
            params = [_json.loads(s) for s in g.best_params]
            for key, dist in spaces.get(model, {}).items():
                if not hasattr(dist, "support"):
                    continue  # kategorikal: dilewati
                lo, hi = dist.support()
                vals = np.array([p.get(f"model__{key}") for p in params if f"model__{key}" in p], dtype=float)
                if len(vals) == 0 or not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
                    continue
                is_log = (dist.dist.name == "loguniform")
                z = (np.log(vals) - np.log(lo)) / (np.log(hi) - np.log(lo)) if is_log else (vals - lo) / (hi - lo)
                rows.append(dict(model=model, parameter=key, rentang=f"{lo:.3g}..{hi:.3g}" + (" (log)" if is_log else ""),
                                 n=len(vals), pct_di_tepi_bawah=100 * float(np.mean(z <= 0.05)),
                                 pct_di_tepi_atas=100 * float(np.mean(z >= 0.95))))
        if rows:
            ed = pd.DataFrame(rows)
            ed["perlu_perlebar_rentang"] = np.where((ed.pct_di_tepi_bawah >= 30) | (ed.pct_di_tepi_atas >= 30),
                                                    "ya", "tidak")
            ed.to_csv(d / "edge_check.csv", index=False)
            report.append("## 10. Cek optimum di tepi rentang pencarian\n\n"
                          "Persentase fold yang memilih nilai di 5% terluar rentang. Jika sering (>= 30%), "
                          "perlebar rentang dan cari ulang. Parameter kategorikal dilewati. Batas alami yang tidak "
                          "bisa diperlebar (mis. `max_leaves`=2, `min_samples_leaf`=1) berarti model sederhana "
                          "dipilih, bukan rentang yang terlalu sempit.\n\n"
                          f"{md_table(ed, 1)}\n")
    except Exception as e:  # noqa: BLE001
        report.append(f"## 10. Cek optimum di tepi rentang\n\nDilewati: {type(e).__name__}: {e}\n")

    # ---- 11. bootstrap CI untuk holdout (n uji kecil) ------------------------
    if "holdout" in set(preds.scheme):
        rng = np.random.default_rng(0)
        brow = []
        for (target, model), g in preds[preds.scheme == "holdout"].groupby(["target", "model"]):
            e2 = (g.y_pred.to_numpy() - g.y_true.to_numpy()) ** 2
            idx = rng.integers(0, len(e2), size=(2000, len(e2)))
            boots = np.sqrt(e2[idx].mean(axis=1))
            brow.append(dict(target=target, model=model, n_uji=len(e2), rmse=float(np.sqrt(e2.mean())),
                             ci95_low=float(np.percentile(boots, 2.5)), ci95_high=float(np.percentile(boots, 97.5))))
        bs = pd.DataFrame(brow).sort_values(["target", "rmse"])
        bs.to_csv(d / "holdout_bootstrap_ci.csv", index=False)
        report.append("## 11. RMSE holdout dengan interval kepercayaan bootstrap 95%\n\n"
                      "Hanya satu split dengan sekitar 154 kasus uji, jadi selisih yang lebih kecil dari lebar "
                      "interval bukan bukti satu model lebih baik. Interval ini hanya memuat variasi sampel uji, "
                      "bukan variasi pemilihan data latih.\n\n"
                      f"{md_table(bs)}\n")

    # ---- 12. efisiensi -------------------------------------------------------
    eff = (res.groupby("model")
           .agg(family=("family", "first"), tuned=("tuned", "first"), n_iter=("n_iter", "first"),
                tuning_s=("tune_time_s", "median"), fit_akhir_s=("final_fit_time_s", "median"),
                predict_s=("predict_time_s", "median"))
           .reset_index())
    eff.to_csv(d / "efficiency.csv", index=False)
    report.append("## 12. Efisiensi (median per fold luar, detik)\n\n"
                  "`tuning_s` mencakup seluruh pencarian hyperparameter; `fit_akhir_s` hanya satu fit "
                  "akhir; `predict_s` untuk seluruh data uji fold. Waktu bergantung pada mesin dan n_jobs.\n\n"
                  f"{md_table(eff, 4)}\n")

    (d / "report.md").write_text("\n".join(report))
    print(f"Selesai. Lihat {d/'report.md'} dan CSV pendukung di {d}/")


if __name__ == "__main__":
    main()
