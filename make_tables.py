#!/usr/bin/env python3
"""
make_tables.py - tabel untuk laporan yang diminta panduan dosen, dibuat dari hasil benchmark.

  python make_tables.py --results hasil_gabungan --runs . --out tables [--data ENB2012_data.csv]

Menghasilkan di --out:
  tuning_table.md/.csv     model x hyperparameter: distribusi, rentang, metode pencarian, anggaran,
                           dan nilai yang TERPILIH (median [min-maks] antar fold luar, per skema)
  tuning_chosen_long.csv   versi panjang (per skema dan target) untuk lampiran
  model_ladder.md          tangga model: tingkat, wakil, dituning atau tidak, jumlah hyperparameter
  reproducibility.md       perangkat keras, versi perangkat lunak, seed, anggaran tuning, hash berkas
Tidak melatih apa pun; hanya membaca results.csv, meta.json, splits.json.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import benchmark as bm  # noqa: E402

TIER = {"dummy": (0, "baseline trivial"), "linear": (1, "klasik (linear)"), "ridge": (1, "klasik (linear + L2)"),
        "svr": (2, "kernel"), "rf": (3, "pohon: bagging"), "xgb": (4, "pohon: boosting"),
        "mlp": (5, "jaringan saraf (model besar)"), "nam": (6, "glass-box: jaringan aditif"),
        "ebm": (6, "glass-box: boosting aditif"), "ebm_ga2m": (6, "glass-box: aditif + interaksi"),
        "tabpfn": (7, "model fondasi tabular")}


def md_table(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |")
    return "\n".join(out)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dist_info(dist):
    if isinstance(dist, (list, tuple)):
        return "kategorikal", "{" + ", ".join(str(x) for x in dist) + "}", True
    lo, hi = dist.support()
    kind = {"loguniform": "log-uniform", "uniform": "uniform", "randint": "bilangan bulat seragam"}.get(
        dist.dist.name, dist.dist.name)
    return kind, f"{lo:.3g} .. {hi:.3g}", False


def fmt_num(x):
    return f"{x:.3g}"


def tuning_tables(res, out, args_ns):
    models = bm.build_models(args_ns)
    tuned = res[res.best_params.notna() & (res.best_params != "{}") & (res.best_params != "")].copy()
    long_rows, wide = [], []
    n_iter = int(res.loc[res.tuned.astype(bool), "n_iter"].max()) if res.tuned.astype(bool).any() else 0
    for model, g in tuned.groupby("model"):
        spec = models.get(model)
        if spec is None:
            continue
        parsed = [(r.scheme, r.target, json.loads(r.best_params)) for r in g.itertuples()]
        for key, dist in spec["space"].items():
            kind, rng, is_cat = dist_info(dist)
            row = dict(model=model, family=spec["family"], hyperparameter=key.split("__")[-1], distribusi=kind, rentang=rng,
                       metode="RandomizedSearchCV", n_percobaan=n_iter,
                       skor="RMSE validasi rata-rata antar fold dalam (neg_root_mean_squared_error)")
            for scheme in sorted(set(s for s, _, _ in parsed)):
                vals = [p.get(f"model__{key}") for s, _, p in parsed if s == scheme and f"model__{key}" in p]
                if not vals:
                    continue
                if is_cat:
                    cnt = pd.Series([str(v) for v in vals]).value_counts()
                    row[f"terpilih_{scheme}"] = "; ".join(f"{k} ({v}/{len(vals)})" for k, v in cnt.head(3).items())
                else:
                    a = np.array(vals, dtype=float)
                    row[f"terpilih_{scheme}"] = (f"{fmt_num(np.median(a))} [{fmt_num(a.min())}-{fmt_num(a.max())}]"
                                                 f" (n={len(a)})")
                for target in sorted(set(t for s, t, _ in parsed if s == scheme)):
                    v2 = [p.get(f"model__{key}") for s, t, p in parsed
                          if s == scheme and t == target and f"model__{key}" in p]
                    if is_cat:
                        long_rows.append(dict(model=model, hyperparameter=key.split("__")[-1], scheme=scheme, target=target,
                                              n=len(v2), modus=pd.Series([str(v) for v in v2]).mode().iat[0]))
                    else:
                        a2 = np.array(v2, dtype=float)
                        long_rows.append(dict(model=model, hyperparameter=key.split("__")[-1], scheme=scheme, target=target,
                                              n=len(a2), median=np.median(a2), q25=np.percentile(a2, 25),
                                              q75=np.percentile(a2, 75), min=a2.min(), max=a2.max()))
            wide.append(row)
    cv = ("CV dalam: GroupKFold(5) pada LOSO; KFold(5, acak) pada holdout/randomcv. "
          "Kombinasi dicuplik dengan seed tetap, jadi daftar kandidatnya sama di semua fold.")
    wdf = pd.DataFrame(wide)
    wdf.to_csv(out / "tuning_table.csv", index=False)
    if long_rows:
        pd.DataFrame(long_rows).to_csv(out / "tuning_chosen_long.csv", index=False)
    notuned = [m for m in res.model.unique() if m in models and not models[m]["space"]]
    nt = ", ".join(f"`{m}`" for m in sorted(notuned)) or "-"
    text = ("# Tabel tuning\n\n"
            f"Semua model yang dituning memakai anggaran yang sama: **{n_iter} percobaan** `RandomizedSearchCV`, "
            f"skor RMSE. {cv}\n\n"
            f"Tidak dituning (tidak punya hyperparameter yang dicari): {nt}. "
            "MLP dan NAM: model akhir adalah rata-rata beberapa seed (lihat `reproducibility.md`).\n\n"
            "`terpilih_*` = median [min-maks] nilai terpilih antar fold luar dan target (n = jumlah fit yang dituning).\n\n"
            + (md_table(wdf.drop(columns=["metode", "n_percobaan", "skor", "family"])) if len(wdf) else "(kosong)")
            + "\n")
    (out / "tuning_table.md").write_text(text)
    return wdf


def ladder_table(res, out, args_ns):
    models = bm.build_models(args_ns)
    rows = []
    for m in sorted(res.model.unique(), key=lambda x: (TIER.get(x, (99, ""))[0], x)):
        if m not in models:
            continue
        t = TIER.get(m, (99, models[m]["family"]))
        sub = res[res.model == m]
        rows.append({"tingkat": t[0], "model": m, "keluarga": t[1], "dituning": "ya" if models[m]["space"] else "tidak",
                     "jumlah_hyperparameter": len(models[m]["space"]),
                     "skema_tersedia": ", ".join(sorted(sub.scheme.unique())),
                     "n_baris_hasil": len(sub), "n_seed_model_akhir": int(sub.n_seeds.max()) if "n_seeds" in sub else 1})
    df = pd.DataFrame(rows)
    df.to_csv(out / "model_ladder.csv", index=False)
    txt = ("# Tangga model\n\nSetiap tingkat punya wakil, semuanya lewat jalur yang sama: split beku, praproses di dalam "
           "pipeline (dipelajari dari data latih saja), anggaran tuning sama.\n\n" + md_table(df) + "\n")
    (out / "model_ladder.md").write_text(txt)


def reproducibility(run_dirs, out, data_path):
    rows, verkeys = [], ["python", "sklearn", "numpy", "pandas", "xgboost", "interpret", "torch", "tabpfn"]
    for d in run_dirs:
        mp = d / "meta.json"
        if not mp.exists():
            continue
        m = json.loads(mp.read_text())
        a = m.get("args", {})
        sp = d / "splits.json"
        # model, skema, dan jumlah baris dibaca dari results.csv: meta.json hasil gabungan (mis. keluaran P5 di Kaggle)
        # hanya menyimpan meta satu run, sehingga daftar `models` di sana tidak menggambarkan isi folder.
        rp = d / "results.csv"
        if rp.exists():
            rr = pd.read_csv(rp, usecols=["scheme", "model"])
            models_txt, schemes_txt, n_rows = ",".join(sorted(rr["model"].unique())), ",".join(sorted(rr["scheme"].unique())), len(rr)
        else:
            models_txt, schemes_txt, n_rows = ",".join(m.get("models", [])), a.get("schemes"), None
        rows.append({"run": d.name, "python": m.get("python"), "platform": m.get("platform"),
                     "processor": m.get("processor"), "cpu_count": m.get("cpu_count"),
                     **{k: m.get(k) for k in verkeys[1:]},
                     "n_jobs": a.get("n_jobs"), "seed": a.get("seed"), "seed_split": a.get("seed_split"),
                     "n_iter": a.get("n_iter"), "inner": a.get("inner"), "k": a.get("k"), "repeats": a.get("repeats"),
                     "final_seeds": a.get("final_seeds"), "models": models_txt,
                     "schemes": schemes_txt, "n_baris": n_rows, "data_rows": m.get("data_rows"),
                     "n_shape_groups": m.get("n_shape_groups"),
                     "splits_sha256": sha256(sp)[:16] if sp.exists() else ""})
    if not rows:
        return None
    df = pd.DataFrame(rows)
    df.to_csv(out / "reproducibility.csv", index=False)
    same = ["python", "sklearn", "numpy", "pandas", "xgboost", "interpret", "torch", "platform", "cpu_count",
            "seed", "seed_split", "n_iter", "inner", "k", "repeats", "final_seeds", "data_rows", "n_shape_groups"]
    diff = [c for c in same if df[c].astype(str).nunique() > 1]
    txt = ["# Perangkat, versi, dan pengaturan run\n"]
    if diff:
        txt.append("**PERINGATAN: kolom ini berbeda antar run yang digabung:** " + ", ".join(f"`{c}`" for c in diff)
                   + ". Anggaran tuning atau seed yang berbeda membuat perbandingan tidak adil; versi/perangkat "
                   "berbeda boleh tetapi harus dilaporkan.\n")
    else:
        txt.append("Perangkat, versi, seed, dan anggaran tuning sama di semua folder yang diperiksa. Catatan: bila sebuah folder adalah "
                   "hasil gabungan beberapa run (mis. keluaran notebook P5), `meta.json`-nya hanya memuat meta satu run; versi library "
                   "run lain di dalamnya tidak tercatat terpisah.\n")
    # tabel tegak untuk run pertama (ringkas), lalu tabel per run
    first = df.iloc[0].drop(["run", "models", "schemes", "n_baris", "splits_sha256"])
    ringkas = pd.DataFrame({"item": first.index, "nilai": first.values})
    txt.append("## Ringkasan (run pertama)\n\n" + md_table(ringkas) + "\n")
    txt.append("## Per run\n\nKolom `models`, `schemes`, dan `n_baris` dibaca dari `results.csv` tiap folder (n_baris termasuk baris ganda "
               "yang dibuang saat penggabungan).\n\n"
               + md_table(df[["run", "models", "schemes", "n_baris", "n_jobs", "cpu_count", "splits_sha256"]]) + "\n")
    if data_path and Path(data_path).exists():
        txt.append(f"## Berkas data\n\n`{Path(data_path).name}` SHA-256: `{sha256(data_path)}`\n")
    txt.append("## Cara mereproduksi\n\n1. Pasang versi di atas (lihat `requirements.txt`).\n"
               "2. Jalankan `run.py` dengan `--seed` dan `--seed-split` yang sama dan anggaran tuning yang sama.\n"
               "3. Bandingkan `splits_sha256` dan `results.csv`. Pada mesin dan versi yang sama, hasil tidak "
               "bergantung pada `--n-jobs` (diuji pada data sintetis: selisih 0). Antar mesin/versi, selisih "
               "numerik kecil mungkin muncul dan belum diuji.\n")
    (out / "reproducibility.md").write_text("\n".join(txt))
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, help="folder gabungan (results.csv, meta.json)")
    ap.add_argument("--runs", default=None, help="folder induk yang berisi hasil_*/meta.json untuk tabel versi")
    ap.add_argument("--out", default="tables")
    ap.add_argument("--data", default=None, help="berkas data untuk hash (opsional)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = pd.read_csv(Path(a.results) / "results.csv")
    res = res[res["error"].isna() | (res["error"] == "")]
    import argparse as _ap
    ns = _ap.Namespace(quick=False, seed=42, final_seeds=5)
    tuning_tables(res, out, ns)
    ladder_table(res, out, ns)
    run_dirs = sorted(p for p in Path(a.runs).glob("hasil_*") if p.is_dir() and p.name != "hasil_gabungan") if a.runs else []
    if not run_dirs:
        run_dirs = [Path(a.results)]
    reproducibility(run_dirs, out, a.data)
    print("Tabel ditulis di", out, ":", ", ".join(sorted(p.name for p in out.iterdir())))


if __name__ == "__main__":
    main()
