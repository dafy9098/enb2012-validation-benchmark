#!/usr/bin/env python3
"""
benchmark.py - Benchmark lintas keluarga model pada UCI Energy Efficiency (ENB2012).

Yang dikerjakan skrip ini
-------------------------
Untuk tiap target (Y1 = Heating Load, Y2 = Cooling Load, satu model per target) dan
tiap model, skrip menjalankan tiga skema validasi:

  holdout   : satu split acak 80:20 (random_state tetap). Sebanding dengan proposal
              dan literatur.
  randomcv  : RepeatedKFold(k=10, repeats=3) acak. Dasar untuk uji Nadeau-Bengio.
  loso      : Leave-One-Shape-Out. 12 fold, tiap fold menahan satu bentuk bangunan
              (grup = tuple X1..X5) sehingga model diuji pada bentuk yang belum
              pernah dilihat.

Keadilan tuning (inti desain)
-----------------------------
* Semua model yang punya hyperparameter mendapat anggaran yang SAMA:
  RandomizedSearchCV dengan n_iter percobaan (default 20), CV dalam (inner CV)
  yang sama, metrik pemilihan sama (RMSE).
* Tuning dilakukan di dalam setiap fold luar (nested CV). Data uji fold luar
  tidak pernah dipakai untuk memilih hyperparameter.
* Pada skema loso, CV dalam juga berbasis grup (GroupKFold), supaya pemilihan
  hyperparameter tidak melihat bentuk yang sama di train dan validasi.
* Model tanpa hyperparameter (linear) atau tanpa tuning (TabPFN, dipakai default)
  ditandai kolom `tuned=False` di results.csv. Laporkan itu apa adanya.
* MLP/NAM: tuning memakai 1 seed (murah), model akhir dirata-rata dari
  `--final-seeds` seed.

Keluaran (folder --out)
-----------------------
  results.csv : satu baris per (skema, fold, target, model): RMSE, MAE, R2, waktu,
                hyperparameter terpilih, pesan error bila ada.
  preds.csv   : prediksi out-of-fold (untuk metrik gabungan/pooled).
  groups.csv  : pemetaan grup bentuk bangunan.
  splits.json : indeks latih/uji setiap fold (agar split bisa diulang persis).
  Kolom tambahan di results.csv: rmse_train/r2_train (latih di samping uji) dan
  seed_rmse_* (sebaran antar-seed untuk mlp/nam; n_seeds > 1).
  meta.json   : argumen dan versi library.

Contoh
------
  python benchmark.py --data ENB2012_data.xlsx --out hasil
  python benchmark.py --data ENB2012_data.xlsx --models linear,ridge,svr,rf,xgb,mlp,ebm,nam
  python benchmark.py --synthetic --quick --out /tmp/uji      # hanya uji kode, hasil tidak bermakna
  python benchmark.py --data ENB2012_data.xlsx --out hasil --resume   # lanjut bila terputus
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import loguniform, randint, uniform
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    LeaveOneGroupOut,
    RandomizedSearchCV,
    RepeatedKFold,
    train_test_split,
)
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVR

FEATURES = [f"X{i}" for i in range(1, 9)]
TARGETS = ["Y1", "Y2"]
NUM = ["X1", "X2", "X3", "X4", "X5", "X7"]  # numerik -> StandardScaler
CAT = ["X6", "X8"]  # diskret -> one-hot
SHAPE_COLS = ["X1", "X2", "X3", "X4", "X5"]  # menentukan 12 bentuk dasar
ALL_SCHEMES = ["holdout", "randomcv", "loso"]
DEFAULT_MODELS = ["dummy", "linear", "ridge", "svr", "rf", "xgb", "mlp", "ebm"]
OPTIONAL_MODELS = ["nam", "tabpfn", "ebm_ga2m"]


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def load_data(path):
    p = Path(path)
    df = pd.read_excel(p) if p.suffix.lower() in (".xlsx", ".xls") else pd.read_csv(p)
    df = df.iloc[:, :10].copy()
    df.columns = FEATURES + TARGETS  # urutan kolom UCI: X1..X8, Y1, Y2
    df = df.apply(pd.to_numeric, errors="coerce").dropna().reset_index(drop=True)
    df["X6"] = df["X6"].round().astype(int)
    df["X8"] = df["X8"].round().astype(int)
    return df


_SHAPES = [
    (0.98, 514.5, 294.0, 110.25, 7.0), (0.90, 563.5, 318.5, 122.5, 7.0),
    (0.86, 588.0, 294.0, 147.0, 7.0), (0.82, 612.5, 318.5, 147.0, 7.0),
    (0.79, 637.0, 343.0, 147.0, 7.0), (0.76, 661.5, 416.5, 122.5, 7.0),
    (0.74, 686.0, 245.0, 220.5, 3.5), (0.71, 710.5, 269.5, 220.5, 3.5),
    (0.69, 735.0, 294.0, 220.5, 3.5), (0.66, 759.5, 318.5, 220.5, 3.5),
    (0.64, 784.0, 343.0, 220.5, 3.5), (0.62, 808.5, 367.5, 220.5, 3.5),
]


def synthetic_data(seed=0):
    """Data SINTETIS berstruktur seperti ENB2012 (12 bentuk x 4 orientasi x 16 kaca).
    Hanya untuk menguji bahwa kode berjalan. Hasilnya tidak bermakna ilmiah."""
    rng = np.random.default_rng(seed)
    glaz = [(0.0, 0)] + [(a, d) for a in (0.10, 0.25, 0.40) for d in (1, 2, 3, 4, 5)]
    rows = []
    for s in _SHAPES:
        for o in (2, 3, 4, 5):
            for a, d in glaz:
                x1, x2, x3, x4, x5 = s
                y1 = 40 * (x1 - 0.55) + 4 * x5 - 0.02 * x4 + 12 * a + 0.3 * d * (a > 0) + rng.normal(0, 0.3)
                y2 = 20 * (x1 - 0.55) + 3 * x5 + 8 * a + 0.5 * d * (a > 0) + 0.2 * o + rng.normal(0, 0.5)
                rows.append([x1, x2, x3, x4, x5, o, a, d, y1 + 5, y2 + 10])
    return pd.DataFrame(rows, columns=FEATURES + TARGETS)


def make_groups(df):
    keys = df[SHAPE_COLS].round(4).astype(str).agg("|".join, axis=1)
    codes, uniques = pd.factorize(keys)
    table = (
        df.assign(group=codes).groupby("group")[SHAPE_COLS].first().reset_index()
        .merge(pd.Series(codes).value_counts().rename("n").rename_axis("group").reset_index(), on="group")
    )
    return codes, table


# ----------------------------------------------------------------------------
# Estimator pembantu
# ----------------------------------------------------------------------------
class SeedEnsemble(BaseEstimator, RegressorMixin):
    """Rata-rata prediksi dari n_seeds salinan `base` dengan seed berbeda."""

    def __init__(self, base=None, n_seeds=1, random_state=0):
        self.base = base
        self.n_seeds = n_seeds
        self.random_state = random_state

    def fit(self, X, y):
        self.models_ = []
        for i in range(int(self.n_seeds)):
            m = clone(self.base)
            seed = int(self.random_state) + i
            for k in m.get_params(deep=True):
                if k == "random_state" or k.endswith("__random_state"):
                    m.set_params(**{k: seed})
            self.models_.append(m.fit(X, y))
        return self

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.models_], axis=0)


class NAMRegressor(BaseEstimator, RegressorMixin):
    """Neural Additive Model sederhana (PyTorch): satu MLP kecil per fitur asli,
    keluarannya dijumlahkan. Fitur one-hot X6 dan X8 masing-masing satu blok.
    Mengikuti urutan kolom ColumnTransformer: 6 numerik, 4 (X6), 6 (X8)."""

    def __init__(self, hidden=32, n_layers=2, dropout=0.0, lr=3e-3, weight_decay=1e-4,
                 epochs=300, batch_size=64, patience=25, block_sizes=(1, 1, 1, 1, 1, 1, 4, 6),
                 random_state=0):
        self.hidden = hidden
        self.n_layers = n_layers
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.block_sizes = block_sizes
        self.random_state = random_state

    def _build(self):
        import torch.nn as nn

        sizes = list(self.block_sizes)

        class Net(nn.Module):
            def __init__(s):
                super().__init__()
                s.bounds, start = [], 0
                for d in sizes:
                    s.bounds.append((start, start + d))
                    start += d
                subs = []
                for d in sizes:
                    layers, cur = [], d
                    for _ in range(int(self.n_layers)):
                        layers += [nn.Linear(cur, int(self.hidden)), nn.ReLU(), nn.Dropout(self.dropout)]
                        cur = int(self.hidden)
                    layers.append(nn.Linear(cur, 1))
                    subs.append(nn.Sequential(*layers))
                s.subs = nn.ModuleList(subs)
                s.bias = nn.Parameter(__import__("torch").zeros(1))

            def forward(s, x):
                out = s.bias
                for (a, b), net in zip(s.bounds, s.subs):
                    out = out + net(x[:, a:b]).squeeze(-1)
                return out

        return Net()

    def fit(self, X, y):
        import torch
        import torch.nn.functional as F

        torch.set_num_threads(1)
        torch.manual_seed(int(self.random_state))
        rng = np.random.default_rng(int(self.random_state))
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)
        self.y_mean_ = float(y.mean())
        self.y_std_ = float(y.std()) or 1.0
        xt = torch.from_numpy(X)
        yt = torch.from_numpy((y - self.y_mean_) / self.y_std_)
        idx = rng.permutation(len(X))
        n_val = max(1, int(0.15 * len(X)))
        va, trn = idx[:n_val], idx[n_val:]
        va_t = torch.as_tensor(va, dtype=torch.long)
        net = self._build()
        opt = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        best, best_state, bad = np.inf, None, 0
        for _ in range(int(self.epochs)):
            net.train()
            perm = rng.permutation(trn)
            for i in range(0, len(perm), int(self.batch_size)):
                b = torch.as_tensor(perm[i:i + int(self.batch_size)], dtype=torch.long)
                opt.zero_grad()
                F.mse_loss(net(xt[b]), yt[b]).backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                v = F.mse_loss(net(xt[va_t]), yt[va_t]).item()
            if v < best - 1e-6:
                best, bad = v, 0
                best_state = {k: t.clone() for k, t in net.state_dict().items()}
            else:
                bad += 1
                if bad >= int(self.patience):
                    break
        net.load_state_dict(best_state)
        net.eval()
        self.net_ = net
        return self

    def predict(self, X):
        import torch

        with torch.no_grad():
            z = self.net_(torch.from_numpy(np.asarray(X, dtype=np.float32))).numpy()
        return z * self.y_std_ + self.y_mean_


# ----------------------------------------------------------------------------
# Daftar model + ruang pencarian (anggaran sama: n_iter percobaan untuk semua)
# ----------------------------------------------------------------------------
def build_models(args):
    q = args.quick
    seed = args.seed

    def prep():
        return ColumnTransformer([
            ("num", StandardScaler(), NUM),
            ("cat", OneHotEncoder(categories=[[2, 3, 4, 5], [0, 1, 2, 3, 4, 5]],
                                  handle_unknown="ignore", sparse_output=False), CAT),
        ])

    def pipe(est, raw=False):
        return Pipeline([("model", est)]) if raw else Pipeline([("prep", prep()), ("model", est)])

    M = {}
    # Baseline trivial (anak tangga paling bawah): selalu memprediksi rata-rata y latih.
    M["dummy"] = dict(family="trivial (rata-rata y)", make=lambda: pipe(DummyRegressor(strategy="mean")), space={})
    M["linear"] = dict(family="linear", make=lambda: pipe(LinearRegression()), space={})
    M["ridge"] = dict(family="linear (L2)", make=lambda: pipe(Ridge()),
                      space={"alpha": loguniform(1e-4, 1e2)})
    M["svr"] = dict(
        family="kernel",
        make=lambda: pipe(TransformedTargetRegressor(regressor=SVR(kernel="rbf"), transformer=StandardScaler())),
        space={"regressor__C": loguniform(1e-1, 1e3), "regressor__gamma": loguniform(1e-3, 1e0),
               "regressor__epsilon": loguniform(1e-3, 1e-1)})
    M["rf"] = dict(
        family="bagging",
        make=lambda: pipe(RandomForestRegressor(n_estimators=100 if q else 300, random_state=seed, n_jobs=1)),
        space={"max_depth": randint(4, 30), "min_samples_leaf": randint(1, 8),
               "max_features": uniform(0.3, 0.7)})

    def make_xgb():
        from xgboost import XGBRegressor
        return pipe(XGBRegressor(tree_method="hist", n_jobs=1, random_state=seed, verbosity=0))

    M["xgb"] = dict(
        family="boosting", make=make_xgb,
        space={"n_estimators": randint(100, 600), "learning_rate": loguniform(2e-2, 3e-1),
               "max_depth": randint(2, 8), "subsample": uniform(0.6, 0.4),
               "colsample_bytree": uniform(0.6, 0.4), "reg_lambda": loguniform(1e-2, 1e1),
               "min_child_weight": randint(1, 6)})

    def make_mlp():
        base = TransformedTargetRegressor(
            regressor=MLPRegressor(max_iter=300 if q else 1000, early_stopping=True,
                                   validation_fraction=0.15, n_iter_no_change=20, random_state=seed),
            transformer=StandardScaler())
        return pipe(SeedEnsemble(base=base, n_seeds=1, random_state=seed))

    M["mlp"] = dict(
        family="neural net (MLP)", make=make_mlp,
        space={"base__regressor__hidden_layer_sizes": [(32,), (64,), (128,), (64, 32), (32, 32), (128, 64)],
               "base__regressor__alpha": loguniform(1e-6, 1e-1),
               "base__regressor__learning_rate_init": loguniform(1e-3, 3e-2),
               "base__regressor__activation": ["relu", "tanh"]},
        final_params={"model__n_seeds": args.final_seeds})

    def make_nam():
        base = NAMRegressor(epochs=100 if q else 300, random_state=seed)
        return pipe(SeedEnsemble(base=base, n_seeds=1, random_state=seed))

    M["nam"] = dict(
        family="neural additive (embedded)", make=make_nam,
        space={"base__hidden": randint(8, 65), "base__n_layers": randint(1, 3),
               "base__dropout": uniform(0.0, 0.2), "base__lr": loguniform(1e-3, 1e-2),
               "base__weight_decay": loguniform(1e-6, 1e-2)},
        final_params={"model__n_seeds": args.final_seeds})

    ebm_types = ["continuous"] * 5 + ["nominal"] + ["continuous"] + ["nominal"]  # X6 dan X8 nominal

    def make_ebm(interactions):
        def _mk():
            from interpret.glassbox import ExplainableBoostingRegressor
            return pipe(ExplainableBoostingRegressor(
                interactions=interactions, outer_bags=4, max_rounds=500 if q else 3000,
                feature_types=ebm_types, random_state=seed, n_jobs=1), raw=True)
        return _mk

    ebm_space = {"learning_rate": loguniform(5e-3, 1e-1), "max_leaves": randint(2, 6),
                 "min_samples_leaf": randint(2, 12)}
    M["ebm"] = dict(family="additive (embedded, EBM)", make=make_ebm(0), space=ebm_space)
    M["ebm_ga2m"] = dict(family="additive + 2-way interaksi", make=make_ebm(8), space=ebm_space)

    def make_tabpfn():
        from tabpfn import TabPFNRegressor
        return pipe(TabPFNRegressor(random_state=seed, device="cpu"), raw=True)

    M["tabpfn"] = dict(family="tabular foundation model", make=make_tabpfn, space={})
    return M


def check_available(names):
    ok = []
    needs = {"xgb": "xgboost", "ebm": "interpret", "ebm_ga2m": "interpret", "nam": "torch", "tabpfn": "tabpfn"}
    for n in names:
        mod = needs.get(n)
        if mod:
            try:
                __import__(mod)
            except Exception as e:  # noqa: BLE001
                print(f"[PERINGATAN] model '{n}' dilewati: library '{mod}' tidak tersedia ({type(e).__name__})",
                      file=sys.stderr)
                continue
        ok.append(n)
    return ok


# ----------------------------------------------------------------------------
# Skema validasi
# ----------------------------------------------------------------------------
def make_splits(scheme, n, groups, args):
    idx = np.arange(n)
    if scheme == "holdout":
        tr, te = train_test_split(idx, test_size=0.2, random_state=args.seed_split)
        return [dict(rep=0, fold=0, held=-1, tr=tr, te=te)]
    if scheme == "randomcv":
        rkf = RepeatedKFold(n_splits=args.k, n_repeats=args.repeats, random_state=args.seed_split)
        return [dict(rep=i // args.k, fold=i % args.k, held=-1, tr=tr, te=te)
                for i, (tr, te) in enumerate(rkf.split(idx))]
    if scheme == "loso":
        out = []
        for i, (tr, te) in enumerate(LeaveOneGroupOut().split(idx, groups=groups)):
            out.append(dict(rep=0, fold=i, held=int(np.unique(groups[te])[0]), tr=tr, te=te))
        return out
    raise ValueError(scheme)


def inner_cv(scheme, args):
    if scheme == "loso":
        return GroupKFold(n_splits=args.inner)
    return KFold(n_splits=args.inner, shuffle=True, random_state=0)


def _jsonable(o):
    return o.item() if hasattr(o, "item") else str(o)


def run_task(task, X, Y, groups, args):
    spec = build_models(args)[task["model"]]
    tr, te, target, scheme = task["tr"], task["te"], task["target"], task["scheme"]
    rec = dict(scheme=scheme, rep=task["rep"], fold=task["fold"], held_group=task["held"], target=target,
               model=task["model"], family=spec["family"], tuned=bool(spec["space"]) and not args.no_tune,
               n_iter=args.n_iter if spec["space"] and not args.no_tune else 0,
               n_train=len(tr), n_test=len(te), rmse=np.nan, mae=np.nan, r2=np.nan,
               rmse_train=np.nan, r2_train=np.nan,
               n_seeds=1, seed_rmse_mean=np.nan, seed_rmse_sd=np.nan, seed_rmse_min=np.nan, seed_rmse_max=np.nan,
               tune_time_s=np.nan, final_fit_time_s=np.nan, predict_time_s=np.nan, best_params="", error="")
    preds = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            Xtr, Xte = X.iloc[tr], X.iloc[te]
            ytr = Y[target].to_numpy()[tr]
            yte = Y[target].to_numpy()[te]
            est = spec["make"]()
            best = {}
            t0 = time.perf_counter()
            if spec["space"] and not args.no_tune:
                grid = {f"model__{k}": v for k, v in spec["space"].items()}
                search = RandomizedSearchCV(
                    est, grid, n_iter=args.n_iter, cv=inner_cv(scheme, args),
                    scoring="neg_root_mean_squared_error", random_state=args.seed,
                    n_jobs=1, refit=False, error_score="raise")
                kw = {"groups": groups[tr]} if scheme == "loso" else {}
                search.fit(Xtr, ytr, **kw)
                cvr = search.cv_results_
                best = cvr["params"][int(np.flatnonzero(cvr["rank_test_score"] == 1)[0])]
            rec["tune_time_s"] = time.perf_counter() - t0
            final = clone(est).set_params(**{**best, **spec.get("final_params", {})})
            t0 = time.perf_counter()
            final.fit(Xtr, ytr)
            rec["final_fit_time_s"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            yp = final.predict(Xte)
            rec["predict_time_s"] = time.perf_counter() - t0
            rec["rmse"] = float(np.sqrt(mean_squared_error(yte, yp)))
            rec["mae"] = float(mean_absolute_error(yte, yp))
            rec["r2"] = float(r2_score(yte, yp))
            # Metrik data latih (untuk melihat overfitting: latih di samping uji)
            yp_tr = final.predict(Xtr)
            rec["rmse_train"] = float(np.sqrt(mean_squared_error(ytr, yp_tr)))
            rec["r2_train"] = float(r2_score(ytr, yp_tr))
            # Sebaran antar-seed untuk model yang dirata-rata dari beberapa seed (mlp, nam):
            # laporkan mean +- SD antar seed, bukan hanya hasil rata-rata ensemble.
            last = final.steps[-1][1]
            if hasattr(last, "models_") and len(last.models_) > 1 and len(final.steps) > 1:
                Xte_t = final[:-1].transform(Xte)
                per_seed = [float(np.sqrt(mean_squared_error(yte, m.predict(Xte_t)))) for m in last.models_]
                rec.update(n_seeds=len(per_seed), seed_rmse_mean=float(np.mean(per_seed)),
                           seed_rmse_sd=float(np.std(per_seed, ddof=1)), seed_rmse_min=float(np.min(per_seed)),
                           seed_rmse_max=float(np.max(per_seed)))
            rec["best_params"] = json.dumps(best, default=_jsonable)
            preds = pd.DataFrame(dict(scheme=scheme, rep=task["rep"], fold=task["fold"], row=te,
                                      target=target, model=task["model"], y_true=yte, y_pred=yp))
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {e}"[:300].replace("\n", " ")
    return rec, preds


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
# Pengaturan yang harus sama antar run yang digabung/dilanjutkan (anggaran tuning, seed, ukuran CV)
SETTING_KEYS = ["n_iter", "inner", "k", "repeats", "final_seeds", "seed", "seed_split", "no_tune"]


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="Path ENB2012_data.xlsx (atau .csv dengan urutan kolom UCI)")
    ap.add_argument("--synthetic", action="store_true", help="Pakai data sintetis (uji kode saja)")
    ap.add_argument("--out", default="hasil")
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS),
                    help=f"Dipisah koma. Tersedia: {','.join(DEFAULT_MODELS + OPTIONAL_MODELS)}")
    ap.add_argument("--schemes", default=",".join(ALL_SCHEMES))
    ap.add_argument("--n-iter", type=int, default=20, help="Anggaran tuning: percobaan per model (sama untuk semua)")
    ap.add_argument("--inner", type=int, default=5, help="Jumlah fold CV dalam")
    ap.add_argument("--k", type=int, default=10, help="Fold untuk randomcv")
    ap.add_argument("--repeats", type=int, default=3, help="Pengulangan untuk randomcv")
    ap.add_argument("--final-seeds", type=int, default=5, help="Jumlah seed rata-rata untuk MLP/NAM akhir")
    ap.add_argument("--n-jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--seed-split", type=int, default=42)
    ap.add_argument("--no-tune", action="store_true", help="Lewati tuning (hanya untuk debugging)")
    ap.add_argument("--quick", action="store_true", help="Pengaturan kecil untuk uji cepat")
    ap.add_argument("--resume", action="store_true", help="Lanjutkan dari results.csv yang ada")
    ap.add_argument("--max-minutes", type=float, default=0.0,
                    help="Berhenti rapi (tanpa error) setelah N menit; tugas tersisa dilanjutkan dengan --resume. 0 = tanpa batas")
    args = ap.parse_args()
    if args.quick:
        args.n_iter, args.inner, args.k, args.repeats, args.final_seeds = 3, 2, 3, 1, 2
    return args


def main():
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.synthetic:
        df = synthetic_data()
        print("[PERINGATAN] Memakai DATA SINTETIS. Hasil tidak bermakna ilmiah.", file=sys.stderr)
    elif args.data:
        df = load_data(args.data)
    else:
        sys.exit("Beri --data PATH atau --synthetic")
    if len(df) != 768:
        print(f"[PERINGATAN] Jumlah baris {len(df)} (ENB2012 asli: 768)", file=sys.stderr)

    X, Y = df[FEATURES].reset_index(drop=True), df[TARGETS].reset_index(drop=True)
    groups, gtable = make_groups(df)
    if len(gtable) != 12:
        print(f"[PERINGATAN] Ditemukan {len(gtable)} grup bentuk (diharapkan 12)", file=sys.stderr)
    gtable.to_csv(out / "groups.csv", index=False)

    models = check_available([m.strip() for m in args.models.split(",") if m.strip()])
    known = build_models(args).keys()
    models = [m for m in models if m in known]
    schemes = [s.strip() for s in args.schemes.split(",") if s.strip()]

    tasks = []
    split_log = []
    for scheme in schemes:
        for sp in make_splits(scheme, len(df), groups, args):
            split_log.append(dict(scheme=scheme, rep=int(sp["rep"]), fold=int(sp["fold"]), held_group=int(sp["held"]),
                                  train_idx=[int(i) for i in sp["tr"]], test_idx=[int(i) for i in sp["te"]]))
            for target in TARGETS:
                for m in models:
                    tasks.append({**sp, "scheme": scheme, "target": target, "model": m})
    # Indeks split disimpan agar eksperimen bisa diulang persis (baris = urutan data setelah dibaca)
    (out / "splits.json").write_text(json.dumps(split_log))

    res_path, pred_path = out / "results.csv", out / "preds.csv"
    if args.resume and res_path.exists():
        meta_old = out / "meta.json"
        if meta_old.exists():
            try:
                old = json.loads(meta_old.read_text()).get("args", {})
            except Exception:  # noqa: BLE001
                old = {}
            diff = {k: (old[k], getattr(args, k)) for k in SETTING_KEYS if k in old and old[k] != getattr(args, k)}
            if diff:
                sys.exit(f"--resume ditolak: pengaturan berbeda dari run sebelumnya (lama, baru): {diff}. "
                         "Menggabungkan anggaran tuning/seed yang berbeda membuat perbandingan tidak adil.")
        done = pd.read_csv(res_path)
        done = done[done["error"].isna() | (done["error"] == "")]
        keys = set(zip(done.scheme, done.rep, done.fold, done.target, done.model))
        tasks = [t for t in tasks if (t["scheme"], t["rep"], t["fold"], t["target"], t["model"]) not in keys]
        print(f"Resume: {len(keys)} tugas sudah selesai, sisa {len(tasks)}")
    elif res_path.exists():
        res_path.unlink()
        if pred_path.exists():
            pred_path.unlink()

    import sklearn
    meta = dict(args=vars(args), models=models, n_tasks=len(tasks), sklearn=sklearn.__version__,
                numpy=np.__version__, pandas=pd.__version__, python=platform.python_version(),
                platform=platform.platform(), processor=platform.processor() or platform.machine(),
                cpu_count=os.cpu_count(), data_rows=len(df), n_shape_groups=int(len(gtable)))
    for lib in ("xgboost", "interpret", "torch", "tabpfn"):
        try:
            meta[lib] = __import__(lib).__version__
        except Exception:  # noqa: BLE001
            pass
    (out / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(f"Model: {models}\nSkema: {schemes}\nTugas: {len(tasks)}  (n_jobs={args.n_jobs})")

    t_start, n_done, n_err = time.perf_counter(), 0, 0
    deadline = t_start + args.max_minutes * 60 if args.max_minutes else None
    state = {"stopped": False}

    def task_iter():
        for t in tasks:
            if deadline is not None and time.perf_counter() > deadline:
                state["stopped"] = True
                return
            yield delayed(run_task)(t, X, Y, groups, args)

    gen = Parallel(n_jobs=args.n_jobs, return_as="generator_unordered")(task_iter())
    for rec, preds in gen:
        pd.DataFrame([rec]).to_csv(res_path, mode="a", header=not res_path.exists(), index=False)
        if preds is not None:
            preds.to_csv(pred_path, mode="a", header=not pred_path.exists(), index=False)
        n_done += 1
        if rec["error"]:
            n_err += 1
            print(f"  [ERROR] {rec['scheme']} fold={rec['fold']} {rec['target']} {rec['model']}: {rec['error']}",
                  file=sys.stderr)
        if n_done % max(1, len(tasks) // 20) == 0 or n_done == len(tasks):
            el = time.perf_counter() - t_start
            eta = el / n_done * (len(tasks) - n_done)
            print(f"  {n_done}/{len(tasks)} selesai | {el/60:.1f} mnt berjalan | sisa ~{eta/60:.1f} mnt | error: {n_err}")
    remaining = len(tasks) - n_done
    complete = remaining == 0 and n_err == 0
    (out / "status.json").write_text(json.dumps(dict(complete=complete, remaining=remaining, errors=n_err,
                                                     stopped_by_time=state["stopped"]), indent=2))
    if state["stopped"]:
        print(f"BERHENTI karena batas waktu --max-minutes. Selesai {n_done}, sisa {remaining} tugas. "
              "Jalankan lagi dengan --resume (atau commit berikutnya dengan RESUME) untuk melanjutkan.")
    elif n_err:
        print(f"[PERINGATAN] {n_err} tugas error; jalankan ulang dengan --resume untuk mencoba lagi tugas itu.")
    print(f"Selesai. Hasil di {out}/ (results.csv, preds.csv, groups.csv, meta.json)")


if __name__ == "__main__":
    main()
