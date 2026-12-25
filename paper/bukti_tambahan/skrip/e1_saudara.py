#!/usr/bin/env python3
"""E1 (eksploratif): berapa banyak baris 'saudara' di data latih yang dibutuhkan model?

Untuk setiap bentuk g: 16 baris uji acak dari bentuk g; data latih = 11 bentuk lain (704 baris)
+ m baris dari 48 baris sisa bentuk g, dengan m dalam {0, 2, 6, 12, 24, 48} (himpunan bersarang).
Hyperparameter = yang dipilih oleh nested CV LOSO studi utama untuk bentuk g (tanpa tuning ulang).
Pada m = 0, prediksi harus sama dengan prediksi LOSO studi utama (cek-diri dicetak di akhir).

Pemakaian:
    python3 -I e1_saudara.py --repo /jalur/ke/enb2012-validation-benchmark --data ENB2012_data.csv --out e1_saudara.csv
Hanya membaca berkas repo; tidak mengubah apa pun di repo.
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

LEVELS = [0, 2, 6, 12, 24, 48]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--repo', required=True, help='akar repo (berisi benchmark.py dan results/hasil_gabungan)')
    ap.add_argument('--data', required=True, help='ENB2012_data.csv (urutan kolom UCI: X1..X8, Y1, Y2)')
    ap.add_argument('--out', default='e1_saudara.csv')
    ap.add_argument('--models', default='linear,ridge,svr,xgb')
    ap.add_argument('--reps', type=int, default=2)
    a = ap.parse_args()
    repo = Path(a.repo)

    sp = importlib.util.spec_from_file_location('bench', repo / 'benchmark.py')
    bench = importlib.util.module_from_spec(sp)
    sys.modules['bench'] = bench
    sp.loader.exec_module(bench)

    args = SimpleNamespace(quick=False, seed=42, final_seeds=5)
    df = bench.load_data(a.data)
    X = df[bench.FEATURES].reset_index(drop=True)
    Y = df[bench.TARGETS].reset_index(drop=True)
    groups, _ = bench.make_groups(df)
    R = repo / 'results' / 'hasil_gabungan'
    res = pd.read_csv(R / 'results.csv')
    pr = pd.read_csv(R / 'preds.csv')
    lo = res[res.scheme == 'loso']
    specs = bench.build_models(args)

    rows, t0 = [], time.time()
    selfcheck = {}
    for name in a.models.split(','):
        for tgt in ['Y1', 'Y2']:
            y = Y[tgt].to_numpy()
            for g in range(12):
                bp = lo[(lo.model == name) & (lo.target == tgt) & (lo.held_group == g)].best_params.iloc[0]
                best = json.loads(bp) if isinstance(bp, str) and bp else {}
                study = (pr[(pr.scheme == 'loso') & (pr.model == name) & (pr.target == tgt) & (pr.fold == g)]
                         .set_index('row').y_pred)
                others = np.where(groups != g)[0]
                for r in range(a.reps):
                    perm = np.random.default_rng(1000 + 100 * g + r).permutation(np.where(groups == g)[0])
                    T, P = perm[:16], perm[16:]
                    for m in LEVELS:
                        tr = np.concatenate([others, P[:m]])
                        est = specs[name]['make']().set_params(**best)
                        est.fit(X.iloc[tr], y[tr])
                        yp = est.predict(X.iloc[T])
                        if m == 0:
                            d = float(np.abs(yp - study.loc[T].values).max())
                            selfcheck[name] = max(selfcheck.get(name, 0.0), d)
                        rows.append(dict(model=name, target=tgt, shape=g, rep=r, m=m,
                                         se=float(((yp - y[T]) ** 2).sum()), n=len(T)))
        print(name, 'selesai', round(time.time() - t0), 'detik', flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    print('cek-diri per model: maks |y_pred(m=0) - y_pred LOSO studi utama| =', selfcheck)
    print('(preds.csv menyimpan prediksi XGBoost sebagai float32 dengan 8 angka penting, jadi selisih ~1e-6 untuk XGBoost',
          'berasal dari pembulatan penyimpanan)')


if __name__ == '__main__':
    main()
