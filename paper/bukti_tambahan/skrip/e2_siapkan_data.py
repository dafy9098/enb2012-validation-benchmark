#!/usr/bin/env python3
"""E2 (pemeriksaan ulang di mesin lain): menyiapkan berkas data dari salinan GitHub.

Sumber: https://github.com/elchuzade/energy_efficiency_dataset (energy.xlsx). Berkas itu bukan berkas
yang dipakai hasil utama (hasil utama membaca ENB2012_data.csv dari dataset Kaggle tim), jadi kami
membandingkan kolom target dengan y_true hasil utama. Satu sel berbeda: baris indeks 30, Y1 = 6.366 pada
salinan GitHub dan 6.37 pada hasil utama. Sel itu disamakan dengan hasil utama sebelum run ulang.

Pemakaian:
    python3 -I e2_siapkan_data.py --repo /jalur/ke/repo --sumber energy.xlsx --keluar enb2012_patched.csv
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--repo', required=True)
    ap.add_argument('--sumber', required=True, help='energy.xlsx dari salinan GitHub')
    ap.add_argument('--keluar', default='enb2012_patched.csv')
    a = ap.parse_args()
    print('SHA-256 sumber:', hashlib.sha256(Path(a.sumber).read_bytes()).hexdigest())
    df = pd.read_excel(a.sumber).iloc[:, :10].copy()
    df.columns = ['X1', 'X2', 'X3', 'X4', 'X5', 'X6', 'X7', 'X8', 'Y1', 'Y2']
    assert len(df) == 768
    assert abs(df.loc[30, 'Y1'] - 6.366) < 1e-9, df.loc[30, 'Y1']
    df.loc[30, 'Y1'] = 6.37
    pr = (pd.read_csv(Path(a.repo) / 'results' / 'hasil_gabungan' / 'preds.csv', usecols=['row', 'target', 'y_true'])
          .drop_duplicates())
    for t in ['Y1', 'Y2']:
        g = pr[pr.target == t].groupby('row').y_true.first()
        assert len(g) == 768 and np.array_equal(df.loc[g.index, t].values, g.values), t
    print('kolom target identik dengan y_true hasil utama: 768/768 untuk Y1 dan Y2 (setelah baris 30 disamakan)')
    df.to_csv(a.keluar, index=False)
    print('SHA-256 keluaran:', hashlib.sha256(Path(a.keluar).read_bytes()).hexdigest())
    print('ditulis', a.keluar)


if __name__ == '__main__':
    main()
