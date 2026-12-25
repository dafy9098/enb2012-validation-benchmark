"""Menghitung semua angka laporan langsung dari CSV hasil (tanpa angka yang diketik tangan).

Dipakai oleh buat_tabel.py (membuat tabel LaTeX) dan cek_angka.py (mencocokkan angka di teks).
Letakkan folder paper/ di akar repo, atau berikan --repo ke akar repo.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

URUT = ['dummy', 'linear', 'ridge', 'svr', 'rf', 'xgb', 'mlp', 'ebm']   # urutan tangga model
TANPA_DUMMY = URUT[1:]
NAMA = {'dummy': 'Dummy', 'linear': 'Linear', 'ridge': 'Ridge', 'svr': 'SVR', 'rf': 'RF',
        'xgb': 'XGBoost', 'mlp': 'MLP', 'ebm': 'EBM'}
SKEMA = ['holdout', 'randomcv', 'loso']
TARGET = ['Y1', 'Y2']
UKURAN_SAUDARA = [0, 2, 6, 12, 24, 48]


def muat(repo: Path, bukti: Path) -> dict:
    R = repo / 'results' / 'hasil_gabungan'
    D = {}
    for n in ['summary', 'generalization_gap', 'friedman', 'pairwise', 'per_shape_loso', 'bias_decomposition',
              'efficiency', 'groups', 'sens_bootstrap', 'sens_jackknife', 'sens_pairwise', 'margin_vs_dummy',
              'holdout_bootstrap_ci', 'seed_spread', 'edge_check', 'rank_agreement', 'train_vs_test', 'results']:
        D[n] = pd.read_csv(R / f'{n}.csv')
    D['preds'] = pd.read_csv(R / 'preds.csv', usecols=['scheme', 'rep', 'fold', 'row', 'target', 'model', 'y_true', 'y_pred'])
    D['meta'] = json.load(open(R / 'meta.json'))
    D['splits'] = json.load(open(R / 'splits.json'))
    D['tuning'] = pd.read_csv(repo / 'tables' / 'tuning_table.csv')
    D['ladder'] = pd.read_csv(repo / 'tables' / 'model_ladder.csv')
    D['repro'] = pd.read_csv(repo / 'tables' / 'reproducibility.csv')
    D['e1'] = pd.read_csv(bukti / 'e1_saudara.csv')
    D['e2_results'] = pd.read_csv(bukti / 'e2_hasil' / 'results.csv')
    D['e2_preds'] = pd.read_csv(bukti / 'e2_hasil' / 'preds.csv')
    D['e2_splits'] = json.load(open(bukti / 'e2_hasil' / 'splits.json'))
    D['e2_meta'] = json.load(open(bukti / 'e2_hasil' / 'meta.json'))
    return D


def _rc_h(label: str) -> tuple[float, float]:
    m = re.match(r'RC=([\d.]+)\s+H=([\d.]+)', label)
    return float(m.group(1)), float(m.group(2))


def hitung(D: dict) -> dict:
    N: dict = {}
    S = D['summary']
    # --- skor pooled per skema, gap ---
    N['rmse'] = {(r.target, r.scheme, r.model): float(r.pooled_rmse) for r in S.itertuples()}
    N['r2'] = {(r.target, r.scheme, r.model): float(r.pooled_r2) for r in S.itertuples()}
    G = D['generalization_gap']
    N['gap'] = {(r.target, r.model): float(r.gap_loso_over_randomcv) for r in G.itertuples()}
    N['gap_tabel'] = {(r.target, r.model): (float(r.holdout), float(r.randomcv), float(r.loso)) for r in G.itertuples()}
    # --- Kendall tau 7 model tanpa dummy, presisi penuh ---
    N['tau'] = {}
    for t in TARGET:
        v = {s: [N['rmse'][(t, s, m)] for m in TANPA_DUMMY] for s in SKEMA}
        for a, b in [('randomcv', 'loso'), ('holdout', 'randomcv'), ('holdout', 'loso')]:
            tau, p = stats.kendalltau(v[a], v[b])
            N['tau'][(t, a, b)] = (float(tau), float(p))
    # pemenang
    N['pemenang_rmse'] = {(t, s): min(TANPA_DUMMY, key=lambda m: N['rmse'][(t, s, m)]) for t in TARGET for s in SKEMA}
    # --- Friedman dan peringkat rata-rata ---
    N['friedman'] = {}
    N['rank'] = {}
    for r in D['friedman'].itertuples():
        N['friedman'][(r.target, r.scheme)] = (float(r.chi2), float(r.p_value), int(r.n_blocks), int(r.n_models))
        N['rank'][(r.target, r.scheme)] = {k.strip(): float(v) for k, v in (x.split('=') for x in r.mean_ranks.split(';'))}
    N['rank_terbaik'] = {k: min(v, key=v.get) for k, v in N['rank'].items()}
    # --- uji berpasangan ---
    P = D['pairwise']
    N['pairs'] = {}
    for (sch, t), d in P.groupby(['scheme', 'target']):
        N['pairs'][(t, sch)] = dict(n=len(d), n_sig=int((d.p_holm < 0.05).sum()), min_p=float(d.p_holm.min()))
    lo = P[P.scheme == 'loso'].sort_values('p_holm').iloc[0]
    N['p_loso_terkecil'] = (lo.target, lo.model_a, lo.model_b, float(lo.p_holm))
    N['n_pasang_loso'] = int(len(P[P.scheme == 'loso']))
    N['n_sig_loso'] = int((P[P.scheme == 'loso'].p_holm < 0.05).sum())
    N['n_pasang_rcv'] = int(len(P[P.scheme == 'randomcv']))
    N['n_sig_rcv'] = int((P[P.scheme == 'randomcv'].p_holm < 0.05).sum())
    # --- galat per bentuk, jackknife, konsentrasi ---
    ps = D['per_shape_loso']
    N['per_bentuk'] = {}
    N['jackknife'] = {}
    N['konsentrasi'] = {}
    N['rentang_bentuk'] = {}
    for t in TARGET:
        sub = ps[ps.target == t].reset_index(drop=True)
        labels = list(sub.bentuk)
        mse = sub[TANPA_DUMMY] ** 2
        full = np.sqrt(mse.mean())
        # pooled dari RMSE per bentuk harus sama dengan pooled dari summary (grup sama besar)
        N['pooled_dari_bentuk'] = N.get('pooled_dari_bentuk', {})
        for m in URUT:
            N['pooled_dari_bentuk'][(t, m)] = float(np.sqrt((sub[m] ** 2).mean()))
        leader = full.idxmin()
        berganti = []
        for i in range(len(sub)):
            ld = np.sqrt(mse.drop(i).mean()).idxmin()
            if ld != leader:
                berganti.append((labels[i], ld))
        N['jackknife'][t] = dict(pemimpin=leader, berganti=berganti)
        for m in URUT:
            N['per_bentuk'][(t, m)] = dict(zip(labels, map(float, sub[m])))
            v = sub[m]
            N['rentang_bentuk'][(t, m)] = (float(v.min()), labels[int(v.idxmin())], float(v.max()), labels[int(v.idxmax())])
        idx = [i for i, l in enumerate(labels) if _rc_h(l) in [(0.79, 7.0), (0.82, 7.0)]]
        assert len(idx) == 2, labels
        for m in URUT:
            sq = sub[m] ** 2
            N['konsentrasi'][(t, m)] = float(sq.iloc[idx].sum() / sq.sum())
    # --- dekomposisi bias ---
    B = D['bias_decomposition']
    N['offset'] = {(r.target, r.model): (float(r.rmse_pooled), float(r.bagian_offset), float(r.rmse_dalam_bentuk)) for r in B.itertuples()}
    # --- bootstrap antar bentuk ---
    N['boot'] = {(r.target, r.model): (float(r.rmse_pooled), float(r.ci95_low), float(r.ci95_high), float(r.p_terbaik), float(r.rasio_ke_dummy))
                 for r in D['sens_bootstrap'].itertuples()}
    N['sens_pair'] = D['sens_pairwise']
    # --- efisiensi ---
    E = D['efficiency'].set_index('model')
    N['tuning_s'] = {m: float(E.loc[m, 'tuning_s']) for m in URUT}
    N['fit_s'] = {m: float(E.loc[m, 'fit_akhir_s']) for m in URUT}
    # --- MLP: sebaran seed ---
    SS = D['seed_spread']
    N['seed'] = {(r.scheme, r.target): (float(r.sd_antar_seed), float(r.min_seed), float(r.max_seed)) for r in SS.itertuples()}
    # --- rata-rata beban per bentuk ---
    pr = D['preds']
    lo_d = pr[(pr.scheme == 'loso') & (pr.model == 'dummy')]
    N['rata_beban'] = {(t, int(g)): float(v) for (t, g), v in lo_d.groupby(['target', 'fold']).y_true.mean().items()}
    # bias rata-rata per bentuk (y_pred - y_true) untuk RC 0,82 dan 0,79
    N['bias_bentuk'] = {}
    for (t, m, g), d in pr[(pr.scheme == 'loso')].groupby(['target', 'model', 'fold']):
        N['bias_bentuk'][(t, m, int(g))] = float((d.y_pred - d.y_true).mean())
    # --- sanity ---
    N['n_baris'] = int(pr[(pr.scheme == 'loso') & (pr.model == 'dummy') & (pr.target == 'Y1')].shape[0])
    # --- tuning: batas rentang ---
    N['edge'] = D['edge_check']
    # --- E1: dose-response saudara ---
    e1 = D['e1']
    N['e1_rmse'] = {}
    N['e1_membaik'] = {}
    N['e1_rasio'] = {}
    rng = np.random.default_rng(11)
    for (mod, tg), d in e1.groupby(['model', 'target']):
        Sx = d.groupby(['shape', 'm']).se.sum().unstack('m')
        Nx = d.groupby(['shape', 'm']).n.sum().unstack('m')

        def rm(idx, m, Sx=Sx, Nx=Nx):
            return float(np.sqrt(Sx.loc[idx, m].sum() / Nx.loc[idx, m].sum()))
        allg = np.arange(12)
        for m in UKURAN_SAUDARA:
            N['e1_rmse'][(mod, tg, m)] = rm(allg, m)
        per0 = np.sqrt(Sx[0] / Nx[0])
        per48 = np.sqrt(Sx[48] / Nx[48])
        N['e1_membaik'][(mod, tg)] = int((per48 < per0).sum())
        bs = [rm(i, 48) / rm(i, 0) for i in (rng.integers(0, 12, 12) for _ in range(4000))]
        lo_, hi_ = np.percentile(bs, [2.5, 97.5])
        N['e1_rasio'][(mod, tg)] = (rm(allg, 48) / rm(allg, 0), float(lo_), float(hi_), rm(allg, 2) / rm(allg, 0))
    N['e1_n_uji'] = int(e1[(e1.model == 'xgb') & (e1.target == 'Y1') & (e1.m == 0)].n.sum())
    N['e1_reps'] = int(e1.rep.nunique())
    # --- E2: reproduksi di mesin lain ---
    N['e2'] = hitung_e2(D)
    return N


def hitung_e2(D: dict) -> dict:
    A_split = {(s['scheme'], s['rep'], s['fold']): s for s in D['splits'] if s['scheme'] in ('holdout', 'loso')}
    B_split = {(s['scheme'], s['rep'], s['fold']): s for s in D['e2_splits']}
    split_sama = set(A_split) == set(B_split) and all(
        A_split[k]['train_idx'] == B_split[k]['train_idx'] and A_split[k]['test_idx'] == B_split[k]['test_idx']
        and A_split[k]['held_group'] == B_split[k]['held_group'] for k in B_split)
    pa = D['preds']
    pb = D['e2_preds']
    K = ['scheme', 'rep', 'fold', 'row', 'target', 'model']
    m = pb.merge(pa, on=K, suffixes=('_baru', '_lama'), validate='one_to_one')
    m['d'] = (m.y_pred_baru - m.y_pred_lama).abs()
    out = dict(split_sama=bool(split_sama), n_split=len(B_split), n_pred_baru=len(pb), n_pred_pasang=len(m),
               y_true_sama=bool((m.y_true_baru == m.y_true_lama).all()))
    ra, rb = D['results'], D['e2_results']
    K2 = ['scheme', 'rep', 'fold', 'target', 'model']
    r = rb.merge(ra, on=K2, suffixes=('_baru', '_lama'), validate='one_to_one')
    r['drmse'] = (r.rmse_baru - r.rmse_lama).abs()
    out['n_tugas'] = len(r)
    out['n_error'] = int(rb.error.fillna('').ne('').sum())
    tuned = r[r.tuned_baru]
    out['n_tuned'] = len(tuned)
    out['n_hp_sama'] = int((tuned.best_params_baru == tuned.best_params_lama).sum())
    per_model = {}
    for mod in sorted(set(r.model)):
        dm = m[m.model == mod]
        rr = r[r.model == mod]
        tt = rr[rr.tuned_baru]
        # RMSE pooled per skema/target dari prediksi
        dp = 0.0
        for (sch, tg), g in dm.groupby(['scheme', 'target']):
            a = np.sqrt(((g.y_pred_baru - g.y_true_baru) ** 2).mean())
            b = np.sqrt(((g.y_pred_lama - g.y_true_lama) ** 2).mean())
            dp = max(dp, abs(float(a - b)))
        per_model[mod] = dict(n_tugas=len(rr), n_tuned=len(tt), n_hp_sama=int((tt.best_params_baru == tt.best_params_lama).sum()),
                              max_dpred=float(dm.d.max()), max_drmse=float(rr.drmse.max()), max_dpooled=dp,
                              n_pred=len(dm))
    out['per_model'] = per_model
    out['max_dpred'] = float(m.d.max())
    out['max_drmse'] = float(r.drmse.max())
    out['max_dpooled'] = max(v['max_dpooled'] for v in per_model.values())
    out['meta'] = D['e2_meta']
    return out
