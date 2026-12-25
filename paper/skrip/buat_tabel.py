"""Membuat berkas tabel LaTeX (folder tabel/) langsung dari CSV hasil.

Pemakaian (dari folder paper/ di dalam repo):
    python skrip/buat_tabel.py                 # repo = folder induk
    python skrip/buat_tabel.py --repo /jalur/ke/enb2012-validation-benchmark

Tidak ada angka yang diketik tangan di tabel. Caption dan catatan tabel ada di bagian/*.tex.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hitung as H  # noqa: E402
from hitung import NAMA, TANPA_DUMMY, TARGET, UKURAN_SAUDARA, URUT  # noqa: E402


def f(x: float, d: int = 3) -> str:
    return f'{x:.{d}f}'.replace('.', ',')


def pval(p: float) -> str:
    return '$<$0,001' if p < 0.001 else f(p, 3)


def sci(x: float) -> str:
    if x == 0:
        return '0'
    mant, exp = f'{x:.1e}'.split('e')
    return f'${mant.replace(".", "{,}")}\\times10^{{{int(exp)}}}$'


def esc(s: str) -> str:
    for a, b in [('\\', r'\textbackslash{}'), ('_', r'\_'), ('{', r'\{'), ('}', r'\}'), ('%', r'\%'), ('&', r'\&'), ('#', r'\#')]:
        s = s.replace(a, b)
    return s


def dk(s: str) -> str:
    """Titik desimal -> koma, tanda hubung rentang -> en dash (hanya antar angka)."""
    s = re.sub(r'(?<=\d)\.(?=\d)', ',', s)
    s = re.sub(r'(?<=\d)-(?=\d)', '--', s)
    s = s.replace(' .. ', '--')
    return s


def tulis(out: Path, nama: str, isi: str) -> None:
    (out / f'{nama}.tex').write_text(isi.rstrip() + '\n', encoding='utf-8')
    print('tulis', out / f'{nama}.tex')


def tab_skor(N) -> str:
    terbaik = {(t, s): min(TANPA_DUMMY, key=lambda m: N['rmse'][(t, s, m)]) for t in TARGET for s in H.SKEMA}
    L = [r'\begin{tabular}{@{}lrrrrrrrr@{}}', r'\toprule',
         r' & \multicolumn{4}{c}{Y1 (beban pemanas)} & \multicolumn{4}{c}{Y2 (beban pendingin)} \\',
         r'\cmidrule(lr){2-5}\cmidrule(lr){6-9}',
         r'Model & Holdout & RCV & LOSO & Rasio & Holdout & RCV & LOSO & Rasio \\', r'\midrule']
    for m in URUT:
        c = [NAMA[m]]
        for t in TARGET:
            for s in H.SKEMA:
                v = f(N['rmse'][(t, s, m)], 3)
                c.append(rf'\textbf{{{v}}}' if terbaik[(t, s)] == m else v)
            c.append(f(N['gap'][(t, m)], 2))
        L.append(' & '.join(c) + r' \\')
        if m == 'dummy':
            L.append(r'\midrule')
    L += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(L)


def tab_model(N, D) -> str:
    lad = D['ladder'].set_index('model')
    pendek = {'baseline trivial': 'baseline', 'klasik (linear)': 'linear (OLS)',
              'klasik (linear + L2)': 'linear + L2', 'jaringan saraf (model besar)': 'jaringan saraf',
              'glass-box: boosting aditif': 'aditif (glass-box)', 'pohon: bagging': 'pohon (bagging)',
              'pohon: boosting': 'pohon (boosting)'}
    L = [r'\setlength{\tabcolsep}{3pt}', r'\begin{tabular}{@{}rllrrr@{}}', r'\toprule',
         r'Tingkat & Model & Keluarga & HP dicari & Waktu (s) & Seed akhir \\', r'\midrule']
    for m in URUT:
        r = lad.loc[m]
        wkt = f(N['tuning_s'][m], 1) if r['dituning'] == 'ya' else '--'
        fam = pendek.get(r['keluarga'], r['keluarga'])
        L.append(f"{int(r['tingkat'])} & {NAMA[m]} & {esc(fam)} & {int(r['jumlah_hyperparameter'])} & {wkt} & {int(r['n_seed_model_akhir'])} \\\\")
    L += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(L)

def tab_peringkat(N) -> str:
    L = [r'\begin{tabular}{@{}lrrrr@{}}', r'\toprule',
         r' & \multicolumn{2}{c}{LOSO (12 blok)} & \multicolumn{2}{c}{RCV (30 blok)} \\',
         r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}',
         r'Model & Y1 & Y2 & Y1 & Y2 \\', r'\midrule']
    for m in TANPA_DUMMY:
        c = [NAMA[m]]
        for s in ['loso', 'randomcv']:
            for t in TARGET:
                c.append(f(N['rank'][(t, s)][m], 2))
        L.append(' & '.join(c) + r' \\')
    L.append(r'\midrule')
    c = [r'$p$ Friedman']
    for s in ['loso', 'randomcv']:
        for t in TARGET:
            c.append(pval(N['friedman'][(t, s)][1]))
    L.append(' & '.join(c) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(L)


def tab_top3(N) -> str:
    L = [r'\setlength{\tabcolsep}{4pt}', r'\begin{tabular}{@{}llrcrrr@{}}', r'\toprule',
         r'Target & Model & RMSE & CI 95\% & Rasio & \multicolumn{2}{c}{RMSE per bentuk} \\',
         r'\cmidrule(lr){6-7}', r' & & & & & min & maks \\', r'\midrule']
    for k, t in enumerate(TARGET):
        top = sorted(TANPA_DUMMY, key=lambda m: N['rmse'][(t, 'loso', m)])[:3]
        for i, m in enumerate(top):
            rm, lo, hi, _, rasio = N['boot'][(t, m)]
            mn, _, mx, _ = N['rentang_bentuk'][(t, m)]
            L.append(f"{t if i == 0 else ''} & {NAMA[m]} & {f(rm, 3)} & [{f(lo, 2)}; {f(hi, 2)}] & {f(rasio, 3)} & {f(mn, 2)} & {f(mx, 2)} \\\\")
        if k == 0:
            L.append(r'\midrule')
    L += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(L)

def tab_offset(N) -> str:
    L = [r'\begin{tabular}{@{}lrrrrrr@{}}', r'\toprule',
         r' & \multicolumn{3}{c}{Y1 (beban pemanas)} & \multicolumn{3}{c}{Y2 (beban pendingin)} \\',
         r'\cmidrule(lr){2-4}\cmidrule(lr){5-7}',
         r'Model & RMSE & Geser (\%) & Dalam & RMSE & Geser (\%) & Dalam \\', r'\midrule']
    for m in URUT:
        c = [NAMA[m]]
        for t in TARGET:
            rm, off, dlm = N['offset'][(t, m)]
            c += [f(rm, 3), f(100 * off, 1), f(dlm, 3)]
        L.append(' & '.join(c) + r' \\')
        if m == 'dummy':
            L.append(r'\midrule')
    L += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(L)


def tab_konsentrasi(N) -> str:
    L = [r'\begin{tabular}{@{}lrr@{}}', r'\toprule',
         r'Model & Y1 (\%) & Y2 (\%) \\', r'\midrule']
    # urut menurun menurut Y1 agar pola terbaca; dummy di akhir sebagai pembanding
    urut = sorted(TANPA_DUMMY, key=lambda m: -N['konsentrasi'][('Y1', m)])
    for m in urut + ['dummy']:
        if m == 'dummy':
            L.append(r'\midrule')
        L.append(' & '.join([NAMA[m]] + [f(100 * N['konsentrasi'][(t, m)], 0) for t in TARGET]) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(L)


def tab_tau(N) -> str:
    L = [r'\begin{tabular}{@{}lrrrr@{}}', r'\toprule',
         r' & \multicolumn{2}{c}{Y1} & \multicolumn{2}{c}{Y2} \\',
         r'\cmidrule(lr){2-3}\cmidrule(lr){4-5}',
         r'Pasangan skema & $\tau$ & $p$ & $\tau$ & $p$ \\', r'\midrule']
    nama = {'holdout': 'Holdout', 'randomcv': 'RCV', 'loso': 'LOSO'}
    for a, b in [('holdout', 'randomcv'), ('holdout', 'loso'), ('randomcv', 'loso')]:
        c = [f'{nama[a]} -- {nama[b]}']
        for t in TARGET:
            tau, p = N['tau'][(t, a, b)]
            c += [f(tau, 2).replace('-', '$-$'), f(p, 3)]
        L.append(' & '.join(c) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(L)


def tab_tepi(N) -> str:
    E = N['edge']
    E = E[E.perlu_perlebar_rentang.astype(str).str.lower().eq('ya')]
    L = [r'\setlength{\tabcolsep}{3pt}', r'\begin{tabular}{@{}llrrr@{}}', r'\toprule',
         r'Model & Hyperparameter & Rentang & Tepi bawah (\%) & Tepi atas (\%) \\', r'\midrule']
    for r in E.itertuples():
        par = esc(str(r.parameter).split('__')[-1]).replace(r'\_', r'\_\allowbreak ')
        L.append(' & '.join([NAMA[r.model], r'\texttt{' + par + '}', dk(str(r.rentang).replace('..', ' .. ')),
                             f(r.pct_di_tepi_bawah, 1), f(r.pct_di_tepi_atas, 1)]) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(L)

def tab_bentuk(N, D) -> str:
    g = D['groups']
    L = [r'\begin{tabular}{@{}rrrrrrrr@{}}', r'\toprule',
         r'No. & RC ($X_1$) & $X_2$ & $X_3$ & $X_4$ & H ($X_5$) & Rerata Y1 & Rerata Y2 \\', r'\midrule']
    for r in g.itertuples():
        L.append(f"{int(r.group) + 1} & {f(r.X1, 2)} & {f(r.X2, 1)} & {f(r.X3, 1)} & {f(r.X4, 2)} & {f(r.X5, 1)} & "
                 f"{f(N['rata_beban'][('Y1', int(r.group))], 1)} & {f(N['rata_beban'][('Y2', int(r.group))], 1)} \\\\")
    L += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(L)


def tab_tuning(D, models) -> str:
    t = D['tuning']
    t = t[t.model.isin(models)]
    L = [r'\setlength{\tabcolsep}{3pt}',
         r'\begin{tabular}{@{}P{0.10\textwidth}P{0.17\textwidth}P{0.125\textwidth}P{0.115\textwidth}P{0.195\textwidth}P{0.195\textwidth}@{}}',
         r'\toprule', r'Model & Hyperparameter & Distribusi & Rentang & Terpilih, LOSO & Terpilih, RCV \\', r'\midrule']
    prev = None
    for r in t.itertuples():
        nm = NAMA.get(r.model, r.model) if r.model != prev else ''
        if prev is not None and r.model != prev:
            L.append(r'\addlinespace[2pt]')
        prev = r.model
        dist = str(r.distribusi).replace('bilangan bulat seragam', 'int. seragam')
        hp = esc(r.hyperparameter).replace(r'\_', r'\_\allowbreak ')
        L.append(f"{nm} & {hp} & {esc(dk(dist))} & {esc(dk(str(r.rentang)))} & "
                 f"{esc(dk(str(r.terpilih_loso)))} & {esc(dk(str(r.terpilih_randomcv)))} \\\\")
    L += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(L)


def tab_lingkungan(N, D) -> str:
    a, b = D['meta'], D['e2_meta']
    s = a['args']
    L = [r'\begin{tabular}{@{}P{0.26\textwidth}P{0.34\textwidth}P{0.34\textwidth}@{}}', r'\toprule', r'Butir & Hasil utama (Kaggle) & Pemeriksaan ulang (mesin lain) \\', r'\midrule']
    rows = [('Python', a['python'], b['python']),
            ('Sistem operasi', esc(a['platform']), esc(b['platform'])),
            ('Prosesor', f"{esc(a['processor'])}, {a['cpu_count']} core", f"{esc(b['processor'])}, {b['cpu_count']} core"),
            ('numpy', a['numpy'], b['numpy']), ('pandas', a['pandas'], b['pandas']),
            ('scikit-learn', a['sklearn'], b['sklearn']), ('SciPy', 'tidak dicatat', '1.15.3'),
            ('XGBoost', a['xgboost'], b['xgboost']), ('interpret (EBM)', a['interpret'], 'tidak dipakai'),
            ('\\texttt{n\\_jobs}', str(s['n_jobs']), str(b['args']['n_jobs'])),
            ('Seed model dan seed split', f"{s['seed']} dan {s['seed_split']}", f"{b['args']['seed']} dan {b['args']['seed_split']}"),
            ('Tuning (percobaan $\\times$ lipatan dalam)', f"{s['n_iter']} $\\times$ {s['inner']}", f"{b['args']['n_iter']} $\\times$ {b['args']['inner']}"),
            ('RCV (lipatan $\\times$ ulangan)', f"{s['k']} $\\times$ {s['repeats']}", 'tidak dijalankan'),
            ('Seed model akhir MLP', str(s['final_seeds']), 'tidak dijalankan')]
    for r in rows:
        r = [x.replace('-', '-\\allowbreak ') if x.startswith('Linux') else x for x in r]
        L.append(' & '.join(r) + r' \\')
    L += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(L)


def tab_e1(N) -> str:
    L = [r'\begin{tabular}{@{}llrrrrrrr@{}}', r'\toprule',
         r' & & \multicolumn{6}{c}{Jumlah baris saudara di data latih ($m$)} & Bentuk membaik \\',
         r'\cmidrule(lr){3-8}',
         r'Model & Target & ' + ' & '.join(str(m) for m in UKURAN_SAUDARA) + r' & ($m=48$ vs $m=0$) \\', r'\midrule']
    modl = ['linear', 'ridge', 'svr', 'xgb']
    for i, m in enumerate(modl):
        for j, t in enumerate(TARGET):
            c = [NAMA[m] if j == 0 else '', t] + [f(N['e1_rmse'][(m, t, k)], 2) for k in UKURAN_SAUDARA]
            c.append(f"{N['e1_membaik'][(m, t)]}/12")
            L.append(' & '.join(c) + r' \\')
        if i < len(modl) - 1:
            L.append(r'\addlinespace[2pt]')
    L += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(L)


def tab_e2(N) -> str:
    e = N['e2']
    L = [r'\setlength{\tabcolsep}{5pt}', r'\begin{tabular}{@{}lrrrrr@{}}', r'\toprule',
         r'Model & Tugas & Dituning & HP identik & maks $|\Delta\hat{y}|$ & maks $|\Delta\mathrm{RMSE}|$ \\', r'\midrule']
    for m in ['dummy', 'linear', 'ridge', 'svr', 'xgb']:
        v = e['per_model'][m]
        hp = f"{v['n_hp_sama']}/{v['n_tuned']}" if v['n_tuned'] else '--'
        L.append(f"{NAMA[m]} & {v['n_tugas']} & {v['n_tuned']} & {hp} & {sci(v['max_dpred'])} & {sci(v['max_dpooled'])} \\\\")
    L.append(r'\midrule')
    L.append(f"Semua & {e['n_tugas']} & {e['n_tuned']} & {e['n_hp_sama']}/{e['n_tuned']} & {sci(e['max_dpred'])} & {sci(e['max_dpooled'])} \\\\")
    L += [r'\bottomrule', r'\end{tabular}']
    return '\n'.join(L)


def main() -> None:
    here = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', default=str(here.parent))
    ap.add_argument('--out', default=str(here / 'tabel'))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    D = H.muat(Path(a.repo), here / 'bukti_tambahan')
    N = H.hitung(D)
    tulis(out, 'tab_skor', tab_skor(N))
    tulis(out, 'tab_model', tab_model(N, D))
    tulis(out, 'tab_peringkat', tab_peringkat(N))
    tulis(out, 'tab_top3', tab_top3(N))
    tulis(out, 'tab_offset', tab_offset(N))
    tulis(out, 'tab_konsentrasi', tab_konsentrasi(N))
    tulis(out, 'tab_tau', tab_tau(N))
    tulis(out, 'tab_tepi', tab_tepi(N))
    tulis(out, 'tab_bentuk', tab_bentuk(N, D))
    tulis(out, 'tab_tuning_a', tab_tuning(D, ['ebm', 'mlp', 'rf']))
    tulis(out, 'tab_tuning_b', tab_tuning(D, ['ridge', 'svr', 'xgb']))
    tulis(out, 'tab_lingkungan', tab_lingkungan(N, D))
    tulis(out, 'tab_e1', tab_e1(N))
    tulis(out, 'tab_e2', tab_e2(N))


if __name__ == '__main__':
    main()
