"""Mencocokkan angka yang ditulis di teks laporan dengan nilai yang dihitung dari CSV hasil.

Pemakaian (dari folder paper/ di dalam repo):
    python3 -I skrip/cek_angka.py
    python3 -I skrip/cek_angka.py --repo /jalur/ke/enb2012-validation-benchmark

Cara kerja. Setiap pemeriksaan memuat sebuah kalimat contoh (kutipan teks laporan yang sudah dinormalkan) dengan
lubang {} untuk angka. Lubang diisi angka yang dihitung dari CSV, lalu kalimat itu dicari di teks laporan
(bagian/*.tex dan main.tex). Bila angka di teks berbeda dari hitungan, kalimat tidak ditemukan dan pemeriksaan GAGAL.
Di akhir, skrip mendaftar kalimat yang masih memuat angka tetapi tidak tercakup pemeriksaan mana pun; daftar itu
perlu dibaca manusia. Keluaran ditulis juga ke cek_angka_hasil.txt.

Catatan jujur: skrip ini memeriksa kesesuaian teks dengan CSV, bukan kebenaran CSV itu sendiri (itu tugas
verify_results.py di repo) dan bukan kebenaran klaim pustaka (itu harus dibaca manusia).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hitung as H  # noqa: E402
from hitung import TANPA_DUMMY, TARGET, URUT  # noqa: E402


def f(x: float, d: int = 3) -> str:
    return f'{x:.{d}f}'.replace('.', ',')


def fs(x: float, d: int = 1) -> str:
    """Dengan tanda: +5,0 atau -7,4 (hubung ASCII)."""
    return ('+' if x >= 0 else '-') + f(abs(x), d)


# ---------------------------------------------------------------- teks laporan
def baca_teks(paper: Path) -> list[tuple[str, int, str]]:
    """Daftar (berkas, nomor baris, isi) tanpa komentar LaTeX."""
    out = []
    for fn in [paper / 'main.tex'] + sorted((paper / 'bagian').glob('*.tex')):
        for i, ln in enumerate(fn.read_text(encoding='utf-8').splitlines(), 1):
            ln = re.sub(r'(?<!\\)%.*$', '', ln)
            if ln.strip():
                out.append((fn.name, i, ln))
    return out


def norm(s: str) -> str:
    s = s.replace('\\%', '%').replace('{,}', ',').replace('\\_', '_').replace('\\allowbreak', '')
    s = s.replace('\\times', '×').replace('\\approx', '≈').replace('\\tau', 'τ').replace('\\gamma', 'γ')
    s = s.replace('\\varepsilon', 'ε').replace('\\ge', '≥').replace('\\,', '')
    s = s.replace('~', ' ').replace('$', '').replace('``', '"').replace("''", '"').replace('--', '–')
    s = re.sub(r'\\(?:textit|emph|texttt|textbf|vp|isi)\{', '', s)
    s = s.replace('{', '').replace('}', '').replace('\\', '')
    return re.sub(r'\s+', ' ', s).strip()


class Pemeriksa:
    def __init__(self, baris: list[tuple[str, int, str]]):
        self.baris = baris
        self.teks = norm(' '.join(b[2] for b in baris))
        self.tercakup: list[tuple[int, int]] = []
        self.hasil: list[tuple[str, str, str]] = []   # (status, label, rincian)

    def T(self, label: str, templat: str, *nilai: str) -> None:
        """Isi lubang {} pada templat dengan angka hitungan, lalu cari di teks."""
        kal = templat.format(*nilai)
        i = self.teks.find(kal)
        if i >= 0:
            self.tercakup.append((i, i + len(kal)))
            self.hasil.append(('OK', label, kal))
        else:
            # cari awalan templat untuk membantu menelusuri
            awal = norm(templat.split('{}')[0])[-30:]
            j = self.teks.find(awal) if awal else -1
            konteks = self.teks[max(0, j): j + len(kal) + 25] if j >= 0 else '(awalan tidak ditemukan)'
            self.hasil.append(('GAGAL', label, f'diharapkan: {kal} | di teks: {konteks}'))

    def A(self, label: str, kondisi: bool, rincian: str = '') -> None:
        """Pernyataan yang harus benar menurut data (tanpa kalimat di teks)."""
        self.hasil.append(('OK' if kondisi else 'GAGAL', label, rincian))


def label_bentuk(g: pd.Series) -> str:
    return f'RC={g.X1:.2f} H={g.X5:.1f}'


def rc_id(lbl: str) -> str:
    """'RC=0.79 H=7.0' -> '0,79'."""
    return lbl.split()[0].split('=')[1].replace('.', ',')


def main() -> None:
    here = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument('--repo', default=str(here.parent))
    ap.add_argument('--keluar', default=str(here / 'cek_angka_hasil.txt'))
    a = ap.parse_args()
    repo = Path(a.repo)
    bukti = here / 'bukti_tambahan'

    D = H.muat(repo, bukti)
    N = H.hitung(D)
    P = Pemeriksa(baca_teks(here))
    R, R2, G = N['rmse'], N['r2'], N['gap']
    pr = D['preds']

    # ---------- struktur data dan pemetaan bentuk ----------
    grp = pd.read_csv(repo / 'results' / 'hasil_gabungan' / 'groups.csv')
    lbl = {int(r.group): label_bentuk(r) for r in grp.itertuples()}
    lbl2g = {v: k for k, v in lbl.items()}
    loso_fold2g = {s['fold']: s['held_group'] for s in D['splits'] if s['scheme'] == 'loso'}
    P.A('12 bentuk, masing-masing 64 baris', len(grp) == 12 and set(grp.n) == {64}, f'{len(grp)} bentuk; n={sorted(set(grp.n))}')
    P.A('setiap RC hanya dimiliki satu bentuk', grp.X1.nunique() == 12, f'{grp.X1.nunique()} nilai X1 unik')
    P.A('X1..X5 tetap di dalam bentuk dan ada 12 kombinasi', len(grp[['X1', 'X2', 'X3', 'X4', 'X5']].drop_duplicates()) == 12)
    y_unik = pr[(pr.scheme == 'loso') & (pr.model == 'dummy')].drop_duplicates(['target', 'row'])
    ny = {t: y_unik[y_unik.target == t].y_true.nunique() for t in TARGET}
    P.T('nilai target unik', 'hanya {} nilai Y1 serta {} nilai Y2 yang unik dari 768 baris', str(ny['Y1']), str(ny['Y2']))
    for t in TARGET:
        v = y_unik[y_unik.target == t].y_true
        P.A(f'768 baris {t}', len(v) == 768)
    s1 = y_unik[y_unik.target == 'Y1'].y_true
    s2 = y_unik[y_unik.target == 'Y2'].y_true
    P.T('sidik jari Y1', '{} nilai Y1 unik (rata-rata {}; terkecil {}; terbesar {})', str(ny['Y1']), f(s1.mean(), 3), f(s1.min(), 2), f(s1.max(), 2))
    P.T('sidik jari Y2', '{} nilai Y2 unik (rata-rata {}; terkecil {}; terbesar {})', str(ny['Y2']), f(s2.mean(), 3), f(s2.min(), 2), f(s2.max(), 2))

    # ---------- overlap saudara dari indeks split ----------
    shape_of = {int(r.row): int(r.group) for r in pd.read_csv(repo / 'results' / 'hasil_gabungan' / 'groups.csv').assign(row=lambda d: d.index).itertuples()} \
        if False else None
    # baris -> bentuk: dari split LOSO (held_group dan test_idx)
    row2g = {}
    for s in D['splits']:
        if s['scheme'] == 'loso':
            for i in s['test_idx']:
                row2g[i] = s['held_group']
    gv = np.array([row2g[i] for i in range(768)])

    def saudara(s):
        trn = pd.Series(gv[s['train_idx']]).value_counts()
        sb = np.array([trn.get(g, 0) for g in gv[s['test_idx']]])
        return 100 * float((sb > 0).mean()), float(np.median(sb))
    sp = {(s['scheme'], s['rep'], s['fold']): s for s in D['splits']}
    ho = saudara(sp[('holdout', 0, 0)])
    rc0 = saudara(sp[('randomcv', 0, 0)])
    lo0 = saudara(sp[('loso', 0, 0)])
    P.T('saudara holdout (pendahuluan)', 'Pada data kami, {}% baris uji pada holdout 80:20 punya saudara di data latih (median {} baris), begitu juga {}% baris uji pada lipatan pertama validasi silang 10-fold (median {} baris); pada validasi yang menahan satu bentuk utuh, angkanya {}%',
        f(ho[0], 0), f(ho[1], 0), f(rc0[0], 0), f(rc0[1], 0), f(lo0[0], 0))
    P.T('saudara (metode)', 'Pada holdout, {}% baris uji punya saudara di data latih (median {} saudara per baris uji); pada lipatan pertama RCV {}% (median {}); pada LOSO {}%',
        f(ho[0], 0), f(ho[1], 0), f(rc0[0], 0), f(rc0[1], 0), f(lo0[0], 0))
    # ukuran split
    ho_s = sp[('holdout', 0, 0)]
    P.T('ukuran holdout', 'dengan N=154 pada holdout dan N=768 pada LOSO', ) if len(ho_s['test_idx']) == 154 else P.A('N holdout = 154', False, str(len(ho_s['test_idx'])))
    P.A('holdout 614/154', len(ho_s['train_idx']) == 614 and len(ho_s['test_idx']) == 154)
    rcv = [s for s in D['splits'] if s['scheme'] == 'randomcv']
    P.A('RCV 30 lipatan, latih ≈691, uji ≈77', len(rcv) == 30 and round(np.mean([len(s['train_idx']) for s in rcv])) == 691 and round(np.mean([len(s['test_idx']) for s in rcv])) == 77,
        f"{len(rcv)} lipatan; latih {np.mean([len(s['train_idx']) for s in rcv]):.1f}; uji {np.mean([len(s['test_idx']) for s in rcv]):.1f}")
    los = [s for s in D['splits'] if s['scheme'] == 'loso']
    P.A('LOSO 12 lipatan, latih 704, uji 64', len(los) == 12 and {len(s['train_idx']) for s in los} == {704} and {len(s['test_idx']) for s in los} == {64})
    P.A('43 split dikunci (1+12+30)', len(D['splits']) == 43)

    # ---------- RMSE pooled RCV dihitung ulang dari prediksi ----------
    selisih = 0.0
    for (t, m), d in pr[pr.scheme == 'randomcv'].groupby(['target', 'model']):
        per_rep = [float(np.sqrt(((g.y_pred - g.y_true) ** 2).mean())) for _, g in d.groupby('rep')]
        selisih = max(selisih, abs(np.mean(per_rep) - R[(t, 'randomcv', m)]))
    P.A('RMSE pooled RCV = rata-rata atas 3 ulangan (dari preds.csv)', selisih < 1e-5, f'selisih terbesar {selisih:.2e} (preds.csv memakai float32 untuk sebagian kolom)')
    for (t, m), v in N['pooled_dari_bentuk'].items():
        if abs(v - R[(t, 'loso', m)]) > 1e-4:
            P.A(f'pooled LOSO dari RMSE per bentuk = summary ({t},{m})', False, f'{v} vs {R[(t, "loso", m)]}')
    P.A('RMSE pooled LOSO dari RMSE per bentuk sama dengan summary (semua model, kedua target)', True)
    gt = N['gap_tabel']
    ok = all(abs(gt[(t, m)][0] - R[(t, 'holdout', m)]) < 1e-9 and abs(gt[(t, m)][1] - R[(t, 'randomcv', m)]) < 1e-9 and abs(gt[(t, m)][2] - R[(t, 'loso', m)]) < 1e-9 and abs(G[(t, m)] - R[(t, 'loso', m)] / R[(t, 'randomcv', m)]) < 1e-9 for t in TARGET for m in URUT)
    P.A('tabel gap (generalization_gap.csv) = summary.csv, dan G = LOSO/RCV', ok)

    # ---------- komposisi 688 baris ----------
    res = D['results']
    cnt = res.groupby('scheme').size().to_dict()
    P.T('688 baris', '({} holdout, {} LOSO, {} RCV; delapan model × dua target)', str(cnt['holdout']), str(cnt['loso']), str(cnt['randomcv']))
    P.A('total 688 baris tanpa galat', len(res) == 688 and res.error.fillna('').eq('').all(), f'{len(res)} baris')
    rp = D['repro'].set_index('run')
    P.T('baris per run', 'Jumlah baris hasil: {}+{}+{}={}, dikurangi 86 baris dummy ganda =688', str(int(rp.loc['hasil_a', 'n_baris'])), str(int(rp.loc['hasil_b1', 'n_baris'])), str(int(rp.loc['hasil_p1p4', 'n_baris'])),
        str(int(rp.n_baris.sum())))
    P.A('774 - 86 = 688', int(rp.n_baris.sum()) - 86 == len(res))
    mn = (repo / 'results' / 'MERGE_NOTES.md').read_text(encoding='utf-8')
    P.A('catatan penggabungan menyebut 86 baris dummy ganda dan 43 split sama', '86 baris `dummy` ganda' in mn and '43 split' in mn)
    for nama, prefix in [('benchmark_runA_B1.py', '01eb3a0d8635')]:
        sha = hashlib.sha256((repo / 'results' / 'provenance' / nama).read_bytes()).hexdigest()
        P.A(f'SHA-256 {nama} berawalan {prefix}', sha.startswith(prefix), sha[:12])
    sha_repo = hashlib.sha256((repo / 'benchmark.py').read_bytes()).hexdigest()
    P.A('SHA-256 benchmark.py repo berawalan 98abaf4f4484', sha_repo.startswith('98abaf4f4484'), sha_repo[:12])
    P.T('SHA-256 di teks', 'SHA-256 berawalan 01eb3a0d8635); P1 sampai P4 memakai versi di repositori (berawalan 98abaf4f4484)')

    # ---------- uji label diacak ----------
    san = (repo / 'results' / 'sanity_report.md').read_text(encoding='utf-8')
    tab = [ln.split('|') for ln in san.splitlines() if ln.startswith('| Y')]
    means = [float(r[5]) for r in tab]
    maxs = [float(r[6]) for r in tab]
    P.A('semua R2 label diacak (rata-rata dan maks) negatif', max(means) < 0 and max(maxs) < 0, f'rata-rata {min(means)}..{max(means)}')
    P.T('R2 label diacak', 'antara {} dan {}, sebagaimana mestinya', f(max(means), 2), f(min(means), 2))

    # ---------- H1 ----------
    xg = 'xgb'
    P.T('H1 skor RCV xgb', 'RMSE RCV {} untuk Y1 dan {} untuk Y2, dengan R^2 pooled {} dan {}',
        f(R[('Y1', 'randomcv', xg)]), f(R[('Y2', 'randomcv', xg)]), f(R2[('Y1', 'randomcv', xg)]), f(R2[('Y2', 'randomcv', xg)]))
    P.T('H1 LOSO xgb', 'Pada LOSO galat XGBoost menjadi {} dan {}, yaitu naik {} kali (Y1) dan {} kali (Y2)',
        f(R[('Y1', 'loso', xg)]), f(R[('Y2', 'loso', xg)]), f(G[('Y1', xg)], 2), f(G[('Y2', xg)], 2))
    gn = [G[(t, m)] for t in TARGET for m in TANPA_DUMMY]
    P.T('H1 rentang gap', 'mengalami kenaikan, antara {} dan {} kali', f(min(gn), 2), f(max(gn), 2))
    kecil = {t: sorted(TANPA_DUMMY, key=lambda m: G[(t, m)])[:2] for t in TARGET}
    P.A('ridge dan linear punya gap terkecil pada kedua target', all(set(kecil[t]) == {'ridge', 'linear'} for t in TARGET), str(kecil))
    P.T('H1 gap terbesar', 'sedangkan XGBoost, MLP, dan RF naik paling besar pada kedua target; XGBoost dan MLP juga yang punya galat acak terkecil pada keduanya')
    P.T('H1 gap ridge dan linear', 'naik paling kecil ({} dan {} pada Y1; {} dan {} pada Y2)',
        f(G[('Y1', 'ridge')], 2), f(G[('Y1', 'linear')], 2), f(G[('Y2', 'ridge')], 2), f(G[('Y2', 'linear')], 2))
    for t in TARGET:
        kecil2 = set(sorted(TANPA_DUMMY, key=lambda m: R[(t, 'randomcv', m)])[:2])
        besar3 = set(sorted(TANPA_DUMMY, key=lambda m: -G[(t, m)])[:3])
        P.A(f'XGBoost, MLP, RF punya tiga gap terbesar; XGBoost dan MLP punya dua galat acak terkecil ({t})', besar3 == {'xgb', 'mlp', 'rf'} and kecil2 == {'xgb', 'mlp'},
            f'gap terbesar: {sorted(besar3)}; galat acak terkecil: {sorted(kecil2)}')
    P.A('gap dummy sama (dibulatkan) pada kedua target', f(G[('Y1', 'dummy')], 2) == f(G[('Y2', 'dummy')], 2) == '1,08', f"{G[('Y1', 'dummy')]:.4f}, {G[('Y2', 'dummy')]:.4f}")
    P.T('H1 dummy', 'Model dummy nyaris tidak berubah ({})', f(G[('Y1', 'dummy')], 2))
    P.T('H1 R2', 'XGBoost turun dari {} ke {} pada Y1 dan dari {} ke {} pada Y2, dan MLP pada Y1 turun dari {} ke -{}, lebih buruk',
        f(R2[('Y1', 'randomcv', xg)]), f(R2[('Y1', 'loso', xg)]), f(R2[('Y2', 'randomcv', xg)]), f(R2[('Y2', 'loso', xg)]), f(R2[('Y1', 'randomcv', 'mlp')]), f(abs(R2[('Y1', 'loso', 'mlp')])))
    P.A('R2 LOSO MLP Y1 negatif', R2[('Y1', 'loso', 'mlp')] < 0)
    hci = D['holdout_bootstrap_ci'].set_index(['target', 'model'])
    P.T('holdout xgb Y1', '(XGBoost Y1: {} pada holdout dan {} pada RCV)', f(R[('Y1', 'holdout', xg)]), f(R[('Y1', 'randomcv', xg)]))
    P.T('CI holdout', 'adalah [{}; {}]', f(hci.loc[('Y1', 'xgb'), 'ci95_low']), f(hci.loc[('Y1', 'xgb'), 'ci95_high']))
    P.A('holdout memakai 154 baris uji', int(hci.loc[('Y1', 'xgb'), 'n_uji']) == 154)

    # ---------- H2 ----------
    pm = N['pemenang_rmse']
    P.A('pemenang RMSE: RCV xgb (Y1,Y2); LOSO svr (Y1), ebm (Y2)', pm[('Y1', 'randomcv')] == 'xgb' and pm[('Y2', 'randomcv')] == 'xgb' and pm[('Y1', 'loso')] == 'svr' and pm[('Y2', 'loso')] == 'ebm', str({k: v for k, v in pm.items() if k[1] != 'holdout'}))
    P.A('pemenang peringkat Friedman LOSO: svr pada kedua target', N['rank_terbaik'][('Y1', 'loso')] == 'svr' and N['rank_terbaik'][('Y2', 'loso')] == 'svr', str({k: v for k, v in N['rank_terbaik'].items() if k[1] == 'loso'}))
    tau = N['tau']
    P.A('tau RCV-LOSO sama pada Y1 dan Y2', f(tau[('Y1', 'randomcv', 'loso')][0], 2) == f(tau[('Y2', 'randomcv', 'loso')][0], 2) and f(tau[('Y1', 'randomcv', 'loso')][1], 3) == f(tau[('Y2', 'randomcv', 'loso')][1], 3))
    P.T('tau RCV-LOSO', 'adalah -{} pada Y1 dan Y2 (p={}; Tabel', f(abs(tau[('Y1', 'randomcv', 'loso')][0]), 2), f(tau[('Y1', 'randomcv', 'loso')][1], 3))
    P.T('tau holdout', 'hampir sama dengan RCV (τ={}) tetapi tidak dengan LOSO (τ=-{})', f(tau[('Y1', 'holdout', 'randomcv')][0], 2), f(abs(tau[('Y1', 'holdout', 'loso')][0]), 2))
    P.A('tau holdout sama pada kedua target', f(tau[('Y1', 'holdout', 'randomcv')][0], 2) == f(tau[('Y2', 'holdout', 'randomcv')][0], 2) and f(tau[('Y1', 'holdout', 'loso')][0], 2) == f(tau[('Y2', 'holdout', 'loso')][0], 2))
    P.A('aturan H2: tau < 0,5 pada kedua target', all(tau[(t, 'randomcv', 'loso')][0] < 0.5 for t in TARGET))
    P.A('linear dan ridge hampir identik pada RCV (selisih RMSE < 0,001)', all(abs(R[(t, 'randomcv', 'linear')] - R[(t, 'randomcv', 'ridge')]) < 0.001 for t in TARGET),
        str({t: abs(R[(t, 'randomcv', 'linear')] - R[(t, 'randomcv', 'ridge')]) for t in TARGET}))

    # ---------- H3 ----------
    fr = N['friedman']
    P.T('Friedman LOSO', 'tidak menolak kesetaraan: p={} untuk Y1 dan p={} untuk Y2', f(fr[('Y1', 'loso')][1], 3), f(fr[('Y2', 'loso')][1], 3))
    pl = N['p_loso_terkecil']
    P.A('p Holm terkecil: MLP lawan SVR pada Y2', pl[0] == 'Y2' and {pl[1], pl[2]} == {'mlp', 'svr'}, str(pl))
    P.T('H3 pasangan LOSO', 'Dari {} pasangan (21 per target), tidak satu pun signifikan setelah koreksi Holm; p Holm terkecil adalah {} (MLP lawan SVR pada Y2)', str(N['n_pasang_loso']), f(pl[3], 4))
    P.A('0 pasangan signifikan pada LOSO', N['n_sig_loso'] == 0)
    rk = N['rank']
    lo_r = [v for (t, s), d in rk.items() if s == 'loso' for v in d.values()]
    P.T('rentang peringkat LOSO', 'Rata-rata peringkat LOSO berada antara {} dan {}', f(min(lo_r), 2), f(max(lo_r), 2))
    P.A('Friedman RCV p < 0,001 pada kedua target', all(fr[(t, 'randomcv')][1] < 0.001 for t in TARGET))
    P.T('RCV pasangan signifikan', 'Friedman p<0,001 pada kedua target dan {} dari {} pasangan signifikan', str(N['n_sig_rcv']), str(N['n_pasang_rcv']))
    sp_ = D['sens_pairwise']
    ci = {(r.target, r.model): (r.ci95_low, r.ci95_high) for r in sp_.itertuples()}
    tak_nol = {t: sorted(m for (tt, m), (lo, hi) in ci.items() if tt == t and lo > 0) for t in TARGET}
    P.A('selisih RMSE tidak mencakup nol: Y1 = mlp, rf; Y2 = xgb, mlp, rf', tak_nol['Y1'] == ['mlp', 'rf'] and tak_nol['Y2'] == ['mlp', 'rf', 'xgb'], str(tak_nol))
    c = lambda t, m: (f(ci[(t, m)][0], 2), f(ci[(t, m)][1], 2))  # noqa: E731
    P.T('CI selisih (eksploratif)', 'untuk MLP ([{}; {}]) dan RF ([{}; {}]) pada Y1, serta untuk XGBoost ([{}; {}]), MLP ([{}; {}]), dan RF ([{}; {}]) pada Y2',
        *c('Y1', 'mlp'), *c('Y1', 'rf'), *c('Y2', 'xgb'), *c('Y2', 'mlp'), *c('Y2', 'rf'))

    # ---------- H4 ----------
    B = N['boot']
    best = {t: min(TANPA_DUMMY, key=lambda m: R[(t, 'loso', m)]) for t in TARGET}
    P.A('model LOSO terbaik: SVR (Y1), EBM (Y2)', best == {'Y1': 'svr', 'Y2': 'ebm'}, str(best))
    P.T('H4 galat terbaik', 'Galat LOSO terbaik adalah {} untuk Y1 (SVR) dan {} untuk Y2 (EBM), sekitar {}% dan {}% dari galat dummy',
        f(R[('Y1', 'loso', 'svr')]), f(R[('Y2', 'loso', 'ebm')]), f(100 * B[('Y1', 'svr')][4], 0), f(100 * B[('Y2', 'ebm')][4], 0))
    P.A('galat terbaik di bulatan 4,25 pada kedua target', f(R[('Y1', 'loso', 'svr')], 2) in ('4,25',) and f(R[('Y2', 'loso', 'ebm')], 2) in ('4,26', '4,25'), f"{R[('Y1', 'loso', 'svr')]:.4f}; {R[('Y2', 'loso', 'ebm')]:.4f}")
    P.A('memangkas galat sekitar 60%', all(0.58 < 1 - B[(t, best[t])][4] < 0.62 for t in TARGET), str({t: 1 - B[(t, best[t])][4] for t in TARGET}))
    P.A('galat acak terbaik 0,3 sampai 0,7', f(R[('Y1', 'randomcv', 'xgb')], 1) == '0,3' and f(R[('Y2', 'randomcv', 'xgb')], 1) == '0,7')
    rb = N['rentang_bentuk']

    def lb(t, m, k):  # label RC
        return rc_id(rb[(t, m)][1 if k == 'min' else 3])
    P.T('H4 rentang SVR Y1', 'RMSE SVR pada Y1 berkisar dari {} (RC {}) sampai {} (RC {})', f(rb[('Y1', 'svr')][0], 2), lb('Y1', 'svr', 'min'), f(rb[('Y1', 'svr')][2], 2), lb('Y1', 'svr', 'max'))
    P.T('H4 rentang EBM Y2', 'dan RMSE EBM pada Y2 dari {} (RC {}) sampai {} (RC {})', f(rb[('Y2', 'ebm')][0], 2), lb('Y2', 'ebm', 'min'), f(rb[('Y2', 'ebm')][2], 2), lb('Y2', 'ebm', 'max'))
    ts = N['tuning_s']
    P.T('H4 waktu tuning', 'adalah {} detik untuk EBM, {} untuk MLP, {} untuk RF, {} untuk XGBoost, {} untuk SVR, dan {} untuk ridge',
        f(ts['ebm'], 1), f(ts['mlp'], 1), f(ts['rf'], 1), f(ts['xgb'], 1), f(ts['svr'], 1), f(ts['ridge'], 1))
    P.T('H4 rasio EBM/SVR', 'EBM kira-kira {} kali lebih lama daripada SVR', f(ts['ebm'] / ts['svr'], 0))
    P.A('galat terbaik sekitar 40% galat dummy pada kedua target', all(0.385 <= B[(t, best[t])][4] <= 0.415 for t in TARGET), str({t: round(B[(t, best[t])][4], 3) for t in TARGET}))
    g425 = f(R[('Y1', 'loso', 'svr')], 2)
    P.T('abstrak galat terbaik', 'Galat terbaik pada bentuk baru sekitar {}, atau sekitar 40% galat prediksi rata-rata', g425)
    P.T('pembahasan galat terbaik', 'galat terbaik sekitar {} (sekitar 40% galat prediksi rata-rata) adalah angka yang lebih relevan', g425)
    P.T('kesimpulan galat terbaik', 'Galat terbaik sekitar {}, atau sekitar 40% galat prediksi rata-rata.', g425)

    # ---------- Angka pustaka ----------
    # Nilai ini BUKAN dari CSV. Sumbernya pemeriksaan web 23 Des 2026 (RMSE dan R2 pemanasan model terbaik tiap studi),
    # dibaca lewat alat peringkas halaman dan belum dibaca manusia; lihat pemeriksaan_referensi.md.
    LIT = {'dal2026': (0.34048, 0.99889), 'atici2025': (0.46, 0.99), 'yosephine2026': (0.4624, 0.9978), 'alazazi2026': (0.604, 0.996)}
    rm_lo, rm_hi = min(v[0] for v in LIT.values()), max(v[0] for v in LIT.values())
    r2_lo, r2_hi = min(v[1] for v in LIT.values()), max(v[1] for v in LIT.values())
    P.T('pustaka: rentang di pendahuluan', 'melaporkan RMSE pemanasan model terbaiknya antara {} dan {} dengan R^2 antara {} dan {}', f(rm_lo, 2), f(rm_hi, 2), f(r2_lo, 2), f(r2_hi, 3))
    P.T('pustaka: rentang di pembahasan', 'sedangkan model terbaik studi lain melaporkan {} sampai {}', f(rm_lo, 2), f(rm_hi, 2))

    # ---------- H5 ----------
    jk = N['jackknife']
    P.A('jackknife Y1: SVR digantikan ridge atau EBM', jk['Y1']['pemimpin'] == 'svr' and {m for _, m in jk['Y1']['berganti']} <= {'ridge', 'ebm'}, str(jk['Y1']))
    P.A('jackknife Y2: EBM digantikan SVR ketika RC 0,76 (H 7,0) dibuang', jk['Y2']['pemimpin'] == 'ebm' and jk['Y2']['berganti'] == [('RC=0.76 H=7.0', 'svr')], str(jk['Y2']))
    P.T('H5 jackknife', 'pemimpin berganti pada {} dari 12 pembuangan pada Y1 (SVR digantikan ridge atau EBM) dan pada {} dari 12 pada Y2', str(len(jk['Y1']['berganti'])), str(len(jk['Y2']['berganti'])))
    P.T('H5 peluang terbaik', 'Peluang menjadi yang terbaik hanya {} untuk SVR pada Y1 dan {} untuk EBM pada Y2', f(B[('Y1', 'svr')][3], 2), f(B[('Y2', 'ebm')][3], 2))
    w = {t: B[(t, best[t])][2] - B[(t, best[t])][1] for t in TARGET}
    P.T('H5 lebar interval', 'adalah {} (Y1) dan {} (Y2), atau {}% dan {}% dari nilai RMSE-nya', f(w['Y1'], 1), f(w['Y2'], 1), f(100 * w['Y1'] / R[('Y1', 'loso', 'svr')], 0), f(100 * w['Y2'] / R[('Y2', 'loso', 'ebm')], 0))
    K = N['konsentrasi']
    P.A('dua bentuk terbanyak galatnya: RC 0,79 dan 0,82 (H 7,0)', 'RC=0.79 H=7.0' in lbl2g and 'RC=0.82 H=7.0' in lbl2g)
    P.T('H5 ambang rata', 'dua dari 12 bentuk akan menyumbang {}%', f(100 * 2 / 12, 1))
    P.T('H5 konsentrasi', 'Pada EBM sumbangannya {}% (Y1) dan {}% (Y2), dan pada ridge {}% dan {}%', f(100 * K[('Y1', 'ebm')], 0), f(100 * K[('Y2', 'ebm')], 0), f(100 * K[('Y1', 'ridge')], 0), f(100 * K[('Y2', 'ridge')], 0))
    pb = N['per_bentuk']
    mn5 = min(pb[(t, m)][b] for t in TARGET for m in TANPA_DUMMY for b in ('RC=0.79 H=7.0', 'RC=0.82 H=7.0'))
    P.A('semua model non-dummy punya RMSE >= 5 pada RC 0,79 dan 0,82 untuk kedua target', mn5 >= 5, f'minimum {mn5:.3f}')
    s76 = 'RC=0.76 H=7.0'
    P.T('H5 RC 0,76', 'RC 0,76 (H 7,0) kecil untuk EBM dan ridge pada Y1 ({} dan {}) tetapi besar untuk XGBoost dan MLP ({} dan {})',
        f(pb[('Y1', 'ebm')][s76], 2), f(pb[('Y1', 'ridge')][s76], 2), f(pb[('Y1', 'xgb')][s76], 2), f(pb[('Y1', 'mlp')][s76], 2))
    s74 = 'RC=0.74 H=3.5'
    P.T('H5 RC 0,74', 'RC 0,74 (H 3,5) besar untuk RF ({}) dan sedang untuk XGBoost ({})', f(pb[('Y1', 'rf')][s74], 2), f(pb[('Y1', 'xgb')][s74], 2))
    P.T('ringkasan H1', 'XGBoost (RMSE RCV terendah): G=17,82 (Y1) dan 8,85 (Y2)') if (f(G[('Y1', 'xgb')], 2), f(G[('Y2', 'xgb')], 2)) == ('17,82', '8,85') else P.A('ringkasan H1', False)
    P.T('ringkasan H3', 'Friedman LOSO p={} dan {}; 0 dari 42 pasangan signifikan setelah Holm', f(fr[('Y1', 'loso')][1], 3), f(fr[('Y2', 'loso')][1], 3))
    P.T('ringkasan H4', 'Galat LOSO terbaik {} (SVR, Y1) dan {} (EBM, Y2), sekitar {}% dan {}% galat dummy', f(R[('Y1', 'loso', 'svr')]), f(R[('Y2', 'loso', 'ebm')]), f(100 * B[('Y1', 'svr')][4], 0), f(100 * B[('Y2', 'ebm')][4], 0))
    P.T('ringkasan H5', 'Pemimpin berganti pada {} dari 12 pembuangan bentuk (Y1) dan {} dari 12 (Y2)', str(len(jk['Y1']['berganti'])), str(len(jk['Y2']['berganti'])))

    # ---------- Pembahasan ----------
    O = N['offset']
    non = [(t, m) for t in TARGET for m in TANPA_DUMMY]
    geser = [O[k][1] for k in non]
    dalam = [O[k][2] for k in non]
    P.T('geser tingkat', 'Untuk model non-dummy, {}% sampai {}% galat kuadrat LOSO berupa pergeseran tingkat seluruh bentuk, sedangkan RMSE di dalam bentuk hanya {} sampai {} (pada dummy: {} dan {})',
        f(100 * min(geser), 1), f(100 * max(geser), 1), f(min(dalam), 2), f(max(dalam), 2), f(O[('Y1', 'dummy')][2], 2), f(O[('Y2', 'dummy')][2], 2))
    P.T('geser tingkat (abstrak)', '{}% sampai {}% galat kuadrat model non-dummy berupa pergeseran tingkat beban satu bentuk penuh', f(100 * min(geser), 0), f(100 * max(geser), 1))
    P.T('geser tingkat (kesimpulan)', 'Sebesar {}% sampai {}% galat kuadrat model non-dummy adalah pergeseran tingkat beban satu bentuk penuh', f(100 * min(geser), 0), f(100 * max(geser), 1))
    # bias dan rata-rata beban
    rata = N['rata_beban']
    g82, g79, g86, g76 = lbl2g['RC=0.82 H=7.0'], lbl2g['RC=0.79 H=7.0'], lbl2g['RC=0.86 H=7.0'], lbl2g['RC=0.76 H=7.0']
    P.T('rata-rata Y1 bentuk', 'RC 0,82 (H 7,0) punya rata-rata Y1 {}, lebih rendah daripada kedua tetangganya pada tinggi yang sama, RC 0,79 ({}) dan RC 0,86 ({})',
        f(rata[('Y1', g82)], 1), f(rata[('Y1', g79)], 1), f(rata[('Y1', g86)], 1))
    fold_of = {g: k for k, g in loso_fold2g.items()}
    bb = N['bias_bentuk']

    def rng_bias(t, g):
        v = [bb[(t, m, fold_of[g])] for m in TANPA_DUMMY]
        return min(v), max(v)
    P.A('semua model non-dummy menaksir RC 0,82 terlalu tinggi dan RC 0,79 terlalu rendah', all(rng_bias(t, g82)[0] > 0 and rng_bias(t, g79)[1] < 0 for t in TARGET))
    a1, a2, b1, b2 = rng_bias('Y1', g82), rng_bias('Y2', g82), rng_bias('Y1', g79), rng_bias('Y2', g79)
    P.T('bias RC 0,82 dan 0,79', '(bias rata-rata {} sampai {} pada Y1 dan {} sampai {} pada Y2) dan RC 0,79 terlalu rendah ({} sampai {} pada Y1 dan {} sampai {} pada Y2)',
        fs(a1[0]), fs(a1[1]), fs(a2[0]), fs(a2[1]), fs(b1[1]), fs(b1[0]), fs(b2[1]), fs(b2[0]))
    db = {g: abs(bb[('Y1', 'dummy', fold_of[g])]) for g in lbl}
    urut_db = sorted(db.values())
    P.A('RC 0,82 punya selisih terkecil dari rata-rata data latih (dummy, Y1)', db[g82] == urut_db[0], f'{db[g82]:.2f} dan berikutnya {urut_db[1]:.2f}')
    P.T('dummy RC 0,82', 'rata-rata bentuk itu hanya {} dari rata-rata data latih pada Y1, yang terkecil dari 12 bentuk (berikutnya {})', f(urut_db[0], 1), f(urut_db[1], 1))
    for t in TARGET:
        P.A(f'dummy lebih baik daripada semua model pada RC 0,82 ({t})', all(pb[(t, 'dummy')]['RC=0.82 H=7.0'] < pb[(t, m)]['RC=0.82 H=7.0'] for m in TANPA_DUMMY),
            f"dummy {pb[(t, 'dummy')]['RC=0.82 H=7.0']:.2f}; model terbaik {min(pb[(t, m)]['RC=0.82 H=7.0'] for m in TANPA_DUMMY):.2f}")
    sq = {m: pb[('Y1', m)][s76] ** 2 for m in URUT}
    P.T('MLP LOSO Y1', 'MLP pada LOSO Y1 punya RMSE pooled {}, lebih buruk daripada prediksi rata-rata (rasio {}), dan RC 0,76 (H 7,0) saja menyumbang {}% galat kuadratnya',
        f(R[('Y1', 'loso', 'mlp')]), f(B[('Y1', 'mlp')][4], 2), f(100 * sq['mlp'] / (12 * R[('Y1', 'loso', 'mlp')] ** 2), 0))
    sd, mnn, mxx = N['seed'][('loso', 'Y1')]
    P.T('MLP sebaran seed', 'adalah {} (terkecil {}, terbesar {})', f(sd, 2), f(mnn, 2), f(mxx, 2))
    # E1
    e1 = (bukti / 'e1_cek_diri.log').read_text(encoding='utf-8')
    dd = eval(re.search(r'= (\{.*\})', e1).group(1), {'__builtins__': {}})  # noqa: S307
    mx_halus = max(dd['linear'], dd['ridge'], dd['svr'])
    sci = lambda x: f'{x / 10 ** int(np.floor(np.log10(x))):.1f}'.replace('.', ',') + '×10^' + str(int(np.floor(np.log10(x))))  # noqa: E731
    P.T('E1 cek diri', 'selisih terbesar {} pada linear, ridge, dan SVR, serta {} pada XGBoost', sci(mx_halus), sci(dd['xgb']))
    P.A('E1: 384 baris uji per model, target, m', N['e1_n_uji'] == 384 and N['e1_reps'] == 2, f"{N['e1_n_uji']} baris; {N['e1_reps']} ulangan")
    P.A('E1: 8 pasangan model-target membaik pada 12/12 bentuk', len(N['e1_membaik']) == 8 and all(v == 12 for v in N['e1_membaik'].values()), str(N['e1_membaik']))
    e = N['e1_rmse']
    P.T('E1 xgb Y1', 'pada Y1, RMSE turun dari {} menjadi {} hanya dengan dua baris saudara (turun {}%), lalu menjadi {} pada m=48',
        f(e[('xgb', 'Y1', 0)], 2), f(e[('xgb', 'Y1', 2)], 2), f(100 * (1 - N['e1_rasio'][('xgb', 'Y1')][3]), 0), f(e[('xgb', 'Y1', 48)], 2))
    r1, r2 = N['e1_rasio'][('xgb', 'Y1')], N['e1_rasio'][('xgb', 'Y2')]
    P.T('E1 rasio', 'adalah {} (interval bootstrap 95% antar bentuk [{}; {}]) pada Y1 dan {} ([{}; {}]) pada Y2', f(r1[0], 2), f(r1[1], 2), f(r1[2], 2), f(r2[0], 2), f(r2[1], 2), f(r2[2], 2))
    P.T('E1 ridge', 'Ridge hampir tidak bergerak dengan dua baris (sekitar {}%)', f(100 * (1 - N['e1_rasio'][('ridge', 'Y1')][3]), 0))
    P.A('E1: ridge ≈1% juga pada Y2', abs(1 - N['e1_rasio'][('ridge', 'Y2')][3]) < 0.015, f"{1 - N['e1_rasio'][('ridge', 'Y2')][3]:.4f}")
    P.A('E1 SVR dan linear membaik bertahap', all(e[(m, t, 0)] > e[(m, t, 6)] > e[(m, t, 48)] for m in ('svr', 'linear') for t in TARGET))
    P.T('implikasi dan kesimpulan 63%', 'dua baris saudara saja menurunkan RMSE XGBoost sekitar {}% pada Y1', f(100 * (1 - N['e1_rasio'][('xgb', 'Y1')][3]), 0))
    # ---------- Keterbatasan ----------
    sv = res[(res.model == 'svr') & (res.scheme == 'randomcv')]
    P.A('SVR memilih kombinasi yang sama pada 60 dari 60 fit RCV', len(sv) == 60 and sv.best_params.nunique() == 1, f'{len(sv)} fit; {sv.best_params.nunique()} kombinasi: {sv.best_params.iloc[0]}')
    bp = eval(sv.best_params.iloc[0].replace('np.float64', '').replace('np.int64', ''), {'__builtins__': {}})  # noqa: S307
    nilai = {k.split('__')[-1]: float(v) for k, v in bp.items()}
    P.T('SVR kombinasi', 'memilih kombinasi yang sama (C={}, γ={}, ε={}) pada 60 dari 60 fit RCV', f'{nilai["C"]:.0f}', f(nilai['gamma'], 3), f(nilai['epsilon'], 4))
    # ---------- E2 ----------
    E2 = N['e2']
    P.A('E2: 13 split identik, y_true identik, 0 galat', E2['split_sama'] and E2['n_split'] == 13 and E2['y_true_sama'] and E2['n_error'] == 0)
    P.T('E2 ringkas', 'Hasilnya {} tugas tanpa galat', str(E2['n_tugas']))
    P.T('E2 split dan prediksi', 'Tiga belas split (1 holdout, 12 LOSO) identik dengan hasil utama, dan {} prediksi dapat dipasangkan satu-satu', f'{E2["n_pred_pasang"]:,}'.replace(',', '.'))
    P.T('E2 hyperparameter', 'Hyperparameter terpilih identik pada {} dari {} tugas yang dituning', str(E2['n_hp_sama']), str(E2['n_tuned']))
    sc = lambda x: ('0' if x == 0 else f'{x / 10 ** int(np.floor(np.log10(x))):.1f}'.replace('.', ',') + '×10^' + str(int(np.floor(np.log10(x)))))  # noqa: E731
    P.T('E2 selisih', 'Selisih prediksi terbesar {} (XGBoost tepat 0), selisih RMSE per tugas terbesar {}, dan selisih RMSE pooled terbesar {}', sc(E2['max_dpred']), sc(E2['max_drmse']), sc(E2['max_dpooled']))
    P.A('E2: selisih XGBoost tepat 0', E2['per_model']['xgb']['max_dpred'] == 0.0)
    P.A('E2: lingkungan: pustaka sama, mesin beda', all(D['e2_meta'][k] == D['meta'][k] for k in ('sklearn', 'numpy', 'pandas', 'xgboost')) and D['e2_meta']['python'] != D['meta']['python'])

    # ---------- keluaran ----------
    # kalimat yang masih memuat angka tetapi belum tercakup
    plain = P.teks
    tutup = sorted(P.tercakup)
    mati = np.zeros(len(plain) + 1, bool)
    for s_, e_ in tutup:
        mati[s_:e_] = True
    kalimat = [(m.start(), m.end()) for m in re.finditer(r'[^.;:]+(?:[.;:](?!\s)[^.;:]*)*[.;:]?', plain)]
    sisa = []
    for s_, e_ in kalimat:
        seg = plain[s_:e_]
        for m in re.finditer(r'\d+(?:[.,]\d+)?', seg):
            if not mati[s_ + m.start()]:
                sisa.append((s_, e_))
                break
    n_ok = sum(1 for h in P.hasil if h[0] == 'OK')
    n_gagal = sum(1 for h in P.hasil if h[0] == 'GAGAL')
    L = [f'PEMERIKSAAN ANGKA LAPORAN: {n_ok} OK, {n_gagal} GAGAL', f'Repo: {repo.name}', '']
    for st, lb_, rc in P.hasil:
        L.append(f'[{st}] {lb_}' + (f'  -> {rc}' if (st == "GAGAL" or rc) else ''))
    L += ['', f'KALIMAT BERANGKA YANG TIDAK TERCAKUP PEMERIKSAAN ({len(sisa)}); baca manusia:']
    seen = set()
    for s_, e_ in sisa:
        if (s_, e_) in seen:
            continue
        seen.add((s_, e_))
        L.append('- ' + plain[s_:e_].strip()[:260])
    out = '\n'.join(L)
    Path(a.keluar).write_text(out + '\n', encoding='utf-8')
    print(out)
    sys.exit(1 if n_gagal else 0)


if __name__ == '__main__':
    main()
