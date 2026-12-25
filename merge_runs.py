#!/usr/bin/env python3
"""merge_runs.py - gabungkan folder hasil mentah (hasil_*) di luar Kaggle.

  python merge_runs.py results

Mencari folder `hasil_*` (selain `hasil_gabungan`) di bawah folder yang diberikan, lalu menjalankan sel gabung yang SAMA
dengan notebooks/presets/P5_gabung_laporan.ipynb: memeriksa pengaturan antar folder, membuang baris error dan ganda
(yang pertama dipertahankan), menulis `hasil_gabungan/` (results.csv, preds.csv, groups.csv, splits.json, meta.json),
lalu menjalankan analyze.py untuk report.md dan CSV pendukung. analyze.py dan benchmark.py dicari di folder skrip ini.
"""
import glob
import json
import os
import sys


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    work = os.path.abspath(sys.argv[1])
    here = os.path.dirname(os.path.abspath(__file__))
    nb_path = os.path.join(here, "notebooks", "presets", "P5_gabung_laporan.ipynb")
    nb = json.load(open(nb_path, encoding="utf-8"))
    cell = next("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code" and "BASE_KEYS" in "".join(c["source"]))
    os.chdir(here)
    sys.path.insert(0, here)
    try:   # jalur relatif terhadap folder skrip, supaya `merged_from` di meta.json tidak memuat jalur mesin ini
        work = os.path.relpath(work, here)
    except ValueError:   # Windows, beda drive
        pass
    g = dict(RUN=False, WORK=work, os=os, glob=glob, display=print,
             Markdown=lambda text: "(report.md ditulis; isinya tidak dicetak)")
    exec(compile(cell, "P5_gabung_laporan: sel gabung", "exec"), g)


if __name__ == "__main__":
    main()
