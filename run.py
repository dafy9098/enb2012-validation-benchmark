#!/usr/bin/env python3
"""
run.py - Satu perintah untuk membangun semua tabel: benchmark -> cek sanity -> analisis.

  python run.py --data ENB2012_data.xlsx --preset hemat --out hasil
  python run.py --synthetic --preset quick --out /tmp/uji        # uji kode saja

Preset:
  quick : pengaturan sangat kecil, hanya untuk memastikan kode jalan (hasil tidak untuk dilaporkan)
  hemat : holdout + loso, tanpa randomcv (lebih cepat)
  full  : semua skema, 10-fold x 3 pengulangan, 20 percobaan tuning per model

Argumen lain (mis. --models, --n-jobs, --n-iter, --resume) diteruskan ke benchmark.py.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRESETS = {
    "quick": ["--quick"],
    "hemat": ["--schemes", "holdout,loso", "--repeats", "1"],
    "full": [],
}


def run(cmd):
    print("\n$ " + " ".join(cmd), flush=True)
    t0 = time.time()
    r = subprocess.run(cmd)
    print(f"[selesai dalam {(time.time() - t0) / 60:.1f} menit, kode keluar {r.returncode}]", flush=True)
    if r.returncode != 0:
        sys.exit(r.returncode)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--out", default="hasil")
    ap.add_argument("--preset", choices=list(PRESETS), default="hemat")
    ap.add_argument("--skip-sanity", action="store_true")
    args, extra = ap.parse_known_args()
    if not args.data and not args.synthetic:
        ap.error("beri --data PATH atau --synthetic")
    src = ["--synthetic"] if args.synthetic else ["--data", args.data]
    py = sys.executable

    run([py, str(HERE / "benchmark.py"), *src, "--out", args.out, *PRESETS[args.preset], *extra])
    if not args.skip_sanity:
        run([py, str(HERE / "sanity_checks.py"), *src, "--out", args.out])
    run([py, str(HERE / "analyze.py"), args.out])
    print(f"\nSelesai. Buka {Path(args.out) / 'report.md'} dan {Path(args.out) / 'sanity_report.md'}")


if __name__ == "__main__":
    main()
