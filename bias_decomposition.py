#!/usr/bin/env python3
"""bias_decomposition.py - ANALISIS EKSPLORATIF PASCA-HOC pada hasil LOSO (tanpa melatih ulang).

  python bias_decomposition.py hasil_gabungan

Pertanyaan: berapa bagian galat kuadrat LOSO yang berupa pergeseran tingkat (offset) satu bentuk penuh,
dan berapa yang berupa sebaran di dalam bentuk itu?

Untuk satu model, satu target, satu bentuk g yang ditahan (64 baris), galat e = prediksi - nilai benar:
    MSE_g = bias_g^2 + var_g        bias_g = mean(e),  var_g = varians e di dalam bentuk (ddof=0)
Karena 12 bentuk sama besar, RMSE pooled^2 = rata-rata MSE_g. Maka
    bagian_offset = rata-rata(bias_g^2) / rata-rata(MSE_g)
    rmse_dalam_bentuk = sqrt(rata-rata(var_g))     (galat bila tingkat tiap bentuk sudah benar; hanya diagnosis)

Ditulis: bias_decomposition.csv dan bias_decomposition.md di folder yang sama.
Analisis ini dibuat SETELAH hasil utama terlihat; bukan bagian aturan H1-H5 di docs/01 §3.2.
"""
import os
import sys

import numpy as np
import pandas as pd


def main(folder):
    preds = pd.read_csv(os.path.join(folder, "preds.csv"))
    loso = preds[preds.scheme == "loso"].copy()
    loso["e"] = loso.y_pred - loso.y_true
    sizes = loso.groupby(["target", "model", "fold"]).size()
    if sizes.nunique() != 1:
        sys.exit("ukuran fold LOSO tidak sama; rumus pooled^2 = rata-rata MSE_g tidak berlaku.")
    g = loso.groupby(["target", "model", "fold"]).e
    per = pd.DataFrame({"bias": g.mean(), "var": g.var(ddof=0)}).reset_index()
    per["mse"] = per["bias"] ** 2 + per["var"]
    out = (per.groupby(["target", "model"])
           .agg(mean_bias2=("bias", lambda s: float(np.mean(s ** 2))),
                mean_var=("var", "mean"), mean_mse=("mse", "mean"))
           .reset_index())
    out["rmse_pooled"] = np.sqrt(out.mean_mse)
    out["bagian_offset"] = out.mean_bias2 / out.mean_mse
    out["rmse_dalam_bentuk"] = np.sqrt(out.mean_var)
    # cek terhadap summary.csv
    s = pd.read_csv(os.path.join(folder, "summary.csv"))
    s = s[s.scheme == "loso"].set_index(["target", "model"]).pooled_rmse
    chk = max(abs(r.rmse_pooled - s[(r.target, r.model)]) for r in out.itertuples())
    if chk > 5e-3:
        sys.exit(f"RMSE hasil dekomposisi tidak cocok dengan summary.csv (selisih {chk:.4f}).")
    out = out[["target", "model", "rmse_pooled", "bagian_offset", "rmse_dalam_bentuk"]]
    out.to_csv(os.path.join(folder, "bias_decomposition.csv"), index=False)
    lines = ["# Dekomposisi galat LOSO: offset bentuk vs sebaran di dalam bentuk",
             "",
             "Eksploratif dan pasca-hoc (dibuat setelah hasil utama terlihat). RMSE pooled^2 = rata-rata dari "
             "bias_g^2 + var_g atas 12 bentuk yang ditahan. `bagian_offset` = porsi galat kuadrat yang berupa "
             "pergeseran tingkat seluruh bentuk. `rmse_dalam_bentuk` = akar rata-rata var_g, yaitu galat bila "
             "tingkat tiap bentuk sudah benar (diagnosis, bukan hasil yang bisa dicapai tanpa mengetahui tingkat itu).",
             ""]
    for t in ("Y1", "Y2"):
        d = out[out.target == t].sort_values("rmse_pooled")
        lines += [f"## {t}", "", "| model | rmse_pooled | bagian_offset | rmse_dalam_bentuk |", "|---|---|---|---|"]
        for r in d.itertuples():
            lines.append(f"| {r.model} | {r.rmse_pooled:.3f} | {100 * r.bagian_offset:.1f}% | {r.rmse_dalam_bentuk:.3f} |")
        lines.append("")
    open(os.path.join(folder, "bias_decomposition.md"), "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines))
    print(f"cek vs summary.csv: selisih maks {chk:.5f}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
