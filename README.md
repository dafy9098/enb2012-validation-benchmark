<a id="readme-top"></a>

<div align="center">

# ENB2012 Validation Benchmark

**Model rankings under random splits vs leave-one-shape-out on the UCI Energy Efficiency dataset (ENB2012)**<br>
*Peringkat model di bawah split acak vs leave-one-shape-out pada dataset UCI Energy Efficiency (ENB2012)*

[English](#english) &nbsp;|&nbsp; [Bahasa Indonesia](#bahasa-indonesia)

</div>

---

## English

This README is bilingual: English first (this section), Indonesian below ([Bahasa Indonesia](#bahasa-indonesia)). The Indonesian version is the reference: if the two ever differ, follow the Indonesian one. The detailed project documents (`docs/`, `MODELS_AND_TUNING.md`, the report in `paper/`, and the generated `report.md` files) are written in Indonesian. English translations of two of them, the final results and the models and tuning protocol, are in `docs/en/` ([final results](docs/en/04_final_results.md), [models and tuning](docs/en/MODELS_AND_TUNING.md)). A glossary of the Indonesian names used in this repo is at the end of this section.

This package compares regression models (mean baseline, linear, Ridge, SVR, RF, XGBoost, MLP, EBM; optional NAM, TabPFN, EBM+interactions) on the UCI Energy Efficiency dataset (ENB2012) for Y1 (Heating Load) and Y2 (Cooling Load), with three validation schemes and statistical tests. Details of the models and the tuning rules are in `MODELS_AND_TUNING.md` (Indonesian; [English translation](docs/en/MODELS_AND_TUNING.md)).

<details>
<summary>Contents</summary>

- [Summary of results (19 Dec 2026)](#summary-of-results-19-dec-2026)
- [Repository structure](#repository-structure)
- [Reproducing the results from the raw outputs (no Kaggle needed)](#reproducing-the-results-from-the-raw-outputs-no-kaggle-needed)
- [Running](#running)
- [Protocol set before the experiment (fill in, then do not change without recording the reason)](#protocol-set-before-the-experiment-fill-in-then-do-not-change-without-recording-the-reason)
- [Mapping to the lecturer's checklist (slide 86)](#mapping-to-the-lecturers-checklist-slide-86)
- [AI use log (fill in yourself)](#ai-use-log-fill-in-yourself)
- [Known limitations](#known-limitations)
- [Saving progress and resuming (`--max-minutes`, `--resume`, `status.json`)](#saving-progress-and-resuming---max-minutes---resume-statusjson)
- [Report documents and helper tools](#report-documents-and-helper-tools-added-15-dec-2026)
- [Ready-to-use Kaggle notebooks](#ready-to-use-kaggle-notebooks-added-16-dec-2026)
- [Report (`paper/`)](#report-paper-added-25-dec-2026)
- [Glossary of Indonesian names used in this repo](#glossary-of-indonesian-names-used-in-this-repo)

</details>

### Summary of results (19 Dec 2026)

688 result rows (8 models x 2 targets x 3 schemes, 0 errors), all runs on Kaggle. Details, decision rules, and limitations: `docs/04_hasil_final.md` (Indonesian; [English translation](docs/en/04_final_results.md)).

- The score under a random split does not predict performance on new building shapes: the pooled RMSE of the best randomcv model (xgb) is 17.8 times higher (Y1) and 8.85 times higher (Y2) under LOSO (leave-one-shape-out).
- Model rankings change: the randomcv winner is xgb, and the LOSO winner is svr (Y1) and ebm (Y2); Kendall tau excluding dummy is -0.33 for both targets.
- Under LOSO no pair of models differs significantly (0 of 42 pairs, Wilcoxon + Holm), and the leader changes when a single shape is dropped.
- LOSO error is almost entirely a level shift of one whole shape (83% to 99.6% of the squared error; exploratory post-hoc analysis).

![RMSE randomcv vs LOSO](figures/fig1_randomcv_vs_loso.png)

### Repository structure

| Folder or file | Contents |
|---|---|
| `benchmark.py`, `analyze.py`, `run.py`, `sanity_checks.py` | experiment, analysis and report, wrapper, sanity checks |
| `merge_runs.py`, `verify_results.py`, `make_tables.py`, `sensitivity.py`, `bias_decomposition.py`, `make_figures.py`, `make_doc04.py` | merge the raw results, independent check of the merged results, report tables, jackknife and bootstrap, error decomposition, figures, builder of the numbers in `docs/04_hasil_final.md` |
| `notebooks/` | Kaggle notebook (`enb_benchmark_kaggle.ipynb`) and presets P1 to P5 in `notebooks/presets/` |
| `results/hasil_a`, `hasil_b1`, `hasil_p1p4` | raw output of each run (`results.csv`, `preds.csv`, `meta.json`, `splits.json`, `groups.csv`) |
| `results/hasil_gabungan` | merged results with 688 rows, `report.md`, and all analysis CSVs |
| `tables/`, `figures/` | report tables (tuning, model ladder, reproducibility) and figures |
| `docs/` | 01 research gap and claims, 02 protocol and compliance, 03 search log, 04 final results (all in Indonesian) |
| `docs/en/` | English translations of `docs/04_hasil_final.md` (as `04_final_results.md`) and of `MODELS_AND_TUNING.md` |
| `paper/` | LaTeX report in Indonesian (Elsevier template), tables generated automatically from the CSVs, number-checking scripts, and additional evidence E1 and E2; see `paper/README_LAPORAN.md` |

The `.py` scripts are the primary source of the experiments and the analysis. The notebooks in `notebooks/` are records of the configuration and runs on Kaggle.

### Reproducing the results from the raw outputs (no Kaggle needed)

The dataset is not included; download it from UCI (id 242) if you want to rerun the experiments. To reproduce the report and the figures from the existing results:

    pip install -r requirements.txt
    python merge_runs.py results
    python verify_results.py results
    python make_tables.py --results results/hasil_gabungan --runs results --out tables
    python sensitivity.py results/hasil_gabungan --boot 5000
    python bias_decomposition.py results/hasil_gabungan
    python make_figures.py --results results/hasil_gabungan --out figures

The experiment numbers (`results.csv`, `preds.csv`) come from Kaggle with the library versions in `requirements.txt` (Python 3.13.16, scikit-learn 1.6.1, numpy 2.1.3, pandas 2.3.3, xgboost 3.4.1, interpret 0.7.8, 4 cores). Rerunning the experiments on another machine or with other versions may give small numerical differences. A partial recheck on one other machine with the same library versions (E2, in `paper/bukti_tambahan/`: dummy, linear, ridge, svr, xgb under the holdout and loso schemes) gave a largest prediction difference of about 6e-13; the randomcv scheme, RF, MLP, EBM, and other library versions have not been tested.

### Running

```bash
pip install -r requirements.txt

python run.py --data ENB2012_data.xlsx --preset quick --out uji     # check that the code runs (minutes)
python run.py --data ENB2012_data.xlsx --preset hemat --out hasil   # holdout + loso
python run.py --data ENB2012_data.xlsx --preset full  --out hasil   # all schemes (long)
```

For Kaggle, use `notebooks/enb_benchmark_kaggle.ipynb`: it has the same contents (the scripts are written out through `%%writefile` cells), plus a configuration cell and a cell that merges the results of several commits.

`run.py` runs three steps: `benchmark.py` (the experiment), `sanity_checks.py` (sanity checks), `analyze.py` (tables and statistical tests). Add `--resume` if a run was interrupted and `--models linear,ridge,...` to choose the models. Make sure the scripts report **768 rows and 12 shape groups**.

Output in the `--out` folder: `report.md` (all tables), `sanity_report.md`, supporting CSVs, `splits.json` (train/test indices of each fold), `meta.json` (arguments, library versions, hardware).

### Protocol set before the experiment (fill in, then do not change without recording the reason)

Date set: ____________ **[FILL IN (ISI) by the team, as it actually happened: the real date this table was filled in. Runs A and B1 were finished before this repo was assembled; if the table was filled in afterwards, write "protocol finalized after Run A". See `docs/02_protokol_kepatuhan.md` §7.]**

| Decision | Content |
|---|---|
| Predictive question | Predict Y1 and Y2 from X1..X8 for building shapes that have not been seen |
| Primary metric | RMSE (kWh/m2), pooled and per fold. Companions: MAE, R2 |
| Baseline | Predict the mean of the training y (`dummy`), then linear and Ridge |
| Validation schemes | holdout 80:20 (seed 42), RepeatedKFold 10x3, leave-one-shape-out (12 shapes) |
| Tuning | RandomizedSearchCV, 20 trials, 5-fold inner CV, nested, the same for every model that has hyperparameters |
| Statistical tests | Friedman; Nadeau-Bengio (randomcv) and Wilcoxon (loso), Holm correction |
| Hypotheses (conjectures being tested, not results) | Model rankings under randomcv do not hold under LOSO; tree-based models drop the most. Results and decision rules: `docs/04_hasil_final.md` |
| Deviations from the protocol | Record here with the reason: |

### Mapping to the lecturer's checklist (slide 86)

| Item | Where |
|---|---|
| Simple baseline in the table | `dummy`, section 7 of the report (margin over the baseline) |
| Same tuning budget | `--n-iter`, `results.csv` columns `tuned`, `n_iter`; `edge_check.csv` for the ranges |
| All learning steps inside the fold | one `Pipeline` per model; tuning and seeds inside the outer fold |
| Split that matches the data structure | LOSO (grouped split) over the 12 shapes; `splits.json` |
| No duplicates and no forbidden features | `sanity_checks.py` part 3; all features are design parameters |
| Primary metric fixed in advance | the table above |
| Uncertainty and tests for the key comparisons | `friedman.csv`, `pairwise.csv`, `holdout_bootstrap_ci.csv`, seed spread of the neural models |
| Code, environment, seeds | this repo, `requirements.txt`, `meta.json`, seeds in `--seed` and `--seed-split` |
| Same numbers in the abstract, text, and tables | tables are generated by code (`report.md`); copy from there |
| Limitations and failures reported | see the limitations section in `MODELS_AND_TUNING.md`; also report models that failed (`error` column in `results.csv`) |
| AI use verified, recorded, disclosed | see the section below |

### AI use log (fill in yourself)

The code in this folder was written with the help of AI (Claude), and so was the initial literature summary. Before using it in the report: read the code line by line, run it yourself, open every reference and check its DOI. Record AI use in the format on the lecturer's slide 79 and write the disclosure statement according to the rules of ITS and your supervising lecturer. A more detailed log is in `docs/02_protokol_kepatuhan.md` section 8.1.

| Date | Tool | Purpose | Kept or changed | Verified by and how |
|---|---|---|---|---|
| | Claude | draft of `benchmark.py`, `analyze.py`, `sanity_checks.py` | | |
| | Claude | literature map and research gap | | |

### Known limitations

- With 12 shapes, LOSO has only 12 folds: low statistical power, and a large p means "not shown to differ".
- Per-fold R2 under LOSO can be very low or negative because the variation of the target within a single shape is small. Also report RMSE per shape and pooled R2.
- ENB2012 is simulated data, not real buildings.
- The `nam` and `tabpfn` code is in `benchmark.py` but has never been run; there are no results for them in this repo. `linear` and `dummy` have no hyperparameters to search (they are not tuned).
- The spread across seeds is reported only for the neural models (`mlp`, `nam`); their final model is an average over several seeds.
- Not done yet: LightGBM/CatBoost, KAN, multi-output, XAI stability analysis (permutation, SHAP, EBM/NAM function shapes across folds).

### Saving progress and resuming (`--max-minutes`, `--resume`, `status.json`)

- Results are written **per task** (scheme, fold, target, model) to `results.csv` and `preds.csv`.
- `--max-minutes N` stops cleanly (without an error) after N minutes by no longer submitting new tasks; tasks already running are finished, then `status.json` is written (`complete`, `remaining`, `errors`, `stopped_by_time`).
- `--resume` skips tasks that are already finished (rows that errored are retried). Resume is **refused** if `n_iter`, `inner`, `k`, `repeats`, `final_seeds`, `seed`, `seed_split`, or `no_tune` differ from the `meta.json` of the previous run.
- Tested on synthetic data: stopped at 36/224 tasks, resumed up to 224/224 with no duplicate rows. Not yet tested on Kaggle.

### Report documents and helper tools (added 15 Dec 2026)

| File | Contents |
|---|---|
| `docs/01_research_gap_dan_klaim.md` | five types of gap with a *so-what test*, the chain gap → claim (H1-H5), decision rules, table of prior studies |
| `docs/02_protokol_kepatuhan.md` | data roles, pipeline, model ladder, search space and fixed settings, leakage, reproducibility, pre-specified vs post-hoc, AI use |
| `docs/03_search_log.md` | literature search log and its limitations, plus a log table for the team |
| `figures/pipeline.svg`, `pipeline.png`, `make_pipeline_figure.py` | pipeline diagram |
| `make_tables.py` | tuning table (ranges and chosen values), model ladder, reproducibility summary from `results.csv` and `meta.json` |
| `sensitivity.py` | jackknife and bootstrap across shapes for the LOSO results (no retraining) |
| `docs/04_hasil_final.md` | final results, application of the H1-H5 decision rules, exploratory post-hoc analysis, limitations, corrections (added 19 Dec 2026) |
| `bias_decomposition.py` | decomposition of the LOSO error: shift in the level of a shape vs spread within a shape (exploratory) |
| `verify_results.py` | recomputes RMSE/MAE/R² per fold and pooled from `preds.csv`, checks coverage, duplicates, and consistency across runs; the output is saved in `results/verifikasi_gabungan.txt` |
| `make_doc04.py` | builds `docs/04_hasil_final.md` from the CSVs (the numbers are computed, not typed). Refuses to overwrite an existing file without `--timpa`, so that hand edits are not lost |
| `make_figures.py` | three result figures (`figures/fig1` to `fig3`) from `summary.csv` and `per_shape_loso.csv` |
| `merge_runs.py` | merges the `hasil_*` folders outside Kaggle with the same merge cell as notebook P5 |

Order of steps after all runs are finished and merged (`hasil_gabungan/`):

    python analyze.py results/hasil_gabungan
    python make_tables.py --results results/hasil_gabungan --runs results --out tables --data ENB2012_data.csv
    python sensitivity.py results/hasil_gabungan --boot 5000
    python bias_decomposition.py results/hasil_gabungan
    python make_figures.py --results results/hasil_gabungan --out figures
    python make_doc04.py results/hasil_gabungan docs/04_hasil_final.md results/sanity_report.md

(`--data` adds the SHA-256 of the data file to `tables/reproducibility.md`; use it when the data file is in this folder. `make_doc04.py` stops if `docs/04_hasil_final.md` already exists, so that hand edits are not overwritten: write to another name or add `--timpa`.)

Note: the documents in `docs/` were made with the help of AI and contain sections marked **[ISI]** ("fill in", in Indonesian). `01` and `02` contain some provisional numbers (the corrections are in the closing note of `01` and in `04` section 5); the final numbers are in `04` and `results/hasil_gabungan/`. Edit, verify, and record in the AI use log before using them in the report.

### Ready-to-use Kaggle notebooks (added 16 Dec 2026)

`notebooks/enb_benchmark_kaggle.ipynb` is a single notebook shared by all runs; only the configuration cell (and the opening line of cell 0) differs. The `notebooks/presets/` folder contains copies with the configuration already filled in:

| File | `MODELS` | `SCHEMES` | `OUT` |
|---|---|---|---|
| `P1_rf_randomcv.ipynb` | `dummy,rf` | `randomcv` | `hasil_b2_rf` |
| `P2_mlp_randomcv.ipynb` | `dummy,mlp` | `randomcv` | `hasil_b2_mlp` |
| `P3_ebm_holdout_loso.ipynb` | `dummy,ebm` | `holdout,loso` | `hasil_c1` |
| `P4_ebm_randomcv.ipynb` | `dummy,ebm` | `randomcv` | `hasil_c2` |
| `P5_gabung_laporan.ipynb` | (not used, `RUN = False`) | - | `hasil_gabungan` |

Old terms: B2 = P1 + P2, C1 = P3, C2 = P4. Run A (`holdout,loso`) and B1 (`randomcv`) were finished earlier, with the initial version of `benchmark.py` (without `--max-minutes` and the `--resume` guard); its copy and the diff are in `results/provenance/`.

The merge cell compares settings across folders only for the relevant keys: `k` and `repeats` are compared only for folders that contain `randomcv`, and `seed_split` for folders that contain `holdout` or `randomcv`. The reason is that the `hemat` preset writes `repeats=1` even though it runs only holdout and LOSO; the earlier version of the merge cell rejected such combinations. A missing `meta.json` or `splits.json` in an old folder only gives a warning; `groups.csv` must still be present in at least one folder.

Local test (synthetic data, `--quick`): P1-P4 were run through the notebooks up to the report without errors, P5 merged their four outputs, and the eight guard cases (same settings, different settings, missing files) behaved as designed. After that, P1 to P4 were run in full on Kaggle by the team and P5 merged their outputs (292 rows, 0 errors); see `docs/04_hasil_final.md` section 6. The time-estimate text in cell 0 was corrected afterwards (EBM: P3 about 30 minutes, P4 about 75 minutes); the code cells did not change.

### Report (`paper/`) (added 25 Dec 2026)

`paper/` contains the report in LaTeX with the Elsevier `elsarticle` template. The tables are generated automatically from the CSVs in `results/hasil_gabungan/`, and the numbers in the text are matched against the CSVs by a checker script. Run the commands from the `paper/` folder:

    python3 -I skrip/buat_tabel.py      # regenerate tabel/*.tex from the CSVs
    python3 -I skrip/cek_angka.py       # match the numbers in the text against the CSVs
    pdflatex main && bibtex main && pdflatex main && pdflatex main

The report is still a working draft: the parts marked `[ISI: ...]` must be filled in by the team and the language must be edited before it is submitted. The to-do list is in `paper/README_LAPORAN.md`. The PDF file is not stored in the repo while it is still a draft. The report is written in Indonesian.

### Glossary of Indonesian names used in this repo

| Indonesian | English | Where |
|---|---|---|
| `hasil` | results | `results/hasil_a`, `hasil_b1`, `hasil_p1p4`, `hasil_gabungan` |
| `gabungan` | merged, combined | `results/hasil_gabungan`, `results/verifikasi_gabungan.txt` |
| `hemat` | economical (the cheaper preset) | `run.py --preset hemat` |
| `timpa` | overwrite | `make_doc04.py --timpa` |
| `bentuk` | (building) shape | `docs/`, the report |
| `laporan` | report | `paper/README_LAPORAN.md` |
| `bagian` | section, part | `paper/bagian/` |
| `tabel` | table, tables | `paper/tabel/`, `paper/skrip/buat_tabel.py` |
| `cek_angka` | check the numbers | `paper/skrip/cek_angka.py` |
| `bukti_tambahan` | additional evidence | `paper/bukti_tambahan/` |
| `saudara` | siblings (other rows of the same shape) | E1 in `paper/bukti_tambahan/` |
| `[ISI]` | [FILL IN] | placeholders in `docs/` and the report |

[Back to top](#readme-top) &nbsp;|&nbsp; [Bahasa Indonesia](#bahasa-indonesia)

---

## Bahasa Indonesia

README ini dua bahasa: Inggris di atas ([English](#english)), Indonesia di sini. Versi Indonesia adalah versi acuan: bila keduanya berbeda, ikuti yang Indonesia. Dokumen rinci (`docs/`, `MODELS_AND_TUNING.md`, laporan di `paper/`, dan `report.md` hasil analisis) berbahasa Indonesia. Terjemahan Inggris dua di antaranya, hasil final serta model dan protokol tuning, ada di `docs/en/` ([hasil final](docs/en/04_final_results.md), [model dan tuning](docs/en/MODELS_AND_TUNING.md)). Daftar istilah Indonesia di repo ini untuk pembaca berbahasa Inggris ada di akhir bagian English.

Paket ini membandingkan model regresi (baseline rata-rata, linear, Ridge, SVR, RF, XGBoost, MLP, EBM; opsional NAM, TabPFN, EBM+interaksi) pada UCI Energy Efficiency (ENB2012) untuk Y1 (Heating Load) dan Y2 (Cooling Load), dengan tiga skema validasi dan uji statistik. Detail model dan aturan tuning ada di `MODELS_AND_TUNING.md` ([terjemahan Inggris](docs/en/MODELS_AND_TUNING.md)).

<details>
<summary>Daftar isi</summary>

- [Hasil singkat (19 Des 2026)](#hasil-singkat-19-des-2026)
- [Struktur repo](#struktur-repo)
- [Mereproduksi hasil dari keluaran mentah (tanpa Kaggle)](#mereproduksi-hasil-dari-keluaran-mentah-tanpa-kaggle)
- [Menjalankan](#menjalankan)
- [Protokol yang ditetapkan sebelum eksperimen (isi, lalu jangan diubah tanpa mencatat alasannya)](#protokol-yang-ditetapkan-sebelum-eksperimen-isi-lalu-jangan-diubah-tanpa-mencatat-alasannya)
- [Pemetaan ke daftar periksa dosen (slide 86)](#pemetaan-ke-daftar-periksa-dosen-slide-86)
- [Catatan penggunaan AI (isi sendiri)](#catatan-penggunaan-ai-isi-sendiri)
- [Keterbatasan yang sudah diketahui](#keterbatasan-yang-sudah-diketahui)
- [Menyimpan progres dan melanjutkan (`--max-minutes`, `--resume`, `status.json`)](#menyimpan-progres-dan-melanjutkan---max-minutes---resume-statusjson)
- [Dokumen laporan dan alat bantu](#dokumen-laporan-dan-alat-bantu-ditambahkan-15-des-2026)
- [Notebook Kaggle siap pakai](#notebook-kaggle-siap-pakai-ditambahkan-16-des-2026)
- [Laporan (`paper/`)](#laporan-paper-ditambahkan-25-des-2026)

</details>

### Hasil singkat (19 Des 2026)

688 baris hasil (8 model x 2 target x 3 skema, 0 error), semua run di Kaggle. Rincian, aturan keputusan, dan keterbatasan: `docs/04_hasil_final.md` ([terjemahan Inggris](docs/en/04_final_results.md)).

- Skor di split acak tidak memprediksi performa pada bentuk bangunan baru: RMSE pooled model terbaik di randomcv (xgb) naik 17,8 kali (Y1) dan 8,85 kali (Y2) pada LOSO (leave-one-shape-out).
- Peringkat model berubah: pemenang randomcv xgb, pemenang LOSO svr (Y1) dan ebm (Y2); Kendall tau tanpa dummy -0,33 di kedua target.
- Pada LOSO tidak ada pasangan model yang berbeda nyata (0 dari 42 pasangan, Wilcoxon + Holm), dan pemimpin berganti bila satu bentuk dibuang.
- Galat LOSO hampir seluruhnya berupa pergeseran tingkat satu bentuk penuh (83% sampai 99,6% galat kuadrat; analisis eksploratif pasca-hoc).

![RMSE randomcv vs LOSO](figures/fig1_randomcv_vs_loso.png)

### Struktur repo

| Folder atau berkas | Isi |
|---|---|
| `benchmark.py`, `analyze.py`, `run.py`, `sanity_checks.py` | eksperimen, analisis dan laporan, pembungkus, cek sanity |
| `merge_runs.py`, `verify_results.py`, `make_tables.py`, `sensitivity.py`, `bias_decomposition.py`, `make_figures.py`, `make_doc04.py` | gabung hasil mentah, pemeriksaan independen hasil gabungan, tabel laporan, jackknife dan bootstrap, dekomposisi galat, gambar, penyusun angka di `docs/04_hasil_final.md` |
| `notebooks/` | notebook Kaggle (`enb_benchmark_kaggle.ipynb`) dan preset P1 sampai P5 di `notebooks/presets/` |
| `results/hasil_a`, `hasil_b1`, `hasil_p1p4` | keluaran mentah tiap run (`results.csv`, `preds.csv`, `meta.json`, `splits.json`, `groups.csv`) |
| `results/hasil_gabungan` | hasil gabungan 688 baris, `report.md`, dan semua CSV analisis |
| `tables/`, `figures/` | tabel laporan (tuning, tangga model, reproduksibilitas) dan gambar |
| `docs/` | 01 research gap dan klaim, 02 protokol dan kepatuhan, 03 log pencarian, 04 hasil final |
| `docs/en/` | terjemahan Inggris `docs/04_hasil_final.md` (sebagai `04_final_results.md`) dan `MODELS_AND_TUNING.md` |
| `paper/` | laporan LaTeX (templat Elsevier), tabel otomatis dari CSV, skrip pemeriksa angka, dan bukti tambahan E1 dan E2; lihat `paper/README_LAPORAN.md` |

Skrip `.py` adalah sumber utama eksperimen dan analisis. Notebook di `notebooks/` adalah catatan konfigurasi dan run di Kaggle.

### Mereproduksi hasil dari keluaran mentah (tanpa Kaggle)

Dataset tidak disertakan; unduh dari UCI (id 242) bila ingin menjalankan ulang eksperimen. Untuk mereproduksi laporan dan gambar dari hasil yang ada:

    pip install -r requirements.txt
    python merge_runs.py results
    python verify_results.py results
    python make_tables.py --results results/hasil_gabungan --runs results --out tables
    python sensitivity.py results/hasil_gabungan --boot 5000
    python bias_decomposition.py results/hasil_gabungan
    python make_figures.py --results results/hasil_gabungan --out figures

Angka eksperimen (`results.csv`, `preds.csv`) berasal dari Kaggle dengan versi library di `requirements.txt` (Python 3.13.16, scikit-learn 1.6.1, numpy 2.1.3, pandas 2.3.3, xgboost 3.4.1, interpret 0.7.8, 4 core). Menjalankan ulang eksperimen di mesin atau versi lain bisa memberi selisih numerik kecil. Pemeriksaan ulang sebagian di satu mesin lain dengan versi pustaka yang sama (E2, di `paper/bukti_tambahan/`: dummy, linear, ridge, svr, xgb pada skema holdout dan loso) memberi selisih prediksi terbesar sekitar 6e-13; skema randomcv, RF, MLP, EBM, dan versi pustaka lain belum diuji.

### Menjalankan

```bash
pip install -r requirements.txt

python run.py --data ENB2012_data.xlsx --preset quick --out uji     # cek kode jalan (menit)
python run.py --data ENB2012_data.xlsx --preset hemat --out hasil   # holdout + loso
python run.py --data ENB2012_data.xlsx --preset full  --out hasil   # semua skema (lama)
```

Untuk Kaggle, pakai `notebooks/enb_benchmark_kaggle.ipynb`: isinya sama (skrip ditulis lewat sel `%%writefile`), ditambah sel konfigurasi dan sel untuk menggabungkan hasil beberapa commit.

`run.py` menjalankan tiga langkah: `benchmark.py` (eksperimen), `sanity_checks.py` (cek sanity), `analyze.py` (tabel dan uji statistik). Tambahkan `--resume` bila terputus dan `--models linear,ridge,...` untuk memilih model. Pastikan skrip melaporkan **768 baris dan 12 grup bentuk**.

Keluaran di folder `--out`: `report.md` (semua tabel), `sanity_report.md`, CSV pendukung, `splits.json` (indeks latih/uji tiap fold), `meta.json` (argumen, versi library, perangkat keras).

### Protokol yang ditetapkan sebelum eksperimen (isi, lalu jangan diubah tanpa mencatat alasannya)

Tanggal ditetapkan: ____________ **[ISI oleh tim, apa adanya: tanggal sebenarnya tabel ini diisi. Run A dan B1 sudah selesai sebelum repo ini disusun; bila tabel diisi setelahnya, tulis "protokol difinalkan setelah Run A". Lihat `docs/02_protokol_kepatuhan.md` §7.]**

| Keputusan | Isi |
|---|---|
| Pertanyaan prediktif | Memprediksi Y1 dan Y2 dari X1..X8 untuk bentuk bangunan yang belum terlihat |
| Metrik utama | RMSE (kWh/m2), pooled dan per fold. Pendamping: MAE, R2 |
| Baseline | Prediksi rata-rata y latih (`dummy`), lalu linear dan Ridge |
| Skema validasi | holdout 80:20 (seed 42), RepeatedKFold 10x3, leave-one-shape-out (12 bentuk) |
| Tuning | RandomizedSearchCV, 20 percobaan, 5 fold CV dalam, nested, sama untuk semua model yang punya hyperparameter |
| Uji statistik | Friedman; Nadeau-Bengio (randomcv) dan Wilcoxon (loso), koreksi Holm |
| Hipotesis (dugaan yang diuji, bukan hasil) | Peringkat model di randomcv tidak bertahan di LOSO; model berbasis pohon turun paling banyak. Hasil dan aturan keputusan: `docs/04_hasil_final.md` |
| Penyimpangan dari protokol | Catat di sini beserta alasannya: |

### Pemetaan ke daftar periksa dosen (slide 86)

| Poin | Di mana |
|---|---|
| Baseline sederhana di tabel | `dummy`, bagian 7 laporan (margin terhadap baseline) |
| Anggaran tuning sama | `--n-iter`, `results.csv` kolom `tuned`, `n_iter`; `edge_check.csv` untuk rentang |
| Semua langkah belajar di dalam fold | `Pipeline` per model; tuning dan seed di dalam fold luar |
| Split sesuai struktur data | LOSO (split berkelompok) untuk 12 bentuk; `splits.json` |
| Tanpa duplikat dan fitur terlarang | `sanity_checks.py` bagian 3; semua fitur adalah parameter desain |
| Metrik utama ditetapkan lebih dulu | tabel di atas |
| Ketidakpastian dan uji untuk perbandingan kunci | `friedman.csv`, `pairwise.csv`, `holdout_bootstrap_ci.csv`, sebaran seed neural |
| Kode, lingkungan, seed | repo ini, `requirements.txt`, `meta.json`, seed di `--seed` dan `--seed-split` |
| Angka sama di abstrak, teks, tabel | tabel dihasilkan dari kode (`report.md`); salin dari sana |
| Keterbatasan dan kegagalan dilaporkan | lihat bagian keterbatasan di `MODELS_AND_TUNING.md`; laporkan juga model yang gagal (kolom `error` di `results.csv`) |
| Penggunaan AI diverifikasi, dicatat, diungkapkan | lihat bagian di bawah |

### Catatan penggunaan AI (isi sendiri)

Kode di folder ini ditulis dengan bantuan AI (Claude), begitu juga ringkasan literatur awal. Sebelum dipakai di laporan: baca kode baris per baris, jalankan sendiri, buka setiap referensi dan cek DOI-nya. Catat penggunaan AI dengan format di slide 79 dosen dan tulis pernyataan pengungkapan sesuai aturan ITS dan dosen pembimbing. Log yang lebih rinci ada di `docs/02_protokol_kepatuhan.md` bagian 8.1.

| Tanggal | Alat | Tujuan | Dipertahankan atau diubah | Diverifikasi oleh dan cara |
|---|---|---|---|---|
| | Claude | draf `benchmark.py`, `analyze.py`, `sanity_checks.py` | | |
| | Claude | peta literatur dan research gap | | |

### Keterbatasan yang sudah diketahui

- Dengan 12 bentuk, LOSO hanya punya 12 fold: daya uji rendah, p besar berarti "tidak terbukti beda".
- R2 per fold pada LOSO bisa sangat rendah atau negatif karena variasi target dalam satu bentuk kecil. Laporkan juga RMSE per bentuk dan R2 pooled.
- ENB2012 adalah data simulasi, bukan bangunan nyata.
- Kode `nam` dan `tabpfn` ada di `benchmark.py` tetapi belum pernah dijalankan; tidak ada hasilnya di repo ini. `linear` dan `dummy` tidak punya hyperparameter yang dicari (tidak dituning).
- Sebaran antar-seed hanya dilaporkan untuk model neural (`mlp`, `nam`); model akhir mereka adalah rata-rata beberapa seed.
- Belum ada: LightGBM/CatBoost, KAN, multi-output, analisis stabilitas XAI (permutation, SHAP, bentuk fungsi EBM/NAM lintas fold).

### Menyimpan progres dan melanjutkan (`--max-minutes`, `--resume`, `status.json`)

- Hasil ditulis **per tugas** (skema, fold, target, model) ke `results.csv` dan `preds.csv`.
- `--max-minutes N` menghentikan pengiriman tugas baru setelah N menit tanpa error; tugas yang sedang berjalan diselesaikan, lalu `status.json` ditulis (`complete`, `remaining`, `errors`, `stopped_by_time`).
- `--resume` melewati tugas yang sudah selesai (baris yang error dicoba ulang). Resume **ditolak** bila `n_iter`, `inner`, `k`, `repeats`, `final_seeds`, `seed`, `seed_split`, atau `no_tune` berbeda dari `meta.json` run sebelumnya.
- Diuji di data sintetis: berhenti di 36/224 tugas, lanjut sampai 224/224 tanpa baris ganda. Belum diuji di Kaggle.

### Dokumen laporan dan alat bantu (ditambahkan 15 Des 2026)

| Berkas | Isi |
|---|---|
| `docs/01_research_gap_dan_klaim.md` | lima jenis gap dengan *so-what test*, rantai gap → klaim (H1-H5), aturan keputusan, tabel penelitian terdahulu |
| `docs/02_protokol_kepatuhan.md` | peran data, pipeline, tangga model, ruang pencarian dan pengaturan tetap, kebocoran, reproduksibilitas, pra-spesifikasi vs post-hoc, penggunaan AI |
| `docs/03_search_log.md` | log pencarian literatur dan keterbatasannya, plus tabel log untuk tim |
| `figures/pipeline.svg`, `pipeline.png`, `make_pipeline_figure.py` | diagram pipeline |
| `make_tables.py` | tabel tuning (rentang dan nilai terpilih), tangga model, ringkasan reproduksibilitas dari `results.csv` dan `meta.json` |
| `sensitivity.py` | jackknife dan bootstrap antar bentuk untuk hasil LOSO (tanpa melatih ulang) |
| `docs/04_hasil_final.md` | hasil final, penerapan aturan keputusan H1-H5, analisis eksploratif pasca-hoc, keterbatasan, koreksi (ditambahkan 19 Des 2026) |
| `bias_decomposition.py` | dekomposisi galat LOSO: pergeseran tingkat bentuk vs sebaran di dalam bentuk (eksploratif) |
| `verify_results.py` | menghitung ulang RMSE/MAE/R² per fold dan pooled dari `preds.csv`, memeriksa cakupan, duplikat, dan konsistensi antar run; keluaran tersimpan di `results/verifikasi_gabungan.txt` |
| `make_doc04.py` | menyusun `docs/04_hasil_final.md` dari CSV (angka dihitung, bukan diketik). Menolak menimpa berkas yang sudah ada tanpa `--timpa`, supaya hasil edit tangan tidak hilang |
| `make_figures.py` | tiga gambar hasil (`figures/fig1` sampai `fig3`) dari `summary.csv` dan `per_shape_loso.csv` |
| `merge_runs.py` | menggabung folder `hasil_*` di luar Kaggle dengan sel gabung yang sama seperti notebook P5 |

Urutan setelah semua run selesai dan digabung (`hasil_gabungan/`):

    python analyze.py results/hasil_gabungan
    python make_tables.py --results results/hasil_gabungan --runs results --out tables --data ENB2012_data.csv
    python sensitivity.py results/hasil_gabungan --boot 5000
    python bias_decomposition.py results/hasil_gabungan
    python make_figures.py --results results/hasil_gabungan --out figures
    python make_doc04.py results/hasil_gabungan docs/04_hasil_final.md results/sanity_report.md

(`--data` menambahkan SHA-256 berkas data ke `tables/reproducibility.md`; pakai bila berkas data ada di folder ini. `make_doc04.py` berhenti bila `docs/04_hasil_final.md` sudah ada, supaya edit tangan tidak tertimpa: tulis ke nama lain atau tambahkan `--timpa`.)

Catatan: dokumen di `docs/` dibuat dengan bantuan AI dan berisi bagian bertanda **[ISI]**. `01` dan `02` memuat sebagian angka sementara (koreksinya ada di catatan akhir `01` dan di `04` bagian 5); angka final ada di `04` dan `results/hasil_gabungan/`. Edit, verifikasi, dan catat di log penggunaan AI sebelum dipakai di laporan.

### Notebook Kaggle siap pakai (ditambahkan 16 Des 2026)

`notebooks/enb_benchmark_kaggle.ipynb` adalah satu notebook yang sama untuk semua run; yang berbeda hanya sel konfigurasi (dan baris pembuka sel 0). Folder `notebooks/presets/` berisi salinan dengan konfigurasi sudah terisi:

| Berkas | `MODELS` | `SCHEMES` | `OUT` |
|---|---|---|---|
| `P1_rf_randomcv.ipynb` | `dummy,rf` | `randomcv` | `hasil_b2_rf` |
| `P2_mlp_randomcv.ipynb` | `dummy,mlp` | `randomcv` | `hasil_b2_mlp` |
| `P3_ebm_holdout_loso.ipynb` | `dummy,ebm` | `holdout,loso` | `hasil_c1` |
| `P4_ebm_randomcv.ipynb` | `dummy,ebm` | `randomcv` | `hasil_c2` |
| `P5_gabung_laporan.ipynb` | (tidak dipakai, `RUN = False`) | - | `hasil_gabungan` |

Istilah lama: B2 = P1 + P2, C1 = P3, C2 = P4. Run A (`holdout,loso`) dan B1 (`randomcv`) sudah selesai sebelumnya, dengan `benchmark.py` versi awal (tanpa `--max-minutes` dan penjaga `--resume`); salinan dan diff-nya ada di `results/provenance/`.

Sel gabung membandingkan pengaturan antar folder hanya untuk kunci yang relevan: `k` dan `repeats` dibandingkan hanya untuk folder yang berisi `randomcv`, `seed_split` untuk folder yang berisi `holdout` atau `randomcv`. Alasannya, preset `hemat` menulis `repeats=1` walau hanya menjalankan holdout dan LOSO; versi sel gabung sebelumnya menolak kombinasi seperti itu. Berkas `meta.json`, `splits.json` yang hilang pada folder lama hanya memberi peringatan; `groups.csv` tetap wajib ada di salah satu folder.

Uji lokal (data sintetis, `--quick`): P1-P4 dijalankan lewat notebook sampai laporan tanpa error, P5 menggabungkan keempat keluarannya, dan delapan kasus guard (pengaturan sama, berbeda, berkas hilang) berperilaku sesuai rancangan. Setelah itu P1 sampai P4 dijalankan penuh di Kaggle oleh tim dan P5 menggabungkan keluarannya (292 baris, 0 error); lihat `docs/04_hasil_final.md` bagian 6. Teks perkiraan waktu di sel 0 dikoreksi sesudahnya (EBM: P3 sekitar 30 menit, P4 sekitar 75 menit); sel kode tidak berubah.

### Laporan (`paper/`) (ditambahkan 25 Des 2026)

`paper/` berisi laporan dalam LaTeX dengan templat Elsevier `elsarticle`. Tabel dibuat otomatis dari CSV di `results/hasil_gabungan/`, dan angka di teks dicocokkan dengan CSV oleh skrip pemeriksa. Perintah dijalankan dari folder `paper/`:

    python3 -I skrip/buat_tabel.py      # membuat ulang tabel/*.tex dari CSV
    python3 -I skrip/cek_angka.py       # mencocokkan angka di teks dengan CSV
    pdflatex main && bibtex main && pdflatex main && pdflatex main

Laporan masih draf kerja: bagian bertanda `[ISI: ...]` harus diisi tim dan bahasanya harus disunting sebelum dikumpulkan. Daftar yang harus dikerjakan ada di `paper/README_LAPORAN.md`. File PDF tidak disimpan di repo selama masih draf.

[Kembali ke atas](#readme-top) &nbsp;|&nbsp; [English](#english)
