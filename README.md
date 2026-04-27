# Agentic Surrogate Optimizer — reproduction package

Reproduces every number in the April-20 submission.

## Layout
```
project/
├── data.py              # MOOT loader (downloads & caches CSVs)
├── metrics.py           # non-dominated sort + normalized hypervolume
├── optimizers.py        # random / greedy / agentic surrogate
├── run_experiments.py   # main driver -> results/raw_results.csv + summary.csv
├── make_plots.py        # citation_knee.pdf, hv_vs_budget.pdf, results_table.tex
├── cache/               # cached MOOT CSVs
├── results/             # raw + summary CSVs
├── figures/             # PDFs + LaTeX table
└── paper/               # paper.tex + refs.bib (drop into Overleaf)
```

## One-shot reproduction
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy pandas scikit-learn matplotlib pymoo
python run_experiments.py    # ~90 s on a 2024 laptop
python make_plots.py
```
All randomness is controlled by `seed` in `optimizers.py`; the
experiment matrix is bit-for-bit reproducible.

## Datasets
Pulled from `https://github.com/timm/moot/tree/master/optimize/process` on
April 20, 2026:
* `nasa93dem.csv`     ( 93 rows, 26 features,  3 objectives)
* `coc1000.csv`       ( 1 000 rows, 20 features, 5 objectives)
* `pom3a.csv`         (20 000 rows,  9 features, 3 objectives)
* `xomo_flight.csv`   (10 000 rows, 27 features, 4 objectives)

## Building the PDF
Upload `paper/paper.tex`, `paper/refs.bib`, and the `figures/` folder to a
new Overleaf project. The class is `\documentclass[sigconf,nonacm]{acmart}`,
which Overleaf compiles out of the box.
