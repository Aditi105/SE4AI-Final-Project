# SE4AI - Final Project 

Aditi Reddy - areddy5

Ashwin Ramesh Kannan - arames27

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

## Datasets

* `nasa93dem.csv`     ( 93 rows, 26 features,  3 objectives)
* `coc1000.csv`       ( 1 000 rows, 20 features, 5 objectives)
* `pom3a.csv`         (20 000 rows,  9 features, 3 objectives)
* `xomo_flight.csv`   (10 000 rows, 27 features, 4 objectives)

