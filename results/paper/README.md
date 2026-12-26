# Archived results behind the published tables

These files are the outputs of the runs reported in the paper (working paper, versions 1 and 2). The analysis scripts read them with `--rows`, so the tables can be rebuilt without rerunning any model.

| File | Contents | Used for |
|---|---|---|
| `e0_table.csv` | Shuffled vs walk-forward AUC and AP, gaps, error ratios and paired-bootstrap 95% intervals, per model | Table 1 |
| `e0_by_window.csv` | Walk-forward AUC by test window (mean and SD across seeds) | Table 2 |
| `e1_rows.csv` | One row per model, design (`all_later`, `adjacent`), test window and random draw `b`: past-only and future-informed AUC and AP, share of the training sample drawn from later periods, pool sizes | Tables 4 and 5, Figure 1 |
| `e2_rows.csv` | One row per model, test window, arm (`full`, `delay`, `control`), delay `k`, repeat and seed: training size, illicit count, AUC and AP | Tables 6, 7 and S1, Figures 2 and 3 |
| `e4_table.csv` | Per feature set (`full`, `tx_nb`, `tx21`, `tx`) and model: shuffled and walk-forward AUC and AP, gaps, error ratios, bootstrap 95% intervals, and the walk-forward AUC lost relative to the full feature set | Table 10 |
| `e4_by_window.csv` | Shuffled and walk-forward AUC by feature set, model and test window | Section 4.5 text |
| `e4_table_s2.csv` | Walk-forward AUC by test window for the feature sets `full`, `tx_nb` and `tx` (three decimals) | Table S2 |

Column definitions follow the experiment scripts in `experiments/`.
