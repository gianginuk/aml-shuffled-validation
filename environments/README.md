# Environments used in the paper

The experiments were run in cloud notebooks. The environments below are listed in Section 3.3 of the paper.

- `kaggle_gpu.txt`: E0 (all models), the TabPFN windows of E1 and all of E2.
- `notebook_cpu.txt`: the classical models of E1 and the graph experiment E3.
- `e4_cpu.txt`: the backward-looking feature benchmark E4 (classical models only).

`kaggle_gpu.txt` and `notebook_cpu.txt` produce identical Random Forest results. The top-share screening measure (Table 3) was computed in a third, local environment (scikit-learn 1.9.1) for the three classical models only. Together with `e4_cpu.txt`, this makes the four environments described in the paper. In `e4_cpu.txt`, Random Forest and XGBoost reproduce the E0 results exactly, and logistic regression agrees to within 0.001. Logistic regression prints the harmless warning "Unknown solver options: iprint" under this SciPy version; the change in the solver behind that warning is also why its results move in the fourth decimal.
