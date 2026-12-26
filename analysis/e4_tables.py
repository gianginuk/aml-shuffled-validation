"""Table 10 (Section 4.5) and Table S2 (Appendix) from the E4 predictions.

For each feature set and model: shuffled and walk-forward AUC and AP (mean over
windows, then seeds), the error ratio, walk-forward AUC by window, and paired
bootstrap intervals (1,000 resamples within windows, seed 2026, as in E0) for
the AUC gap, the error ratio, and the walk-forward AUC difference between the
full feature set and each subset. The same resample is applied to every
feature set, model and seed.

  python analysis/e4_tables.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from _path import RESULTS  # noqa: E402
from amlval.data import WINDOWS, load_elliptic, window_label  # noqa: E402

SETS = ["full", "tx_nb", "tx21", "tx"]
MODELS = ["Logistic", "Random Forest", "XGBoost"]
BOOT_SEED = 2026


def auc(y, p):
    r = rankdata(p)
    n1 = y.sum()
    n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def load(ts):
    preds = {}
    for f in sorted((RESULTS / "e4_predictions").glob("*.npz")):
        z = np.load(f, allow_pickle=True)
        preds.setdefault((str(z["fset"]), str(z["model"])), []).append((z["wf"], z["sh"]))
        idx = z["idx"]
    wins = [np.where((ts[idx] >= lo) & (ts[idx] < hi))[0] for lo, hi in WINDOWS]
    return preds, idx, wins


def auc_scores(y, runs, wins, rows=None):
    out = np.zeros((len(runs), len(wins), 2))
    for s, (wf, sh) in enumerate(runs):
        for w, ix in enumerate(wins):
            ii = ix if rows is None else rows[w]
            out[s, w] = [auc(y[ii], sh[ii]), auc(y[ii], wf[ii])]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    _, _, y, ts, _ = load_elliptic()
    preds, idx, wins = load(ts)
    ye = y[idx]
    keys = [(s, m) for s in SETS for m in MODELS if (s, m) in preds]

    rows, by_win, point = [], [], {}
    for k in keys:
        runs = preds[k]
        a = auc_scores(ye, runs, wins)
        ap_ = np.array([[[average_precision_score(ye[ix], sh[ix]), average_precision_score(ye[ix], wf[ix])]
                         for ix in wins] for wf, sh in runs])
        sh_auc, wf_auc = a.mean(axis=(0, 1))
        sh_ap, wf_ap = ap_.mean(axis=(0, 1))
        point[k] = (sh_auc, wf_auc)
        rows.append({"Features": k[0], "Model": k[1], "Seeds": len(runs), "Shuffled AUC": sh_auc,
                     "Walk-forward AUC": wf_auc, "AUC gap": sh_auc - wf_auc, "Shuffled AP": sh_ap,
                     "Walk-forward AP": wf_ap, "AP gap": sh_ap - wf_ap,
                     "Error ratio": (1 - wf_auc) / (1 - sh_auc)})
        for w, (lo, hi) in enumerate(WINDOWS):
            by_win.append({"Features": k[0], "Model": k[1], "Window": window_label(lo, hi),
                           "WF AUC": a[:, w, 1].mean(), "Shuffled AUC": a[:, w, 0].mean()})

    rng = np.random.default_rng(BOOT_SEED)
    boot = {k: [] for k in keys}
    for b in range(args.n_boot):
        rr = [rng.choice(ix, len(ix), replace=True) for ix in wins]
        for k in keys:
            boot[k].append(auc_scores(ye, preds[k], wins, rr).mean(axis=(0, 1)))
        if (b + 1) % 100 == 0:
            print(f"bootstrap {b + 1}/{args.n_boot}", flush=True)
    boot = {k: np.array(v) for k, v in boot.items()}
    ci = lambda v: f"[{np.percentile(v, 2.5):.3f}, {np.percentile(v, 97.5):.3f}]"  # noqa: E731
    for r in rows:
        k = (r["Features"], r["Model"])
        v = boot[k]
        r["AUC gap 95% CI"] = ci(v[:, 0] - v[:, 1])
        r["Error ratio 95% CI"] = ci((1 - v[:, 1]) / (1 - v[:, 0]))
        if k[0] != "full" and ("full", k[1]) in boot:
            d = boot[("full", k[1])][:, 1] - v[:, 1]
            r["WF AUC full minus subset"] = point[("full", k[1])][1] - point[k][1]
            r["WF AUC full minus subset 95% CI"] = ci(d)
            ds = boot[("full", k[1])][:, 0] - v[:, 0]
            r["Shuffled AUC full minus subset"] = point[("full", k[1])][0] - point[k][0]
            r["Shuffled AUC full minus subset 95% CI"] = ci(ds)
    t = pd.DataFrame(rows)
    t.round(5).to_csv(RESULTS / "e4_table.csv", index=False)
    bw = pd.DataFrame(by_win)
    bw.round(5).to_csv(RESULTS / "e4_by_window.csv", index=False)
    # Table S2: walk-forward AUC by window, feature sets full, tx_nb, tx
    s2 = bw[bw["Features"].isin(["full", "tx_nb", "tx"])].pivot_table(
        index=["Features", "Model"], columns="Window", values="WF AUC").round(3)
    s2 = s2.reindex(pd.MultiIndex.from_product([["full", "tx_nb", "tx"], MODELS], names=["Features", "Model"]))
    s2.to_csv(RESULTS / "e4_table_s2.csv")
    pd.set_option("display.width", 250)
    print(t.round(4).to_string(index=False))
    print(pd.DataFrame(by_win).pivot_table(index=["Features", "Model"], columns="Window", values="WF AUC")
          .round(3).to_string())


if __name__ == "__main__":
    main()
