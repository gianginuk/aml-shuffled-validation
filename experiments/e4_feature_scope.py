"""E4 (Section 4.5): backward-looking feature benchmark.

Repeats the E0 comparison (shuffled five-fold CV versus walk-forward
validation, same windows, seeds and models) on subsets of the supplied
features, to bound how much look-ahead remains in the features themselves.

Feature sets (column names in the FIN510 parquet, where feat_1 to feat_93 are
the local features and feat_94 to feat_165 the neighbour aggregates; the time
step is not among them):

  full   all 165 supplied features (reproduces E0)
  tx     feat_1-feat_20: the transaction-scoped local features identified by
         Safar et al. (2026), who count the time step as the first of their 21
         transaction-scoped features. Computed from the transaction alone, so
         they cannot contain information from later periods. Strict benchmark.
  tx21   feat_1-feat_21: sensitivity check in case the 21 exclude the time step.
  tx_nb  tx plus the 72 one-hop neighbour aggregates (feat_94-feat_165), which
         Weber et al. (2019) and Safar et al. (2026) describe as aggregates of
         transaction-level quantities (volume, fee, input and output counts)
         over neighbouring transactions in the same time step.

  python experiments/e4_feature_scope.py --sets full tx tx21 tx_nb
"""
import argparse
import time

import numpy as np
from sklearn.model_selection import StratifiedKFold

from _path import RESULTS
from amlval.data import WINDOWS, load_elliptic
from amlval.models import SEEDS, fit_proba, seeds_for

SPLIT_SEED = 42


def feature_sets(feat_cols):
    pos = {c: i for i, c in enumerate(feat_cols)}
    rng = lambda a, b: [pos[f"feat_{k}"] for k in range(a, b + 1)]  # noqa: E731
    return {
        "full": list(range(len(feat_cols))),
        "tx": rng(1, 20),
        "tx21": rng(1, 21),
        "tx_nb": rng(1, 20) + rng(94, 165),
    }


def run(name, X, y, ts, seed):
    all_idx = np.arange(len(y))
    eval_idx = all_idx[ts >= WINDOWS[0][0]]
    wf = np.full(len(y), np.nan)
    for lo, hi in WINDOWS:
        tr = all_idx[ts < lo]
        te = all_idx[(ts >= lo) & (ts < hi)]
        wf[te] = fit_proba(name, X, y, tr, te, seed)
    sh = np.full(len(y), np.nan)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SPLIT_SEED)
    for tr, te in skf.split(X, y):
        sh[te] = fit_proba(name, X, y, tr, te, seed)
    return eval_idx, wf[eval_idx], sh[eval_idx]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", nargs="+", default=["full", "tx", "tx21", "tx_nb"])
    ap.add_argument("--models", nargs="+", default=["Logistic", "Random Forest", "XGBoost"])
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    args = ap.parse_args()

    _, X, y, ts, feat_cols = load_elliptic()
    sets = feature_sets(feat_cols)
    out = RESULTS / "e4_predictions"
    out.mkdir(parents=True, exist_ok=True)
    for fs in args.sets:
        Xs = X[:, sets[fs]]
        for name in args.models:
            for seed in seeds_for(name, args.seeds):
                f = out / f"{fs}_{name.replace(' ', '_')}_seed{seed}.npz"
                if f.exists():
                    continue
                t0 = time.time()
                idx, wf, sh = run(name, Xs, y, ts, seed)
                np.savez_compressed(f, idx=idx, wf=wf, sh=sh, model=name, seed=seed, fset=fs,
                                    n_features=Xs.shape[1])
                print(f"{fs} {name} seed {seed}: {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
