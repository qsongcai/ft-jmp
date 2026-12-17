"""TSTR evaluation of the four marginal inputs on Adult-56 and Loans-128.

The four inputs (IVW, per-table clipping, per-table simplex repair, FT-JMP) go
through the same FactoredInference synthesizer and the same logistic-regression
scorer, so only the input marginal changes. Adult uses a binary target; Loans
collapses the four ``loan_status`` levels to 0 (full repayment) and 1 (any
delinquency) and reports the binary AUC, with the macro one-vs-rest value
recorded but not used as the main criterion.

Data layout, all under ``--data-dir`` (default: this directory):
    adult56_clean.csv   from prepare_adult56.py
    loans_orig.csv      the integer-encoded Loans subset, see data/README.md

Both transcripts are measured on the full dataset, and the split below is drawn
afterwards for scoring only, so the held-out records enter the released
marginals. The reported numbers are therefore the utility of a full-data release
on a held-out split, not a generalisation estimate. All four inputs share the
same transcript, so comparisons among them are unaffected.

Usage:
    python tstr_run.py --dataset adult
    python tstr_run.py --dataset loans
    python tstr_run.py --dataset both --out tstr_results.csv
"""
import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "audit"))
sys.path.insert(0, str(HERE))

from mbi import Domain
from mbi.inference import FactoredInference

from ftjmp import FTJMP
from ftjmp import postprocess as pp

MD_ITERS = 40
SYN_ROWS = 10000
SEEDS = [1001, 1002, 1003, 1004, 1005]
EPSES = [0.1, 1.0, 4.0]

LOANS_SUBSET = ["loan_status", "grade", "home_ownership", "term",
                "emp_length", "purpose", "pub_rec", "delinq_2yrs"]


def measurements_from(tables, cols, domain):
    meas = []
    for C, a in tables.items():
        proj = tuple(x for x in cols if x in C)
        d = int(np.prod([domain[x] for x in proj]))
        meas.append((sparse.eye(d), np.maximum(a, 0).ravel(), 1.0, proj))
    return meas


def synthesize(tables, cols, domain, total):
    dom = Domain.fromdict({a: int(domain[a]) for a in cols})
    inf = FactoredInference(dom, metric="L2", iters=MD_ITERS)
    model = inf.estimate(measurements_from(tables, cols, domain), total=total)
    return model.synthetic_data(rows=SYN_ROWS).df[cols].values


def method_tables(tr):
    ft, _ = FTJMP(tr["cols"], tr["domain"], tr["workload"]).solve(
        tr["ivw"], tr["T"])
    return {
        "IVW": tr["ivw"],
        "CLIP": pp.apply_per_table(tr["ivw"], pp.clip_only),
        "SIMPLEX": pp.apply_per_table(
            tr["ivw"], lambda a: pp.simplex_project(a, tr["T"])),
        "FTJMP": ft,
    }


def run_adult(data_dir):
    import pandas as pd
    from transcript import run_transcript
    target = "income>50K"
    cols = list(pd.read_csv(os.path.join(data_dir, "adult56_clean.csv"),
                            nrows=1).columns)
    real = np.loadtxt(os.path.join(data_dir, "adult56_clean.csv"),
                      delimiter=",", skiprows=1, dtype=int)
    tj = cols.index(target)
    Xr, Xte, yr, yte = train_test_split(
        np.delete(real, tj, 1), real[:, tj], test_size=0.3,
        stratify=real[:, tj], random_state=0)
    out = []
    lr = LogisticRegression(max_iter=2000).fit(Xr, yr)
    out.append(("adult", "RTR", "", "",
                accuracy_score(yte, lr.predict(Xte)),
                roc_auc_score(yte, lr.predict_proba(Xte)[:, 1]), ""))
    for eps in EPSES:
        for seed in SEEDS:
            tr = run_transcript(eps, seed)
            for name, tab in method_tables(tr).items():
                syn = synthesize(tab, tr["cols"], tr["domain"], tr["T"])
                Xs, ys = np.delete(syn, tj, 1), syn[:, tj]
                clf = LogisticRegression(max_iter=2000).fit(Xs, ys)
                out.append(("adult", name, eps, seed,
                            accuracy_score(yte, clf.predict(Xte)),
                            roc_auc_score(yte, clf.predict_proba(Xte)[:, 1]),
                            ""))
            print("adult eps=%s seed=%d done" % (eps, seed), flush=True)
    return out


def run_loans(data_dir):
    import pandas as pd
    from loans_transcript import run_loans_transcript
    real_df = pd.read_csv(os.path.join(data_dir, "loans_orig.csv"))[LOANS_SUBSET]
    cols = list(real_df.columns)
    real = real_df.values
    tj = cols.index("loan_status")
    Xr, Xte, yr, yte = train_test_split(
        np.delete(real, tj, 1), real[:, tj], test_size=0.3,
        stratify=real[:, tj], random_state=0)
    yte_bin = (yte > 0).astype(int)
    out = []
    lr = LogisticRegression(max_iter=2000).fit(Xr, yr)
    p = lr.predict_proba(Xte)
    bin_proba = p[:, 1:].sum(1)
    out.append(("loans", "RTR", "", "",
                accuracy_score(yte, lr.predict(Xte)),
                roc_auc_score(yte_bin, bin_proba),
                roc_auc_score(yte, p, multi_class="ovr", average="macro")))
    for eps in EPSES:
        for seed in SEEDS:
            tr = run_loans_transcript(eps, seed, K=128)
            keep = [C for C in tr["workload"]
                    if all(a in LOANS_SUBSET for a in C)]
            sub_cols = [a for a in tr["cols"] if a in LOANS_SUBSET]
            sub_dom = {a: tr["domain"][a] for a in sub_cols}
            for name, tab0 in method_tables(tr).items():
                sub_tabs = {C: tab0[C] for C in keep}
                dom = Domain.fromdict({a: int(sub_dom[a]) for a in sub_cols})
                inf = FactoredInference(dom, metric="L2", iters=MD_ITERS)
                model = inf.estimate(
                    measurements_from(sub_tabs, sub_cols, sub_dom),
                    total=tr["T"])
                syn = model.synthetic_data(rows=SYN_ROWS).df[sub_cols].values
                sj = sub_cols.index("loan_status")
                Xs, ys = np.delete(syn, sj, 1), syn[:, sj]
                clf = LogisticRegression(max_iter=2000).fit(Xs, ys)
                ppb = clf.predict_proba(Xte)
                full = np.zeros((len(yte), 4))
                for k, cls in enumerate(clf.classes_):
                    full[:, cls] = ppb[:, k]
                binp = full[:, 1:].sum(1)
                out.append(("loans", name, eps, seed,
                            accuracy_score(yte, clf.predict(Xte)),
                            roc_auc_score(yte_bin, binp),
                            roc_auc_score(yte, full, multi_class="ovr",
                                          average="macro")))
            print("loans eps=%s seed=%d done" % (eps, seed), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["adult", "loans", "both"], default="both")
    ap.add_argument("--data-dir", default=str(HERE))
    ap.add_argument("--out", default=str(HERE / "tstr_results.csv"))
    a = ap.parse_args()
    rows = []
    if a.dataset in ("adult", "both"):
        rows += run_adult(a.data_dir)
    if a.dataset in ("loans", "both"):
        rows += run_loans(a.data_dir)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "method", "epsilon", "seed",
                    "accuracy", "auc_binary", "auc_macro4"])
        w.writerows(rows)
    print("wrote", a.out, len(rows), "rows")


if __name__ == "__main__":
    main()
