"""Build the 8-attribute Adult-56 table used by the TSTR experiment.

Two steps are kept separate so that the intermediate file can be inspected.
Step 1 concatenates the UCI ``adult.data`` and ``adult.test`` files, keeping
``?`` as an ordinary category. Step 2 selects the eight attributes, factorizes
the categorical ones in order of appearance, bins ``capital-gain`` into 32 equal
width bins and densely re-encodes the non-empty bins (12 levels), and renames
``income`` to ``income>50K``.

Usage:
    python prepare_adult56.py --raw-dir /path/to/uci/adult --out-dir .

``--raw-dir`` must contain ``adult.data`` and ``adult.test``. If
``--aim-data-dir`` is given, the clean table is additionally written to that
directory as ``adult.csv`` and ``adult_domain.json``, which is where the AIM+GReM
upstream expects the dataset when ``load_dataset("adult")`` is called.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

COLS = ["age", "workclass", "fnlwgt", "education", "education-num",
        "marital-status", "occupation", "relationship", "race", "sex",
        "capital-gain", "capital-loss", "hours-per-week", "native-country",
        "income"]
SUB = ["occupation", "capital-gain", "workclass", "marital-status",
       "relationship", "race", "sex", "income"]
CAT = ["occupation", "workclass", "marital-status", "relationship", "race",
       "sex", "income"]


def concat_raw(raw_dir, out_dir):
    train = pd.read_csv(os.path.join(raw_dir, "adult.data"), header=None,
                        names=COLS, skipinitialspace=True, na_values=[],
                        keep_default_na=False)
    test = pd.read_csv(os.path.join(raw_dir, "adult.test"), header=None,
                       names=COLS, skiprows=1, skipinitialspace=True,
                       na_values=[], keep_default_na=False)
    test["income"] = test["income"].str.rstrip(".")
    df = pd.concat([train, test], ignore_index=True)
    assert len(df) == 48842, len(df)
    path = os.path.join(out_dir, "adult_full.csv")
    df.to_csv(path, index=False)
    return df


def build_subset(df, out_dir, aim_data_dir=None):
    sub = df[SUB].copy()
    for c in CAT:
        sub[c] = pd.factorize(sub[c])[0]
    v = sub["capital-gain"].values.astype(float)
    edges = np.linspace(v.min(), v.max(), 33)
    raw = np.digitize(v, edges[1:-1])
    _, dense = np.unique(raw, return_inverse=True)
    sub["capital-gain"] = dense
    assert sub["capital-gain"].nunique() == 12
    sub = sub.rename(columns={"income": "income>50K"})

    domain = {c: int(sub[c].nunique()) for c in sub.columns}
    sub.to_csv(os.path.join(out_dir, "adult56_clean.csv"), index=False)
    with open(os.path.join(out_dir, "adult56_domain.json"), "w") as f:
        json.dump(domain, f)
    if aim_data_dir:
        sub.to_csv(os.path.join(aim_data_dir, "adult.csv"), index=False)
        with open(os.path.join(aim_data_dir, "adult_domain.json"), "w") as f:
            json.dump(domain, f)
    return domain


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", required=True)
    ap.add_argument("--out-dir", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--aim-data-dir", default=None)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    df = concat_raw(a.raw_dir, a.out_dir)
    domain = build_subset(df, a.out_dir, a.aim_data_dir)
    print("rows", len(df))
    print("domain", json.dumps(domain))


if __name__ == "__main__":
    main()
