# TSTR experiment

Train-on-synthetic, test-on-real evaluation of the four marginal inputs on
Adult-56 and Loans-128. This directory reproduces the numbers in Section 4.3 and
Section S5.2 of the paper. Only the input marginal changes across the four
methods; the synthesizer and the scorer are identical.

## Files

- `prepare_adult56.py` builds `adult56_clean.csv` from the UCI Adult files.
- `transcript.py` runs one AIM+GReM (CRP + IVW) transcript on Adult.
- `tstr_run.py` runs the four methods, synthesizes, scores, and writes the CSV.
- `tstr_results.csv` is the result file the paper reports.

## Dependencies

- Python 3.11 with `numpy`, `scipy`, `pandas`, `scikit-learn`, and `mbi`.
  The reported numbers were produced with `mbi` 2.0.0.
- The upstream AIM+GReM implementation is not redistributed here. Point
  `AIM_DADERP_PATH` at a checkout of
  https://github.com/Miguel-Fuentes/tens_daderp, the same convention used by
  `audit/loans_transcript.py` for the Loans transcript.
- The solvers used for the four inputs come from this repository: `ftjmp.FTJMP`
  and `ftjmp.postprocess`.

## Data

`prepare_adult56.py` needs `adult.data` and `adult.test` from the UCI Adult
archive:

```
export AIM_DADERP_PATH=/path/to/tens_daderp
python prepare_adult56.py --raw-dir /path/to/uci/adult \
    --aim-data-dir $AIM_DADERP_PATH/data/clean
```

The first command writes `adult56_clean.csv` and `adult56_domain.json` here, and
the second destination is where the upstream `load_dataset("adult")` looks for
the table.

`loans_orig.csv` is the integer-encoded Loans subset, which is not
redistributed. See `data/README.md` for how it is reconstructed from the public
source, and `audit/loans_transcript.py` for the loader.

## Running

```
export AIM_DADERP_PATH=/path/to/tens_daderp
python tstr_run.py --dataset adult
python tstr_run.py --dataset loans
python tstr_run.py --dataset both --out tstr_results.csv
```

`--data-dir` defaults to this directory. Each run costs 3 budgets x 5 seeds x 4
methods of synthesis and scoring, and the Adult transcript dominates the wall
time.

## What the numbers mean

Both transcripts are measured on the full dataset, and the train/test split is
drawn afterwards for scoring only. The held-out records therefore enter the
released marginals, so the reported AUC and accuracy measure the utility of a
full-data release on a held-out split and are not a generalisation estimate. All
four inputs share the same transcript, so comparisons among them are unaffected.

Expected ranges with the committed `tstr_results.csv`:

- Adult: binary AUC 0.726 to 0.748, accuracy 0.768 to 0.777, RTR AUC 0.760.
- Loans: binary AUC 0.494 to 0.511, macro one-vs-rest AUC 0.486 to 0.520,
  RTR AUC 0.631.

The Loans four-level target is collapsed to 0 (full repayment) and 1 (any
delinquency) before scoring; the macro value is recorded but is not the main
criterion, because the delinquency classes carry little signal.
