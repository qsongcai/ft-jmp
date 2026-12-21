# FT-JMP reproduction. Run from the repository root.
# Core targets need only the committed data and results. The e2e target also
# needs AIM_DADERP_PATH pointing at a checkout of the upstream tens_daderp repo.

PYTHON ?= python3

.PHONY: install checksum test qp analysis benchmark e2e cert-utility cert-loans cert-all gram-check all

install:
	$(PYTHON) -m pip install -r requirements.txt

checksum:
	$(PYTHON) data/download_data.py

# Self-contained regression, degenerate-branch, and exact segment-bound checks
test:
	$(PYTHON) audit/regression_tests.py
	$(PYTHON) audit/test_degenerate_branches.py
	$(PYTHON) audit/test_segment_joint_release_bound.py
	$(PYTHON) audit/test_release_final_gate.py

# Independent high-precision QP reference (CLARABEL and SCS)
qp:
	$(PYTHON) audit/qp_reference.py

# Re-run the paired utility and honest scaling analyses on committed results
analysis:
	$(PYTHON) audit/paired_utility.py
	$(PYTHON) audit/scaling_analysis.py

# Full 48-run same-hardware four-method resource benchmark
benchmark:
	$(PYTHON) audit/benchmark.py

# End-to-end four-method comparison on one dataset, budget, and seed
# Usage: make e2e DATASET=titanic EPSILON=1.0 SEED=1001
DATASET ?= titanic
EPSILON ?= 1.0
SEED ?= 1001
e2e:
	AIM_DADERP_PATH=$${AIM_DADERP_PATH} $(PYTHON) experiments/run_four_methods.py \
		$(DATASET) $(EPSILON) $(SEED)

# Matrix-free certificates on NLTCS, Salary, and Titanic (3 x 3 x 10 runs)
cert-utility:
	$(PYTHON) audit/cert_newds_all.py

# Matrix-free certificate on one Loans size, fresh process
# Usage: make cert-loans K=1024
K ?= 1024
cert-loans:
	$(PYTHON) audit/cert_loans_worker.py $(K) 1.0 1001 1e-9

# Full certificate suite: 90 new-dataset runs, then the six Loans sizes
cert-all:
	bash audit/run_cert_r3.sh

# Explicit unequal-size Gram, marginalization, and QP cross-check
gram-check:
	$(PYTHON) audit/unequal_gram_check.py

all: checksum test qp analysis
