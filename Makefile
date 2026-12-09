# FT-JMP reproduction. Run from the repository root.
# Core targets need only the committed data and results. The e2e target also
# needs AIM_DADERP_PATH pointing at a checkout of the upstream tens_daderp repo.

PYTHON ?= python3

.PHONY: install checksum test qp analysis benchmark e2e all

install:
	$(PYTHON) -m pip install -r requirements.txt

checksum:
	$(PYTHON) data/download_data.py

# Five self-contained regression scenarios with the independent KKT verifier
test:
	$(PYTHON) audit/regression_tests.py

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

all: checksum test qp analysis
