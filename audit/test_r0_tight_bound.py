import json
import math
from pathlib import Path

import numpy as np


RESULT = Path(__file__).resolve().parent / "results" / "r0_budget.json"


def test_polarization_factor_is_one_quarter():
    rng = np.random.default_rng(0)
    for _ in range(100):
        a = rng.normal(size=20)
        b = rng.normal(size=20)
        inner = float(a @ b)
        upper = 0.25 * float(np.sum((a + b) ** 2))
        residual = 0.25 * float(np.sum((a - b) ** 2))
        assert math.isclose(upper - inner, residual, rel_tol=1e-12)
        assert inner <= upper + 1e-12


def test_archived_tight_r0_bounds_measured_multipliers():
    records = json.loads(RESULT.read_text())
    assert len(records) == 6

    for record in records.values():
        r0 = float(record["R0"])
        weak_r0 = float(record["R0_weak_duality"])
        measured = float(record["R_measured"])

        assert r0 > 0.0
        assert math.isclose(weak_r0, 2.0 * r0, rel_tol=1e-12)
        assert r0 + 1e-7 >= measured

        expected_budget = math.ceil(4.0 * r0 * r0)
        assert record["budgets_R0"]["dist<=1.0"] == expected_budget
