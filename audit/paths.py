"""Repository paths with environment overrides.

Every script resolves data and results relative to the repository root instead
of hardcoded absolute paths. The data and results directories can be redirected
with the FTJMP_DATA_DIR and FTJMP_RESULTS_DIR environment variables.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("FTJMP_DATA_DIR", ROOT / "data"))
RESULTS = Path(os.environ.get("FTJMP_RESULTS_DIR", ROOT / "results"))
AUDIT_RESULTS = ROOT / "audit" / "results"
FIGURES = AUDIT_RESULTS / "figures"
