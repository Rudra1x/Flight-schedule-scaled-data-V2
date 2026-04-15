# src/config.py
import os

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FILE  = os.path.join(BASE_DIR, "data", "Synthetic_Indigo_Error_Free_2.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
LOG_DIR    = os.path.join(BASE_DIR, "logs")

# ── Operational Constraints ───────────────────────────────────────────────────
MIN_TAT_MINUTES  = 35
MAX_WAIT_MINUTES = 720

# ── Cost Function ─────────────────────────────────────────────────────────────
COST_PER_MINUTE_IDLE = 1.0

# ── Rotation Generator ────────────────────────────────────────────────────────
POOL_MULTIPLIER = 3

# ── Chain-Exchange QUBO Parameters ───────────────────────────────────────────
# Minimum gap (minutes) for a split point to be considered a swap candidate.
# Old value: 60 min → found 226 candidates
# New value: 35 min → finds ~100 more small-but-real improvement candidates
SWAP_MIN_GAP_MINS = 35

# SA reads per QUBO solve.
SA_NUM_READS = 5000

# How many times to re-solve the QUBO on the updated rotations.
# Each pass finds new swaps that became possible after the previous pass
# applied improvements. Usually 2-3 passes capture most of the value.
QUBO_ITERATIONS = 3

# ── Targeted LNS Parameters ──────────────────────────────────────────────────
LNS_ITERATIONS   = 100   # was 50 — TNS had not converged at 50
LNS_MIN_GAP_MINS = 35    # was 60 — match QUBO threshold for consistency

# ── Columns to ignore ─────────────────────────────────────────────────────────
DROP_COLUMNS = ["Unnamed: 10"]

# ── Aircraft type mapping ─────────────────────────────────────────────────────
AIRCRAFT_TYPE_MAP = {
    "E Class":     "NARROW",
    "J / E Class": "WIDE",
}