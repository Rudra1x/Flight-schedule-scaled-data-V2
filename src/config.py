# =============================================================================
#  src/config.py — Centralised configuration for the Hybrid Tail Assignment Solver
# =============================================================================
"""
All tuneable parameters live here.  No magic numbers appear elsewhere.
Change this file to adapt the solver to a different dataset or time budget.
"""
import os

# ── Path resolution ────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FILE  = os.path.join(BASE_DIR, "data", "Synthetic_Indigo_Error_Free_2.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
LOG_DIR    = os.path.join(BASE_DIR, "logs")

# ── Operational constraints ────────────────────────────────────────────────────
MIN_TAT_MINUTES      = 35    # Minimum turnaround time between consecutive flights
MAX_WAIT_MINUTES     = 720   # Maximum ground time before a connection is skipped
COST_PER_MINUTE_IDLE = 1.0   # Edge weight scale factor (1 = idle minutes)

# ── Data loading ───────────────────────────────────────────────────────────────
DROP_COLUMNS = ["Unnamed: 10"]   # Columns to silently discard on load
AIRCRAFT_TYPE_MAP = {
    "E Class":     "NARROW",
    "J / E Class": "WIDE",
}

# ── QUBO hyperparameters ───────────────────────────────────────────────────────
SWAP_MIN_GAP_MINS = 35   # Minimum gap (min) for a split-point to be a swap candidate
SA_NUM_READS      = 5000  # Simulated-annealing reads per BQM solve
QUBO_ITERATIONS   = 5     # Maximum Chain-Exchange QUBO passes per aircraft type

# ── Targeted Neighbourhood Search ─────────────────────────────────────────────
LNS_ITERATIONS   = 15   # Maximum greedy-descent iterations
LNS_MIN_GAP_MINS = 35   # Minimum gap (min) for suffix-swap eligibility

# ── Schedule-level Simulated Annealing ────────────────────────────────────────
# Temperature schedule calibration (geometric cooling):
#   T_start = 2000  → P(accept +200 min worse) = exp(-200/2000) ≈ 90%
#   T_end   = 1     → P(accept +200 min worse) ≈ 0% (greedy behaviour)
#   α = 0.9995, 10 000 iters → T_final ≈ 2000 × 0.9995^10000 ≈ 13.5
SA_T_START       = 2000    # Initial temperature
SA_T_END         = 1       # Minimum temperature (cooling floor)
SA_ALPHA         = 0.9995  # Geometric cooling factor (per iteration)
SA_ITERATIONS    = 10_000  # Total SA iterations
SA_RANDOM_SEED   = 42      # Seed for full reproducibility
SA_ORIGINAL_IDLE = 115_887  # Baseline idle of the original unoptimised schedule