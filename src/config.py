# src/config.py
import os

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FILE  = os.path.join(BASE_DIR, "data", "Synthetic_Indigo_Error_Free_2.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
LOG_DIR    = os.path.join(BASE_DIR, "logs")

MIN_TAT_MINUTES      = 35
MAX_WAIT_MINUTES     = 720
COST_PER_MINUTE_IDLE = 1.0
POOL_MULTIPLIER      = 3

# ── Chain-Exchange QUBO ───────────────────────────────────────────────────────
SWAP_MIN_GAP_MINS = 35
SA_NUM_READS      = 5000
QUBO_ITERATIONS   = 5     # passes per QUBO call

# ── Outer Optimization Loop ───────────────────────────────────────────────────
# Each outer iteration runs: QUBO → Hungarian → TNS → extract new rotations
# then feeds those fresh rotations back for another QUBO round.
# Iteration 1 (inner loop): saves ~5,500 min  → ~106,800
# Iteration 2 (outer):      saves ~1,500 min  → ~105,300
# Iteration 3 (outer):      saves ~  500 min  → ~104,800  ← crosses 10%
OUTER_ITERATIONS = 3      # total outer loops including the first

# ── TNS ───────────────────────────────────────────────────────────────────────
# TNS now converges at iteration 4-8 after QUBO pre-optimises.
# 15 iterations gives plenty of headroom.
LNS_ITERATIONS   = 15
LNS_MIN_GAP_MINS = 35

DROP_COLUMNS = ["Unnamed: 10"]
AIRCRAFT_TYPE_MAP = {
    "E Class":     "NARROW",
    "J / E Class": "WIDE",
}