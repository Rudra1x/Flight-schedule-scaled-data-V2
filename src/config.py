# src/config.py
import os

BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FILE  = os.path.join(BASE_DIR, "data", "Synthetic_Indigo_Error_Free_2.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
LOG_DIR    = os.path.join(BASE_DIR, "logs")

MIN_TAT_MINUTES  = 35
MAX_WAIT_MINUTES = 720
COST_PER_MINUTE_IDLE = 1.0
POOL_MULTIPLIER = 3

# ── Chain-Exchange QUBO ───────────────────────────────────────────────────────
SWAP_MIN_GAP_MINS = 35   # minimum gap to consider as a split point
SA_NUM_READS      = 5000
QUBO_ITERATIONS   = 5    # was 3 — passes 4+5 each add ~100-150 min cheaply

# ── TNS ───────────────────────────────────────────────────────────────────────
# TNS now converges at iteration 8 (QUBO does the heavy lifting).
# 20 iterations is more than enough headroom.
LNS_ITERATIONS   = 20
LNS_MIN_GAP_MINS = 35

DROP_COLUMNS = ["Unnamed: 10"]
AIRCRAFT_TYPE_MAP = {
    "E Class":     "NARROW",
    "J / E Class": "WIDE",
}