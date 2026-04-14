# src/config.py
"""
Central configuration for the Hybrid Quantum-Classical Tail Assignment Solver.
All tunable parameters live here. No hardcoded constants anywhere else.
"""
import os

# ── File Paths ────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_FILE  = os.path.join(BASE_DIR, "data", "Synthetic_Indigo_Error_Free_2.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
LOG_DIR    = os.path.join(BASE_DIR, "logs")

# ── Operational Constraints ───────────────────────────────────────────────────
MIN_TAT_MINUTES  = 35    # Minimum turnaround time between two flights on same tail
MAX_WAIT_MINUTES = 720   # Maximum ground wait (12 hrs) — beyond this, not same chain

# ── Cost Function ─────────────────────────────────────────────────────────────
COST_PER_MINUTE_IDLE = 1.0   # Each idle ground minute costs this much (objective weight)

# ── Rotation Generator ────────────────────────────────────────────────────────
# How many candidate rotations to generate per fleet type.
# POOL_MULTIPLIER = 3 means 3 * fleet_size candidate rotations per type.
# Larger pool → QUBO has more freedom to find better combinations,
# but QUBO variable count grows linearly with pool size.
POOL_MULTIPLIER = 10

# ── SPP QUBO Parameters ───────────────────────────────────────────────────────
# Penalty for violating coverage constraint (each flight must appear exactly once).
# Must be large enough to dominate the objective (idle-time cost).
# Rule of thumb: P_coverage >= max_rotation_idle_cost * 2
# With max idle ~500 min per rotation, P_coverage = 2000 is safe.
P_COVERAGE = 2000.0

# Penalty for violating fleet-size constraint (must select exactly N tails).
P_FLEET    = 5000.0

# SimulatedAnnealing reads per QUBO solve.
# Larger pool → need more reads to explore the space.
# 500 reads works well for pool sizes up to ~1000 variables.
SA_NUM_READS = 5000

# ── Targeted LNS Parameters ──────────────────────────────────────────────────
LNS_ITERATIONS    = 50   # Maximum 2-opt refinement passes
LNS_MIN_GAP_MINS  = 60   # Only consider swapping gaps larger than this (saves time)

# ── Columns to ignore in the raw CSV ─────────────────────────────────────────
DROP_COLUMNS = ["Unnamed: 10"]   # Disruption notes column — kept for future use

# ── Aircraft type mapping from Config column ──────────────────────────────────
# Keys must match the exact strings in the CSV 'Config' column.
# Values are short type codes used throughout the pipeline.
AIRCRAFT_TYPE_MAP = {
    "E Class":     "NARROW",   # 180-seat A320 family
    "J / E Class": "WIDE",     # 220-seat A321 / widebody
}