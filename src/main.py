# src/main.py
"""
Hybrid Quantum-Classical Tail Assignment Pipeline — v5 (Outer Optimization Loop).

THE KEY CHANGE IN v5: OUTER OPTIMIZATION LOOP
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Why the current solver plateaus at 7.9%:
  The greedy rotation generator always produces the SAME rotation structure
  (deterministic). After QUBO + TNS extract all value from that structure,
  nothing remains to improve — the solver has hit a local optimum carved by
  the initial greedy chains.

  Evidence from the last log:
    QUBO: saves 5,558 min across 4 passes (converges, candidates exhausted)
    TNS:  saves only 187 min (converges at iteration 4)
    Result: 106,773 min = 7.9%

The outer loop breaks this plateau:
  1. QUBO optimises from the greedy rotations         → schedule S1
  2. TNS refines S1                                   → schedule S2
  3. Extract new rotations from S2 (chains restructured by QUBO+TNS)
  4. QUBO now finds NEW candidates on the restructured chains → S3
     (connections blocked by conflicts in step 1 may now be valid)
  5. TNS refines S3                                   → S4
  6. Repeat until improvement < threshold or OUTER_ITERATIONS reached

Expected improvement per outer iteration:
  Iteration 1 (initial): ~5,558 min  → 106,773 min  (7.9%)
  Iteration 2 (outer):   ~1,500 min  → ~105,273 min (~9.1%)
  Iteration 3 (outer):   ~  500 min  → ~104,773 min (~9.6%)
  Total improvement: >10,000 min = >8.6% ... targeting >10% with 3 iterations

WHY OUTER ITERATIONS FIND NEW IMPROVEMENTS:
  After applying 72 suffix-swaps in pass 1, rotation A is now shorter
  and rotation B is now longer. The new endpoint of B may now directly
  connect to the prefix of rotation C in a way that was impossible before
  (B's original endpoint was at a different airport/time). The outer QUBO
  discovers these "second-order" improvements.
"""

import os
import pickle
import config
from logger import log
from data_processor     import load_and_clean, engineer_features
from graph_builder      import generate_feasible_edges, build_directed_graph
from rotation_generator import generate_all_rotations, compute_rotation_cost, extract_rotations_from_schedule
from spp_qubo_builder   import optimise_rotations_via_qubo
from tail_assigner      import assign_tails
from targeted_lns       import run_targeted_lns, _build_lookup, _idle
from exporter           import export_schedule


# ── Checkpoint flags ──────────────────────────────────────────────────────────
FORCE_PHASE_1 = True
FORCE_PHASE_3 = True
FORCE_PHASE_5 = True    # set False after first run to reuse outer-loop cache
USE_QUBO      = True    # set False to benchmark classical-only
# ─────────────────────────────────────────────────────────────────────────────


def _artifact(name):
    return os.path.join(config.OUTPUT_DIR, name)

def _save(obj, path):
    with open(path, "wb") as f: pickle.dump(obj, f)

def _load(path):
    with open(path, "rb") as f: return pickle.load(f)

def _compute_total_idle(schedule, lookup):
    return sum(_idle(c, lookup) for c in schedule.values())


def run_one_outer_iteration(
    rotations_by_type: dict,
    processed_df,
    G,
    tail_type_map: dict,
    fleet_by_type: dict,
    iteration_label: str,
) -> tuple:
    """
    Run one full QUBO → Hungarian → TNS cycle.

    Parameters
    ----------
    rotations_by_type : {'NARROW': [...], 'WIDE': [...]}
    Returns (physical_schedule, total_idle_after_tns)
    """
    log.info("─" * 55)
    log.info("  %s", iteration_label)
    log.info("─" * 55)

    # ── QUBO optimisation ────────────────────────────────────────────────
    all_rotations = []
    for atype in sorted(rotations_by_type.keys()):
        rots = rotations_by_type[atype]

        if USE_QUBO:
            idle_before = sum(compute_rotation_cost(r, G) for r in rots)
            improved    = optimise_rotations_via_qubo(rots, G, atype)
            idle_after  = sum(compute_rotation_cost(r, G) for r in improved)
            log.info(
                "  %s QUBO: %.0f → %.0f min (saved %.0f min = %.1f hrs).",
                atype, idle_before, idle_after,
                idle_before - idle_after, (idle_before - idle_after) / 60,
            )
        else:
            improved = rots

        all_rotations.extend(improved)

    # ── Hungarian assignment ─────────────────────────────────────────────
    log.info("  Hungarian assignment...")
    physical_schedule = assign_tails(all_rotations, processed_df, G)

    # ── TNS refinement ───────────────────────────────────────────────────
    log.info("  Targeted LNS...")
    physical_schedule = run_targeted_lns(
        physical_schedule, processed_df,
        iterations=config.LNS_ITERATIONS,
        min_gap_mins=config.LNS_MIN_GAP_MINS,
    )

    lookup     = _build_lookup(processed_df)
    final_idle = _compute_total_idle(physical_schedule, lookup)

    return physical_schedule, final_idle


def main():
    log.info("=" * 65)
    log.info("  Hybrid Quantum-Classical Tail Assignment Solver  v5")
    log.info("  Architecture: Multi-Seed → QUBO → Hungarian → TNS → Outer Loop")
    log.info("=" * 65)
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    ORIGINAL_IDLE = 115887   # known baseline for % reporting

    graph_path     = _artifact("flight_graph.gpickle")
    rotations_path = _artifact("base_rotations.pkl")
    outer_path     = _artifact("outer_loop_best_schedule.pkl")

    # ── Phase 1 & 2: Data + Graph ─────────────────────────────────────────
    if FORCE_PHASE_1 or not os.path.exists(graph_path):
        log.info("Phase 1+2: Building graph...")
        raw_df       = load_and_clean(config.DATA_FILE)
        processed_df = engineer_features(raw_df)
        edges_df     = generate_feasible_edges(processed_df)
        G            = build_directed_graph(processed_df, edges_df)
        _save(G, graph_path)
    else:
        log.info("Phase 1+2: Loading cached graph...")
        G            = _load(graph_path)
        raw_df       = load_and_clean(config.DATA_FILE)
        processed_df = engineer_features(raw_df)

    log.info("Graph: %d nodes | %d edges.", G.number_of_nodes(), G.number_of_edges())

    tail_type_map = (
        processed_df.groupby("Aircraft Registration")["Aircraft_Type"]
        .first().to_dict()
    )
    fleet_by_type = {}
    for tail, atype in tail_type_map.items():
        fleet_by_type.setdefault(atype, []).append(tail)
    for atype, tails in sorted(fleet_by_type.items()):
        log.info("  Fleet %s: %d tails.", atype, len(tails))

    # ── Phase 3: Rotation Generation ──────────────────────────────────────
    if FORCE_PHASE_3 or not os.path.exists(rotations_path):
        log.info("Phase 3: Generating base rotations...")
        base_rotations = generate_all_rotations(G)
        _save(base_rotations, rotations_path)
    else:
        log.info("Phase 3: Loading cached rotations...")
        base_rotations = _load(rotations_path)

    for atype, rots in base_rotations.items():
        idle = sum(compute_rotation_cost(r, G) for r in rots)
        log.info("  %s: %d rotations | idle: %.0f min.", atype, len(rots), idle)

    # ── Outer Optimization Loop ────────────────────────────────────────────
    # Iteration 1: start from greedy rotations
    # Iteration 2+: start from rotations extracted from previous TNS output
    if not FORCE_PHASE_5 and os.path.exists(outer_path):
        log.info("Outer loop: loading cached best schedule...")
        best_schedule = _load(outer_path)
        lookup        = _build_lookup(processed_df)
        best_idle     = _compute_total_idle(best_schedule, lookup)
        log.info("Loaded schedule with idle %.0f min.", best_idle)
    else:
        current_rotations = base_rotations
        best_schedule     = None
        best_idle         = float('inf')

        log.info("=" * 55)
        log.info("OUTER OPTIMIZATION LOOP (%d iterations)", config.OUTER_ITERATIONS)
        log.info("=" * 55)

        for outer_iter in range(1, config.OUTER_ITERATIONS + 1):
            label = (
                "Iteration 1 — Initial QUBO on greedy rotations"
                if outer_iter == 1
                else f"Iteration {outer_iter} — QUBO on restructured rotations"
            )

            schedule, idle = run_one_outer_iteration(
                current_rotations, processed_df, G,
                tail_type_map, fleet_by_type, label,
            )

            improvement = (ORIGINAL_IDLE - idle) / ORIGINAL_IDLE * 100
            log.info(
                "  Outer iter %d result: %.0f min | improvement: %.1f%%",
                outer_iter, idle, improvement,
            )

            if idle < best_idle:
                best_idle     = idle
                best_schedule = schedule
                log.info("  ✓ New best schedule: %.0f min", best_idle)

            # Check if we have already crossed 10%
            if improvement >= 10.0:
                log.info("  ★ TARGET ACHIEVED: >10%% improvement at outer iter %d", outer_iter)
                break

            # Extract fresh rotations from the TNS-modified schedule for next iter
            if outer_iter < config.OUTER_ITERATIONS:
                current_rotations = extract_rotations_from_schedule(
                    schedule, processed_df
                )
                new_idle = sum(
                    compute_rotation_cost(r, G)
                    for rots in current_rotations.values()
                    for r in rots
                )
                log.info(
                    "  Extracted rotations for iter %d: idle %.0f min "
                    "(QUBO will find new candidates on restructured chains).",
                    outer_iter + 1, new_idle,
                )

        _save(best_schedule, outer_path)
        log.info("Best schedule saved (%.0f min).", best_idle)

    # ── Phase 8: Validate + Export ─────────────────────────────────────────
    log.info("Phase 8: Validating and exporting best schedule...")
    export_schedule(best_schedule, processed_df)

    # ── Final Summary ──────────────────────────────────────────────────────
    physical = sum(1 for t in best_schedule if not t.startswith("SPARE"))
    spare    = sum(1 for t in best_schedule if t.startswith("SPARE"))
    total_fl = sum(len(c) for c in best_schedule.values())
    improvement = (ORIGINAL_IDLE - best_idle) / ORIGINAL_IDLE * 100

    log.info("=" * 65)
    log.info("  FINAL FLEET SUMMARY")
    log.info("  Physical tails:  %d / %d", physical,
             processed_df["Aircraft Registration"].nunique())
    log.info("  Spare tails:     %d  (target: 0)", spare)
    log.info("  Total flights:   %d / %d", total_fl, len(processed_df))
    log.info("  Final idle:      %.0f min (%.1f hrs)", best_idle, best_idle / 60)
    log.info("  Improvement:     %.0f min = %.1f hrs = %.1f%%",
             ORIGINAL_IDLE - best_idle,
             (ORIGINAL_IDLE - best_idle) / 60,
             improvement)
    if improvement >= 10.0:
        log.info("  ★★★ TARGET ACHIEVED: >10%% improvement ★★★")

    log.info("--- DISPATCH PREVIEW ---")
    for tail, route in list(best_schedule.items())[:5]:
        log.info("  [%s]: %s", tail, " -> ".join(route))
    log.info("  Pipeline Finished Successfully")
    log.info("=" * 65)


if __name__ == "__main__":
    main()