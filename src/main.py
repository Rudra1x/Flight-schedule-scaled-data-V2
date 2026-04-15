# src/main.py
"""
Hybrid Quantum-Classical Tail Assignment Pipeline — v4 (Chain-Exchange QUBO).

WHAT CHANGED IN THIS VERSION:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━
The SPP "selection" QUBO proved ineffective across 7 experimental runs:
  • Post-QUBO idle was always exactly 112,518 min regardless of reads
  • 500 reads and 5000 reads produced identical energy (-418,307,689)
  • Classical-only run achieved 108,489 min — BETTER than any QUBO run
  • Root cause: penalty ratio 34× made the warm-start an inescapable trap

The new Chain-Exchange QUBO asks a fundamentally different question:
  OLD: "Which 288 rotations from 864 candidates should we select?"
  NEW: "Which suffix-swaps between our 288 rotations reduce idle time?"

The new QUBO:
  • Has ~300 variables (vs 864)
  • Has NO coverage or fleet-size penalties (every state is feasible)
  • Has conflict penalties of ~2× max_saved (vs old 34×)
  • Can explore freely — SA is not trapped by a 34× penalty wall

PIPELINE FLOW:
━━━━━━━━━━━━━
Phase 1+2: Data + Graph          [Classical, type-pure, vectorized]
Phase 3:   Rotation Generation   [Classical DP, 100% coverage in 0.07s]
Phase 4:   Pool Expansion        [Classical, kept for future use]
Phase 5:   Chain-Exchange QUBO   [Quantum-inspired, swap-based]
Phase 6:   Hungarian Assignment  [Classical, type-safe]
Phase 7:   Targeted LNS          [Classical, monotonic improvement]
Phase 8:   Validation + Export   [Classical, 5-constraint check]
"""

import os
import pickle
import config
from logger import log
from data_processor     import load_and_clean, engineer_features
from graph_builder      import generate_feasible_edges, build_directed_graph
from rotation_generator import generate_all_rotations, compute_rotation_cost
from pool_expander      import build_candidate_pool
from spp_qubo_builder   import optimise_rotations_via_qubo
from tail_assigner      import assign_tails
from targeted_lns       import run_targeted_lns
from exporter           import export_schedule


# ── Checkpoint flags ──────────────────────────────────────────────────────────
FORCE_PHASE_1  = True    # Graph rebuild (fast, always safe)
FORCE_PHASE_3  = True    # Rotation generation (fast, rebuild when graph changes)
FORCE_PHASE_5  = True    # QUBO optimisation (set False to reuse cached result)
USE_QUBO       = True    # Set False to benchmark classical-only path

# ─────────────────────────────────────────────────────────────────────────────

def _artifact(name: str) -> str:
    return os.path.join(config.OUTPUT_DIR, name)

def _save(obj, path: str):
    with open(path, "wb") as f:
        pickle.dump(obj, f)

def _load(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


def main():
    log.info("=" * 65)
    log.info("  Hybrid Quantum-Classical Tail Assignment Solver  v4")
    log.info("  Architecture: Rotation → Chain-Exchange QUBO → Hungarian → TNS")
    log.info("=" * 65)
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    graph_path     = _artifact("flight_graph.gpickle")
    rotations_path = _artifact("base_rotations.pkl")
    qubo_path      = _artifact("qubo_improved_rotations.pkl")

    # ── Phase 1 & 2: Data Engineering + Graph ─────────────────────────────
    if FORCE_PHASE_1 or not os.path.exists(graph_path):
        log.info("Phase 1+2: Data engineering and graph construction...")
        raw_df       = load_and_clean(config.DATA_FILE)
        processed_df = engineer_features(raw_df)
        edges_df     = generate_feasible_edges(processed_df)
        G            = build_directed_graph(processed_df, edges_df)
        _save(G, graph_path)
        log.info("Phase 1+2 complete. Graph saved.")
    else:
        log.info("Phase 1+2: Loading cached graph...")
        G            = _load(graph_path)
        raw_df       = load_and_clean(config.DATA_FILE)
        processed_df = engineer_features(raw_df)

    log.info("Graph: %d nodes | %d edges.", G.number_of_nodes(), G.number_of_edges())

    # Fleet composition
    tail_type_map = (
        processed_df.groupby("Aircraft Registration")["Aircraft_Type"]
        .first().to_dict()
    )
    fleet_by_type = {}
    for tail, atype in tail_type_map.items():
        fleet_by_type.setdefault(atype, []).append(tail)
    for atype, tails in sorted(fleet_by_type.items()):
        log.info("  Fleet %s: %d tails.", atype, len(tails))

    # ── Phase 3: Classical Rotation Generation ─────────────────────────────
    if FORCE_PHASE_3 or not os.path.exists(rotations_path):
        log.info("Phase 3: Generating base rotations (classical DP)...")
        base_rotations = generate_all_rotations(G)
        _save(base_rotations, rotations_path)
    else:
        log.info("Phase 3: Loading cached base rotations...")
        base_rotations = _load(rotations_path)

    for atype, rots in base_rotations.items():
        covered = sum(len(r) for r in rots)
        total_idle = sum(compute_rotation_cost(r, G) for r in rots)
        log.info(
            "  %s: %d rotations | %d flights | idle: %.0f min (%.1f hrs).",
            atype, len(rots), covered, total_idle, total_idle / 60,
        )

    # ── Phase 5: Chain-Exchange QUBO ──────────────────────────────────────
    if not USE_QUBO:
        log.warning(
            "Phase 5 SKIPPED: USE_QUBO is False. Using classical baseline."
        )
        # Flatten base rotations for Hungarian
        selected_rotations = [
            r for rots in base_rotations.values() for r in rots
        ]

    elif not FORCE_PHASE_5 and os.path.exists(qubo_path):
        log.info("Phase 5: Loading cached QUBO-improved rotations...")
        selected_rotations = _load(qubo_path)
        log.info("Loaded %d rotations.", len(selected_rotations))

    else:
        log.info("Phase 5: Chain-Exchange QUBO optimisation...")
        selected_rotations = []

        for atype in sorted(base_rotations.keys()):
            rots = base_rotations[atype]
            log.info("  Running %s Chain-Exchange QUBO (%d rotations)...", atype, len(rots))

            idle_before = sum(compute_rotation_cost(r, G) for r in rots)
            improved    = optimise_rotations_via_qubo(rots, G, atype)
            idle_after  = sum(compute_rotation_cost(r, G) for r in improved)

            log.info(
                "  %s: idle %.0f → %.0f min (QUBO saved %.0f min = %.1f hrs).",
                atype,
                idle_before, idle_after,
                idle_before - idle_after,
                (idle_before - idle_after) / 60,
            )

            selected_rotations.extend(improved)

        _save(selected_rotations, qubo_path)
        log.info(
            "Phase 5 complete: %d total rotations.", len(selected_rotations)
        )

    # ── Phase 6: Hungarian Physical Tail Assignment ────────────────────────
    log.info("Phase 6: Hungarian tail assignment...")
    physical_schedule = assign_tails(selected_rotations, processed_df, G)
    log.info("Phase 6 complete: %d tails assigned.", len(physical_schedule))

    # ── Phase 7: Targeted LNS Refinement ──────────────────────────────────
    log.info("Phase 7: Targeted LNS refinement...")
    physical_schedule = run_targeted_lns(
        physical_schedule,
        processed_df,
        iterations   = config.LNS_ITERATIONS,
        min_gap_mins = config.LNS_MIN_GAP_MINS,
    )
    log.info("Phase 7 complete.")

    # ── Phase 8: Validation + Export ──────────────────────────────────────
    log.info("Phase 8: Validating and exporting schedule...")
    export_schedule(physical_schedule, processed_df)

    # ── Final Summary ──────────────────────────────────────────────────────
    from targeted_lns import _build_lookup, _idle
    lookup     = _build_lookup(processed_df)
    final_idle = sum(_idle(c, lookup) for c in physical_schedule.values())

    physical = sum(1 for t in physical_schedule if not t.startswith("SPARE"))
    spare    = sum(1 for t in physical_schedule if t.startswith("SPARE"))
    total_fl = sum(len(c) for c in physical_schedule.values())

    log.info("=" * 65)
    log.info("  FINAL FLEET SUMMARY")
    log.info("  Physical tails used:  %d / %d",
             physical, processed_df["Aircraft Registration"].nunique())
    log.info("  Spare tails (target zero): %d", spare)
    log.info("  Total flights scheduled:   %d / %d",
             total_fl, len(processed_df))
    log.info("  Final total idle time:     %.0f min (%.1f hrs)",
             final_idle, final_idle / 60)
    log.info("  Improvement vs original:   %.0f min (%.1f hrs) = %.1f%%",
             115887 - final_idle,
             (115887 - final_idle) / 60,
             (115887 - final_idle) / 115887 * 100)

    log.info("--- DISPATCH PREVIEW (first 5 tails) ---")
    for tail, route in list(physical_schedule.items())[:5]:
        log.info("  [%s]: %s", tail, " -> ".join(route))

    log.info("  Pipeline Execution Finished Successfully")
    log.info("=" * 65)


if __name__ == "__main__":
    main()