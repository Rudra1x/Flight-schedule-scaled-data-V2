# src/main.py
"""
Master Orchestrator — Hybrid Quantum-Classical Tail Assignment Pipeline.

ARCHITECTURE OVERVIEW:
  ┌─────────────────────────────────────────────────────────────────┐
  │  Phase 1: Data Engineering (data_processor.py)                  │
  │    Load CSV, validate, build Unique_Flight_ID, encode type      │
  ├─────────────────────────────────────────────────────────────────┤
  │  Phase 2: Graph Construction (graph_builder.py)                 │
  │    Type-pure feasibility filter → NetworkX DiGraph              │
  ├─────────────────────────────────────────────────────────────────┤
  │  Phase 3: Rotation Generation [CLASSICAL] (rotation_generator)  │
  │    Tightest-connection DP → exactly N_fleet complete rotations  │
  │    Guarantees: 100% coverage, 0 orphans, type purity            │
  ├─────────────────────────────────────────────────────────────────┤
  │  Phase 4: Pool Expansion [CLASSICAL] (pool_expander.py)         │
  │    Perturbation + cross-splice → 3x candidate pool              │
  │    Gives QUBO meaningful optimization freedom                    │
  ├─────────────────────────────────────────────────────────────────┤
  │  Phase 5: SPP QUBO [QUANTUM-INSPIRED] (spp_qubo_builder.py)    │
  │    Set Partitioning: select best N_fleet from 3x candidate pool  │
  │    Warm-started from greedy baseline, SA + steepest descent      │
  ├─────────────────────────────────────────────────────────────────┤
  │  Phase 6: Hungarian Assignment [CLASSICAL] (tail_assigner.py)   │
  │    Map abstract rotations to physical tail registrations         │
  │    Type-constrained cost matrix → 0 type violations             │
  ├─────────────────────────────────────────────────────────────────┤
  │  Phase 7: Targeted LNS [CLASSICAL] (targeted_lns.py)           │
  │    2-opt suffix swaps + single-flight relocation                │
  │    Monotonic idle-time reduction, strict type safety             │
  ├─────────────────────────────────────────────────────────────────┤
  │  Phase 8: Validation + Export (exporter.py)                     │
  │    Constraint check before OCC handoff → CSV output             │
  └─────────────────────────────────────────────────────────────────┘

CHECKPOINT FLAGS:
  Set FORCE_PHASE_X = True to rebuild that phase even if cache exists.
  Set to False after a successful run to reuse the cached artifacts.
  This saves hours of QUBO runtime on re-runs where only downstream
  parameters changed.
"""
import os
import pickle
import networkx as nx
import config
from logger import log
from data_processor    import load_and_clean, engineer_features
from graph_builder     import generate_feasible_edges, build_directed_graph
from rotation_generator import generate_all_rotations
from pool_expander     import build_candidate_pool
from spp_qubo_builder  import solve_spp_for_type
from tail_assigner     import assign_tails
from targeted_lns      import run_targeted_lns
from exporter          import export_schedule


# ── Checkpoint flags ──────────────────────────────────────────────────────────
FORCE_PHASE_1 = True    # Data + graph (fast, always safe to rebuild)
FORCE_PHASE_3 = True   # Rotation generation (fast, rebuild when graph changes)
FORCE_PHASE_4 = True   # Pool expansion (fast, rebuild when rotations change)
FORCE_PHASE_5 = True     # QUBO solve (slow, set False to reuse after first run)
# Phases 6, 7, 8 are always fast — no checkpoints needed.
USE_QUBO = True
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
    log.info("  Hybrid Quantum-Classical Tail Assignment Solver")
    log.info("  Architecture: Rotation-SPP-QUBO + Hungarian + TNS")
    log.info("=" * 65)
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    graph_path    = _artifact("flight_graph.gpickle")
    rotations_path = _artifact("base_rotations.pkl")
    pool_path     = _artifact("candidate_pool.pkl")
    qubo_path     = _artifact("qubo_selected_rotations.pkl")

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

    # Determine fleet composition from processed data
    tail_type_map = (
        processed_df.groupby("Aircraft Registration")["Aircraft_Type"]
        .first()
        .to_dict()
    )
    fleet_by_type = {}
    for tail, atype in tail_type_map.items():
        fleet_by_type.setdefault(atype, []).append(tail)

    for atype, tails in fleet_by_type.items():
        log.info("  Fleet %s: %d tails.", atype, len(tails))

    # ── Phase 3: Classical Rotation Generation ─────────────────────────────
    if FORCE_PHASE_3 or not os.path.exists(rotations_path):
        log.info("Phase 3: Generating base rotations (classical DP)...")
        base_rotations = generate_all_rotations(G)
        _save(base_rotations, rotations_path)
        log.info("Phase 3 complete: %d rotation sets.",
                 sum(len(v) for v in base_rotations.values()))
    else:
        log.info("Phase 3: Loading cached base rotations...")
        base_rotations = _load(rotations_path)

    for atype, rots in base_rotations.items():
        covered = sum(len(r) for r in rots)
        log.info(
            "  %s: %d rotations covering %d flights.",
            atype, len(rots), covered,
        )

    # ── Phase 4: Candidate Pool Expansion ─────────────────────────────────
    if FORCE_PHASE_4 or not os.path.exists(pool_path):
        log.info("Phase 4: Expanding candidate pool (perturbation + splice)...")
        candidate_pool = build_candidate_pool(
            base_rotations, G, pool_multiplier=config.POOL_MULTIPLIER
        )
        _save(candidate_pool, pool_path)
        log.info("Phase 4 complete.")
    else:
        log.info("Phase 4: Loading cached candidate pool...")
        candidate_pool = _load(pool_path)

    for atype, pool in candidate_pool.items():
        log.info("  %s: %d candidate rotations.", atype, len(pool))

    # ── Phase 5: SPP QUBO — Select Optimal Rotations ──────────────────────
    '''if FORCE_PHASE_5 or not os.path.exists(qubo_path):
        log.info("Phase 5: SPP QUBO — selecting optimal rotations...")
        selected_rotations = []

        for atype in sorted(candidate_pool.keys()):
            pool  = candidate_pool[atype]
            base  = base_rotations[atype]
            n_t   = len(fleet_by_type.get(atype, []))

            if n_t == 0:
                log.warning("No tails of type %s found in fleet.", atype)
                continue

            log.info(
                "  %s QUBO: %d candidates -> selecting %d.", atype, len(pool), n_t
            )
            selected = solve_spp_for_type(
                candidate_pool=pool,
                base_rotations=base,
                G=G,
                aircraft_type=atype,
                n_tails=n_t,
            )
            selected_rotations.extend(selected)
            log.info("  %s: %d rotations selected.", atype, len(selected))

        _save(selected_rotations, qubo_path)
        log.info(
            "Phase 5 complete: %d total rotations selected.", len(selected_rotations)
        )
    else:
        log.info("Phase 5: Loading cached QUBO selections...")
        selected_rotations = _load(qubo_path)
        log.info("Loaded %d selected rotations.", len(selected_rotations))'''
# ── Phase 5: SPP QUBO — Select Optimal Rotations ──────────────────────
    if USE_QUBO:
        if FORCE_PHASE_5 or not os.path.exists(qubo_path):
            log.info("Phase 5: SPP QUBO — selecting optimal rotations...")
            selected_rotations = []

            for atype in sorted(candidate_pool.keys()):
                pool  = candidate_pool[atype]
                base  = base_rotations[atype]
                n_t   = len(fleet_by_type.get(atype, []))

                if n_t == 0: continue

                log.info("  %s QUBO: %d candidates -> selecting %d.", atype, len(pool), n_t)
                selected = solve_spp_for_type(
                    candidate_pool=pool, base_rotations=base, G=G,
                    aircraft_type=atype, n_tails=n_t,
                )
                selected_rotations.extend(selected)

            _save(selected_rotations, qubo_path)
            log.info("Phase 5 complete: %d total rotations selected.", len(selected_rotations))
        else:
            log.info("Phase 5: Loading cached QUBO selections...")
            selected_rotations = _load(qubo_path)
            log.info("Loaded %d selected rotations.", len(selected_rotations))
            
    else:
        # THE BYPASS: Skip QUBO and use the Classical Greedy Baseline directly
        log.warning("Phase 5 SKIPPED: USE_QUBO is False. Using classical baseline.")
        selected_rotations = []
        for rots in base_rotations.values():
            selected_rotations.extend(rots)

    # ── Phase 6: Hungarian Physical Tail Assignment ────────────────────────
    log.info("Phase 6: Hungarian tail assignment...")
    physical_schedule = assign_tails(selected_rotations, processed_df, G)
    log.info("Phase 6 complete: %d tails assigned.", len(physical_schedule))

    # ── Phase 7: Targeted LNS Refinement ──────────────────────────────────
    log.info("Phase 7: Targeted LNS refinement...")
    physical_schedule = run_targeted_lns(
        physical_schedule,
        processed_df,
        iterations = config.LNS_ITERATIONS,
        min_gap_mins = config.LNS_MIN_GAP_MINS,
    )
    log.info("Phase 7 complete.")

    # ── Phase 8: Validation + Export ──────────────────────────────────────
    log.info("Phase 8: Validating and exporting schedule...")
    export_schedule(physical_schedule, processed_df)

    # ── Final Summary ──────────────────────────────────────────────────────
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

    log.info("--- DISPATCH PREVIEW (first 5 tails) ---")
    for tail, route in list(physical_schedule.items())[:5]:
        log.info("  [%s]: %s", tail, " -> ".join(route))

    log.info("  Pipeline Execution Finished Successfully")
    log.info("=" * 65)


if __name__ == "__main__":
    main()