# src/tail_assigner.py
"""
Phase 6 — Hungarian Physical Tail Assignment.

The QUBO selects 350 abstract rotation sequences (lists of flight IDs).
This module maps each abstract rotation to a specific physical aircraft
registration (VT000X, VT001X, ...) using the Hungarian algorithm
(Linear Sum Assignment).

TYPE SAFETY:
  The cost matrix is set to +infinity for any (rotation, tail) pair where
  the rotation's aircraft type does not match the tail's fleet type.
  The Hungarian solver will NEVER cross types because infinity always
  dominates any finite cost.

COST FUNCTION:
  cost[rotation][tail] = idle_minutes(rotation)  (same for all tails of matching type)
  This means the Hungarian solver simply needs to find a valid type-matching
  assignment — the actual idle-time optimisation was already done by the QUBO.
  For future work: cost could be differentiated by tail age, maintenance
  schedule, or base airport to add further operational constraints.
"""
import numpy as np
import pandas as pd
import networkx as nx
from scipy.optimize import linear_sum_assignment
from logger import log
from rotation_generator import compute_rotation_cost
import config


def build_tail_type_map(nodes_df: pd.DataFrame) -> dict:
    """
    Build a mapping {tail_registration: aircraft_type} from the raw DataFrame.
    Each physical tail flies exactly one aircraft type in the dataset.
    """
    tail_type = (
        nodes_df.groupby("Aircraft Registration")["Aircraft_Type"]
        .first()
        .to_dict()
    )
    log.info(
        "Tail type map: %d NARROW tails, %d WIDE tails.",
        sum(1 for t in tail_type.values() if t == "NARROW"),
        sum(1 for t in tail_type.values() if t == "WIDE"),
    )
    return tail_type


def assign_tails(
    selected_rotations: list,
    nodes_df: pd.DataFrame,
    G: nx.DiGraph,
) -> dict:
    """
    Map abstract rotations to physical aircraft registrations.

    Parameters
    ----------
    selected_rotations : list of rotation lists (from SPP QUBO output)
    nodes_df           : processed flight DataFrame (has Aircraft_Type column)
    G                  : directed flight graph (for cost computation)

    Returns
    -------
    schedule : dict {tail_registration: [flight_id_1, flight_id_2, ...]}
               All tails assigned, 0 unassigned rotations.
    """
    log.info(
        "Assigning %d rotations to physical tails...", len(selected_rotations)
    )

    tail_type_map  = build_tail_type_map(nodes_df)
    available_tails = list(tail_type_map.keys())

    # Determine rotation type from first flight
    def rotation_type(rotation: list) -> str:
        if not rotation:
            return "NARROW"
        node_data = G.nodes.get(rotation[0], {})
        return node_data.get("aircraft_type", "NARROW")

    n_rotations = len(selected_rotations)
    n_tails     = len(available_tails)
    INF         = 1e12

    # Build type-constrained cost matrix
    # cost[i][j] = idle_cost(rotation_i)  if types match
    #            = INF                     otherwise
    cost_matrix = np.full((n_rotations, n_tails), INF)
    rotation_costs = []

    for i, rotation in enumerate(selected_rotations):
        rtype = rotation_type(rotation)
        cost  = compute_rotation_cost(rotation, G)
        rotation_costs.append(cost)

        for j, tail in enumerate(available_tails):
            if tail_type_map[tail] == rtype:
                cost_matrix[i, j] = cost

    log.info("Running Linear Sum Assignment (Hungarian)...")
    row_ind, col_ind = linear_sum_assignment(cost_matrix)

    schedule     = {}
    type_mismatches = 0

    for k in range(len(row_ind)):
        rot_idx  = row_ind[k]
        tail_idx = col_ind[k]
        assigned_cost = cost_matrix[rot_idx, tail_idx]

        if assigned_cost >= INF:
            type_mismatches += 1
            log.error(
                "Hungarian assigned rotation %d to incompatible tail %s — "
                "this should never happen with the INF penalty.",
                rot_idx, available_tails[tail_idx],
            )
            continue

        tail      = available_tails[tail_idx]
        rotation  = selected_rotations[rot_idx]
        schedule[tail] = rotation

    if type_mismatches:
        log.error("%d type-mismatched assignments detected!", type_mismatches)
    else:
        log.info("Hungarian assignment complete: 0 type mismatches.")

    total_idle = sum(rotation_costs)
    log.info(
        "Assignment done: %d tails | total idle: %.0f min (%.1f hrs).",
        len(schedule), total_idle, total_idle / 60,
    )

    return schedule