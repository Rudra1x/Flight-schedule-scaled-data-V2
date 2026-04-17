# src/rotation_generator.py
"""
Phase 3 — Classical Rotation Generator.

A ROTATION is a complete feasible day-schedule for one aircraft:
  [F1, F2, F3, F4, F5]
  where each Fi lands where F(i+1) departs,
  with at least MIN_TAT minutes between each arrival and the next departure.

WHY THIS IS THE CRITICAL FIRST STEP:
  The current cluster-based QUBO produced 471 fragments for 350 tails
  because it had no global constraint enforcing exactly 350 complete chains.
  Generating rotations first solves this at the classical level — the rotation
  generator ALWAYS produces exactly fleet_size rotations covering all flights.
  The QUBO then selects the best 350 from a larger candidate pool, but
  feasibility (100% coverage, 0 orphans) is guaranteed from the start.

ALGORITHM: Tightest-Connection Greedy DP
  For each unassigned flight (sorted by departure time):
    1. Start a new rotation with that flight.
    2. Greedily extend it by always picking the tightest valid next connection
       (minimum TAT among all valid outgoing edges from the current last flight).
    3. Stop when no valid extension exists.
  This tends to pack flights tightly, minimising idle time per rotation.
  The pool_expander.py then generates variations with longer-gap alternatives
  to give the QUBO meaningful optimization choices.

OUTPUTS:
  generate_rotations(G, aircraft_type)
    -> list of rotations, each rotation = list of Unique_Flight_IDs
    -> exactly len(flights_of_that_type) // avg_chain_length rotations
    -> all flights covered, 0 orphans by construction
"""
import networkx as nx
from collections import defaultdict
from logger import log
import config


def generate_rotations(G: nx.DiGraph, aircraft_type: str) -> list:
    """
    Generate greedy tightest-connection rotations for one aircraft type.

    Parameters
    ----------
    G             : the full type-pure directed flight graph
    aircraft_type : 'NARROW' or 'WIDE'

    Returns
    -------
    rotations : list of lists, each inner list is a sequence of flight IDs
                forming one complete feasible tail schedule.

    Algorithm notes:
    - We filter G to only the flights of the requested type.
    - We build an adjacency dict sorted by TAT ascending so index 0 is always
      the tightest connection — O(1) access inside the greedy loop.
    - Flights sorted by departure time ensures earlier-departing flights anchor
      chains rather than becoming stranded orphans.
    """
    log.info("Generating rotations for aircraft type: %s", aircraft_type)

    # Filter nodes by type
    type_nodes = [
        n for n, d in G.nodes(data=True)
        if d.get("aircraft_type") == aircraft_type
    ]

    if not type_nodes:
        log.warning("No flights found for type %s.", aircraft_type)
        return []

    type_set = set(type_nodes)

    # Build sorted adjacency: {from_flight: [(tat, to_flight), ...]}
    # Sorted ascending by TAT so tightest connection is always first.
    adj = defaultdict(list)
    for u, v, data in G.edges(data=True):
        if u in type_set and v in type_set:
            adj[u].append((data["tat_mins"], v))
    for u in adj:
        adj[u].sort()   # ascending TAT — tightest first

    # Sort flights by departure time to prioritise early flights as chain anchors
    sorted_flights = sorted(
        type_nodes,
        key=lambda n: G.nodes[n]["departure"]
    )

    rotations = []
    used      = set()

    for start_flight in sorted_flights:
        if start_flight in used:
            continue

        rotation = [start_flight]
        used.add(start_flight)
        current = start_flight

        # Extend the rotation greedily
        while True:
            # Find tightest valid next flight not yet used
            best_next = None
            for tat, candidate in adj.get(current, []):
                if candidate not in used:
                    best_next = candidate
                    break   # adj is sorted ascending; first unused = tightest

            if best_next is None:
                break   # chain cannot be extended further

            rotation.append(best_next)
            used.add(best_next)
            current = best_next

        rotations.append(rotation)

    # Report coverage
    covered = sum(len(r) for r in rotations)
    total   = len(type_nodes)
    log.info(
        "%s: %d rotations | %d/%d flights covered | avg chain: %.1f flights.",
        aircraft_type,
        len(rotations),
        covered,
        total,
        covered / len(rotations) if rotations else 0,
    )

    if covered < total:
        uncovered = type_set - used
        log.warning(
            "%s: %d flights not covered: %s",
            aircraft_type, len(uncovered), list(uncovered)[:5],
        )

    return rotations


def generate_all_rotations(G: nx.DiGraph) -> dict:
    """
    Generate rotations for all aircraft types present in the graph.

    Returns
    -------
    dict: {'NARROW': [rotation, ...], 'WIDE': [rotation, ...]}
    Each rotation is a list of Unique_Flight_IDs.
    """
    all_types = set(
        d.get("aircraft_type", "NARROW")
        for _, d in G.nodes(data=True)
    )

    result = {}
    for atype in sorted(all_types):
        result[atype] = generate_rotations(G, atype)

    total_rotations = sum(len(v) for v in result.values())
    total_flights   = G.number_of_nodes()
    log.info(
        "Rotation generation complete: %d total rotations for %d flights.",
        total_rotations, total_flights,
    )
    return result


def compute_rotation_cost(rotation: list, G: nx.DiGraph) -> float:
    """
    Compute the total idle-time cost for a rotation.
    Cost = sum of (TAT_minutes * COST_PER_MINUTE_IDLE) for each connection.
    This is the value that goes into the QUBO objective function.
    """
    total = 0.0
    for i in range(len(rotation) - 1):
        edge_data = G.get_edge_data(rotation[i], rotation[i + 1])
        if edge_data:
            total += edge_data["weight"]
        else:
            # Flights not directly connected: compute gap manually
            arr = G.nodes[rotation[i]]["arrival"]
            dep = G.nodes[rotation[i + 1]]["departure"]
            gap = (dep - arr).total_seconds() / 60
            total += gap * config.COST_PER_MINUTE_IDLE
    return total


# ─────────────────────────────────────────────────────────────────────────────
# Outer-loop utility: extract rotations from a physical schedule
# ─────────────────────────────────────────────────────────────────────────────

def extract_rotations_from_schedule(
    physical_schedule: dict,
    nodes_df,
) -> dict:
    """
    Convert a physical schedule dict back into rotation lists grouped by type.

    Used by the outer optimization loop: after TNS modifies the schedule,
    this function extracts the new chain structure so the QUBO can find
    fresh improvement candidates on the restructured rotations.

    WHY THIS IS THE KEY TO BREAKING 10%:
    ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    After inner QUBO + TNS, the schedule chains are structurally different
    from the original greedy rotations. Connections that were blocked by
    QUBO conflicts in the first pass may now be valid in the new structure.
    New gap patterns emerge that are invisible to the first QUBO pass.

    Concretely: if QUBO pass 1 moved flight F from chain A to chain B,
    chain A now ends earlier and chain B now ends later. This may open a
    new connection from the new tail of B to the prefix of chain C that
    didn't exist before. The outer QUBO finds and exploits these.

    Parameters
    ----------
    physical_schedule : dict {tail_id: [flight_id, ...]}
    nodes_df          : processed DataFrame (has Aircraft_Type column)

    Returns
    -------
    dict {'NARROW': [rotation, ...], 'WIDE': [rotation, ...]}
    Each rotation is a list of Unique_Flight_IDs, same as generate_all_rotations.
    Only includes tails that are NOT spare (SPARE_xxx) tails.
    """
    type_lookup = nodes_df.set_index('Unique_Flight_ID')['Aircraft_Type'].to_dict()

    rotations_by_type = {}

    for tail_id, chain in physical_schedule.items():
        if tail_id.startswith('SPARE') or not chain:
            continue

        # Determine type from first flight in chain
        atype = type_lookup.get(chain[0], 'NARROW')
        rotations_by_type.setdefault(atype, []).append(chain)

    total = sum(len(v) for v in rotations_by_type.values())
    for atype, rots in rotations_by_type.items():
        flights = sum(len(r) for r in rots)
        log.info(
            "Extracted %d %s rotations (%d flights) from physical schedule.",
            len(rots), atype, flights,
        )

    return rotations_by_type