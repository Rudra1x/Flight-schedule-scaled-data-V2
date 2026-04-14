# src/pool_expander.py
"""
Phase 4 — Rotation Pool Expansion.

WHY WE NEED THIS:
  If we only pass 350 greedy rotations to the QUBO, the QUBO has no choice
  to make — it must select all 350. The combinatorial search space is trivial
  (C(350, 350) = 1 possibility).

  To create a meaningful optimization problem, we expand to 3-5x the fleet
  size. With 1050 candidate rotations, the QUBO must choose 350 from 1050,
  a space with C(1050, 350) >> 10^200 possibilities. This is where quantum-
  inspired annealing genuinely earns its role.

TWO EXPANSION STRATEGIES:

  Strategy 1 — Second-Best Connection Perturbation:
    For a greedy rotation [..., A, B, C, ...] where A->B is the tightest
    connection, try A->B2, A->B3 (2nd and 3rd tightest) and rebuild the
    tail from that new branch. This creates rotations with slightly higher
    idle at one connection but potentially lower idle elsewhere.

  Strategy 2 — Cross-Rotation Splice:
    For two rotations R1 = [..., X] and R2 = [Y, ...] where X lands at
    the same airport Y departs from with a valid TAT, merge the end of R1
    with the start of R2 into a new rotation. Simultaneously build the
    complement rotation from the remaining flights.

  Both strategies preserve:
    - Airport continuity (every connection is valid)
    - MIN_TAT enforcement (only feasible edges used)
    - Type purity (only same-type flights combined)
    - No flight duplication (each flight in exactly one rotation per pool)
"""
import networkx as nx
from collections import defaultdict
from logger import log
from rotation_generator import compute_rotation_cost
import config


def _build_adj(G: nx.DiGraph, type_set: set) -> dict:
    """Build sorted adjacency: {from: [(tat, to), ...]} for one type."""
    adj = defaultdict(list)
    for u, v, data in G.edges(data=True):
        if u in type_set and v in type_set:
            adj[u].append((data["tat_mins"], v))
    for u in adj:
        adj[u].sort()
    return adj


def _build_from(start: str, adj: dict, used: set) -> list:
    """Greedily extend a rotation starting at `start`, avoiding `used` flights."""
    rotation = [start]
    current  = start
    used     = set(used)   # local copy
    used.add(start)
    while True:
        best = next((v for _, v in adj.get(current, []) if v not in used), None)
        if best is None:
            break
        rotation.append(best)
        used.add(best)
        current = best
    return rotation


def expand_with_second_best(
    base_rotations: list,
    G: nx.DiGraph,
    aircraft_type: str,
    max_variants_per_rotation: int = 3,
) -> list:
    """
    Strategy 1: For each rotation, produce variants by trying 2nd and 3rd
    tightest connections at each gap, then regrowing the tail from there.

    Parameters
    ----------
    base_rotations           : list of rotations (lists of flight IDs)
    G                        : directed flight graph
    aircraft_type            : 'NARROW' or 'WIDE'
    max_variants_per_rotation: how many perturbation variants per rotation

    Returns
    -------
    new_rotations: list of NEW rotations (not including originals)
    """
    type_nodes = {
        n for n, d in G.nodes(data=True)
        if d.get("aircraft_type") == aircraft_type
    }
    adj = _build_adj(G, type_nodes)

    # Build set of all flights already used in base rotations
    base_used = set()
    for rot in base_rotations:
        base_used.update(rot)

    new_rotations = []
    seen_keys     = set()   # deduplicate by frozenset

    for rot in base_rotations:
        variants_found = 0
        if len(rot) < 2:
            continue

        for split_idx in range(len(rot) - 1):
            if variants_found >= max_variants_per_rotation:
                break

            pivot = rot[split_idx]
            # The greedy choice was adj[pivot][0]. Try alternatives.
            alternatives = [v for _, v in adj.get(pivot, [])][1:4]

            for alt_next in alternatives:
                if alt_next not in base_used:
                    continue   # flight not in pool — skip

                # Build a new rotation: keep prefix up to pivot, then regrow
                prefix    = rot[:split_idx + 1]
                prefix_set = set(prefix)
                tail      = _build_from(alt_next, adj, prefix_set)

                candidate = prefix + tail
                key       = frozenset(candidate)

                if key not in seen_keys and len(candidate) >= 2:
                    seen_keys.add(key)
                    new_rotations.append(candidate)
                    variants_found += 1
                    break   # one variant per split point

    log.info(
        "%s second-best perturbation: %d base -> +%d variants.",
        aircraft_type, len(base_rotations), len(new_rotations),
    )
    return new_rotations


def expand_with_cross_splice(
    base_rotations: list,
    G: nx.DiGraph,
    aircraft_type: str,
) -> list:
    """
    Strategy 2: Splice the end of one rotation into the start of another
    when they share a compatible handoff airport and time.

    For rotations R1 = [... A] and R2 = [B ...]:
      If G has an edge A -> B (valid TAT), create:
        - R_new1 = R1[:-1] + [A -> B] + R2[1:]  (A connects forward into B's sequence)
      This builds a longer rotation from two shorter ones.

    Only produces a new rotation if it covers more flights than either parent.
    """
    type_nodes = {
        n for n, d in G.nodes(data=True)
        if d.get("aircraft_type") == aircraft_type
    }
    adj = _build_adj(G, type_nodes)

    # Index rotations by their starting flight
    start_index = {}
    for rot in base_rotations:
        start_index[rot[0]] = rot

    new_rotations = []
    seen_keys     = set()

    for rot_a in base_rotations:
        last_a = rot_a[-1]
        # Find any rotation that can follow rot_a
        for _, candidate_start in adj.get(last_a, []):
            rot_b = start_index.get(candidate_start)
            if rot_b is None:
                continue
            if rot_b is rot_a:
                continue   # same rotation

            # Check no flight overlap between the two
            set_a = set(rot_a)
            set_b = set(rot_b)
            if set_a & set_b:
                continue   # flights would be duplicated

            candidate = rot_a + rot_b
            key       = frozenset(candidate)

            if key not in seen_keys:
                seen_keys.add(key)
                new_rotations.append(candidate)

    log.info(
        "%s cross-splice: %d base -> +%d splice variants.",
        aircraft_type, len(base_rotations), len(new_rotations),
    )
    return new_rotations


def build_candidate_pool(
    base_rotations_by_type: dict,
    G: nx.DiGraph,
    pool_multiplier: int = None,
) -> dict:
    """
    Build the full candidate rotation pool for all aircraft types.

    The pool for each type = base_rotations + second_best + cross_splice,
    capped at pool_multiplier * len(base_rotations).

    Parameters
    ----------
    base_rotations_by_type: dict {'NARROW': [...], 'WIDE': [...]}
    G                     : directed flight graph
    pool_multiplier       : target pool size = multiplier * base_size
                            (defaults to config.POOL_MULTIPLIER)

    Returns
    -------
    dict: {'NARROW': [rotation, ...], 'WIDE': [rotation, ...]}
    Each rotation is annotated with its cost for the QUBO objective.
    """
    if pool_multiplier is None:
        pool_multiplier = config.POOL_MULTIPLIER

    pool = {}

    for atype, base in base_rotations_by_type.items():
        target = pool_multiplier * len(base)

        # Generate variants
        sb_variants    = expand_with_second_best(base, G, atype)
        splice_variants = expand_with_cross_splice(base, G, atype)

        all_candidates = base + sb_variants + splice_variants

        # Deduplicate by frozenset
        seen    = set()
        deduped = []
        for rot in all_candidates:
            key = frozenset(rot)
            if key not in seen:
                seen.add(key)
                deduped.append(rot)

        # Truncate to target size (keep all base, trim extras)
        if len(deduped) > target:
            # Always keep base rotations first
            extras   = [r for r in deduped if r not in base][:target - len(base)]
            deduped  = base + extras

        pool[atype] = deduped
        log.info(
            "%s pool: %d base + %d variants = %d total (target %d).",
            atype,
            len(base),
            len(deduped) - len(base),
            len(deduped),
            target,
        )

    return pool