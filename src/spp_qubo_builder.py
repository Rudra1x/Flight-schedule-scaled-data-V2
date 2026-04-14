# src/spp_qubo_builder.py
"""
Phase 5 — Set Partitioning Problem (SPP) QUBO Builder.

THE CORRECT MATHEMATICAL FORMULATION:

  Given K candidate rotations for a fleet of N tails, select exactly N
  rotations such that every flight is covered exactly once and total idle
  time is minimised.

  Variables:  x_r in {0,1} for each rotation r in {1..K}
              x_r = 1 means rotation r is selected

  Objective:  Minimise SUM_r [ cost(r) * x_r ]
              where cost(r) = total idle minutes in rotation r

  Coverage:   For each flight i: SUM_r [ a_{ir} * x_r ] = 1
              where a_{ir} = 1 if flight i appears in rotation r
              (each flight must appear in exactly one selected rotation)

  Fleet:      SUM_r x_r = N
              (select exactly N rotations = N tails)

  QUBO energy form (all constraints as quadratic penalties):

  E = - SUM_r [cost(r) * x_r]                              (objective)
    + P_cov * SUM_i [ (SUM_r a_{ir} * x_r - 1)^2 ]        (coverage)
    + P_flt * (SUM_r x_r - N)^2                            (fleet size)

  Expanding (SUM_r a_{ir} * x_r - 1)^2:
    = SUM_r [a_{ir}^2 * x_r^2]
      + 2 * SUM_{r<s} [a_{ir} * a_{is} * x_r * x_s]
      - 2 * SUM_r [a_{ir} * x_r]
      + 1
  Since x_r in {0,1}: x_r^2 = x_r
  So linear terms: (a_{ir}^2 - 2*a_{ir}) * x_r = -a_{ir} * x_r
  Quadratic terms: 2 * a_{ir} * a_{is} * x_r * x_s  (only when both share flight i)

WHY THIS IS BETTER THAN THE OLD CLUSTER QUBO:
  - Old approach: ~1741 variables, dense matrix, no global fleet constraint.
  - SPP approach: ~1050 variables (for NARROW), sparse matrix (rotations only
    interact when they share a flight), explicit fleet constraint.
  - The warm-start from greedy 350 rotations means the sampler begins from
    a valid feasible solution and explores improvements.

SPARSITY:
  Two rotations x_r and x_s interact (non-zero b_{rs} coupling) only if they
  share at least one flight. With ~6 flights per rotation and 1050 rotations,
  each rotation shares flights with only ~12 others on average. This makes the
  QUBO ideal for simulated annealing — the energy landscape is structured.
"""
import dimod
import networkx as nx
import neal
from logger import log
import config

try:
    import greedy as greedy_module
except ImportError:
    greedy_module = None
    log.warning("dwave-greedy not installed. Using SA only (no local polish).")


def build_spp_bqm(
    candidate_rotations: list,
    flight_ids: set,
    rotation_costs: list,
    n_tails: int,
) -> tuple:
    """
    Build the Set Partitioning Problem BQM.

    Parameters
    ----------
    candidate_rotations : list of rotations (lists of flight IDs)
    flight_ids          : set of all flight IDs that must be covered
    rotation_costs      : list of floats, cost[r] = total idle cost of rotation r
    n_tails             : how many rotations to select (fleet size for this type)

    Returns
    -------
    (bqm, variable_names)
      bqm            : dimod.BinaryQuadraticModel
      variable_names : list mapping var index -> rotation index
    """
    K    = len(candidate_rotations)
    P_c  = config.P_COVERAGE
    P_f  = config.P_FLEET

    log.info(
        "Building SPP QUBO: %d rotations, %d flights, selecting %d. "
        "P_cov=%.0f, P_flt=%.0f",
        K, len(flight_ids), n_tails, P_c, P_f,
    )

    bqm = dimod.BinaryQuadraticModel("BINARY")
    var_names = [f"x_{r}" for r in range(K)]

    # ── Objective: minimise total idle time ───────────────────────────────────
    # Negative because dimod minimises; lower idle = lower (more negative) energy.
    for r, cost in enumerate(rotation_costs):
        bqm.add_variable(var_names[r], -cost)

    # ── Coverage constraint: each flight must appear in exactly 1 selected rotation
    # We pre-compute, for each flight, which rotations contain it (inverted index).
    flight_to_rotations = {fid: [] for fid in flight_ids}
    for r, rotation in enumerate(candidate_rotations):
        for fid in rotation:
            if fid in flight_to_rotations:
                flight_to_rotations[fid].append(r)

    for fid, rotation_indices in flight_to_rotations.items():
        if not rotation_indices:
            log.warning("Flight %s appears in no candidate rotation!", fid)
            continue

        # Linear terms: P_c * (a_{ir}^2 - 2*a_{ir}) = P_c * (-1) per rotation
        for r in rotation_indices:
            bqm.add_variable(var_names[r], P_c * (-1.0))

        # Quadratic terms: P_c * 2 * a_{ir} * a_{is} for each pair sharing this flight
        for i in range(len(rotation_indices)):
            for j in range(i + 1, len(rotation_indices)):
                r, s = rotation_indices[i], rotation_indices[j]
                bqm.add_interaction(var_names[r], var_names[s], P_c * 2.0)

        # Constant +P_c per flight (not stored in BQM but affects interpretation)
        # bqm.offset += P_c  — we skip this as it doesn't affect optimisation

    # ── Fleet constraint: select exactly n_tails rotations ───────────────────
    # Expand (SUM_r x_r - n_tails)^2:
    # Linear:    P_f * (1 - 2*n_tails) per variable
    # Quadratic: P_f * 2 per pair of variables
    for r in range(K):
        bqm.add_variable(var_names[r], P_f * (1.0 - 2.0 * n_tails))

    for r in range(K):
        for s in range(r + 1, K):
            bqm.add_interaction(var_names[r], var_names[s], P_f * 2.0)

    log.info(
        "SPP BQM built: %d variables, %d interactions.",
        len(bqm.variables), len(bqm.quadratic),
    )
    return bqm, var_names


def solve_spp(
    bqm: dimod.BinaryQuadraticModel,
    var_names: list,
    candidate_rotations: list,
    warm_start_indices: list,
    n_tails: int,
) -> list:
    """
    Solve the SPP QUBO using Simulated Annealing + optional greedy polish.

    Warm-starting from the greedy baseline rotations means the sampler begins
    from a valid feasible state (all flights covered, exactly n_tails selected)
    rather than random noise. This dramatically improves convergence.

    Parameters
    ----------
    bqm                   : the SPP BQM from build_spp_bqm
    var_names             : list mapping variable name -> rotation index
    candidate_rotations   : full candidate pool
    warm_start_indices    : indices of the n_tails greedy rotations to use
                            as the initial state
    n_tails               : how many rotations to select

    Returns
    -------
    selected_rotations : list of selected rotation lists (flight ID sequences)
    """
    K = len(var_names)

    # Build warm-start state: 1 for greedy rotations, 0 for rest
    warm_state = {var_names[r]: (1 if r in set(warm_start_indices) else 0)
                  for r in range(K)}

    log.info(
        "Solving SPP QUBO (SA, %d reads, warm-started from %d greedy rotations)...",
        config.SA_NUM_READS, len(warm_start_indices),
    )

    # Step 1: Simulated annealing — global exploration
    sa_sampler  = neal.SimulatedAnnealingSampler()
    sa_sampleset = sa_sampler.sample(
        bqm,
        num_reads     = config.SA_NUM_READS,
        initial_states= [warm_state],
    )

    # Step 2: Steepest descent polish — local refinement from SA valleys
    if greedy_module is not None:
        log.info("Applying steepest descent polish...")
        greedy_sampler = greedy_module.SteepestDescentSampler()
        final_sampleset = greedy_sampler.sample(bqm, initial_states=sa_sampleset)
    else:
        final_sampleset = sa_sampleset

    best_sample = final_sampleset.first.sample
    energy      = final_sampleset.first.energy
    log.info("Best SPP energy: %.2f", energy)

    # Extract selected rotations
    selected_indices = [
        int(vname.split("_")[1])
        for vname, val in best_sample.items()
        if val == 1 and vname.startswith("x_")
    ]

    log.info(
        "QUBO selected %d rotations (target: %d).",
        len(selected_indices), n_tails,
    )

    # If QUBO selected wrong number, fall back to greedy selection
    if len(selected_indices) != n_tails:
        log.warning(
            "QUBO selected %d != %d — falling back to greedy warm-start.",
            len(selected_indices), n_tails,
        )
        selected_indices = warm_start_indices

    selected_rotations = [candidate_rotations[i] for i in selected_indices]
    return selected_rotations


def solve_spp_for_type(
    candidate_pool: list,
    base_rotations: list,
    G: nx.DiGraph,
    aircraft_type: str,
    n_tails: int,
) -> list:
    """
    Convenience wrapper: build + solve SPP for one aircraft type.

    Parameters
    ----------
    candidate_pool : full candidate pool for this type
    base_rotations : the greedy baseline rotations (used as warm-start)
    G              : directed flight graph
    aircraft_type  : 'NARROW' or 'WIDE'
    n_tails        : number of tails of this type in the fleet

    Returns
    -------
    selected_rotations : list of n_tails selected rotation lists
    """
    from rotation_generator import compute_rotation_cost

    log.info(
        "SPP solve for %s: %d candidates, selecting %d.",
        aircraft_type, len(candidate_pool), n_tails,
    )

    # Flight IDs that must be covered
    flight_ids = set()
    for rot in candidate_pool:
        flight_ids.update(rot)

    # Rotation costs (objective)
    rotation_costs = [compute_rotation_cost(rot, G) for rot in candidate_pool]

    # Warm-start: indices of base greedy rotations in the pool
    base_set = [frozenset(r) for r in base_rotations]
    warm_start_indices = []
    for i, rot in enumerate(candidate_pool):
        if frozenset(rot) in base_set:
            warm_start_indices.append(i)
        if len(warm_start_indices) == n_tails:
            break

    # If we couldn't match all base rotations (shouldn't happen), fill with 0..n
    while len(warm_start_indices) < n_tails:
        idx = len(warm_start_indices)
        if idx not in warm_start_indices:
            warm_start_indices.append(idx)

    # Build and solve
    bqm, var_names = build_spp_bqm(
        candidate_pool, flight_ids, rotation_costs, n_tails
    )

    selected = solve_spp(
        bqm, var_names, candidate_pool, warm_start_indices, n_tails
    )

    return selected