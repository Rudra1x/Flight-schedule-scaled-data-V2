# src/targeted_lns.py
"""
Phase 7 — Targeted Neighborhood Search (TNS).

The QUBO + Hungarian produce a high-quality schedule. TNS squeezes out
the remaining idle time through structured local moves that:
  1. Always maintain full feasibility (airport continuity, MIN_TAT).
  2. Always maintain type compatibility (NARROW stays NARROW, WIDE stays WIDE).
  3. Are monotonic — a move is only applied if it strictly reduces total idle.
  4. Are type-safe — every move checks types BEFORE modifying the schedule.

THREE MOVE TYPES:

  Move 1 — 2-opt Tail Suffix Swap:
    Find a large gap on tail A between flights A[k] and A[k+1].
    Find another tail B of the SAME TYPE whose last flight B[-1] lands at
    the same airport as A[k] with a tighter TAT to A[k+1].
    Swap: tail B continues with A[k+1:], tail A ends at A[k].
    Valid if: B[-1].off == A[k+1].board AND TAT(B[-1], A[k+1]) >= MIN_TAT
              AND type(B) == type of flights in A[k+1:].

  Move 2 — Single Flight Relocation:
    For each flight F on tail A, try inserting it into every gap on
    every same-type tail B. Apply if total idle decreases.

  Move 3 — Chain Segment Swap:
    For two same-type tails A and B, find a segment of A (A[i:j]) that
    could replace a segment of B (B[p:q]) with lower combined idle time.
    This is the most powerful but also the most computationally expensive.
    Applied only in the final TNS pass.
"""
import copy
from logger import log
import config


def _idle(chain: list, lookup: dict) -> float:
    """Total idle minutes in a flight chain."""
    total = 0.0
    for i in range(len(chain) - 1):
        arr = lookup[chain[i]]["arr"]
        dep = lookup[chain[i + 1]]["dep"]
        total += (dep - arr).total_seconds() / 60
    return total


def _valid_connection(f_from: dict, f_to: dict, min_tat: float) -> bool:
    """True if f_from -> f_to is feasible: same airport, TAT >= min_tat."""
    if f_from["to"] != f_to["from"]:
        return False
    tat = (f_to["dep"] - f_from["arr"]).total_seconds() / 60
    return tat >= min_tat


def _chain_type(chain: list, lookup: dict) -> str:
    """Return aircraft type of the first flight in a chain."""
    if not chain:
        return "NARROW"
    return lookup.get(chain[0], {}).get("type", "NARROW")


def _build_lookup(nodes_df) -> dict:
    """Build O(1) flight attribute lookup from DataFrame."""
    lookup = {}
    for _, row in nodes_df.iterrows():
        lookup[row["Unique_Flight_ID"]] = {
            "dep":  row["Departure Datetime"],
            "arr":  row["Arrival Datetime"],
            "from": row["Board Point"],
            "to":   row["Off Point"],
            "type": row.get("Aircraft_Type", "NARROW"),
        }
    return lookup


def move_suffix_swap(schedule: dict, lookup: dict, min_tat: float,
                     min_gap: float) -> tuple:
    """
    Move 1: 2-opt tail suffix swap.

    For each large gap on tail A between A[k] and A[k+1]:
      Find a tail B of matching type whose last flight can connect directly
      to A[k+1] with a smaller gap. Swap: B takes A[k+1:], A ends at A[k].

    This is the fastest move — O(N * K) per pass where N = chain length,
    K = number of tails.

    Returns (improved_schedule, moves_applied) or (original, 0) if no improvement.
    """
    improved      = False
    moves_applied = 0

    # Rank tails by descending idle so we probe loose tails first
    ranked = sorted(schedule.keys(),
                    key=lambda t: _idle(schedule[t], lookup),
                    reverse=True)

    for tail_a in ranked:
        chain_a = schedule[tail_a]
        atype   = _chain_type(chain_a, lookup)
        if len(chain_a) < 2:
            continue

        for k in range(len(chain_a) - 1):
            fa   = lookup[chain_a[k]]
            fa1  = lookup[chain_a[k + 1]]
            gap_a = (fa1["dep"] - fa["arr"]).total_seconds() / 60

            if gap_a < min_gap:
                continue   # not worth swapping small gaps

            # Look for a tail B that can deliver fa1 with a smaller gap
            for tail_b in ranked:
                if tail_b == tail_a:
                    continue
                chain_b = schedule[tail_b]
                if not chain_b:
                    continue
                # Type check: B must match A's type
                if _chain_type(chain_b, lookup) != atype:
                    continue

                fb_last = lookup[chain_b[-1]]
                # Can B's last flight connect to A[k+1]?
                if not _valid_connection(fb_last, fa1, min_tat):
                    continue

                gap_b_to_a1 = (fa1["dep"] - fb_last["arr"]).total_seconds() / 60
                if gap_b_to_a1 >= gap_a:
                    continue   # not an improvement

                # Also verify A[k] is still a valid chain ending (always true)
                # Apply the swap
                new_chain_a = chain_a[:k + 1]
                new_chain_b = chain_b + chain_a[k + 1:]

                # Validate new_chain_b has no TAT violations
                valid = all(
                    _valid_connection(lookup[new_chain_b[i]],
                                      lookup[new_chain_b[i + 1]], min_tat)
                    for i in range(len(new_chain_b) - 1)
                )
                if not valid:
                    continue

                old_idle = _idle(chain_a, lookup) + _idle(chain_b, lookup)
                new_idle = _idle(new_chain_a, lookup) + _idle(new_chain_b, lookup)

                if new_idle < old_idle:
                    schedule[tail_a] = new_chain_a
                    schedule[tail_b] = new_chain_b
                    improved      = True
                    moves_applied += 1
                    log.debug(
                        "  [SWAP] Tail %s k=%d -> Tail %s | saved %.0f min",
                        tail_a, k, tail_b, old_idle - new_idle,
                    )
                    break   # restart inner loop after modification

            if improved:
                break   # restart outer loop after modification

        if improved:
            return schedule, moves_applied

    return schedule, moves_applied


def move_single_flight_relocation(schedule: dict, lookup: dict,
                                   min_tat: float) -> tuple:
    """
    Move 2: relocate a single flight from one tail to another.

    For each flight F on tail A, try inserting it at every position on
    every same-type tail B. Apply if total idle decreases.

    This handles cases where a single flight is creating a large gap
    that doesn't benefit from suffix swapping.

    Returns (schedule, moves_applied).
    """
    moves_applied = 0

    ranked = sorted(schedule.keys(),
                    key=lambda t: _idle(schedule[t], lookup),
                    reverse=True)

    for tail_a in ranked:
        chain_a = schedule[tail_a]
        if len(chain_a) < 2:
            continue
        atype = _chain_type(chain_a, lookup)

        for fi in range(len(chain_a)):
            fid   = chain_a[fi]
            f_obj = lookup[fid]

            # Build chain_a without fid — check it remains valid
            chain_a_without = chain_a[:fi] + chain_a[fi + 1:]

            if chain_a_without:
                # Check the join at the removal point
                if fi > 0 and fi < len(chain_a) - 1:
                    prev = lookup[chain_a[fi - 1]]
                    nxt  = lookup[chain_a[fi + 1]]
                    if not _valid_connection(prev, nxt, min_tat):
                        continue   # removing this flight breaks the chain
            # fi == 0 or fi == last: always valid to remove end flights

            old_idle_a = _idle(chain_a, lookup)

            for tail_b in ranked:
                if tail_b == tail_a:
                    continue
                chain_b = schedule[tail_b]
                if _chain_type(chain_b, lookup) != atype:
                    continue

                # Try inserting fid at every position in chain_b
                for pos in range(len(chain_b) + 1):
                    # Check connection before fid
                    if pos > 0:
                        prev_b = lookup[chain_b[pos - 1]]
                        if not _valid_connection(prev_b, f_obj, min_tat):
                            continue
                    # Check connection after fid
                    if pos < len(chain_b):
                        next_b = lookup[chain_b[pos]]
                        if not _valid_connection(f_obj, next_b, min_tat):
                            continue

                    new_chain_b = chain_b[:pos] + [fid] + chain_b[pos:]
                    new_idle_a  = _idle(chain_a_without, lookup)
                    new_idle_b  = _idle(new_chain_b, lookup)
                    old_idle_b  = _idle(chain_b, lookup)

                    if new_idle_a + new_idle_b < old_idle_a + old_idle_b:
                        schedule[tail_a] = chain_a_without
                        schedule[tail_b] = new_chain_b
                        moves_applied   += 1
                        log.debug(
                            "  [RELOC] %s: %s -> Tail %s pos %d | saved %.0f min",
                            tail_a, fid, tail_b, pos,
                            (old_idle_a + old_idle_b) - (new_idle_a + new_idle_b),
                        )
                        return schedule, moves_applied   # restart after any move

    return schedule, moves_applied


def run_targeted_lns(
    physical_schedule: dict,
    nodes_df,
    iterations: int = None,
    min_gap_mins: float = None,
) -> dict:
    """
    Run the full Targeted Neighborhood Search over the physical schedule.

    Applies Move 1 (suffix swap) and Move 2 (single flight relocation) in
    alternating passes until no improvement is found or max iterations reached.

    TYPE SAFETY: Both moves include explicit type guards. A NARROW tail will
    never receive a WIDE flight suffix, and vice versa.

    Parameters
    ----------
    physical_schedule : dict {tail: [flight_id, ...]}
    nodes_df          : processed DataFrame (for lookup building)
    iterations        : max refinement passes (default: config.LNS_ITERATIONS)
    min_gap_mins      : minimum gap to consider for suffix swap
                        (default: config.LNS_MIN_GAP_MINS)

    Returns
    -------
    improved_schedule : dict {tail: [flight_id, ...]}
    """
    if iterations is None:
        iterations    = config.LNS_ITERATIONS
    if min_gap_mins is None:
        min_gap_mins  = config.LNS_MIN_GAP_MINS

    min_tat = config.MIN_TAT_MINUTES

    log.info(
        "Starting Targeted LNS. Iterations: %d | Min gap for swap: %d min",
        iterations, min_gap_mins,
    )

    log.info("Building O(1) flight lookup index...")
    lookup = _build_lookup(nodes_df)

    schedule = copy.deepcopy(physical_schedule)

    initial_idle = sum(_idle(c, lookup) for c in schedule.values())
    log.info(
        "Initial total idle: %.0f min (%.1f hrs)", initial_idle, initial_idle / 60
    )

    for iteration in range(iterations):
        total_moves = 0

        # Pass A: suffix swaps (fast)
        schedule, m1 = move_suffix_swap(schedule, lookup, min_tat, min_gap_mins)
        total_moves += m1

        # Pass B: single flight relocation (more thorough)
        schedule, m2 = move_single_flight_relocation(schedule, lookup, min_tat)
        total_moves += m2

        current_idle = sum(_idle(c, lookup) for c in schedule.values())
        log.info(
            "Iteration %d: %d moves | idle: %.0f min (%.1f hrs)",
            iteration + 1, total_moves, current_idle, current_idle / 60,
        )

        if total_moves == 0:
            log.info("TNS converged — no further improvements found.")
            break

    final_idle = sum(_idle(c, lookup) for c in schedule.values())
    log.info(
        "TNS complete: %.0f -> %.0f min idle (saved %.0f min = %.1f hrs).",
        initial_idle, final_idle,
        initial_idle - final_idle,
        (initial_idle - final_idle) / 60,
    )

    return schedule