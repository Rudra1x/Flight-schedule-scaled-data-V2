# src/targeted_lns.py
"""
Targeted Neighborhood Search — v2 (Three Move Types).

WHAT CHANGED FROM v1:
━━━━━━━━━━━━━━━━━━━━
v1 had two move types:
  Move 1: Suffix swap (fast, O(N×K))
  Move 2: Single-flight relocation (thorough)

v2 adds:
  Move 3: Segment swap — exchange a block of consecutive flights
           between two same-type tails when it reduces combined idle.
           This captures improvements that neither suffix-swap nor
           single-flight relocation can find, because the optimal move
           involves reshuffling multiple flights simultaneously.

CONVERGENCE IMPROVEMENT:
  v1 was capped at 50 iterations but still finding 2 improvements/iteration.
  v2 config sets LNS_ITERATIONS=100 and LNS_MIN_GAP_MINS=35 (matching QUBO).
  The TNS will naturally converge faster after the QUBO pre-optimises the
  rotation structure, but we give it enough headroom to fully converge.

TYPE SAFETY:
  All three move types include explicit type guards before any modification.
  A NARROW tail cannot receive a WIDE flight suffix under any path.
"""

import copy
from logger import log
import config


# ─────────────────────────────────────────────────────────────────────────────
# Utilities
# ─────────────────────────────────────────────────────────────────────────────

def _build_lookup(nodes_df) -> dict:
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


def _idle(chain: list, lookup: dict) -> float:
    total = 0.0
    for i in range(len(chain) - 1):
        arr = lookup[chain[i]]["arr"]
        dep = lookup[chain[i + 1]]["dep"]
        total += (dep - arr).total_seconds() / 60
    return total


def _valid_connection(f_from: dict, f_to: dict, min_tat: float) -> bool:
    if f_from["to"] != f_to["from"]:
        return False
    return (f_to["dep"] - f_from["arr"]).total_seconds() / 60 >= min_tat


def _chain_type(chain: list, lookup: dict) -> str:
    return lookup.get(chain[0], {}).get("type", "NARROW") if chain else "NARROW"


# ─────────────────────────────────────────────────────────────────────────────
# Move 1: Suffix Swap
# ─────────────────────────────────────────────────────────────────────────────

def move_suffix_swap(
    schedule: dict, lookup: dict,
    min_tat: float, min_gap: float,
) -> tuple:
    """
    For each large gap on tail A between A[k] and A[k+1]:
    find a tail B whose last flight can connect to A[k+1] with a tighter TAT.
    Swap: tail B inherits A[k+1:], tail A ends at A[k].
    Type guard: B must be same type as the flights in A[k+1:].
    Returns (schedule, moves_applied).
    """
    ranked = sorted(schedule.keys(), key=lambda t: _idle(schedule[t], lookup), reverse=True)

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
                continue

            for tail_b in ranked:
                if tail_b == tail_a:
                    continue
                chain_b = schedule[tail_b]
                if not chain_b:
                    continue
                if _chain_type(chain_b, lookup) != atype:
                    continue

                fb_last = lookup[chain_b[-1]]
                if not _valid_connection(fb_last, fa1, min_tat):
                    continue
                if (fa1["dep"] - fb_last["arr"]).total_seconds() / 60 >= gap_a:
                    continue

                new_b = chain_b + chain_a[k + 1:]
                if not all(
                    _valid_connection(lookup[new_b[i]], lookup[new_b[i + 1]], min_tat)
                    for i in range(len(new_b) - 1)
                ):
                    continue

                new_a    = chain_a[:k + 1]
                old_idle = _idle(chain_a, lookup) + _idle(chain_b, lookup)
                new_idle = _idle(new_a, lookup)   + _idle(new_b, lookup)

                if new_idle < old_idle:
                    schedule[tail_a] = new_a
                    schedule[tail_b] = new_b
                    log.debug(
                        "  [SWAP] Tail %s k=%d -> Tail %s | saved %.0f min",
                        tail_a, k, tail_b, old_idle - new_idle,
                    )
                    return schedule, 1

    return schedule, 0


# ─────────────────────────────────────────────────────────────────────────────
# Move 2: Single-Flight Relocation
# ─────────────────────────────────────────────────────────────────────────────

def move_single_flight_relocation(
    schedule: dict, lookup: dict, min_tat: float,
) -> tuple:
    """
    Try relocating each flight to every position in every same-type tail.
    Apply if combined idle decreases. Returns (schedule, moves_applied).
    """
    ranked = sorted(schedule.keys(), key=lambda t: _idle(schedule[t], lookup), reverse=True)

    for tail_a in ranked:
        chain_a = schedule[tail_a]
        if len(chain_a) < 2:
            continue
        atype = _chain_type(chain_a, lookup)

        for fi in range(len(chain_a)):
            fid   = chain_a[fi]
            f_obj = lookup[fid]

            chain_without = chain_a[:fi] + chain_a[fi + 1:]

            # Verify removal doesn't break chain_a continuity
            if fi > 0 and fi < len(chain_a) - 1:
                if not _valid_connection(lookup[chain_a[fi - 1]], lookup[chain_a[fi + 1]], min_tat):
                    continue

            old_idle_a = _idle(chain_a, lookup)

            for tail_b in ranked:
                if tail_b == tail_a:
                    continue
                chain_b = schedule[tail_b]
                if _chain_type(chain_b, lookup) != atype:
                    continue

                for pos in range(len(chain_b) + 1):
                    if pos > 0:
                        if not _valid_connection(lookup[chain_b[pos - 1]], f_obj, min_tat):
                            continue
                    if pos < len(chain_b):
                        if not _valid_connection(f_obj, lookup[chain_b[pos]], min_tat):
                            continue

                    new_b    = chain_b[:pos] + [fid] + chain_b[pos:]
                    old_idle = old_idle_a + _idle(chain_b, lookup)
                    new_idle = _idle(chain_without, lookup) + _idle(new_b, lookup)

                    if new_idle < old_idle:
                        schedule[tail_a] = chain_without
                        schedule[tail_b] = new_b
                        log.debug(
                            "  [RELOC] %s: %s -> Tail %s pos %d | saved %.0f min",
                            tail_a, fid, tail_b, pos, old_idle - new_idle,
                        )
                        return schedule, 1

    return schedule, 0


# ─────────────────────────────────────────────────────────────────────────────
# Move 3: Segment Swap (NEW in v2)
# ─────────────────────────────────────────────────────────────────────────────

def move_segment_swap(
    schedule: dict, lookup: dict, min_tat: float,
) -> tuple:
    """
    Exchange a block of consecutive flights between two same-type tails.

    For tails A and B:
      Segment SA = A[i:j]  (consecutive slice)
      Segment SB = B[p:q]  (consecutive slice of same length)

    Swap is valid when:
      • A[i-1] → SB[0] is a valid connection (or i=0, B prefix connects)
      • SB[-1] → A[j]  is a valid connection (or j=len(A), doesn't matter)
      • B[p-1] → SA[0] is a valid connection (or p=0)
      • SA[-1] → B[q]  is a valid connection (or q=len(B))
      • Both tails are same aircraft type
      • Combined idle decreases

    This captures cases where two rotations have a "crossing" structure —
    flights that would be more efficient on the other tail — that neither
    suffix-swap nor single-flight relocation can resolve in one move.

    We limit segment length to 3 flights for tractability (O(N²K²×len³)).
    """
    ranked = sorted(schedule.keys(), key=lambda t: _idle(schedule[t], lookup), reverse=True)
    MAX_SEG_LEN = 3

    for idx_a, tail_a in enumerate(ranked):
        chain_a = schedule[tail_a]
        if len(chain_a) < 2:
            continue
        atype = _chain_type(chain_a, lookup)

        for tail_b in ranked[idx_a + 1:]:
            chain_b = schedule[tail_b]
            if not chain_b or _chain_type(chain_b, lookup) != atype:
                continue

            old_idle = _idle(chain_a, lookup) + _idle(chain_b, lookup)

            # Try all segment pairs of length 1..MAX_SEG_LEN
            for seg_len in range(1, MAX_SEG_LEN + 1):
                for i in range(len(chain_a) - seg_len + 1):
                    sa = chain_a[i:i + seg_len]
                    for p in range(len(chain_b) - seg_len + 1):
                        sb = chain_b[p:p + seg_len]

                        # Build candidate new chains after swap
                        new_a = chain_a[:i] + sb + chain_a[i + seg_len:]
                        new_b = chain_b[:p] + sa + chain_b[p + seg_len:]

                        # Validate new_a continuity
                        a_valid = all(
                            _valid_connection(lookup[new_a[x]], lookup[new_a[x + 1]], min_tat)
                            for x in range(len(new_a) - 1)
                        )
                        if not a_valid:
                            continue

                        # Validate new_b continuity
                        b_valid = all(
                            _valid_connection(lookup[new_b[x]], lookup[new_b[x + 1]], min_tat)
                            for x in range(len(new_b) - 1)
                        )
                        if not b_valid:
                            continue

                        new_idle = _idle(new_a, lookup) + _idle(new_b, lookup)
                        if new_idle < old_idle:
                            schedule[tail_a] = new_a
                            schedule[tail_b] = new_b
                            log.debug(
                                "  [SEG_SWAP] %s[%d:%d] <-> %s[%d:%d] | saved %.0f min",
                                tail_a, i, i + seg_len,
                                tail_b, p, p + seg_len,
                                old_idle - new_idle,
                            )
                            return schedule, 1

    return schedule, 0


# ─────────────────────────────────────────────────────────────────────────────
# Main TNS Orchestrator
# ─────────────────────────────────────────────────────────────────────────────

def run_targeted_lns(
    physical_schedule: dict,
    nodes_df,
    iterations: int = None,
    min_gap_mins: float = None,
) -> dict:
    """
    Run the full Targeted Neighborhood Search.

    v2 Pass Order (per iteration):
      1. Suffix swap       — fastest, catches big gaps immediately
      2. Single relocation — catches isolated flight improvements
      3. Segment swap      — catches multi-flight structural improvements

    Each iteration applies ONE move from each type (first improving).
    Stops when all three move types find nothing in the same iteration,
    or when max iterations reached.

    LNS_ITERATIONS=100 and LNS_MIN_GAP_MINS=35 in config give the TNS
    room to fully converge (was stopping prematurely at 50 iterations).
    """
    if iterations   is None: iterations   = config.LNS_ITERATIONS
    if min_gap_mins is None: min_gap_mins = config.LNS_MIN_GAP_MINS
    min_tat = config.MIN_TAT_MINUTES

    log.info(
        "Targeted LNS v2. Iterations: %d | Min gap: %d min | "
        "Move types: suffix-swap, relocation, segment-swap",
        iterations, min_gap_mins,
    )

    log.info("Building flight lookup index...")
    lookup = _build_lookup(nodes_df)

    schedule     = copy.deepcopy(physical_schedule)
    initial_idle = sum(_idle(c, lookup) for c in schedule.values())
    log.info("Initial idle: %.0f min (%.1f hrs)", initial_idle, initial_idle / 60)

    for iteration in range(iterations):
        m_total = 0

        schedule, m1 = move_suffix_swap(schedule, lookup, min_tat, min_gap_mins)
        m_total += m1

        schedule, m2 = move_single_flight_relocation(schedule, lookup, min_tat)
        m_total += m2

        schedule, m3 = move_segment_swap(schedule, lookup, min_tat)
        m_total += m3

        current_idle = sum(_idle(c, lookup) for c in schedule.values())
        log.info(
            "Iteration %d: %d moves (swap=%d, reloc=%d, seg=%d) | "
            "idle: %.0f min (%.1f hrs)",
            iteration + 1, m_total, m1, m2, m3,
            current_idle, current_idle / 60,
        )

        if m_total == 0:
            log.info("TNS converged at iteration %d.", iteration + 1)
            break

    final_idle = sum(_idle(c, lookup) for c in schedule.values())
    log.info(
        "TNS complete: %.0f → %.0f min (saved %.0f min = %.1f hrs).",
        initial_idle, final_idle,
        initial_idle - final_idle,
        (initial_idle - final_idle) / 60,
    )
    return schedule