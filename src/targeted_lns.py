# =============================================================================
#  src/targeted_lns.py — Targeted Neighbourhood Search (greedy local search)
# =============================================================================
"""
Greedy local search applied to the physical schedule after Hungarian assignment.

Three move types are tried each iteration; the first improving solution found
is accepted and the iteration restarts:

  1. Suffix Swap:      tail A gives A[k+1:] to tail B when B[-1] connects
                       to A[k+1] with a tighter TAT than the current gap.
  2. Flight Relocation: move one flight from tail A to the best valid position
                       in tail B, reducing combined idle time.
  3. Segment Swap:     exchange a block of 1-3 consecutive flights between
                       two same-type tails when it reduces combined idle.

All moves are validated against graph edges (airport continuity + TAT ≥ 35 min).
TNS converges at iteration 2-3 after QUBO pre-optimises the rotation structure.
It typically adds ~170 min on top of the ~5 600 min QUBO contribution.
"""
import copy
from logger import log
import config


def _build_lookup(nodes_df) -> dict:
    lookup = {}
    for _, row in nodes_df.iterrows():
        fid = row["Unique_Flight_ID"]
        lookup[fid] = {
            "dep":  row["Departure Datetime"],
            "arr":  row["Arrival Datetime"],
            "from": row["Board Point"],
            "to":   row["Off Point"],
            "type": row.get("Aircraft_Type", "NARROW"),
        }
    return lookup


def _idle(chain, lookup):
    total = 0.0
    for i in range(len(chain) - 1):
        gap = (lookup[chain[i + 1]]["dep"] - lookup[chain[i]]["arr"]).total_seconds() / 60
        if gap > 0:
            total += gap
    return total


def _conn_ok(f1, f2, min_tat):
    if f1["to"] != f2["from"]:
        return False
    tat = (f2["dep"] - f1["arr"]).total_seconds() / 60
    return min_tat <= tat <= config.MAX_WAIT_MINUTES


def _atype(chain, lookup):
    return lookup.get(chain[0], {}).get("type", "NARROW") if chain else "NARROW"


# ── Move 1: Suffix Swap ────────────────────────────────────────────────────────
def _suffix_swap(schedule, lookup, min_tat, min_gap):
    ranked = sorted(schedule, key=lambda t: _idle(schedule[t], lookup), reverse=True)
    for ta in ranked:
        ca = schedule[ta]
        if len(ca) < 2:
            continue
        at = _atype(ca, lookup)
        for k in range(len(ca) - 1):
            fa  = lookup[ca[k]]
            fa1 = lookup[ca[k + 1]]
            gap = (fa1["dep"] - fa["arr"]).total_seconds() / 60
            if gap < min_gap:
                continue
            for tb in ranked:
                if tb == ta:
                    continue
                cb = schedule[tb]
                if not cb or _atype(cb, lookup) != at:
                    continue
                fb = lookup[cb[-1]]
                if not _conn_ok(fb, fa1, min_tat):
                    continue
                new_gap = (fa1["dep"] - fb["arr"]).total_seconds() / 60
                if new_gap >= gap:
                    continue
                new_b = cb + ca[k + 1:]
                if not all(_conn_ok(lookup[new_b[x]], lookup[new_b[x+1]], min_tat)
                           for x in range(len(new_b) - 1)):
                    continue
                new_a = ca[:k + 1]
                if (_idle(new_a, lookup) + _idle(new_b, lookup) <
                        _idle(ca, lookup) + _idle(cb, lookup)):
                    schedule[ta] = new_a
                    schedule[tb] = new_b
                    return schedule, 1
    return schedule, 0


# ── Move 2: Flight Relocation ─────────────────────────────────────────────────
def _flight_reloc(schedule, lookup, min_tat):
    ranked = sorted(schedule, key=lambda t: _idle(schedule[t], lookup), reverse=True)
    for ta in ranked:
        ca = schedule[ta]
        if len(ca) < 2:
            continue
        at = _atype(ca, lookup)
        ia_old = _idle(ca, lookup)
        for fi in range(len(ca)):
            fid = ca[fi]
            f   = lookup[fid]
            if fi == 0:
                cw = ca[1:]; ok = True
            elif fi == len(ca) - 1:
                cw = ca[:-1]; ok = True
            else:
                ok = _conn_ok(lookup[ca[fi-1]], lookup[ca[fi+1]], min_tat)
                cw = ca[:fi] + ca[fi+1:]
            if not ok:
                continue
            ia_w = _idle(cw, lookup)
            for tb in ranked:
                if tb == ta:
                    continue
                cb = schedule[tb]
                if not cb or _atype(cb, lookup) != at:
                    continue
                ib_old = _idle(cb, lookup)
                for pos in range(len(cb) + 1):
                    if pos > 0 and not _conn_ok(lookup[cb[pos-1]], f, min_tat):
                        continue
                    if pos < len(cb) and not _conn_ok(f, lookup[cb[pos]], min_tat):
                        continue
                    new_b = cb[:pos] + [fid] + cb[pos:]
                    if ia_w + _idle(new_b, lookup) < ia_old + ib_old:
                        schedule[ta] = cw
                        schedule[tb] = new_b
                        return schedule, 1
    return schedule, 0


# ── Move 3: Segment Swap ───────────────────────────────────────────────────────
def _segment_swap(schedule, lookup, min_tat):
    ranked = sorted(schedule, key=lambda t: _idle(schedule[t], lookup), reverse=True)
    MAX_SEG = 3
    for ia, ta in enumerate(ranked):
        ca = schedule[ta]
        if len(ca) < 2:
            continue
        at = _atype(ca, lookup)
        for tb in ranked[ia + 1:]:
            cb = schedule[tb]
            if not cb or _atype(cb, lookup) != at:
                continue
            old = _idle(ca, lookup) + _idle(cb, lookup)
            for seg in range(1, MAX_SEG + 1):
                for i in range(len(ca) - seg + 1):
                    sa = ca[i:i + seg]
                    for p in range(len(cb) - seg + 1):
                        sb = cb[p:p + seg]
                        na = ca[:i] + sb + ca[i + seg:]
                        nb = cb[:p] + sa + cb[p + seg:]
                        if (all(_conn_ok(lookup[na[x]], lookup[na[x+1]], min_tat)
                                for x in range(len(na)-1)) and
                            all(_conn_ok(lookup[nb[x]], lookup[nb[x+1]], min_tat)
                                for x in range(len(nb)-1))):
                            if _idle(na, lookup) + _idle(nb, lookup) < old:
                                schedule[ta] = na
                                schedule[tb] = nb
                                return schedule, 1
    return schedule, 0


# ── Orchestrator ───────────────────────────────────────────────────────────────
def run_targeted_lns(physical_schedule, nodes_df,
                     iterations=None, min_gap_mins=None):
    """
    Run greedy Targeted Neighbourhood Search on the physical schedule.

    Parameters
    ----------
    physical_schedule : dict {tail_id: [flight_id, ...]}
    nodes_df          : processed DataFrame
    iterations        : max iterations (default: config.LNS_ITERATIONS)
    min_gap_mins      : min gap for suffix-swap (default: config.LNS_MIN_GAP_MINS)

    Returns
    -------
    improved schedule dict
    """
    iterations   = iterations   or config.LNS_ITERATIONS
    min_gap_mins = min_gap_mins or config.LNS_MIN_GAP_MINS
    min_tat      = config.MIN_TAT_MINUTES

    log.info("Targeted LNS: iterations=%d | min_gap=%d min | "
             "moves: suffix-swap, relocation, segment-swap",
             iterations, min_gap_mins)

    lookup   = _build_lookup(nodes_df)
    schedule = copy.deepcopy(physical_schedule)
    idle_0   = sum(_idle(c, lookup) for c in schedule.values())
    log.info("Initial idle: %.0f min (%.1f hrs)", idle_0, idle_0 / 60)

    for it in range(1, iterations + 1):
        m = 0
        schedule, m1 = _suffix_swap(schedule, lookup, min_tat, min_gap_mins)
        m += m1
        schedule, m2 = _flight_reloc(schedule, lookup, min_tat)
        m += m2
        schedule, m3 = _segment_swap(schedule, lookup, min_tat)
        m += m3

        cur = sum(_idle(c, lookup) for c in schedule.values())
        log.info("Iteration %d: %d moves (swap=%d reloc=%d seg=%d) | idle: %.0f min",
                 it, m, m1, m2, m3, cur)
        if m == 0:
            log.info("TNS converged at iteration %d.", it)
            break

    idle_f = sum(_idle(c, lookup) for c in schedule.values())
    log.info("TNS complete: %.0f → %.0f min (saved %.0f min = %.1f hrs).",
             idle_0, idle_f, idle_0 - idle_f, (idle_0 - idle_f) / 60)
    return schedule