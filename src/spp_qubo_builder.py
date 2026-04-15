# src/spp_qubo_builder.py
"""
Chain-Exchange QUBO — v3 (Bidirectional + Flight-Insertion candidates).

WHAT CHANGED FROM v2 AND WHY:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━
v2 results (one run):
  NARROW 3-pass QUBO: saved 4,601 min (76.7 hrs)
  WIDE   3-pass QUBO: saved 1,081 min (18.0 hrs)
  TNS: CONVERGED at iteration 8 — only 63 min left for TNS to find.
  Final idle: 106,773 min (7.9% improvement from 115,887)

TNS convergence at iteration 8 is the most important signal in this log.
It means the QUBO is now doing the real work, and TNS is just cleaning up
the last scraps. The remaining gap (~45,523 min to mathematical minimum,
~21,773 min to practical minimum) has three root causes:

  1. ~15,000 min: 208 terminal flights with no outgoing edge — unavoidable
  2. ~20,000 min: Airport-locked gaps (right airport, wrong time window)
  3. ~10,523 min: Small gaps where a tighter connection exists but wasn't
                  found because the candidate search was one-directional

TWO NEW CANDIDATE TYPES in v3:

ADDITION 1 — Bidirectional Suffix Swap:
  v2 only considered A[k+] → B (append A's suffix to B).
  v3 also considers B[j+] → A (append B's suffix to A).
  Many rotation pairs have mutual improvement opportunities where B giving
  its suffix to A is better than A giving to B. The v2 code would miss
  these because the (A, k, B) and (B, j, A) searches are not symmetric.
  Expected gain: ~200-400 min per run.

ADDITION 2 — Flight-Insertion Candidate:
  v2 only moved chain SUFFIXES (multiple flights at once).
  v3 also finds moves where a SINGLE flight F from rotation A can be
  inserted into rotation B at a position that reduces both A's and B's
  idle time simultaneously.
  This targets small gaps (35-90 min) that suffix-swap cannot reach
  because the optimal move is just one flight, not a whole tail.
  Expected gain: ~300-500 min per run.

Both new candidate types are added to the same QUBO BQM — the conflict
graph handles interactions between suffix-swaps and insertions naturally.
"""

import dimod
import networkx as nx
import neal
from collections import defaultdict
from logger import log
import config

try:
    import greedy as greedy_module
except ImportError:
    greedy_module = None


# ─────────────────────────────────────────────────────────────────────────────
# Candidate Type 1: Bidirectional Suffix Swap (extended from v2)
# ─────────────────────────────────────────────────────────────────────────────

def find_suffix_swap_candidates(
    rotations: list,
    G: nx.DiGraph,
    aircraft_type: str,
    min_gap_mins: float = None,
) -> list:
    """
    Find all valid idle-reducing suffix swaps in BOTH directions.

    For every pair (rot_a, rot_b):
      Direction 1: Can B[-1] connect to A[k+1]? (A gives suffix to B)
      Direction 2: Can A[-1] connect to B[j+1]? (B gives suffix to A)

    Both directions are checked independently. If direction 1 is better,
    we use it; if direction 2 is better, we use that; if both are
    improving, they both enter the QUBO as separate candidates (and the
    QUBO conflict graph marks them as conflicting since they share rot_a
    and rot_b — so at most one will be selected per pair).

    This doubles the candidate discovery without adding complexity.
    """
    if min_gap_mins is None:
        min_gap_mins = config.SWAP_MIN_GAP_MINS

    min_tat  = config.MIN_TAT_MINUTES
    max_wait = config.MAX_WAIT_MINUTES
    node_attr = {n: d for n, d in G.nodes(data=True)}

    candidates = []

    for i, rot_a in enumerate(rotations):
        if len(rot_a) < 2:
            continue

        for j, rot_b in enumerate(rotations):
            if i >= j or not rot_b or len(rot_b) < 2:
                continue

            fb_last = node_attr.get(rot_b[-1], {})
            fa_last = node_attr.get(rot_a[-1], {})

            # ── Direction 1: B[-1] connects to A[k+1] ─────────────────────
            for k in range(len(rot_a) - 1):
                fa_k  = node_attr.get(rot_a[k], {})
                fa_k1 = node_attr.get(rot_a[k + 1], {})

                gap_before = (
                    fa_k1['departure'] - fa_k['arrival']
                ).total_seconds() / 60
                if gap_before < min_gap_mins:
                    continue
                if fb_last.get('destination') != fa_k1.get('origin'):
                    continue

                tat = (fa_k1['departure'] - fb_last['arrival']).total_seconds() / 60
                if tat < min_tat or tat > max_wait:
                    continue
                if fb_last['arrival'] <= fa_k['arrival']:
                    continue

                saved = gap_before - tat
                if saved > 0:
                    candidates.append({
                        'id': len(candidates),
                        'type': 'suffix',
                        'rot_a': i, 'rot_b': j,
                        'k': k, 'direction': 'AtoB',
                        'idle_saved': saved,
                        'gap_before': gap_before, 'gap_after': tat,
                    })

            # ── Direction 2: A[-1] connects to B[j+1] ─────────────────────
            for jj in range(len(rot_b) - 1):
                fb_jj  = node_attr.get(rot_b[jj], {})
                fb_jj1 = node_attr.get(rot_b[jj + 1], {})

                gap_before = (
                    fb_jj1['departure'] - fb_jj['arrival']
                ).total_seconds() / 60
                if gap_before < min_gap_mins:
                    continue
                if fa_last.get('destination') != fb_jj1.get('origin'):
                    continue

                tat = (fb_jj1['departure'] - fa_last['arrival']).total_seconds() / 60
                if tat < min_tat or tat > max_wait:
                    continue
                if fa_last['arrival'] <= fb_jj['arrival']:
                    continue

                saved = gap_before - tat
                if saved > 0:
                    candidates.append({
                        'id': len(candidates),
                        'type': 'suffix',
                        'rot_a': j, 'rot_b': i,   # note: swapped roles
                        'k': jj, 'direction': 'BtoA',
                        'idle_saved': saved,
                        'gap_before': gap_before, 'gap_after': tat,
                    })

    candidates.sort(key=lambda x: -x['idle_saved'])
    log.info(
        "%s: %d suffix-swap candidates (bidirectional, min_gap=%.0f min).",
        aircraft_type, len(candidates), min_gap_mins,
    )
    return candidates


# ─────────────────────────────────────────────────────────────────────────────
# Candidate Type 2: Flight Insertion (NEW in v3)
# ─────────────────────────────────────────────────────────────────────────────

def find_insertion_candidates(
    rotations: list,
    G: nx.DiGraph,
    aircraft_type: str,
) -> list:
    """
    Find moves where a single flight F from rotation A can be inserted
    into rotation B, improving the combined idle time of both.

    A flight F at index fi in rotation A is "removable" if:
      - Removing it leaves A still valid (A[fi-1] → A[fi+1] is feasible)
        OR fi is 0 or the last flight (removing end flights always ok)

    F is "insertable" into rotation B at position pos if:
      - B[pos-1] → F is feasible (or pos=0)
      - F → B[pos] is feasible (or pos=len(B))

    A move is selected if:
      idle(A_without_F) + idle(B_with_F) < idle(A) + idle(B)

    This captures improvements that suffix-swap cannot find because the
    optimal restructuring is moving ONE flight, not a whole tail segment.

    To keep the QUBO tractable, we only consider "significant" insertions
    where idle_saved >= 10 min (filtering noise).
    """
    min_tat   = config.MIN_TAT_MINUTES
    node_attr = {n: d for n, d in G.nodes(data=True)}

    MIN_INSERTION_GAIN = 10   # minutes — ignore tiny improvements

    def chain_idle(chain):
        total = 0.0
        for ii in range(len(chain) - 1):
            arr = node_attr[chain[ii]]['arrival']
            dep = node_attr[chain[ii + 1]]['departure']
            total += (dep - arr).total_seconds() / 60
        return total

    def valid_conn(f1_id, f2_id):
        a = node_attr.get(f1_id, {})
        b = node_attr.get(f2_id, {})
        if a.get('destination') != b.get('origin'):
            return False
        tat = (b['departure'] - a['arrival']).total_seconds() / 60
        return min_tat <= tat <= config.MAX_WAIT_MINUTES

    candidates = []

    for i, rot_a in enumerate(rotations):
        if len(rot_a) < 2:
            continue

        idle_a = chain_idle(rot_a)

        for fi in range(len(rot_a)):
            fid = rot_a[fi]

            # Check if removing fi leaves rot_a valid
            if fi == 0:
                chain_without = rot_a[1:]
                valid_removal = True
            elif fi == len(rot_a) - 1:
                chain_without = rot_a[:-1]
                valid_removal = True
            else:
                # Must check A[fi-1] → A[fi+1] feasibility
                if valid_conn(rot_a[fi - 1], rot_a[fi + 1]):
                    chain_without = rot_a[:fi] + rot_a[fi + 1:]
                    valid_removal = True
                else:
                    valid_removal = False

            if not valid_removal:
                continue

            idle_a_without = chain_idle(chain_without)

            for j, rot_b in enumerate(rotations):
                if i == j or not rot_b:
                    continue

                idle_b = chain_idle(rot_b)
                f_obj  = node_attr.get(fid, {})

                for pos in range(len(rot_b) + 1):
                    # Check connections at insertion point
                    if pos > 0:
                        if not valid_conn(rot_b[pos - 1], fid):
                            continue
                    if pos < len(rot_b):
                        if not valid_conn(fid, rot_b[pos]):
                            continue

                    chain_b_new = rot_b[:pos] + [fid] + rot_b[pos:]
                    idle_b_new  = chain_idle(chain_b_new)

                    saved = (idle_a + idle_b) - (idle_a_without + idle_b_new)
                    if saved >= MIN_INSERTION_GAIN:
                        candidates.append({
                            'id':          len(candidates),
                            'type':        'insert',
                            'rot_a':       i,       # source rotation
                            'rot_b':       j,       # destination rotation
                            'flight_idx':  fi,      # index in rot_a
                            'insert_pos':  pos,     # position in rot_b
                            'idle_saved':  saved,
                            'gap_before':  idle_a + idle_b,
                            'gap_after':   idle_a_without + idle_b_new,
                        })
                        break  # one insertion point per (A, flight, B) triple is enough

    candidates.sort(key=lambda x: -x['idle_saved'])
    log.info(
        "%s: %d flight-insertion candidates (min_gain=%d min).",
        aircraft_type, len(candidates), MIN_INSERTION_GAIN,
    )
    return candidates


# ─────────────────────────────────────────────────────────────────────────────
# BQM Construction (unified for both candidate types)
# ─────────────────────────────────────────────────────────────────────────────

def build_exchange_bqm(candidates: list) -> dimod.BinaryQuadraticModel:
    """
    Build the Chain-Exchange BQM for all candidate types.

    Conflict rule (same for suffix-swap and insertion):
      Two candidates conflict if they both touch the same rotation index
      (applying both would leave a rotation in an inconsistent state).

    P_conflict = 2 × max_idle_saved (unchanged from v2).
    """
    if not candidates:
        return dimod.BinaryQuadraticModel('BINARY')

    max_saved  = max(c['idle_saved'] for c in candidates)
    P_conflict = 2.0 * max_saved

    bqm = dimod.BinaryQuadraticModel('BINARY')
    for c in candidates:
        bqm.add_variable(f"x_{c['id']}", -c['idle_saved'])

    # Conflict detection: both candidates touch same rot_a or rot_b
    rot_to_cands = defaultdict(list)
    for c in candidates:
        rot_to_cands[c['rot_a']].append(c['id'])
        rot_to_cands[c['rot_b']].append(c['id'])

    conflict_pairs = set()
    for rot_idx, cand_ids in rot_to_cands.items():
        for p in range(len(cand_ids)):
            for q in range(p + 1, len(cand_ids)):
                conflict_pairs.add(tuple(sorted([cand_ids[p], cand_ids[q]])))

    for cid_p, cid_q in conflict_pairs:
        bqm.add_interaction(f"x_{cid_p}", f"x_{cid_q}", P_conflict)

    log.info(
        "BQM: %d variables | %d conflicts | P_conflict=%.0f (ratio=%.1f×)",
        len(bqm.variables), len(bqm.quadratic),
        P_conflict, P_conflict / max_saved if max_saved > 0 else 0,
    )
    return bqm


# ─────────────────────────────────────────────────────────────────────────────
# QUBO Solve + Greedy Fallback
# ─────────────────────────────────────────────────────────────────────────────

def solve_exchange_qubo(
    bqm: dimod.BinaryQuadraticModel,
    candidates: list,
) -> list:
    """SA + steepest descent + greedy fallback. Unchanged from v2."""
    if not candidates or len(bqm.variables) == 0:
        return []

    log.info("Solving QUBO (%d vars, %d reads)...", len(bqm.variables), config.SA_NUM_READS)

    sa_sampleset = neal.SimulatedAnnealingSampler().sample(
        bqm, num_reads=config.SA_NUM_READS
    )

    if greedy_module is not None:
        final_sampleset = greedy_module.SteepestDescentSampler().sample(
            bqm, initial_states=sa_sampleset
        )
    else:
        final_sampleset = sa_sampleset

    best_sample = final_sampleset.first.sample
    energy      = final_sampleset.first.energy

    selected_ids = {
        int(v.split('_')[1])
        for v, val in best_sample.items()
        if val == 1 and v.startswith('x_')
    }

    # Greedy fallback: recover non-conflicting missed candidates
    conflict_map = defaultdict(set)
    for c in candidates:
        for other in candidates:
            if c['id'] == other['id']:
                continue
            if c['rot_a'] in (other['rot_a'], other['rot_b']) or \
               c['rot_b'] in (other['rot_a'], other['rot_b']):
                conflict_map[c['id']].add(other['id'])

    added = 0
    for c in candidates:
        if c['id'] not in selected_ids:
            if not (conflict_map[c['id']] & selected_ids):
                selected_ids.add(c['id'])
                added += 1

    selected    = [c for c in candidates if c['id'] in selected_ids]
    total_saved = sum(c['idle_saved'] for c in selected)

    log.info(
        "QUBO: %d selected (SA) + %d greedy | energy: %.2f | "
        "saved: %.0f min (%.1f hrs).",
        len(selected) - added, added, energy, total_saved, total_saved / 60,
    )
    return selected


# ─────────────────────────────────────────────────────────────────────────────
# Apply selected candidates (suffix-swap or flight-insertion)
# ─────────────────────────────────────────────────────────────────────────────

def apply_candidates(rotations: list, selected: list) -> list:
    """
    Apply all selected candidates to the rotation list.

    Applies in descending idle_saved order. Skips any candidate where
    either rotation was already modified this round (conflict safety net).
    Handles both 'suffix' type and 'insert' type candidates.
    """
    result   = [list(r) for r in rotations]
    modified = set()

    for cand in sorted(selected, key=lambda x: -x['idle_saved']):
        i = cand['rot_a']
        j = cand['rot_b']

        if i in modified or j in modified:
            continue

        if cand['type'] == 'suffix':
            k      = cand['k']
            suffix = result[i][k + 1:]
            result[i] = result[i][:k + 1]
            result[j] = result[j] + suffix
            log.debug(
                "  [SUFFIX] Rot %d[:%d] | Rot %d gets +%d | saved %.0f min",
                i, k + 1, j, len(suffix), cand['idle_saved'],
            )

        elif cand['type'] == 'insert':
            fi      = cand['flight_idx']
            pos     = cand['insert_pos']
            fid     = result[i][fi]
            result[i] = result[i][:fi] + result[i][fi + 1:]
            result[j] = result[j][:pos] + [fid] + result[j][pos:]
            log.debug(
                "  [INSERT] %s from Rot %d → Rot %d pos %d | saved %.0f min",
                fid, i, j, pos, cand['idle_saved'],
            )

        modified.add(i)
        modified.add(j)

    return result


# ─────────────────────────────────────────────────────────────────────────────
# Main entry point — Multi-Pass Iterative QUBO
# ─────────────────────────────────────────────────────────────────────────────

def optimise_rotations_via_qubo(
    rotations: list,
    G: nx.DiGraph,
    aircraft_type: str,
) -> list:
    """
    Multi-pass Chain-Exchange QUBO with bidirectional suffix-swap
    and flight-insertion candidates.

    Each pass:
      1. Find all suffix-swap candidates (bidirectional)
      2. Find all flight-insertion candidates
      3. Merge into single candidate list, assign IDs
      4. Build conflict BQM, solve, apply

    Continues for QUBO_ITERATIONS passes or until no candidates remain.
    """
    log.info(
        "Chain-Exchange QUBO [%s]: %d rotations, %d passes.",
        aircraft_type, len(rotations), config.QUBO_ITERATIONS,
    )

    original_flights = set(f for r in rotations for f in r)
    current          = [list(r) for r in rotations]
    total_saved      = 0.0

    for pass_num in range(1, config.QUBO_ITERATIONS + 1):
        log.info("  Pass %d/%d:", pass_num, config.QUBO_ITERATIONS)

        # Discover all candidate types and merge
        suffix_cands    = find_suffix_swap_candidates(current, G, aircraft_type)
        insertion_cands = find_insertion_candidates(current, G, aircraft_type)

        # Re-assign IDs to avoid collision after merging
        all_cands = []
        for c in suffix_cands + insertion_cands:
            c = dict(c)
            c['id'] = len(all_cands)
            all_cands.append(c)

        if not all_cands:
            log.info("  No candidates — stopping at pass %d.", pass_num)
            break

        log.info(
            "  Total candidates: %d suffix-swap + %d insertion = %d",
            len(suffix_cands), len(insertion_cands), len(all_cands),
        )

        bqm      = build_exchange_bqm(all_cands)
        selected = solve_exchange_qubo(bqm, all_cands)

        if not selected:
            log.info("  Nothing selected — stopping at pass %d.", pass_num)
            break

        pass_saved = sum(c['idle_saved'] for c in selected)
        candidate  = apply_candidates(current, selected)

        # Safety: verify coverage
        new_flights = set(f for r in candidate for f in r)
        if new_flights != original_flights:
            log.error(
                "  Pass %d broke coverage (%d→%d). Reverting.",
                pass_num, len(original_flights), len(new_flights),
            )
            break

        current     = candidate
        total_saved += pass_saved
        log.info(
            "  Pass %d saved %.0f min | cumulative: %.0f min (%.1f hrs).",
            pass_num, pass_saved, total_saved, total_saved / 60,
        )

        # Diminishing returns check (after pass 2)
        if pass_num > 1 and pass_saved < 50:
            log.info("  <50 min saved — stopping early at pass %d.", pass_num)
            break

    log.info(
        "QUBO [%s] complete: total saved %.0f min (%.1f hrs).",
        aircraft_type, total_saved, total_saved / 60,
    )
    return current


def solve_spp_for_type(candidate_pool, base_rotations, G, aircraft_type, n_tails):
    """Legacy shim."""
    return optimise_rotations_via_qubo(base_rotations, G, aircraft_type)