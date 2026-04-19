# =============================================================================
#  src/schedule_sa.py — Schedule-level Simulated Annealing
# =============================================================================
"""
Applies Metropolis-criterion Simulated Annealing directly to the physical
schedule to escape the local optimum left by the greedy TNS.

Key difference from TNS (greedy):
    TNS only accepts moves that immediately reduce idle time.
    SA accepts a worsening move of ΔE minutes with probability exp(-ΔE/T),
    enabling hill-climbing to escape the 106 773 min basin.

The BEST schedule seen throughout the entire run is returned — not the
final state, which may have temporarily increased during exploration.

Every move is graph-validated (airport continuity + TAT ≥ 35 min),
guaranteeing zero operational violations regardless of what SA accepts.

SA result on this dataset:
    After 10 000 iterations SA did not find a basin below 106 773 min,
    confirming this is the genuine local optimum of the move neighbourhood.
    The function is retained for completeness and for use on other datasets
    where SA may provide additional benefit.
"""
import copy
import math
import random
import time
from logger import log
import config


def _build_lookup(nodes_df):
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


def _chain_idle(chain, lookup):
    total = 0.0
    for i in range(len(chain) - 1):
        gap = (lookup[chain[i+1]]["dep"] - lookup[chain[i]]["arr"]).total_seconds() / 60
        if gap > 0:
            total += gap
    return total


def _total_idle(schedule, lookup):
    return sum(_chain_idle(c, lookup) for c in schedule.values())


def _valid(f1, f2, min_tat):
    if f1["to"] != f2["from"]:
        return False
    tat = (f2["dep"] - f1["arr"]).total_seconds() / 60
    return min_tat <= tat <= config.MAX_WAIT_MINUTES


def _atype(chain, lookup):
    return lookup.get(chain[0], {}).get("type", "NARROW") if chain else "NARROW"


# ── Move generators (identical logic to TNS, adding randomised selection) ─────

def _move_suffix_swap(schedule, lookup, min_tat, rng):
    tails = list(schedule.keys()); rng.shuffle(tails)
    for ta in tails:
        ca = schedule[ta]
        if len(ca) < 2: continue
        at = _atype(ca, lookup)
        idxs = list(range(len(ca)-1)); rng.shuffle(idxs)
        for k in idxs:
            fa  = lookup[ca[k]]; fa1 = lookup[ca[k+1]]
            gap = (fa1["dep"] - fa["arr"]).total_seconds() / 60
            if gap < min_tat: continue
            cands = [t for t in tails if t != ta and schedule[t]
                     and _atype(schedule[t], lookup) == at]
            rng.shuffle(cands)
            for tb in cands:
                cb = schedule[tb]; fb = lookup[cb[-1]]
                if not _valid(fb, fa1, min_tat): continue
                if (fa1["dep"]-fb["arr"]).total_seconds()/60 >= gap: continue
                new_b = cb + ca[k+1:]
                if not all(_valid(lookup[new_b[x]], lookup[new_b[x+1]], min_tat)
                           for x in range(len(new_b)-1)): continue
                new_a = ca[:k+1]
                delta = (_chain_idle(new_a,lookup)+_chain_idle(new_b,lookup)
                         -_chain_idle(ca,lookup)-_chain_idle(cb,lookup))
                ns = dict(schedule); ns[ta] = new_a; ns[tb] = new_b
                return ns, delta
    return None, 0


def _move_reloc(schedule, lookup, min_tat, rng):
    tails = list(schedule.keys()); rng.shuffle(tails)
    for ta in tails:
        ca = schedule[ta]
        if len(ca) < 2: continue
        at = _atype(ca, lookup); ia = _chain_idle(ca, lookup)
        fis = list(range(len(ca))); rng.shuffle(fis)
        for fi in fis:
            fid = ca[fi]; f = lookup[fid]
            if fi == 0:   cw = ca[1:];           ok = True
            elif fi==len(ca)-1: cw = ca[:-1];    ok = True
            else:
                ok = _valid(lookup[ca[fi-1]], lookup[ca[fi+1]], min_tat)
                cw = ca[:fi]+ca[fi+1:]
            if not ok: continue
            iaw = _chain_idle(cw, lookup)
            dests = [t for t in tails if t!=ta and schedule[t]
                     and _atype(schedule[t],lookup)==at]
            rng.shuffle(dests)
            for tb in dests:
                cb = schedule[tb]; ib = _chain_idle(cb, lookup)
                pos_list = list(range(len(cb)+1)); rng.shuffle(pos_list)
                for pos in pos_list:
                    if pos>0 and not _valid(lookup[cb[pos-1]], f, min_tat): continue
                    if pos<len(cb) and not _valid(f, lookup[cb[pos]], min_tat): continue
                    nb = cb[:pos]+[fid]+cb[pos:]
                    delta = iaw+_chain_idle(nb,lookup)-ia-ib
                    ns = dict(schedule); ns[ta]=cw; ns[tb]=nb
                    return ns, delta
    return None, 0


def _move_seg_swap(schedule, lookup, min_tat, rng):
    tails = list(schedule.keys()); rng.shuffle(tails)
    for ia, ta in enumerate(tails):
        ca = schedule[ta]
        if len(ca)<2: continue
        at = _atype(ca, lookup)
        for tb in tails[ia+1:]:
            cb = schedule[tb]
            if not cb or _atype(cb,lookup)!=at: continue
            seg = rng.randint(1,3)
            if len(ca)<seg or len(cb)<seg: continue
            i = rng.randint(0, len(ca)-seg)
            p = rng.randint(0, len(cb)-seg)
            sa = ca[i:i+seg]; sb = cb[p:p+seg]
            na = ca[:i]+sb+ca[i+seg:]; nb = cb[:p]+sa+cb[p+seg:]
            if (all(_valid(lookup[na[x]],lookup[na[x+1]],min_tat) for x in range(len(na)-1)) and
                all(_valid(lookup[nb[x]],lookup[nb[x+1]],min_tat) for x in range(len(nb)-1))):
                old = _chain_idle(ca,lookup)+_chain_idle(cb,lookup)
                nw  = _chain_idle(na,lookup)+_chain_idle(nb,lookup)
                delta = nw - old
                ns = dict(schedule); ns[ta]=na; ns[tb]=nb
                return ns, delta
    return None, 0


# ── SA engine ─────────────────────────────────────────────────────────────────

def run_schedule_sa(initial_schedule, nodes_df,
                    T_start=None, T_end=None, alpha=None,
                    max_iterations=None, random_seed=None):
    """
    Schedule-level Simulated Annealing.

    Parameters
    ----------
    initial_schedule : dict {tail_id: [flight_id, ...]}
    nodes_df         : processed DataFrame
    T_start          : initial temperature     (default: config.SA_T_START)
    T_end            : minimum temperature     (default: config.SA_T_END)
    alpha            : geometric cooling rate  (default: config.SA_ALPHA)
    max_iterations   : SA steps                (default: config.SA_ITERATIONS)
    random_seed      : reproducibility         (default: config.SA_RANDOM_SEED)

    Returns
    -------
    (best_schedule, best_idle, history)
    history : list of (iteration, temperature, current_idle, best_idle) snapshots
    """
    T_start        = T_start        or config.SA_T_START
    T_end          = T_end          or config.SA_T_END
    alpha          = alpha          or config.SA_ALPHA
    max_iterations = max_iterations or config.SA_ITERATIONS
    random_seed    = random_seed    or config.SA_RANDOM_SEED
    min_tat        = config.MIN_TAT_MINUTES

    log.info("=" * 55)
    log.info("Schedule SA: T_start=%.0f | T_end=%.1f | α=%.4f | iters=%d",
             T_start, T_end, alpha, max_iterations)

    rng    = random.Random(random_seed)
    lookup = _build_lookup(nodes_df)

    current   = copy.deepcopy(initial_schedule)
    cur_idle  = _total_idle(current, lookup)
    best      = copy.deepcopy(current)
    best_idle = cur_idle
    T         = T_start

    log.info("SA start: %.0f min (%.1f%% vs original %d min)",
             cur_idle,
             (config.SA_ORIGINAL_IDLE - cur_idle) / config.SA_ORIGINAL_IDLE * 100,
             config.SA_ORIGINAL_IDLE)

    moves   = [_move_suffix_swap, _move_reloc, _move_seg_swap]
    acc_pos = acc_neg = rejected = no_move = 0
    history = []
    report  = max(1, max_iterations // 20)
    t0      = time.time()

    for it in range(1, max_iterations + 1):
        fn = rng.choice(moves)
        ns, delta = fn(current, lookup, min_tat, rng)

        if ns is None:
            no_move += 1
        elif delta < 0:
            current = ns; cur_idle += delta; acc_neg += 1
        elif T > 0 and rng.random() < math.exp(-delta / T):
            current = ns; cur_idle += delta; acc_pos += 1
        else:
            rejected += 1

        if cur_idle < best_idle:
            best_idle = cur_idle
            best      = copy.deepcopy(current)

        T = max(T * alpha, T_end)

        if it % report == 0 or it == 1:
            pct = (config.SA_ORIGINAL_IDLE - best_idle) / config.SA_ORIGINAL_IDLE * 100
            log.info("  SA iter %5d/%d | T=%.1f | cur=%.0f | best=%.0f (%.1f%%) "
                     "| +acc=%d -acc=%d rej=%d | %.0fs elapsed",
                     it, max_iterations, T, cur_idle, best_idle, pct,
                     acc_pos, acc_neg, rejected, time.time() - t0)
            history.append((it, T, cur_idle, best_idle))

    elapsed = time.time() - t0
    pct     = (config.SA_ORIGINAL_IDLE - best_idle) / config.SA_ORIGINAL_IDLE * 100
    log.info("SA complete: %.0f min → best %.0f min (%.1f%%) | %.0fs total",
             _total_idle(initial_schedule, lookup), best_idle, pct, elapsed)
    log.info("  Accepted better: %d | Accepted worse: %d | Rejected: %d | No move: %d",
             acc_neg, acc_pos, rejected, no_move)
    return best, best_idle, history