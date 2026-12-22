"""
exact_flow.py - Independent optimality and validity check for the V2 tail-assignment result.

What it does
------------
1. Builds the same connection rules as the pipeline (src/graph_builder.py):
   same airport, 35 <= ground time <= 720 minutes, same aircraft type.
2. Computes the exact minimum idle time for each aircraft type. A plan that flies
   F flights with N aircraft uses exactly F - N connections, each flight has at most
   one successor and one predecessor, and idle time is the sum of the chosen ground
   gaps. This is a minimum-cost flow (bipartite matching with fixed cardinality),
   solved exactly as an integer program with HiGHS.
3. Computes the idle time of the original schedule in the input CSV.
4. Independently re-checks the pipeline's exported schedule: every flight covered
   exactly once, every connection legal, no type mixing, one rotation per tail,
   and its total idle time compared with the exact optimum.

It does not import or run any pipeline module. Run time is a few seconds.

Usage (from the repository root):
    python exact_flow.py
    python exact_flow.py --data data/Synthetic_Indigo_Error_Free_2.csv \
                         --schedule outputs/Final_Operational_Schedule.csv \
                         --out results/exact_check

Outputs (all saved locally in --out):
    exact_summary.json            all numbers reported by this script
    exact_connections_<TYPE>.csv  the connections chosen by the exact optimum
    schedule_check_issues.csv     any rule violations found in the exported schedule
"""

import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

MIN_TAT = 35
MAX_WAIT = 720
TYPE_MAP = {"E Class": "NARROW", "J / E Class": "WIDE"}


# ---------------------------------------------------------------- data
def load_flights(path):
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    df["dep"] = pd.to_datetime(df["Flight Date"] + " " + df["Start Time"])
    df["arr"] = pd.to_datetime(df["Flight Date"] + " " + df["End Time"])
    over = df["arr"] < df["dep"]
    df.loc[over, "arr"] += timedelta(days=1)
    df["atype"] = df["Config"].map(TYPE_MAP).fillna("NARROW")
    df["fid"] = np.arange(len(df))
    return df


def legal_edges(df):
    a = df[["fid", "Off Point", "arr", "atype"]].rename(
        columns={"fid": "i", "Off Point": "ap", "atype": "ta"})
    b = df[["fid", "Board Point", "dep", "atype"]].rename(
        columns={"fid": "j", "Board Point": "ap", "atype": "tb"})
    m = a.merge(b, on="ap")
    m["gap"] = (m["dep"] - m["arr"]).dt.total_seconds() / 60
    keep = (m["gap"] >= MIN_TAT) & (m["gap"] <= MAX_WAIT) & \
           (m["i"] != m["j"]) & (m["ta"] == m["tb"])
    return m.loc[keep, ["i", "j", "ap", "gap", "ta"]].reset_index(drop=True)


# ---------------------------------------------------------------- exact optimum
def exact_min_idle(flights, edges, n_aircraft):
    """Min total gap over exactly F - N connections, <=1 out and <=1 in per flight."""
    ids = flights["fid"].to_numpy()
    pos = {f: k for k, f in enumerate(ids)}
    F, E = len(ids), len(edges)
    k_conn = F - n_aircraft
    rows_out = edges["i"].map(pos).to_numpy()
    rows_in = edges["j"].map(pos).to_numpy() + F
    cols = np.arange(E)
    A = csr_matrix(
        (np.ones(2 * E + E),
         (np.concatenate([rows_out, rows_in, np.full(E, 2 * F)]),
          np.concatenate([cols, cols, cols]))),
        shape=(2 * F + 1, E))
    lb = np.concatenate([np.zeros(2 * F), [k_conn]])
    ub = np.concatenate([np.ones(2 * F), [k_conn]])
    t0 = time.perf_counter()
    res = milp(c=edges["gap"].to_numpy(),
               constraints=LinearConstraint(A, lb, ub),
               integrality=np.ones(E), bounds=Bounds(0, 1),
               options={"disp": False})
    secs = time.perf_counter() - t0
    if not res.success:
        raise RuntimeError(f"Exact solve failed: {res.message}")
    chosen = edges.loc[res.x > 0.5].copy()
    return float(res.fun), chosen, secs, k_conn


def original_idle(df):
    total = {}
    for t, g in df.groupby("atype"):
        s = 0.0
        for _, r in g.groupby("Aircraft Registration"):
            r = r.sort_values("dep")
            s += (r["dep"].iloc[1:].to_numpy() - r["arr"].iloc[:-1].to_numpy()
                  ).astype("timedelta64[s]").astype(float).sum() / 60
        total[t] = s
    return total


# ---------------------------------------------------------------- schedule check
def check_schedule(df, path):
    out = pd.read_csv(path)
    key_in = df["Flight Number"].astype(str) + "|" + df["Board Point"] + "|" + \
        df["Off Point"] + "|" + df["dep"].dt.strftime("%H:%M")
    key_out = out["Flight Number"].astype(str) + "|" + out["Origin"] + "|" + \
        out["Destination"] + "|" + out["STD (Scheduled Time of Departure)"].astype(str).str[:5]
    lookup = dict(zip(key_in, df["fid"]))
    out["fid"] = key_out.map(lookup)

    issues = []
    unmatched = int(out["fid"].isna().sum())
    if unmatched:
        issues.append(("UNMATCHED_ROW", f"{unmatched} exported rows not found in input"))
    covered = out["fid"].dropna().astype(int)
    dup = int(covered.duplicated().sum())
    missing = len(set(df["fid"]) - set(covered))
    if dup:
        issues.append(("DUPLICATE", f"{dup} flights assigned more than once"))
    if missing:
        issues.append(("MISSING", f"{missing} flights not assigned"))

    f = df.set_index("fid")
    idle = {"NARROW": 0.0, "WIDE": 0.0}
    tails = {"NARROW": 0, "WIDE": 0}
    for tail, g in out.dropna(subset=["fid"]).groupby("Aircraft Registration"):
        g = g.sort_values("Routing Sequence")
        seq = g["fid"].astype(int).tolist()
        types = set(f.loc[seq, "atype"])
        if len(types) > 1:
            issues.append(("TYPE_MIX", f"{tail} flies more than one aircraft type"))
        t = f.loc[seq[0], "atype"]
        tails[t] += 1
        for a, b in zip(seq, seq[1:]):
            gap = (f.loc[b, "dep"] - f.loc[a, "arr"]).total_seconds() / 60
            if f.loc[a, "Off Point"] != f.loc[b, "Board Point"]:
                issues.append(("CONTINUITY", f"{tail}: {a}->{b} airport mismatch"))
            if not (MIN_TAT <= gap <= MAX_WAIT):
                issues.append(("TURNAROUND", f"{tail}: {a}->{b} gap {gap:.0f} min"))
            idle[t] += gap
    return {"rows": len(out), "unmatched_rows": unmatched, "duplicates": dup,
            "missing": missing, "tails_used": tails, "idle_by_type": idle,
            "idle_total": sum(idle.values()), "violations": len(issues)}, issues


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/Synthetic_Indigo_Error_Free_2.csv")
    ap.add_argument("--schedule", default="outputs/Final_Operational_Schedule.csv")
    ap.add_argument("--out", default="results/exact_check")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df = load_flights(args.data)
    edges = legal_edges(df)
    fleet = df.groupby("atype")["Aircraft Registration"].nunique().to_dict()
    orig = original_idle(df)

    summary = {"run_at": datetime.now().isoformat(timespec="seconds"),
               "python": sys.version.split()[0], "scipy": scipy.__version__,
               "platform": platform.platform(), "data": args.data,
               "rules": {"min_turnaround_min": MIN_TAT, "max_ground_min": MAX_WAIT},
               "flights": len(df), "airports": int(pd.concat(
                   [df["Board Point"], df["Off Point"]]).nunique()),
               "legal_connections": len(edges),
               "flight_pairs": len(df) ** 2, "by_type": {}}

    opt_total = 0.0
    for t in sorted(fleet):
        fl = df[df["atype"] == t]
        ed = edges[edges["ta"] == t]
        val, chosen, secs, k = exact_min_idle(fl, ed, fleet[t])
        opt_total += val
        chosen.to_csv(os.path.join(args.out, f"exact_connections_{t}.csv"), index=False)
        summary["by_type"][t] = {"flights": len(fl), "aircraft": fleet[t],
                                 "legal_connections": len(ed), "connections_used": k,
                                 "original_idle_min": round(orig[t], 1),
                                 "exact_min_idle_min": round(val, 1),
                                 "solve_seconds": round(secs, 3)}
        print(f"{t:6s} flights={len(fl):5d} aircraft={fleet[t]:4d} "
              f"original={orig[t]:9.0f} optimum={val:9.0f} min  ({secs:.2f} s)")

    orig_total = sum(orig.values())
    summary["original_idle_total_min"] = round(orig_total, 1)
    summary["exact_min_idle_total_min"] = round(opt_total, 1)
    summary["max_possible_saving_min"] = round(orig_total - opt_total, 1)
    print(f"TOTAL  original={orig_total:.0f} optimum={opt_total:.0f} "
          f"max saving={orig_total - opt_total:.0f} min "
          f"({100 * (orig_total - opt_total) / orig_total:.2f}%)")

    if os.path.exists(args.schedule):
        chk, issues = check_schedule(df, args.schedule)
        chk["gap_to_optimum_min"] = round(chk["idle_total"] - opt_total, 1)
        chk["is_optimal"] = abs(chk["idle_total"] - opt_total) < 0.5 and chk["violations"] == 0
        summary["pipeline_schedule_check"] = chk
        pd.DataFrame(issues, columns=["type", "detail"]).to_csv(
            os.path.join(args.out, "schedule_check_issues.csv"), index=False)
        print(f"Pipeline schedule: idle={chk['idle_total']:.0f} min, "
              f"violations={chk['violations']}, missing={chk['missing']}, "
              f"duplicates={chk['duplicates']}, tails={chk['tails_used']}, "
              f"gap to optimum={chk['gap_to_optimum_min']:.0f} min, "
              f"optimal={chk['is_optimal']}")
    else:
        print(f"Schedule file not found, skipped: {args.schedule}")

    with open(os.path.join(args.out, "exact_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2, default=str)
    print(f"Saved results to {args.out}")


if __name__ == "__main__":
    main()
