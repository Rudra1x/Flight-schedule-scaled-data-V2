# src/exporter.py
"""
Phase 8 — Validation + Export.

Two responsibilities:
  1. validate_schedule: runs a complete constraint check on the final
     schedule BEFORE writing it to disk. If any violation is found it
     is logged as ERROR so the OCC knows exactly which legs need review.
     The export still proceeds so the OCC gets a complete picture.

  2. export_schedule: translates the internal {tail: [flight_ids]} dict
     into a human-readable CSV with one row per flight leg, sorted by
     tail and departure time.

Validation checks:
  - Airport continuity: every consecutive pair on a tail must have
    f[i].off_point == f[i+1].board_point.
  - TAT enforcement: gap between f[i].arrival and f[i+1].departure >= 35 min.
  - Type consistency: all flights on a tail must be the same Aircraft_Type.
  - No duplicate flights: each Unique_Flight_ID appears exactly once.
  - Full coverage: every flight in the dataset is in the schedule.
"""
import pandas as pd
import os
from logger import log
import config


def validate_schedule(schedule: dict, nodes_df: pd.DataFrame) -> list:
    """
    Run constraint checks on the final schedule.

    Returns a list of violation strings (empty list = 0 violations).
    """
    log.info("Running schedule validator...")

    violations   = []
    flight_count = {}
    min_tat      = config.MIN_TAT_MINUTES

    # Build O(1) lookup
    lookup = nodes_df.set_index("Unique_Flight_ID").to_dict("index")

    for tail, chain in schedule.items():
        for fid in chain:
            flight_count[fid] = flight_count.get(fid, 0) + 1

        for i in range(len(chain) - 1):
            f1 = lookup.get(chain[i])
            f2 = lookup.get(chain[i + 1])

            if f1 is None or f2 is None:
                violations.append(
                    f"[UNKNOWN_FLIGHT] Tail {tail}: {chain[i]} or {chain[i+1]} "
                    f"not found in flight data."
                )
                continue

            # Airport continuity
            if f1["Off Point"] != f2["Board Point"]:
                violations.append(
                    f"[AIRPORT_BREAK] Tail {tail}: "
                    f"{chain[i]} lands {f1['Off Point']} but "
                    f"{chain[i+1]} departs {f2['Board Point']}."
                )

            # Minimum turnaround
            tat = (
                f2["Departure Datetime"] - f1["Arrival Datetime"]
            ).total_seconds() / 60
            if tat < min_tat:
                violations.append(
                    f"[TAT_VIOLATION] Tail {tail}: "
                    f"{chain[i]} -> {chain[i+1]}: TAT={tat:.1f} min < {min_tat} min."
                )

            # Type consistency
            t1 = f1.get("Aircraft_Type", "NARROW")
            t2 = f2.get("Aircraft_Type", "NARROW")
            if t1 != t2:
                violations.append(
                    f"[TYPE_MISMATCH] Tail {tail}: "
                    f"{chain[i]} is {t1} but {chain[i+1]} is {t2}."
                )

    # Duplicate flights
    duplicates = {f: c for f, c in flight_count.items() if c > 1}
    for fid, cnt in duplicates.items():
        violations.append(f"[DUPLICATE] Flight {fid} assigned to {cnt} tails.")

    # Coverage: every flight must appear
    all_scheduled = set(flight_count.keys())
    all_flights   = set(nodes_df["Unique_Flight_ID"])
    missing       = all_flights - all_scheduled
    for fid in missing:
        violations.append(f"[MISSING] Flight {fid} not assigned to any tail.")

    if violations:
        log.error("VALIDATION FAILED: %d violation(s).", len(violations))
        for v in violations:
            log.error("  %s", v)
    else:
        total = sum(len(c) for c in schedule.values())
        log.info(
            "Validation PASSED: %d tails, %d flights, 0 violations.",
            len(schedule), total,
        )

    return violations


def export_schedule(schedule: dict, nodes_df: pd.DataFrame) -> None:
    """
    Write the final schedule to CSV in OCC-readable format.

    Columns:
      Aircraft Registration, Routing Sequence, Flight Number,
      Date, Origin, Destination, STD, STA, Capacity, Aircraft_Type
    """
    log.info("Exporting schedule to CSV...")

    # Run validation before export
    validate_schedule(schedule, nodes_df)

    lookup = nodes_df.set_index("Unique_Flight_ID").to_dict("index")
    rows   = []

    for tail, chain in sorted(schedule.items()):
        for seq_num, fid in enumerate(chain, start=1):
            fd = lookup.get(fid)
            if fd is None:
                log.warning("Flight %s not found — skipping export row.", fid)
                continue

            rows.append({
                "Aircraft Registration":              tail,
                "Routing Sequence":                   seq_num,
                "Flight Number":                      fd["Flight Number"],
                "Date":                               fd["Departure Datetime"].strftime("%Y-%m-%d"),
                "Origin":                             fd["Board Point"],
                "Destination":                        fd["Off Point"],
                "STD (Scheduled Time of Departure)":  fd["Departure Datetime"].strftime("%H:%M"),
                "STA (Scheduled Time of Arrival)":    fd["Arrival Datetime"].strftime("%H:%M"),
                "Capacity":                           fd["Capacity"],
                "Aircraft_Type":                      fd.get("Aircraft_Type", "UNKNOWN"),
            })

    final_df = pd.DataFrame(rows)
    final_df = final_df.sort_values(
        by=["Aircraft Registration", "Routing Sequence"]
    )

    output_path = os.path.join(config.OUTPUT_DIR, "Final_Operational_Schedule.csv")
    final_df.to_csv(output_path, index=False, encoding="utf-8")

    total = len(final_df)
    log.info("Schedule saved: %s | %d rows.", output_path, total)

    # Coverage summary
    narrow = (final_df["Aircraft_Type"] == "NARROW").sum()
    wide   = (final_df["Aircraft_Type"] == "WIDE").sum()
    log.info("  NARROW: %d flights | WIDE: %d flights | Total: %d.", narrow, wide, total)