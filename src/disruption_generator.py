"""
Phase 1 — Data Engineering.

Responsibilities:
  1. Load raw CSV and drop junk columns.
  2. Validate required columns and null values (fail fast).
  3. Normalize and strictly parse datetime fields.
  4. Handle overnight flights.
  5. Assign Unique_Flight_ID.
  6. Encode Aircraft_Type (NARROW / WIDE).
  7. Enforce strong data quality checks.

Output: a clean pandas DataFrame ready for graph_builder.py.
"""

import pandas as pd
from datetime import timedelta
import config
from logger import log


REQUIRED_COLUMNS = [
    "Aircraft Registration",
    "Flight Date",
    "Board Point",
    "Off Point",
    "Flight Number",
    "Start Time",
    "End Time",
    "Capacity",
    "Config",
]


def load_and_clean(filepath: str) -> pd.DataFrame:
    """Load CSV, drop noise columns, validate structure."""
    log.info("Loading data from: %s", filepath)
    df = pd.read_csv(filepath)

    # Drop known-useless columns (non-fatal if absent)
    for col in config.DROP_COLUMNS:
        if col in df.columns:
            df = df.drop(columns=[col])

    # Gate 1: required columns
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"CSV is missing required columns: {missing}\n"
            f"Found: {list(df.columns)}"
        )
    log.info("Column check passed.")

    # Gate 2: no nulls in critical fields
    null_counts = df[REQUIRED_COLUMNS].isnull().sum()
    bad_nulls = null_counts[null_counts > 0]
    if not bad_nulls.empty:
        raise ValueError(f"Null values in critical columns:\n{bad_nulls}")
    log.info("Null-value check passed.")

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build datetime columns, Unique_Flight_ID, and Aircraft_Type.
    """
    log.info("Engineering features...")
    df = df.copy()

    # ----------------------------
    # Normalize string fields
    # ----------------------------
    df["Config"] = df["Config"].astype(str).str.upper().str.strip()
    df["Board Point"] = df["Board Point"].astype(str).str.strip()
    df["Off Point"] = df["Off Point"].astype(str).str.strip()

    # ----------------------------
    # Normalize time format (HH:MM → HH:MM:SS)
    # ----------------------------
    def normalize_time(t):
        t = str(t).strip()
        if len(t) == 5:  # HH:MM
            return t + ":00"
        return t

    df["Start Time"] = df["Start Time"].apply(normalize_time)
    df["End Time"] = df["End Time"].apply(normalize_time)

    # ----------------------------
    # Validate time format BEFORE parsing
    # ----------------------------
    time_pattern = r"^\d{2}:\d{2}:\d{2}$"

    bad_times = df[
        ~df["Start Time"].str.match(time_pattern) |
        ~df["End Time"].str.match(time_pattern)
    ]

    if not bad_times.empty:
        raise ValueError(
            f"Invalid time format detected:\n"
            f"{bad_times[['Start Time','End Time']].head()}"
        )

    # ----------------------------
    # Strict datetime parsing
    # ----------------------------
    try:
        df["Departure Datetime"] = pd.to_datetime(
            df["Flight Date"] + " " + df["Start Time"],
            format="%Y-%m-%d %H:%M:%S",
            errors="raise"
        )
        df["Arrival Datetime"] = pd.to_datetime(
            df["Flight Date"] + " " + df["End Time"],
            format="%Y-%m-%d %H:%M:%S",
            errors="raise"
        )
    except Exception as e:
        raise ValueError(f"Datetime parsing failed after normalization: {e}")

    # ----------------------------
    # Overnight flights
    # ----------------------------
    overnight = df["Arrival Datetime"] < df["Departure Datetime"]
    df.loc[overnight, "Arrival Datetime"] += timedelta(days=1)

    if overnight.sum():
        log.info("Corrected %d overnight flight(s).", overnight.sum())

    # ----------------------------
    # Gate 3: positive duration
    # ----------------------------
    duration = (
        df["Arrival Datetime"] - df["Departure Datetime"]
    ).dt.total_seconds() / 60

    bad_dur = df[duration <= 0]
    if not bad_dur.empty:
        raise ValueError(
            f"{len(bad_dur)} flight(s) have zero/negative duration:\n"
            f"{bad_dur[['Flight Number','Board Point','Off Point','Start Time','End Time']]}"
        )

    # ----------------------------
    # Gate 4: self-loops (configurable)
    # ----------------------------
    selfloops = df[df["Board Point"] == df["Off Point"]]

    if not selfloops.empty:
        if getattr(config, "ALLOW_SELF_LOOPS", False):
            log.warning(
                "%d self-loop flight(s) detected (allowed by config).",
                len(selfloops)
            )
        else:
            raise ValueError(
                f"{len(selfloops)} flight(s) depart and arrive at same airport."
            )

    # ----------------------------
    # Gate 5: capacity validation
    # ----------------------------
    if not pd.api.types.is_numeric_dtype(df["Capacity"]):
        raise ValueError("Capacity column must be numeric.")

    if (df["Capacity"] <= 0).any():
        bad_cap = df[df["Capacity"] <= 0]
        raise ValueError(
            f"{len(bad_cap)} flight(s) have invalid capacity:\n"
            f"{bad_cap[['Flight Number','Capacity']]}"
        )

    # ----------------------------
    # Unique IDs
    # ----------------------------
    df["Unique_Flight_ID"] = (
        "F" + df.index.astype(str) + "_" + df["Flight Number"].astype(str)
    )

    # ----------------------------
    # Aircraft type encoding
    # ----------------------------
    df["Aircraft_Type"] = df["Config"].map(config.AIRCRAFT_TYPE_MAP)

    unknown = df[df["Aircraft_Type"].isnull()]["Config"].unique()
    if len(unknown):
        log.warning(
            "Unknown Config values (defaulting to NARROW): %s",
            list(unknown)
        )
        df["Aircraft_Type"] = df["Aircraft_Type"].fillna("NARROW")

    # ----------------------------
    # Duplicate detection
    # ----------------------------
    dupes = df.duplicated(
        subset=[
            "Aircraft Registration",
            "Flight Number",
            "Departure Datetime"
        ]
    )

    if dupes.any():
        raise ValueError(f"Duplicate flights detected: {dupes.sum()}")

    # ----------------------------
    # Sorting (important downstream)
    # ----------------------------
    df = df.sort_values("Departure Datetime").reset_index(drop=True)

    # ----------------------------
    # Summary logging
    # ----------------------------
    log.info("Loaded %d flights.", len(df))

    for atype, cnt in df["Aircraft_Type"].value_counts().items():
        log.info("  %s: %d flights", atype, cnt)

    log.info(
        "Fleet: %d tails | %d airports | %d dates",
        df["Aircraft Registration"].nunique(),
        df["Board Point"].nunique(),
        df["Flight Date"].nunique(),
    )

    log.info(
        "Time range: %s → %s",
        df["Departure Datetime"].min(),
        df["Arrival Datetime"].max(),
    )

    return df