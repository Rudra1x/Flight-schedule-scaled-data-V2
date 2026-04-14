# src/data_processor.py
"""
Phase 1 — Data Engineering.

Responsibilities:
  1. Load raw CSV and drop junk columns.
  2. Validate required columns and null values (fail fast with a clear error
     rather than crashing 40 minutes later inside the QUBO).
  3. Parse datetime strings into proper datetime objects (handle overnight flights).
  4. Assign Unique_Flight_ID (prevents ambiguity if flight numbers repeat).
  5. Encode Aircraft_Type (NARROW / WIDE) from the Config column.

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
    bad_nulls   = null_counts[null_counts > 0]
    if not bad_nulls.empty:
        raise ValueError(f"Null values in critical columns:\n{bad_nulls}")
    log.info("Null-value check passed.")

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build datetime columns, Unique_Flight_ID, and Aircraft_Type.

    Unique_Flight_ID format: F{dataframe_index}_{FlightNumber}
    The index prefix guarantees uniqueness even if flight numbers are re-used
    across different tails or dates.
    """
    log.info("Engineering features...")
    df = df.copy()

    # Parse datetimes
    df["Departure Datetime"] = pd.to_datetime(
        df["Flight Date"] + " " + df["Start Time"]
    )
    df["Arrival Datetime"] = pd.to_datetime(
        df["Flight Date"] + " " + df["End Time"]
    )

    # Overnight flights: arrival before departure on the clock
    overnight = df["Arrival Datetime"] < df["Departure Datetime"]
    df.loc[overnight, "Arrival Datetime"] += timedelta(days=1)
    if overnight.sum():
        log.info("Corrected %d overnight flight(s).", overnight.sum())

    # Gate 3: positive flight duration
    duration = (df["Arrival Datetime"] - df["Departure Datetime"]).dt.total_seconds() / 60
    bad_dur  = df[duration <= 0]
    if not bad_dur.empty:
        raise ValueError(
            f"{len(bad_dur)} flight(s) have zero or negative duration:\n"
            f"{bad_dur[['Flight Number','Board Point','Off Point','Start Time','End Time']]}"
        )

    # Gate 4: no self-loops (depart == arrive airport)
    selfloops = df[df["Board Point"] == df["Off Point"]]
    if not selfloops.empty:
        raise ValueError(
            f"{len(selfloops)} flight(s) depart and arrive at the same airport."
        )

    # Unique IDs
    df["Unique_Flight_ID"] = (
        "F" + df.index.astype(str) + "_" + df["Flight Number"].astype(str)
    )

    # Aircraft type encoding
    df["Aircraft_Type"] = df["Config"].map(config.AIRCRAFT_TYPE_MAP)
    unknown = df[df["Aircraft_Type"].isnull()]["Config"].unique()
    if len(unknown):
        log.warning("Unknown Config values (defaulting to NARROW): %s", unknown)
        df["Aircraft_Type"] = df["Aircraft_Type"].fillna("NARROW")

    # Summary
    log.info("Loaded %d flights.", len(df))
    for atype, cnt in df["Aircraft_Type"].value_counts().items():
        log.info("  %s: %d flights", atype, cnt)
    log.info(
        "Fleet: %d unique tails | %d airports | Date: %s",
        df["Aircraft Registration"].nunique(),
        df["Board Point"].nunique(),
        df["Flight Date"].iloc[0],
    )

    return df