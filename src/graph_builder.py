# src/graph_builder.py
"""
Phase 2 — Feasibility Filtering and Graph Construction.

Key design decisions:
  - Vectorized pd.merge instead of nested iterrows loops (6-10x faster).
  - Type compatibility enforced at edge-generation time: NARROW flights
    can only connect to NARROW flights, WIDE to WIDE. This means cross-type
    edges are structurally impossible in the graph — no downstream sanitizer needed.
  - Self-loop guard: a flight cannot connect to itself.
  - Logs chain-starter / chain-ender counts so rotation_generator.py can
    predict its feasibility before running.

Output:
  - edges_df: DataFrame of valid (From_Flight, To_Flight, TAT_mins, Weight)
  - G: NetworkX DiGraph with node attributes (departure, arrival, origin,
       destination, capacity, aircraft_type)
"""
import pandas as pd
import networkx as nx
from datetime import timedelta
import config
from logger import log


def generate_feasible_edges(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the feasibility-filtered edge table using a vectorized cross-join.

    The merge logic:
      1. For every pair of flights (arr, dep) at the same airport,
         check that dep departs at least MIN_TAT minutes after arr arrives
         and at most MAX_WAIT minutes later.
      2. Exclude self-connections (same Unique_Flight_ID on both sides).
      3. Exclude cross-type connections (NARROW <-> WIDE).

    Weight = TAT_minutes * COST_PER_MINUTE_IDLE so the optimizer naturally
    prefers tighter turnarounds (lower weight = lower cost).
    """
    log.info("Feasibility filtering (vectorized)...")

    min_tat  = config.MIN_TAT_MINUTES
    max_wait = config.MAX_WAIT_MINUTES

    # Prepare arrival and departure tables
    arr = df[["Unique_Flight_ID", "Off Point",
              "Arrival Datetime", "Aircraft_Type"]].copy()
    arr.columns = ["From_Flight", "Airport", "Arr_Time", "Arr_Type"]

    dep = df[["Unique_Flight_ID", "Board Point",
              "Departure Datetime", "Aircraft_Type"]].copy()
    dep.columns = ["To_Flight", "Airport", "Dep_Time", "Dep_Type"]

    # Cross-join on shared airport
    merged = pd.merge(arr, dep, on="Airport")

    # Compute TAT and apply all filters in one vectorised pass
    merged["TAT_mins"] = (
        merged["Dep_Time"] - merged["Arr_Time"]
    ).dt.total_seconds() / 60

    mask = (
        (merged["TAT_mins"] >= min_tat) &        # minimum turnaround
        (merged["TAT_mins"] <= max_wait) &        # maximum ground wait
        (merged["From_Flight"] != merged["To_Flight"]) &  # no self-loops
        (merged["Arr_Type"]   == merged["Dep_Type"])      # type compatibility
    )
    edges_df = merged[mask].copy()
    edges_df["Weight"] = edges_df["TAT_mins"] * config.COST_PER_MINUTE_IDLE

    edges_df = edges_df[[
        "From_Flight", "To_Flight", "Airport", "TAT_mins", "Weight"
    ]].reset_index(drop=True)

    log.info(
        "Feasibility filter: %d feasible edges from %d flights "
        "(%d theoretical combinations, type-pure by construction).",
        len(edges_df), len(df), len(df) ** 2,
    )

    # Structural insight: predict orphan risk for rotation generator
    out_deg   = edges_df.groupby("From_Flight").size()
    in_deg    = edges_df.groupby("To_Flight").size()
    no_out    = set(df["Unique_Flight_ID"]) - set(out_deg.index)
    no_in     = set(df["Unique_Flight_ID"]) - set(in_deg.index)
    fleet_size = df["Aircraft Registration"].nunique()
    log.info(
        "Chain-starters (no incoming): %d | Chain-enders (no outgoing): %d",
        len(no_in), len(no_out),
    )
    log.info(
        "Theoretical minimum spare chains: max(0, %d - %d) = %d",
        len(no_in), fleet_size, max(0, len(no_in) - fleet_size),
    )

    return edges_df


def build_directed_graph(nodes_df: pd.DataFrame,
                         edges_df: pd.DataFrame) -> nx.DiGraph:
    """
    Convert the filtered edge table into a NetworkX DiGraph.

    Node attributes are stored here so downstream modules never have to
    query the DataFrame again — they use graph.nodes[fid]['departure'] etc.
    This is critical for the rotation generator which needs fast attribute
    access inside tight loops.
    """
    log.info("Building directed graph...")
    G = nx.DiGraph()

    # Add nodes with full metadata
    for _, row in nodes_df.iterrows():
        G.add_node(
            row["Unique_Flight_ID"],
            departure     = row["Departure Datetime"],
            arrival       = row["Arrival Datetime"],
            origin        = row["Board Point"],
            destination   = row["Off Point"],
            capacity      = row["Capacity"],
            aircraft_type = row["Aircraft_Type"],
            registration  = row["Aircraft Registration"],
        )

    # Add edges with cost weights
    for _, row in edges_df.iterrows():
        G.add_edge(
            row["From_Flight"],
            row["To_Flight"],
            weight    = row["Weight"],
            tat_mins  = row["TAT_mins"],
            airport   = row["Airport"],
        )

    log.info(
        "Graph built: %d nodes | %d edges.",
        G.number_of_nodes(), G.number_of_edges(),
    )
    return G