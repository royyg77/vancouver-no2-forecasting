"""Graph model inputs: station grid, observed-value mask, station coordinates and distances."""

import numpy as np
import pandas as pd

from pipeline import config, features


def build_graph_inputs(max_dist_km: float = 25.0) -> dict:
    """Prepare node features, missingness masks, and 25 km adjacency matrix for the GNN."""
    grid = pd.read_parquet(config.CLEAN / "clean_grid.parquet")
    stations = pd.read_parquet(config.CLEAN / "stations.parquet")
    dist_df = pd.read_parquet(config.CLEAN / "station_distances.parquet")

    qualifying_ids = features.get_qualifying_station_ids(stations)
    air_meta = stations.set_index("station_id").loc[qualifying_ids]

    # Node feature tensor: shape (T_hours, N_stations, 2) -> [NO2, O3]
    no2_cols = [f"no2_{sid}" for sid in qualifying_ids]
    o3_cols = [f"o3_{sid}" for sid in qualifying_ids]

    no2_vals = grid[no2_cols].to_numpy(dtype="float32")
    o3_vals = grid.reindex(columns=o3_cols).to_numpy(dtype="float32") # stations with no O3 column (Langdale) get blank O3
    obs_mask = ~np.isnan(no2_vals) # True where NO2 sensor reading is present
    o3_mask = ~np.isnan(o3_vals) # True where an O3 reading is present, so zero-filled O3 isn't read as data

    # Fill missing inputs with 0.0 for tensor math while preserving obs_mask for loss/attention
    node_features = np.stack([np.nan_to_num(no2_vals, nan=0.0), np.nan_to_num(o3_vals, nan=0.0)], axis=-1)

    # Pairwise distance matrix (km) & 25 km spatial adjacency matrix
    dist_km = dist_df.loc[qualifying_ids, qualifying_ids].to_numpy(dtype="float32")
    adj_25km = ((dist_km > 0) & (dist_km <= max_dist_km)).astype("float32")

    return {
        "timestamps_utc": grid.index,
        "station_ids": qualifying_ids,
        "stations": air_meta,
        "node_features": node_features, # (T, 27, 2)
        "obs_mask": obs_mask, # (T, 27)
        "o3_mask": o3_mask, # (T, 27)
        "dist_km": dist_km, # (27, 27)
        "adj_25km": adj_25km, # (27, 27)
    }