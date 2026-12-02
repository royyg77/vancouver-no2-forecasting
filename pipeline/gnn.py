"""Graph model (GNN): forecast windows, wind-aware edge weights, the message-passing GRU forecaster,
masked training, and predictions as rows for evaluate.score().

Needs torch (requirements-gnn.txt). Nothing else in pipeline/ imports this module, so
`import pipeline` and the table tests run without torch. Inputs come from graph.load_graph_inputs().
"""

import copy
import random

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from pipeline import config, evaluate, graph

N_AHEAD = len(config.HORIZONS)
MS_TO_KMH = 3.6
LINKS = ("none", "distance", "wind") # allowed values of the links setting


def pick_device() -> torch.device:
    """NVIDIA GPU (e.g. Colab) if there is one, else Apple GPU (MPS), else CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seeds(seed: int = config.GNN_SEED) -> None:
    """Seed Python, numpy and torch. GPU (MPS) kernels may still differ slightly between runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------- samples ----------

class GraphWindows(Dataset):
    """One sample per forecast origin, cut from the saved arrays when asked for (not stored).

    For the origin at grid row p:
    - X (W, N, F): node inputs, rows p - W ... p - 1 (graph.cut_window), F = len(graph.node_feature_names(use_o3)):
      NO2 and its mask, with use_o3 also the station's own O3 and its mask, then weather and calendar
    - wind (W, 2): filled YVR wind in m/s, same rows (for the edge weights)
    - cal (72, C): calendar of the target rows p ... p + 71
    - y (N, 72): unfilled NO2 targets, z-scored; blanks are 0
    - y_mask (N, 72): 1 where the target was measured
    """

    def __init__(
            self,
            inputs: dict,
            positions: np.ndarray,
            window: int = config.GNN_WINDOW_HOURS,
            use_o3: bool = config.GNN_USE_O3,
        ):
        self.inputs = inputs
        self.positions = np.asarray(positions, dtype="int64")
        self.window = window
        self.use_o3 = use_o3
        y_z = (inputs["no2_ppb"] - inputs["no2_mean"]) / inputs["no2_std"] # (T, N), blanks stay NaN
        self.y_mask = (~np.isnan(y_z)).astype("float32")
        self.y = np.nan_to_num(y_z, nan=0.0).astype("float32")

    def __len__(self) -> int:
        return len(self.positions)

    def __getitem__(self, k: int):
        p = int(self.positions[k])
        future = slice(p, p + N_AHEAD)
        return (
            torch.from_numpy(graph.cut_window(self.inputs, p, self.window, self.use_o3)),
            torch.from_numpy(self.inputs["wind_uv_ms"][p - self.window:p]),
            torch.from_numpy(self.inputs["calendar"][future]),
            torch.from_numpy(np.ascontiguousarray(self.y[future].T)),
            torch.from_numpy(np.ascontiguousarray(self.y_mask[future].T)),
        )


def split_windows(
        inputs: dict,
        split: str,
        window: int = config.GNN_WINDOW_HOURS,
        use_o3: bool = config.GNN_USE_O3,
    ) -> GraphWindows:
    return GraphWindows(inputs, inputs["origin_position"][inputs["origin_split"] == split], window, use_o3)


# ---------- edge weights ----------

def edge_weights(
        dist_km: torch.Tensor,
        bearings: torch.Tensor,
        neighbours: torch.Tensor,
        wind_uv_ms: torch.Tensor,
        calm_kmh: float = config.GNN_CALM_KMH,
        links: str = config.GNN_LINKS,
    ) -> torch.Tensor:
    """Weight from station j into station i at [..., i, j], for each hour of wind (..., 2) → (..., N, N).

    links="wind": (along-wind speed from j toward i in km/h, negatives set to 0, + calm_kmh) / distance.
    links="distance": 1 / distance (wind is ignored).
    Zero outside the neighbour mask and on the diagonal; each row then sums to 1, or stays 0
    for a station with no neighbours. links="none" has no edge weights at all (the model skips this).
    """
    if links not in ("distance", "wind"):
        raise ValueError(f"edge weights need links='distance' or 'wind', got {links!r}")
    safe_dist = torch.where(neighbours > 0, dist_km, torch.ones_like(dist_km))
    if links == "wind":
        wind_kmh = wind_uv_ms * MS_TO_KMH
        along = (wind_kmh[..., None, None, :] * bearings).sum(-1) # u · e_x + v · e_y, e = unit vector from j to i
        w = (torch.relu(along) + calm_kmh) / safe_dist
    else:
        w = (1.0 / safe_dist).expand(*wind_uv_ms.shape[:-1], *dist_km.shape)
    w = w * neighbours
    return w / w.sum(-1, keepdim=True).clamp_min(1e-12)


# ---------- model ----------

class GNNForecaster(nn.Module):
    """Reads the window hour by hour: each station encodes its inputs, takes in a weighted mix of its
    neighbours' current states, and updates its memory with a GRU cell (weights shared by all stations).
    After the last hour, one linear layer per hour ahead turns [memory, calendar of that hour] into
    a prediction, all 72 at once. Output (B, N, 72) in z-score units.

    links sets the neighbours' part (see edge_weights): "wind" or "distance" weight the neighbours'
    states; "none" makes the neighbour message zero for every station and hour, so each station reads
    only its own inputs. The layers are the same in all three, so with "none" the neighbour layer is unused.

    use_o3 records whether the inputs include ozone (n_features must match graph.node_feature_names(use_o3));
    a window with a different number of inputs is refused.
    """

    def __init__(
            self,
            n_features: int,
            n_calendar: int,
            dist_km: np.ndarray,
            bearings: np.ndarray,
            neighbours: np.ndarray,
            hidden: int = config.GNN_HIDDEN,
            calm_kmh: float = config.GNN_CALM_KMH,
            links: str = config.GNN_LINKS,
            use_o3: bool = config.GNN_USE_O3,
        ):
        super().__init__()
        if links not in LINKS:
            raise ValueError(f"links must be one of {LINKS}, got {links!r}")
        expected = len(graph.node_feature_names(use_o3))
        if n_features != expected:
            raise ValueError(f"use_o3={use_o3} means {expected} inputs per station, but n_features is {n_features}")
        self.n_features = n_features
        self.use_o3 = use_o3
        self.hidden = hidden
        self.calm_kmh = calm_kmh
        self.links = links
        self.register_buffer("dist_km", torch.as_tensor(dist_km, dtype=torch.float32))
        self.register_buffer("bearings", torch.as_tensor(bearings, dtype=torch.float32))
        self.register_buffer("neighbours", torch.as_tensor(neighbours, dtype=torch.float32))
        self.encode = nn.Linear(n_features, hidden)
        self.message = nn.Linear(hidden, hidden)
        self.gru = nn.GRUCell(2 * hidden, hidden)
        bound = (hidden + n_calendar) ** -0.5 # same scale as nn.Linear's default
        self.out_weight = nn.Parameter(torch.empty(N_AHEAD, hidden + n_calendar).uniform_(-bound, bound))
        self.out_bias = nn.Parameter(torch.zeros(N_AHEAD))

    def forward(self, x: torch.Tensor, wind: torch.Tensor, cal: torch.Tensor) -> torch.Tensor:
        b, w, n, f = x.shape
        if f != self.n_features:
            raise ValueError(
                f"the model was built with use_o3={self.use_o3} ({self.n_features} inputs per station), "
                f"but the windows have {f}; build the model and the windows with the same use_o3"
            )
        no_links = self.links == "none"
        if not no_links:
            adj = edge_weights(self.dist_km, self.bearings, self.neighbours, wind, self.calm_kmh, self.links) # (B, W, N, N)
        h = x.new_zeros(b, n, self.hidden)
        for k in range(w):
            e = self.encode(x[:, k])
            if no_links:
                m = torch.zeros_like(h) # no neighbour information
            else:
                m = adj[:, k] @ self.message(h) # neighbours' current states, weighted
            h = self.gru(torch.cat([e, m], -1).reshape(b * n, -1), h.reshape(b * n, -1)).reshape(b, n, -1)
        head_in = torch.cat([
            h[:, :, None, :].expand(b, n, N_AHEAD, self.hidden),
            cal[:, None, :, :].expand(b, n, N_AHEAD, cal.shape[-1]),
        ], -1) # (B, N, 72, H + C)
        return (head_in * self.out_weight).sum(-1) + self.out_bias


def build_model(inputs: dict, use_o3: bool = config.GNN_USE_O3, **kwargs) -> GNNForecaster:
    """The forecaster for these inputs; use_o3 must match the windows it will read (split_windows)."""
    return GNNForecaster(
        n_features=len(graph.node_feature_names(use_o3)),
        use_o3=use_o3,
        n_calendar=len(inputs["calendar_names"]),
        dist_km=inputs["dist_km"],
        bearings=inputs["bearings"],
        neighbours=inputs["neighbours"],
        **kwargs,
    )


# ---------- training ----------

def masked_mse(pred: torch.Tensor, y: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean squared error over measured target hours only; every station's hours count equally."""
    return ((pred - y) ** 2 * mask).sum() / mask.sum().clamp_min(1.0)


def _batches(ds: Dataset, batch_size: int, shuffle: bool, seed: int = config.GNN_SEED) -> DataLoader:
    gen = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=gen if shuffle else None)


@torch.no_grad()
def dataset_loss(model: GNNForecaster, ds: Dataset, batch_size: int = 256, device=None) -> float:
    """masked_mse over a whole dataset (summed over all its measured target hours)."""
    device = device or next(model.parameters()).device
    model.eval()
    sq, count = 0.0, 0.0
    for x, wind, cal, y, mask in _batches(ds, batch_size, shuffle=False):
        x, wind, cal, y, mask = (t.to(device) for t in (x, wind, cal, y, mask))
        sq += float(((model(x, wind, cal) - y) ** 2 * mask).sum())
        count += float(mask.sum())
    return sq / max(count, 1.0)


def train_model(
        model: GNNForecaster,
        train_ds: Dataset,
        val_ds: Dataset,
        lr: float = config.GNN_LR,
        batch_size: int = config.GNN_BATCH,
        max_epochs: int = config.GNN_MAX_EPOCHS,
        patience: int = config.GNN_PATIENCE,
        seed: int = config.GNN_SEED,
        device=None,
        log=print,
    ) -> pd.DataFrame:
    """Adam on shuffled batches of training origins. After each epoch, the loss on val (2023);
    the best model is kept and loaded back at the end; training stops after `patience` epochs
    without a better val loss. Returns one row per epoch.
    """
    set_seeds(seed)
    device = device or pick_device()
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loader = _batches(train_ds, batch_size, shuffle=True, seed=seed)
    history, best_loss, best_state, since_best = [], float("inf"), None, 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        sq, count = 0.0, 0.0
        for x, wind, cal, y, mask in loader:
            x, wind, cal, y, mask = (t.to(device) for t in (x, wind, cal, y, mask))
            pred = model(x, wind, cal)
            loss = masked_mse(pred, y, mask)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sq += float(loss.detach()) * float(mask.sum())
            count += float(mask.sum())
        val_loss = dataset_loss(model, val_ds, device=device)
        history.append({"epoch": epoch, "train_loss": sq / count, "val_loss": val_loss})
        log(f"epoch {epoch:3d}  train {sq / count:.4f}  val {val_loss:.4f}")

        if val_loss < best_loss:
            best_loss, best_state, since_best = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            since_best += 1
            if since_best >= patience:
                log(f"stopped: no better val loss for {patience} epochs")
                break

    model.load_state_dict(best_state)
    return pd.DataFrame(history)


# ---------- predictions and scoring ----------

@torch.no_grad()
def predict(model: GNNForecaster, ds: Dataset, batch_size: int = 256, device=None) -> np.ndarray:
    """Predictions for every origin of the dataset, in z-score units → (S, N, 72)."""
    device = device or next(model.parameters()).device
    model.eval()
    out = [model(x.to(device), wind.to(device), cal.to(device)).cpu().numpy() for x, wind, cal, _, _ in _batches(ds, batch_size, shuffle=False)]
    return np.concatenate(out)


def predictions_to_rows(pred_z: np.ndarray, issue_utc: pd.Series, inputs: dict) -> pd.DataFrame:
    """(S, N, 72) z-scores → one row per (issue_utc, h, station_id) with the prediction in ppb.

    Predictions are clipped at 0 ppb: NO2 can't be negative, and since every reading is >= 0,
    raising a negative forecast to 0 never increases its error.
    """
    s, n, a = pred_z.shape
    pred_ppb = pred_z * inputs["no2_std"][None, :, None] + inputs["no2_mean"][None, :, None]
    pred_ppb = np.maximum(pred_ppb, 0.0) # the output layer is linear in z-space, so it can go below 0 ppb
    return pd.DataFrame({
        "issue_utc": np.repeat(pd.DatetimeIndex(issue_utc), n * a),
        "h": np.tile(np.array(config.HORIZONS, dtype="int64"), s * n),
        "station_id": np.tile(np.repeat(inputs["station_ids"], a), s),
        "pred": pred_ppb.reshape(-1).astype("float32"),
    })


def predict_split_rows(model: GNNForecaster, inputs: dict, split: str) -> pd.DataFrame:
    """Predict every origin of a split and return them as rows (see predictions_to_rows).
    The windows use the model's own use_o3.
    """
    origins = graph.origins_frame(inputs)
    origins = origins[origins["split"] == split]
    pred_z = predict(model, GraphWindows(inputs, origins["position"].to_numpy(), use_o3=model.use_o3))
    return predictions_to_rows(pred_z, origins["issue_utc"], inputs)


def join_predictions(rows: pd.DataFrame, table: pd.DataFrame, station_id: str) -> np.ndarray:
    """Each table row's prediction for station_id, matched on (issue_utc, h); NaN where there is none."""
    pred = rows.loc[rows["station_id"] == station_id].set_index(["issue_utc", "h"])["pred"]
    keys = pd.MultiIndex.from_arrays([table["issue_utc"], table["h"].astype("int64")])
    return pred.reindex(keys).to_numpy(dtype="float64")


def score_station(rows: pd.DataFrame, table: pd.DataFrame, grid: pd.DataFrame, station_id: str) -> pd.DataFrame:
    """evaluate.score() on a station's model table (one split), exactly as for LightGBM."""
    return evaluate.score(table, join_predictions(rows, table, station_id), evaluate.training_stats(grid, station_id))
