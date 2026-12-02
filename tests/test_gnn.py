"""Graph model: output shape, a one-batch overfit check, and edge weights. Skipped without torch."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pipeline import config, graph, gnn # noqa: E402 (after the torch check on purpose)


@pytest.fixture(scope="module")
def inputs() -> dict:
    if not graph.GRAPH_FILE.exists():
        pytest.skip("run `python build.py graph` first")
    return graph.load_graph_inputs()


@pytest.fixture(scope="module")
def small_batch(inputs):
    ds = gnn.split_windows(inputs, "train")
    return next(iter(torch.utils.data.DataLoader(ds, batch_size=4)))


def first_batch(inputs: dict, use_o3: bool, size: int = 4):
    ds = gnn.split_windows(inputs, "train", use_o3=use_o3)
    return next(iter(torch.utils.data.DataLoader(ds, batch_size=size)))


@pytest.mark.parametrize("use_o3", [True, False])
def test_sample_and_output_shapes(inputs, use_o3):
    x, wind, cal, y, mask = first_batch(inputs, use_o3)
    n, f, c = len(inputs["station_ids"]), len(graph.node_feature_names(use_o3)), len(inputs["calendar_names"])
    w = config.GNN_WINDOW_HOURS
    assert f == (20 if use_o3 else 18)
    assert x.shape == (4, w, n, f)
    assert wind.shape == (4, w, 2)
    assert cal.shape == (4, gnn.N_AHEAD, c)
    assert y.shape == mask.shape == (4, n, gnn.N_AHEAD)
    gnn.set_seeds(0)
    model = gnn.build_model(inputs, use_o3=use_o3)
    assert model(x, wind, cal).shape == (4, n, gnn.N_AHEAD) == (4, 27, 72)


@pytest.mark.parametrize("use_o3", [True, False])
def test_model_refuses_windows_with_the_other_ozone_setting(inputs, use_o3):
    x, wind, cal, _, _ = first_batch(inputs, not use_o3)
    model = gnn.build_model(inputs, use_o3=use_o3)
    with pytest.raises(ValueError, match="same use_o3"):
        model(x, wind, cal)


def test_one_batch_overfit(inputs, small_batch):
    """If the model can't fit two samples, it is broken.

    Two samples and hidden 64 on purpose: the output layer is linear in [memory, calendar]
    (64 + 11 numbers), so it can match all 72 hours exactly only for at most that many
    (sample, station) rows: 2 × 27 = 54 fits, 4 × 27 = 108 doesn't.
    """
    x, wind, cal, y, mask = (t[:2] for t in small_batch)
    gnn.set_seeds(0)
    model = gnn.build_model(inputs, hidden=64)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    first = float(gnn.masked_mse(model(x, wind, cal), y, mask).detach())
    for _ in range(400):
        loss = gnn.masked_mse(model(x, wind, cal), y, mask)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert float(loss.detach()) < 0.01, (first, float(loss.detach()))


def test_calm_hour_weights_depend_on_distance_only(inputs):
    dist = torch.as_tensor(inputs["dist_km"])
    bearings = torch.as_tensor(inputs["bearings"])
    nb = torch.as_tensor(inputs["neighbours"], dtype=torch.float32)
    calm = gnn.edge_weights(dist, bearings, nb, torch.zeros(1, 2))[0]
    dist_only = gnn.edge_weights(dist, bearings, nb, torch.tensor([[5.0, -3.0]]), use_wind=False)[0]
    assert torch.allclose(calm, dist_only, atol=1e-6)

    rows = calm.sum(-1)
    has_nb = nb.sum(-1) > 0
    assert torch.allclose(rows[has_nb], torch.ones(int(has_nb.sum())), atol=1e-5)
    assert (rows[~has_nb] == 0).all()
    assert (calm.diagonal() == 0).all() and (calm[nb == 0] == 0).all()


def test_west_wind_favours_the_downwind_station():
    """Three stations on an east-west line, 10 km apart: under a west wind, the middle station
    takes more from its western neighbour (upwind) than from its eastern one."""
    lat = np.array([49.2, 49.2, 49.2])
    lon = np.array([-123.2, -123.06, -122.92])
    bearings = torch.as_tensor(graph.station_bearings(lat, lon))
    dist = torch.tensor([[0.0, 10.0, 20.0], [10.0, 0.0, 10.0], [20.0, 10.0, 0.0]])
    nb = torch.as_tensor(graph.neighbour_mask(dist.numpy()), dtype=torch.float32)
    w = gnn.edge_weights(dist, bearings, nb, torch.tensor([[5.0, 0.0]]))[0] # blowing toward the east
    assert w[1, 0] > w[1, 2]
