"""Tests for src/extract.py.

Builds a tiny synthetic simulation in AirfRANS's on-disk format: a NACA 2412
surface plus a small O-grid of quads around it, with an analytic pressure field
Cp = -2y. For that field the pressure force has a closed form, by the divergence
theorem: Force/q = -∮ Cp n ds = (0, 2*Area), so cl_p = 2A cos(alpha) and
cd_p = 2A sin(alpha). That checks the ordering, the Cp scaling and the integration
against an exact answer, without downloading the real dataset.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import pyvista as pv
from airfrans.naca_generator import naca_generator

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import extract  # noqa: E402

U_INF, ALPHA = 50.0, 5.0
NAME = f"airFoil2D_SST_{U_INF}_{ALPHA}_2.0_4.0_12.0"


def _outward_point_normals(xy: np.ndarray) -> np.ndarray:
    seg = np.roll(xy, -1, axis=0) - xy
    seg_n = np.stack([seg[:, 1], -seg[:, 0]], axis=1)  # outward for a CCW loop
    seg_n /= np.linalg.norm(seg_n, axis=1, keepdims=True)
    n = seg_n + np.roll(seg_n, 1, axis=0)
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def _polygon_area(xy: np.ndarray) -> float:
    x, y = xy[:, 0], xy[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def make_fake_simulation(root: Path, name: str = NAME, n_rings: int = 6, h: float = 0.01, seed: int = 0) -> np.ndarray:
    """Write <root>/<name>/{name}_internal.vtu and _aerofoil.vtp. Returns the CCW surface loop."""
    xy = naca_generator([2.0, 4.0, 12.0], nb_samples=80, verbose=False)[:-1]  # drop repeated TE
    n = len(xy)
    n_out = _outward_point_normals(xy)
    q = 0.5 * U_INF**2

    def p_kin(y):  # kinematic pressure for Cp = -2y
        return q * (-2.0 * y)

    # Internal O-grid: ring 0 is the wall.
    rings = np.concatenate([xy + k * h * n_out for k in range(n_rings + 1)])
    pts = np.column_stack([rings, np.full(len(rings), 0.5)])
    quads = [[k * n + i, k * n + (i + 1) % n, (k + 1) * n + (i + 1) % n, (k + 1) * n + i]
             for k in range(n_rings) for i in range(n)]
    internal = pv.UnstructuredGrid({pv.CellType.QUAD: np.array(quads)}, pts)
    ring_idx = np.repeat(np.arange(n_rings + 1), n)
    a = np.deg2rad(ALPHA)
    u = np.zeros((len(pts), 3))
    u[:, 0] = U_INF * np.cos(a) * ring_idx / n_rings
    u[:, 1] = U_INF * np.sin(a) * ring_idx / n_rings
    internal.point_data["U"] = u
    internal.point_data["p"] = p_kin(pts[:, 1])
    internal.point_data["nut"] = np.zeros(len(pts))
    internal.point_data["implicit_distance"] = -h * ring_idx.astype(float)

    # Airfoil patch: same nodes, but shuffled so the extractor has to reorder them.
    perm = np.random.default_rng(seed).permutation(n)
    inv = np.argsort(perm)
    seg = [(inv[i], inv[(i + 1) % n]) for i in range(n)]
    np.random.default_rng(seed + 1).shuffle(seg)
    airfoil = pv.PolyData(np.column_stack([xy[perm], np.full(n, 0.5)]),
                          lines=np.array([[2, s, t] for s, t in seg]).ravel())
    airfoil.point_data["U"] = np.zeros((n, 3))
    airfoil.point_data["p"] = p_kin(xy[perm, 1])
    airfoil.point_data["nut"] = np.zeros(n)
    airfoil.point_data["Normals"] = np.column_stack([-n_out[perm], np.zeros(n)])  # AirfRANS normals point inward

    d = root / name
    d.mkdir(parents=True)
    internal.save(d / f"{name}_internal.vtu")
    airfoil.save(d / f"{name}_aerofoil.vtp")
    return xy


def test_parse_name_4_and_5_digit():
    r4 = extract.parse_name("airFoil2D_SST_31.677_-0.742_2.926_5.236_12.5")
    assert r4["naca_family"] == 4 and r4["naca4_m"] == 2.926 and r4["thickness"] == 12.5
    assert r4["u_inf"] == 31.677 and r4["alpha_deg"] == -0.742
    assert np.isnan(r4["naca5_l"])
    r5 = extract.parse_name("airFoil2D_SST_60.0_10.0_2.1_3.0_0.0_15.0")
    assert r5["naca_family"] == 5 and r5["naca5_q"] == 0.0 and r5["thickness"] == 15.0
    with pytest.raises(ValueError):
        extract.parse_name("airFoil2D_SST_60.0_10.0_2.1")


def test_integrate_cp_exact_on_linear_field():
    xy = naca_generator([2.0, 4.0, 12.0], nb_samples=80, verbose=False)[:-1]
    area = _polygon_area(xy)
    cl_p, cd_p = extract.integrate_cp(xy[:, 0], xy[:, 1], -2.0 * xy[:, 1], ALPHA)
    a = np.deg2rad(ALPHA)
    assert cl_p == pytest.approx(2 * area * np.cos(a), rel=1e-12)
    assert cd_p == pytest.approx(2 * area * np.sin(a), rel=1e-12)


def test_order_surface_loop_recovers_ccw_from_trailing_edge():
    xy = naca_generator([2.0, 4.0, 12.0], nb_samples=80, verbose=False)[:-1]
    n = len(xy)
    perm = np.random.default_rng(3).permutation(n)
    inv = np.argsort(perm)
    lines = np.array([(inv[i], inv[(i + 1) % n]) for i in range(n)])
    order = extract.order_surface_loop(lines, xy[perm])
    assert np.array_equal(xy[perm][order], xy)  # identical to the original CCW loop


def test_order_surface_loop_rejects_open_surface():
    xy = np.array([[1.0, 0.0], [0.5, 0.1], [0.0, 0.0], [0.5, -0.1]])
    with pytest.raises(ValueError):
        extract.order_surface_loop(np.array([[0, 1], [1, 2], [2, 3]]), xy)


def test_process_one_and_extract_end_to_end(tmp_path):
    xy = make_fake_simulation(tmp_path)
    (tmp_path / "manifest.json").write_text(json.dumps({"full_train": [NAME], "full_test": []}))

    row, surf = extract.process_one(str(tmp_path), NAME)
    area, a = _polygon_area(xy), np.deg2rad(ALPHA)
    assert np.allclose(surf[:, :2], xy)
    assert np.allclose(surf[:, 2], -2.0 * xy[:, 1])
    assert row["cl_pressure_from_cp"] == pytest.approx(2 * area * np.cos(a), rel=1e-10)
    # airfrans' own integration uses averaged point normals, so it agrees only approximately.
    assert row["cl_pressure"] == pytest.approx(row["cl_pressure_from_cp"], rel=2e-2)
    assert row["reynolds"] == pytest.approx(U_INF / 1.56e-5, rel=0.02)

    df = extract.extract(tmp_path, tmp_path / "out", workers=1)
    assert bool(df.loc[0, "full_train"]) and not bool(df.loc[0, "full_test"])
    z = np.load(tmp_path / "out" / "surface.npz")  # allow_pickle=False: names must be a plain string array
    assert z["offsets"].tolist() == [0, len(xy)]
    assert np.allclose(z["cp"], surf[:, 2])
    assert z["names"].tolist() == [NAME]
