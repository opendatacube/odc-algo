# This file is part of the Open Data Cube, see https://opendatacube.org for more information
#
# Copyright (c) 2015-2026 ODC Contributors
# SPDX-License-Identifier: Apache-2.0
import importlib.util
import sys

import dask
import dask.array as da
import numpy as np
import pytest
from xarray import DataArray, Dataset

from odc.algo import geomedian_with_mads, rust_geomedian, rust_geomedian_with_mads

HAS_DATACUBE_COMPUTE = importlib.util.find_spec("datacube_compute") is not None
HAS_GEOMAD = importlib.util.find_spec("geomad") is not None


def test_rust_geomedian_missing_dependency_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "datacube_compute", None)

    arr = np.ones((2, 2, 1, 2), dtype=np.float32)
    with pytest.raises(ImportError, match=r"odc-algo\[rust\]"):
        rust_geomedian(arr)

    da_tyx = DataArray(
        da.from_array(np.ones((2, 2, 2), dtype=np.float32), chunks=(2, 2, 2)),
        dims=["time", "y", "x"],
    )
    ds = Dataset({"b1": da_tyx})
    with pytest.raises(ImportError, match=r"odc-algo\[rust\]"):
        rust_geomedian_with_mads(ds)


@pytest.mark.skipif(
    not HAS_DATACUBE_COMPUTE, reason="datacube-compute is not installed"
)
def test_rust_geomedian_float32():
    const_arr = np.full((4, 5, 3, 6), 2.5, dtype=np.float32)
    gm_const, mads_const = rust_geomedian(const_arr)
    assert gm_const.shape == (4, 5, 3)
    assert mads_const.shape == (4, 5, 3)
    assert gm_const.dtype == np.float32
    assert mads_const.dtype == np.float32
    np.testing.assert_allclose(gm_const, 2.5, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(mads_const, 0.0, atol=1e-5)

    rng = np.random.default_rng(42)
    rand_arr = rng.random((4, 5, 3, 6), dtype=np.float32)
    gm_rand, mads_rand = rust_geomedian(rand_arr)
    assert gm_rand.shape == (4, 5, 3)
    assert mads_rand.shape == (4, 5, 3)
    assert gm_rand.dtype == np.float32
    assert mads_rand.dtype == np.float32


@pytest.mark.skipif(
    not HAS_DATACUBE_COMPUTE, reason="datacube-compute is not installed"
)
@pytest.mark.parametrize(
    ("dtype", "fill", "nodata"),
    [
        (np.int16, 1200, -999),
        (np.uint16, 1200, 0),
    ],
)
def test_rust_geomedian_integers(dtype, fill, nodata):
    arr = np.full((3, 4, 2, 5), fill, dtype=dtype)

    # Default nodata=None path should rely on datacube-compute dtype defaults
    gm_default, mads_default = rust_geomedian(arr, scale=0.0001)
    assert gm_default.shape == (3, 4, 2)
    assert mads_default.shape == (3, 4, 3)
    assert gm_default.dtype == dtype
    assert mads_default.dtype == np.float32
    np.testing.assert_array_equal(gm_default, fill)

    # Explicit nodata + scale
    arr_with_nodata = arr.copy()
    arr_with_nodata[0, 0, :, 0] = nodata
    gm_explicit, mads_explicit = rust_geomedian(
        arr_with_nodata, nodata=nodata, scale=0.0001, offset=0.0
    )
    assert gm_explicit.shape == (3, 4, 2)
    assert mads_explicit.shape == (3, 4, 3)
    assert gm_explicit.dtype == dtype
    np.testing.assert_array_equal(gm_explicit, fill)


@pytest.mark.skipif(
    not HAS_DATACUBE_COMPUTE, reason="datacube-compute is not installed"
)
def test_rust_geomedian_with_mads_float32():
    nt, ny, nx = 5, 8, 9
    rng = np.random.default_rng(7)
    coords = {
        "time": np.arange(nt),
        "y": np.arange(ny) * 10,
        "x": np.arange(nx) * 10,
        "spatial_ref": "epsg:3577",
    }
    ds = Dataset(
        {
            "b1": DataArray(
                da.from_array(
                    rng.random((nt, ny, nx), dtype=np.float32), chunks=(2, 4, 5)
                ),
                dims=("time", "y", "x"),
            ),
            "b2": DataArray(
                da.from_array(
                    rng.random((nt, ny, nx), dtype=np.float32), chunks=(2, 4, 5)
                ),
                dims=("time", "y", "x"),
            ),
            "b3": DataArray(
                da.from_array(
                    rng.random((nt, ny, nx), dtype=np.float32), chunks=(2, 4, 5)
                ),
                dims=("time", "y", "x"),
            ),
        },
        coords=coords,
    )

    result = rust_geomedian_with_mads(ds, work_chunks=(4, 5))
    assert dask.is_dask_collection(result)

    computed = result.compute()
    assert not dask.is_dask_collection(computed)
    assert set(computed.data_vars) == {
        "b1",
        "b2",
        "b3",
        "emad",
        "smad",
        "bcmad",
        "count",
    }
    assert "spatial_ref" in computed.coords
    for name in ("b1", "b2", "b3", "emad", "smad", "bcmad"):
        assert computed[name].shape == (ny, nx)
        assert computed[name].dtype == np.float32
    assert computed["count"].shape == (ny, nx)
    assert computed["count"].dtype == np.uint16
    assert np.all(computed["count"].values == nt)


@pytest.mark.skipif(
    not HAS_DATACUBE_COMPUTE, reason="datacube-compute is not installed"
)
def test_rust_geomedian_with_mads_uint16():
    nt, ny, nx = 4, 6, 6
    b1_np = np.full((nt, ny, nx), 1500, dtype=np.uint16)
    b2_np = np.full((nt, ny, nx), 2500, dtype=np.uint16)
    # Mark two time steps as nodata for pixel (0, 0)
    b1_np[:2, 0, 0] = 0
    b2_np[:2, 0, 0] = 0

    ds = Dataset(
        {
            "b1": (
                ("time", "y", "x"),
                da.from_array(b1_np, chunks=(2, 3, 3)),
                {"nodata": 0},
            ),
            "b2": (
                ("time", "y", "x"),
                da.from_array(b2_np, chunks=(2, 3, 3)),
                {"nodata": 0},
            ),
        },
        coords={"time": np.arange(nt), "y": np.arange(ny), "x": np.arange(nx)},
    )

    result = rust_geomedian_with_mads(ds, scale=0.0001, work_chunks=(3, 3))
    computed = result.compute()

    assert computed["b1"].dtype == np.uint16
    assert computed["b2"].dtype == np.uint16
    for mad in ("emad", "smad", "bcmad"):
        assert computed[mad].dtype == np.float32
    assert computed["count"].dtype == np.uint16
    assert int(computed["count"].isel(y=0, x=0)) == 2
    assert int(computed["count"].isel(y=1, x=1)) == nt
    np.testing.assert_array_equal(computed["b1"].values, 1500)
    np.testing.assert_array_equal(computed["b2"].values, 2500)


@pytest.mark.skipif(
    not (HAS_DATACUBE_COMPUTE and HAS_GEOMAD),
    reason="requires both geomad and datacube-compute",
)
def test_rust_geomedian_matches_geomad():
    nt, ny, nx = 5, 4, 4
    rng = np.random.default_rng(123)
    ds = Dataset(
        {
            band: (
                ("time", "y", "x"),
                da.from_array(
                    rng.random((nt, ny, nx), dtype=np.float32), chunks=(5, 4, 4)
                ),
            )
            for band in ("b1", "b2", "b3")
        },
        coords={"time": np.arange(nt), "y": np.arange(ny), "x": np.arange(nx)},
    )

    rust_res = rust_geomedian_with_mads(ds, work_chunks=(4, 4)).compute()
    geomad_res = geomedian_with_mads(ds, work_chunks=(4, 4)).compute()

    for band in ("b1", "b2", "b3"):
        np.testing.assert_allclose(
            rust_res[band].values, geomad_res[band].values, rtol=1e-3, atol=1e-3
        )
    np.testing.assert_array_equal(rust_res["count"].values, geomad_res["count"].values)
