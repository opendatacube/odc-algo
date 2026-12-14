# This file is part of the Open Data Cube, see https://opendatacube.org for more information
#
# Copyright (c) 2015-2026 ODC Contributors
# SPDX-License-Identifier: Apache-2.0
import dask
import dask.array as da
import numpy as np
import pytest
import xarray as xr

from odc.algo import apply_numexpr, expr_eval, safe_div
from odc.algo._numexpr import apply_numexpr_np


def test_apply_numexpr_np():
    a = np.array([1.0, 2.0, 3.0], dtype="float32")
    b = np.array([4.0, 5.0, 6.0], dtype="float32")

    out = apply_numexpr_np("a + b * k", data={"a": a, "b": b}, k=2.0)
    np.testing.assert_allclose(out, [9.0, 12.0, 15.0])

    out_kw = apply_numexpr_np("a - b", a=a, b=b, dtype="float64")
    assert out_kw.dtype == np.float64
    np.testing.assert_allclose(out_kw, [-3.0, -3.0, -3.0])


def test_expr_eval():
    a = da.from_array(np.array([[1, 2], [3, 4]], dtype="int16"), chunks=(1, 2))
    b = da.from_array(np.array([[2, 2], [2, 2]], dtype="int16"), chunks=(1, 2))

    res = expr_eval("(a + b) * _half", {"a": a, "b": b}, dtype="float32", _half=0.5)
    assert dask.is_dask_collection(res)
    assert res.dtype == np.float32
    np.testing.assert_allclose(res.compute(), [[1.5, 2.0], [2.5, 3.0]])


def test_apply_numexpr_numpy_and_dask():
    red = xr.DataArray(
        np.array([[10, 20], [30, 40]], dtype="int16"),
        dims=("y", "x"),
        coords={"y": [0, 1], "x": [10, 20]},
        attrs={"nodata": -999},
    )
    nir = xr.DataArray(
        np.array([[30, 60], [30, 120]], dtype="int16"),
        dims=("y", "x"),
        coords={"y": [0, 1], "x": [10, 20]},
    )
    ds = xr.Dataset({"red": red, "nir": nir})

    ndvi = apply_numexpr(
        "(_1f * nir - red) / (_1f * nir + red)",
        ds,
        dtype="float32",
        _1f=np.float32(1),
    )
    assert ndvi.dtype == np.float32
    assert ndvi.dims == ("y", "x")
    np.testing.assert_allclose(ndvi.values, [[0.5, 0.5], [0.0, 0.5]])

    ds_dask = ds.chunk({"y": 1, "x": 1})
    ndvi_dask = apply_numexpr(
        "(_1f * nir - red) / (_1f * nir + red)",
        ds_dask,
        dtype="float32",
        _1f=np.float32(1),
    )
    assert dask.is_dask_collection(ndvi_dask)
    np.testing.assert_allclose(ndvi_dask.compute().values, ndvi.values)

    with pytest.raises(ValueError, match="Found no bands on input"):
        apply_numexpr("a + b", ds, dtype="float32")

    with pytest.raises(ValueError, match="aliased by a parameter"):
        apply_numexpr("red + nir", ds, dtype="float32", red=1)


def test_safe_div():
    num = xr.DataArray(np.array([[1, 4], [9, 0]], dtype="int16"), dims=("y", "x"))
    den = xr.DataArray(np.array([[2, 0], [3, 0]], dtype="int16"), dims=("y", "x"))

    out = safe_div(num, den)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out.values, [[0.5, np.nan], [3.0, np.nan]])

    out_dask = safe_div(num.chunk({"y": 1}), den.chunk({"y": 1}), dtype="float64")
    assert dask.is_dask_collection(out_dask)
    assert out_dask.dtype == np.float64
    np.testing.assert_allclose(
        out_dask.compute().values, [[0.5, np.nan], [3.0, np.nan]]
    )
