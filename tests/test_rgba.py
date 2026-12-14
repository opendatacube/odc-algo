# This file is part of the Open Data Cube, see https://opendatacube.org for more information
#
# Copyright (c) 2015-2026 ODC Contributors
# SPDX-License-Identifier: Apache-2.0
import dask.array as da
import numpy as np
import pytest
import xarray as xr

from odc.algo import colorize, is_rgb, to_rgba, to_rgba_np


def test_is_rgb():
    assert is_rgb(xr.DataArray(np.zeros((4, 5, 3), dtype="uint8")))
    assert is_rgb(xr.DataArray(np.zeros((4, 5, 4), dtype="uint8")))
    assert not is_rgb(xr.DataArray(np.zeros((4, 5, 3), dtype="uint16")))
    assert not is_rgb(xr.DataArray(np.zeros((4, 5), dtype="uint8")))
    assert not is_rgb(xr.DataArray(np.zeros((4, 5, 2), dtype="uint8")))


def test_to_rgba_np():
    r = np.array([[0, 128], [255, 0]], dtype="uint16")
    g = np.array([[0, 64], [255, 0]], dtype="uint16")
    b = np.array([[0, 32], [255, 0]], dtype="uint16")
    out = to_rgba_np(r, g, b, nodata=0, clamp=(0, 255))
    assert out.dtype == np.uint8
    assert out.shape == (2, 2, 4)
    np.testing.assert_array_equal(out[..., 3], [[0, 255], [255, 0]])
    np.testing.assert_array_equal(out[0, 1], [128, 64, 32, 255])

    rf = np.array([[np.nan, 0.5], [-1.0, 1.0]], dtype="float32")
    gf = np.array([[0.0, 0.5], [0.0, 1.0]], dtype="float32")
    bf = np.array([[0.0, 0.5], [0.0, 1.0]], dtype="float32")
    out_f = to_rgba_np(rf, gf, bf, nodata=-1.0, clamp=(0.0, 1.0))
    np.testing.assert_array_equal(out_f[..., 3], [[0, 255], [0, 255]])
    assert out_f[0, 1, 0] == 127


def test_to_rgba_numpy_and_dask():
    ds = xr.Dataset(
        {
            "red": xr.DataArray(
                np.array([[0, 100], [200, 255]], dtype="uint16"),
                dims=("y", "x"),
                attrs={"nodata": 0},
            ),
            "green": xr.DataArray(
                np.array([[0, 50], [150, 255]], dtype="uint16"),
                dims=("y", "x"),
                attrs={"nodata": 0},
            ),
            "blue": xr.DataArray(
                np.array([[0, 25], [100, 255]], dtype="uint16"),
                dims=("y", "x"),
                attrs={"nodata": 0},
            ),
        }
    )

    rgba_auto = to_rgba(ds)
    rgba_scalar = to_rgba(ds, clamp=255)
    rgba_tuple = to_rgba(ds, clamp=(0, 255))
    rgba_kw = to_rgba(ds, vmin=0, vmax=255)
    assert is_rgb(rgba_scalar)
    np.testing.assert_array_equal(rgba_auto.values, rgba_scalar.values)
    np.testing.assert_array_equal(rgba_scalar.values, rgba_tuple.values)
    np.testing.assert_array_equal(rgba_scalar.values, rgba_kw.values)

    ds_dask = ds.chunk({"y": 1, "x": 1})
    rgba_dask = to_rgba(ds_dask, clamp=255).compute()
    np.testing.assert_array_equal(rgba_dask.values, rgba_scalar.values)

    with pytest.raises(ValueError):
        to_rgba(ds_dask)

    with pytest.raises(ValueError, match="Cannot specify both"):
        to_rgba(ds, clamp=255, vmin=0)


def test_colorize_numpy_and_dask():
    arr = xr.DataArray(np.array([[0, 1], [2, 1]], dtype="uint8"), dims=("y", "x"))
    cmap4 = np.array(
        [[0, 0, 0, 255], [255, 0, 0, 255], [0, 255, 0, 255]], dtype="uint8"
    )
    res4 = colorize(arr, cmap4)
    assert res4.shape == (2, 2, 4)
    assert list(res4.coords["band"].values) == ["r", "g", "b", "a"]

    arr_dask = xr.DataArray(da.from_array(arr.values, chunks=(1, 1)), dims=("y", "x"))
    res4_dask = colorize(arr_dask, cmap4).compute()
    np.testing.assert_array_equal(res4.values, res4_dask.values)

    cmap3 = cmap4[:, :3]
    res3 = colorize(arr, cmap3)
    assert res3.shape == (2, 2, 3)
    assert list(res3.coords["band"].values) == ["r", "g", "b"]
