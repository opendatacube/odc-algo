# This file is part of the Open Data Cube, see https://opendatacube.org for more information
#
# Copyright (c) 2015-2026 ODC Contributors
# SPDX-License-Identifier: Apache-2.0
import pickle

import dask
import dask.array as da
import numpy as np
import pytest
import xarray as xr
from dask.distributed import Client

from odc.algo._memsink import (
    Cache,
    CachedArray,
    Token,
    _da_from_mem,
    da_mem_sink,
    da_yxbt_sink,
    da_yxt_sink,
    store_to_mem,
    yxbt_sink,
    yxbt_sink_to_mem,
    yxt_sink,
)


def test_cache():
    k = Cache.new((5,), "uint8")
    assert isinstance(k, Token)
    xx = Cache.get(k)
    assert xx.shape == (5,)
    assert xx.dtype == "uint8"
    assert Cache.get(k) is xx
    assert Cache.get("some bad key") is None
    assert Cache.pop(k) is xx
    assert Cache.get(k) is None


def test_cached_array():
    ds = CachedArray.new((100, 200), "uint16")
    xx = ds.data
    assert xx.shape == (100, 200)
    assert xx.dtype == "uint16"
    assert ds.data is xx

    ds[:] = 0x1020
    assert (xx == 0x1020).all()

    ds2 = ds[:10, :20]
    assert ds2.data.shape == (10, 20)
    ds2[:, :] = 133
    assert (ds.data[:10, :20] == ds2.data).all()
    assert (ds.data[:10, :20] == 133).all()

    ds.release()


def test_da_from_mem():
    shape = (100, 200)
    chunks = (10, 101)
    xx = (np.random.uniform(size=shape) * 1000).astype("uint16")

    k = Cache.put(xx)
    yy = _da_from_mem(
        dask.delayed(str(k)), xx.shape, xx.dtype, chunks=chunks, name="yy"
    )
    assert yy.name.startswith("yy-")
    assert yy.shape == xx.shape
    assert yy.dtype == xx.dtype
    assert yy.chunks[1] == (101, 99)

    assert (yy.compute() == xx).all()

    assert (yy[:3, :5].compute() == xx[:3, :5]).all()


def test_cache_dask_new():
    tk = Cache.dask_new((10, 10), "float32", "jj")
    assert dask.is_dask_collection(tk)
    assert tk.key.startswith("jj-")


def test_da_to_mem():
    xx = da.random.uniform(size=(10, 20), chunks=(5, 4))
    yy = da_mem_sink(xx, chunks=(-1, -1), name="yy")

    assert dask.is_dask_collection(yy)
    assert xx.shape == yy.shape
    assert xx.dtype == yy.dtype

    _yy = yy.compute()
    _xx = xx.compute()
    assert (_xx == _yy).all()


def test_yxbt_sink():
    NT, NY, NX = 3, 10, 20
    NB = 2
    aa = da.random.uniform(size=(NT, NY, NX), chunks=(1, 5, 4))
    bb = da.random.uniform(size=(NT, NY, NX), chunks=(1, 5, 4))

    yxbt = da_yxbt_sink((aa, bb), (5, 5, -1, -1))
    assert dask.is_dask_collection(yxbt)
    assert yxbt.chunksize == (5, 5, NB, NT)
    assert yxbt.shape == (NY, NX, NB, NT)
    assert yxbt.dtype == aa.dtype

    _yxbt = yxbt.compute()
    _aa = aa.compute()
    _bb = bb.compute()
    for t_idx in range(NT):
        assert (_yxbt[:, :, 0, t_idx] == _aa[t_idx]).all()
        assert (_yxbt[:, :, 1, t_idx] == _bb[t_idx]).all()


def test_da_yxt_sink():
    NT, NY, NX = 3, 10, 20
    aa = da.random.uniform(size=(NT, NY, NX), chunks=(1, 5, 4))

    yxt = da_yxt_sink(aa, (5, 5, -1))
    assert dask.is_dask_collection(yxt)
    assert yxt.chunksize == (5, 5, NT)
    assert yxt.shape == (NY, NX, NT)
    assert yxt.dtype == aa.dtype

    _yxt = yxt.compute()
    _aa = aa.compute()
    for t_idx in range(NT):
        assert (_yxt[:, :, t_idx] == _aa[t_idx]).all()


def test_yxt_sink():
    NT, NY, NX = 3, 10, 20

    data = da.random.uniform(size=(NT, NY, NX), chunks=(1, 5, 4))
    aa = xr.DataArray(
        data=data,
        dims=("time", "y", "x"),
        coords={
            "time": np.arange(0, NT),
            "x": np.arange(0, NX),
            "y": np.arange(0, NY),
        },
    )

    yxt = yxt_sink(aa, (5, 5, -1))
    assert yxt.data.chunksize == (5, 5, NT)
    assert yxt.shape == (NY, NX, NT)
    assert yxt.dtype == aa.dtype

    assert (yxt.x == aa.x).all()
    assert (yxt.y == aa.y).all()
    assert (yxt.time == aa.time).all()

    _yxt = yxt.compute()
    _aa = aa.compute()
    for t_idx in range(NT):
        assert (_yxt[:, :, t_idx] == _aa[t_idx]).all()


def test_yxbt_sink_dataset():
    nt, ny, nx = 3, 6, 8
    coords = {"time": np.arange(nt), "y": np.arange(ny), "x": np.arange(nx)}
    b1 = xr.DataArray(
        da.from_array(np.arange(nt * ny * nx).reshape(nt, ny, nx), chunks=(1, 3, 4)),
        dims=("time", "y", "x"),
        coords=coords,
        attrs={"nodata": 0},
    )
    ds = xr.Dataset({"b1": b1, "b2": b1 + 10})
    yxbt = yxbt_sink(ds, (3, 4, -1, -1))
    assert yxbt.dims == ("y", "x", "band", "time")
    assert list(yxbt.coords["band"].values) == ["b1", "b2"]
    assert yxbt.attrs["nodata"] == 0
    out = yxbt.compute()
    np.testing.assert_array_equal(out.isel(band=0).values, b1.values.transpose(1, 2, 0))
    np.testing.assert_array_equal(
        out.isel(band=1).values, (b1 + 10).values.transpose(1, 2, 0)
    )


def test_token_and_cached_array_errors():
    arr = np.arange(6, dtype="int16").reshape(2, 3)
    wrapped = CachedArray.wrap(arr)
    assert wrapped.shape == (2, 3)
    assert wrapped.dtype == np.int16
    assert wrapped.ndim == 2
    wrapped.release()
    with pytest.raises(ValueError, match="missing from cache"):
        _ = wrapped.data

    tk = Cache.new((2, 2), "uint8")
    with pytest.raises(ValueError, match="not be pickled"):
        pickle.dumps(tk)
    tk.release()


def test_store_to_mem_and_yxbt_sink_to_mem():
    with Client(
        processes=False, n_workers=1, threads_per_worker=1, dashboard_address=None
    ) as client:
        xx = da.from_array(np.arange(12, dtype="uint16").reshape(3, 4), chunks=(2, 2))
        res = store_to_mem(xx, client)
        np.testing.assert_array_equal(res, xx.compute())

        out = np.empty((3, 4), dtype="uint16")
        res2 = store_to_mem(xx, client, out=out)
        assert res2 is out
        np.testing.assert_array_equal(out, xx.compute())

        b1 = da.from_array(
            np.arange(24, dtype="uint16").reshape(2, 3, 4), chunks=(1, 2, 2)
        )
        b2 = b1 + 100
        yxbt = yxbt_sink_to_mem((b1, b2), client)
        assert yxbt.shape == (3, 4, 2, 2)
        np.testing.assert_array_equal(yxbt[:, :, 0, :], b1.compute().transpose(1, 2, 0))
        np.testing.assert_array_equal(yxbt[:, :, 1, :], b2.compute().transpose(1, 2, 0))
