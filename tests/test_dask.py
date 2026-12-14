# This file is part of the Open Data Cube, see https://opendatacube.org for more information
#
# Copyright (c) 2015-2026 ODC Contributors
# SPDX-License-Identifier: Apache-2.0
import dask
import dask.array as da
import numpy as np
import pytest
import toolz
import xarray as xr
from dask import delayed
from dask.distributed import Client

from odc.algo import dask_compute_stream, pool_broadcast, seq_to_bags
from odc.algo._dask import (
    _get_all_chunks,
    _rechunk_2x2,
    _stack_2d_np,
    chunked_persist,
    chunked_persist_da,
    chunked_persist_ds,
    compute_chunk_range,
    crop_2d_dense,
    empty_maker,
    flatten_kv,
    is_single_chunk_xy,
    list_reshape,
    reshape_yxbt,
    unflatten_kv,
    unpack_chunksize,
    wait_for_future,
    with_deps,
)


@delayed
def slow_compute(delay, value=None, fail=False):
    import time

    if delay > 0:
        time.sleep(delay)
    if fail:
        raise ValueError("Failing as requested")
    return value


def test_wait_for_future():
    with Client(
        processes=False, n_workers=1, threads_per_worker=1, dashboard_address=None
    ) as client:
        fut = client.compute(slow_compute(1))
        rr = list(wait_for_future(fut, 0.1))
        assert fut.done()
        assert len(rr) > 1

        # Check that exception doesn't leak out
        fut = client.compute(slow_compute(1, fail=True))
        rr = list(wait_for_future(fut, 0.1))
        assert fut.done()
        assert fut.status == "error"
        assert len(rr) > 1
        print(fut)


def test_1():
    xx = da.random.uniform(0, 10, size=(16, 6), chunks=(4, 3)).astype("uint8")
    yy = _rechunk_2x2(xx)
    assert xx.dtype == yy.dtype
    assert xx.shape == yy.shape
    assert (xx.compute() == yy.compute()).all()


@pytest.mark.parametrize(
    "chunk, n, expect",
    [
        (4, 7, (4, 3)),
        (3, 9, (3, 3, 3)),
        (8, 8, (8,)),
        (1, 3, (1, 1, 1)),
        (10, 3, (3,)),
    ],
)
def test_unpack_chunks(chunk, n, expect):
    assert unpack_chunksize(chunk, n) == expect


@pytest.mark.parametrize(
    "shape, block_shape",
    [
        [(2, 3), (2, 2)],
        [(3, 2), (1, 2)],
        [(1, 2), (2, 3)],
        [(1, 1), (2, 3)],
        [(2, 3), (2, 3, 3)],
        [(2, 3), (3, 2, 4)],
        [(2, 3), (3, 2, 4, 1)],
    ],
)
def test_stack2d_np(shape, block_shape, verbose=False):
    aa = np.zeros((block_shape), dtype="int8")

    h, w = shape
    seq = [aa + i for i in range(w * h)]

    expect = np.vstack([np.hstack(row) for row in toolz.partition_all(w, seq)])

    cc = _stack_2d_np(shape, *seq)

    assert (cc == expect).all()

    if verbose:
        print()
        if cc.ndim == 2:
            print(cc)
        elif cc.ndim == 3:
            print(cc[:, :, 0], f"x{cc.shape[2:]}")
        else:
            print(f"x{cc.shape}")


def test_stack2d_np_ndim(verbose=False):
    shape = (4, 3)
    h, w = shape

    aa = np.zeros((10, 2, 3, 3), dtype="int8")
    seq = [aa + i for i in range(w * h)]

    cc = _stack_2d_np(shape, *seq, axis=1)
    assert cc.shape == (10, 8, 9, 3)
    if verbose:
        print()
        print(cc[0, :, :, 0])


@pytest.mark.parametrize(
    "span, chunks, summed, bspan, pspan",
    [
        (np.s_[:], (4, 4), False, slice(0, 2), slice(0, 8)),
        (np.s_[0:], (4, 4), False, slice(0, 2), slice(0, 8)),
        (np.s_[0:-1], (4, 4), False, slice(0, 2), slice(0, 7)),
        (np.s_[-1:], (4, 4), False, slice(1, 2), slice(3, 4)),
        (np.s_[-4:], (4, 4), False, slice(1, 2), slice(0, 4)),
        (np.s_[0:8], (4, 4), False, slice(0, 2), slice(0, 8)),
        (np.s_[1:], (4, 4), False, slice(0, 2), slice(1, 8)),
        (np.s_[1:4], (4, 4), False, slice(0, 1), slice(1, 4)),
        (np.s_[:], (2, 4, 6, 11, 13), True, slice(0, 5), slice(0, 13)),
        (np.s_[2:7], (2, 4, 6, 11, 13), True, slice(1, 4), slice(0, 5)),
        (np.s_[3:7], (2, 4, 6, 11, 13), True, slice(1, 4), slice(1, 5)),
        (np.s_[3:], (2, 4, 6, 11, 13), True, slice(1, 5), slice(1, 13 - 3 + 1)),
    ],
)
def test_chunk_range(span, chunks, summed, bspan, pspan):
    _bspan, _pspan = compute_chunk_range(span, chunks, summed)
    assert _bspan == bspan
    assert _pspan == pspan


@pytest.mark.parametrize(
    "yx_roi",
    [np.s_[:, :], np.s_[:1, :1], np.s_[3:, 1:], np.s_[3:-3, 1:-5], np.s_[3:-3, -5:]],
)
def test_crop_2d_dense(yx_roi):
    # Y,X
    xx = da.random.uniform(0, 10, size=(16, 6), chunks=(4, 3)).astype("uint8")

    yy = crop_2d_dense(xx, yx_roi)
    assert xx.dtype == yy.dtype
    assert yy.shape == xx[yx_roi].shape
    assert yy.shape == yy.chunksize

    assert (xx[yx_roi].compute() == yy.compute()).all()

    # Y, X, Band
    xx = da.random.uniform(0, 10, size=(16, 6, 4), chunks=(4, 3, 4)).astype("uint8")

    yy = crop_2d_dense(xx, yx_roi)
    _roi = (*yx_roi, np.s_[:])
    assert xx.dtype == yy.dtype
    assert yy.shape == xx[_roi].shape
    assert yy.shape[:2] == yy.chunksize[:2]

    assert (xx[_roi].compute() == yy.compute()).all()

    # Time, Y, X
    xx = da.random.uniform(0, 10, size=(5, 16, 6), chunks=(1, 4, 3)).astype("uint8")

    yy = crop_2d_dense(xx, yx_roi, axis=1)
    _roi = (np.s_[:], *yx_roi)
    assert xx.dtype == yy.dtype
    assert yy.shape == xx[_roi].shape
    assert yy.shape[1:3] == yy.chunksize[1:3]
    assert yy.chunksize[0] == xx.chunksize[0]

    assert (xx[_roi].compute() == yy.compute()).all()

    # Time, Y, X, Band
    xx = da.random.uniform(0, 10, size=(5, 16, 6, 3), chunks=(1, 4, 3, 3)).astype(
        "uint8"
    )

    yy = crop_2d_dense(xx, yx_roi, axis=1)
    _roi = (np.s_[:], *yx_roi, np.s_[:])
    assert xx.dtype == yy.dtype
    assert yy.shape == xx[_roi].shape
    assert yy.shape[1:3] == yy.chunksize[1:3]
    assert yy.chunksize[0] == xx.chunksize[0]
    assert yy.chunksize[-1] == xx.chunksize[-1]

    assert (xx[_roi].compute() == yy.compute()).all()


def test_dask_small_helpers():
    assert list_reshape(list(range(6)), (2, 3)) == [[0, 1, 2], [3, 4, 5]]

    kv = flatten_kv({"a": 1, "b": 2})
    assert kv == ["a", 1, "b", 2]
    assert unflatten_kv(kv) == {"a": 1, "b": 2}

    single = da.zeros((4, 4), chunks=(4, 4))
    multi = da.zeros((4, 4), chunks=(2, 2))
    assert is_single_chunk_xy(single)
    assert not is_single_chunk_xy(multi)

    assert len(_get_all_chunks(multi, flat=True)) == 4
    nested = _get_all_chunks(multi, flat=False)
    assert len(nested) == 2
    assert len(nested[0]) == 2

    dsk = {}
    mk_empty = empty_maker(-1, "int16", dsk, name="fill")
    k1 = mk_empty((2, 3))
    k2 = mk_empty((2, 3))
    assert k1 == k2
    arr = dask.get(dsk, k1)
    assert arr.shape == (2, 3)
    assert (arr == -1).all()

    dep = delayed(lambda: 99)()
    res = with_deps("ok", dep)
    assert res.compute() == "ok"


def test_reshape_yxbt():
    nt, ny, nx = 3, 6, 8
    coords = {
        "time": np.arange(nt),
        "y": np.arange(ny),
        "x": np.arange(nx),
    }
    b1 = xr.DataArray(
        da.from_array(np.arange(nt * ny * nx).reshape(nt, ny, nx), chunks=(1, 4, 4)),
        dims=("time", "y", "x"),
        coords=coords,
        attrs={"nodata": 0},
    )
    b2 = b1 + 100
    ds = xr.Dataset({"b1": b1, "b2": b2})

    yxbt = reshape_yxbt(ds)
    assert yxbt.dims == ("y", "x", "band", "time")
    assert yxbt.shape == (ny, nx, 2, nt)
    assert yxbt.data.numblocks[2:] == (1, 1)
    computed = yxbt.compute()
    np.testing.assert_array_equal(
        computed.isel(band=0).values, b1.values.transpose(1, 2, 0)
    )
    np.testing.assert_array_equal(
        computed.isel(band=1).values, b2.values.transpose(1, 2, 0)
    )

    yxbt_sub = reshape_yxbt(ds, yx_chunks=(2, 3))
    assert yxbt_sub.chunks[:2] == ((2, 2, 2), (3, 1, 3, 1))
    np.testing.assert_array_equal(yxbt_sub.compute().values, computed.values)

    yxbt_int = reshape_yxbt(ds, yx_chunks=2)
    assert yxbt_int.chunks[:2] == ((2, 2, 2), (2, 2, 2, 2))

    with pytest.raises(ValueError, match="Dask inputs"):
        reshape_yxbt(ds.compute())

    bad_ds = xr.Dataset({"b1": b1.chunk({"time": 2})})
    with pytest.raises(ValueError, match="chunk=1"):
        reshape_yxbt(bad_ds)


def test_chunked_persist_and_distributed_helpers():
    with Client(
        processes=False, n_workers=1, threads_per_worker=2, dashboard_address=None
    ) as client:
        xx = da.from_array(np.arange(16, dtype="int32").reshape(4, 4), chunks=(2, 2))
        persisted = chunked_persist(xx, n_concurrent=2, client=client)
        np.testing.assert_array_equal(persisted.compute(), xx.compute())

        da_x = xr.DataArray(
            xx, dims=("y", "x"), coords={"y": [0, 1, 2, 3], "x": [0, 1, 2, 3]}
        )
        persisted_da = chunked_persist_da(da_x, n_concurrent=2, client=client)
        np.testing.assert_array_equal(persisted_da.compute().values, da_x.values)

        ds = xr.Dataset({"a": da_x, "b": da_x + 1})
        persisted_ds = chunked_persist_ds(ds, client=client)
        np.testing.assert_array_equal(persisted_ds["a"].compute().values, da_x.values)
        np.testing.assert_array_equal(
            persisted_ds["b"].compute().values, da_x.values + 1
        )

        bags = list(seq_to_bags(range(5), 2))
        assert [b.compute() for b in bags] == [[0, 1], [2, 3], [4]]

        streamed = list(
            dask_compute_stream(
                client, lambda v: v * 2, range(7), lump=2, max_in_flight=4
            )
        )
        assert streamed == [0, 2, 4, 6, 8, 10, 12]

        bcast = pool_broadcast(client, lambda v, scale=1: v * scale, 3, scale=4)
        assert bcast == [12, 12]
