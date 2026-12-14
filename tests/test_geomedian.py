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

from odc.algo import (
    geomedian_with_mads,
    int_geomedian,
    reshape_for_geomedian,
    wait_for_future,
    xr_geomedian,
)
from odc.algo._geomedian import _slices, int_geomedian_np, xr_weighted_geomedian

HAS_GEOMAD = importlib.util.find_spec("geomad") is not None


@pytest.mark.skipif(not HAS_GEOMAD, reason="geomad is not installed")
def test_geomedian_yxbt():
    NT, NY, NX = 3, 1000, 2000
    NB = 5
    rng = np.random.default_rng()
    np_yxbt = rng.random(dtype=da.float32, size=(NY, NX, NB, NT))
    yxbt = da.from_array(np_yxbt, chunks=(100, 101, -1, -1))

    xcoords = list(range(0, NX * 5, 5))
    ycoords = list(range(0, NY * 5, 5))
    tcoords = [
        np.datetime64("2023-04-07"),
        np.datetime64("2023-04-08"),
        np.datetime64("2023-04-09"),
    ]
    bcoords = ["b1", "b2", "b3", "b4", "b5"]
    srcoords = "epsg:1234"
    src = DataArray(
        yxbt,
        coords={
            "x": xcoords,
            "y": ycoords,
            "time": tcoords,
            "band": bcoords,
            "spatial_ref": srcoords,
        },
        dims=["y", "x", "band", "time"],
    )
    result = geomedian_with_mads(src)
    assert dask.is_dask_collection(result)
    computed_result = result.compute()
    assert not dask.is_dask_collection(computed_result)
    assert "band" not in computed_result.data_vars
    assert "b1" in computed_result.data_vars
    assert "bcmad" in computed_result.data_vars
    assert "band" not in computed_result.dims
    assert "x" in computed_result.dims
    assert "spatial_ref" in computed_result.coords


@pytest.mark.skipif(not HAS_GEOMAD, reason="geomad is not installed")
def test_geomedian_dataset():
    NT, NY, NX = 3, 1000, 2000

    xcoords = list(range(0, NX * 5, 5))
    ycoords = list(range(0, NY * 5, 5))
    tcoords = [
        np.datetime64("2023-04-07"),
        np.datetime64("2023-04-08"),
        np.datetime64("2023-04-09"),
    ]

    # Could specify a seed here to guarantee same random input every test, but doesn't really matter for this test.
    rng = np.random.default_rng()
    b1 = DataArray(
        da.from_array(
            rng.random(dtype=da.float32, size=(NT, NY, NX)), chunks=(1, 100, 101)
        ),
        coords={"x": xcoords, "y": ycoords, "time": tcoords},
        dims=["time", "y", "x"],
    )
    b2 = DataArray(
        da.from_array(
            rng.random(dtype=da.float32, size=(NT, NY, NX)), chunks=(1, 100, 101)
        ),
        coords={"x": xcoords, "y": ycoords, "time": tcoords},
        dims=["time", "y", "x"],
    )
    b3 = DataArray(
        da.from_array(
            rng.random(dtype=da.float32, size=(NT, NY, NX)), chunks=(1, 100, 101)
        ),
        coords={"x": xcoords, "y": ycoords, "time": tcoords},
        dims=["time", "y", "x"],
    )
    b4 = DataArray(
        da.from_array(
            rng.random(dtype=da.float32, size=(NT, NY, NX)), chunks=(1, 100, 101)
        ),
        coords={"x": xcoords, "y": ycoords, "time": tcoords},
        dims=["time", "y", "x"],
    )
    b5 = DataArray(
        da.from_array(
            rng.random(dtype=da.float32, size=(NT, NY, NX)), chunks=(1, 100, 101)
        ),
        coords={"x": xcoords, "y": ycoords, "time": tcoords},
        dims=["time", "y", "x"],
    )
    srcoords = "epsg:1234"

    src = Dataset(
        data_vars={
            "b1": b1,
            "b2": b2,
            "b3": b3,
            "b4": b4,
            "b5": b5,
        },
        coords={"x": xcoords, "y": ycoords, "time": tcoords, "spatial_ref": srcoords},
    )
    result = geomedian_with_mads(src)
    assert dask.is_dask_collection(result)
    computed_result = result.compute()
    assert not dask.is_dask_collection(computed_result)
    assert "band" not in computed_result.data_vars
    assert "b1" in computed_result.data_vars
    assert "bcmad" in computed_result.data_vars
    assert "band" not in computed_result.dims
    assert "x" in computed_result.dims
    assert "spatial_ref" in computed_result.coords


@pytest.mark.skipif(not HAS_GEOMAD, reason="geomad is not installed")
def test_geomedian_mem():
    # Sleep long enough to start dask console
    # time.sleep(8)
    # NT, NY, NX = 7, 3200, 3200
    # work_chunks = (400, 400)
    NT, NY, NX = 4, 1200, 1200
    work_chunks = (400, 400)

    xcoords = list(range(0, NX * 5, 5))
    ycoords = list(range(0, NY * 5, 5))
    tcoords = [
        np.datetime64("2023-04-07"),
        np.datetime64("2023-04-08"),
        np.datetime64("2023-04-09"),
        np.datetime64("2023-04-10"),
        np.datetime64("2023-04-11"),
        np.datetime64("2023-04-12"),
        np.datetime64("2023-04-13"),
        np.datetime64("2023-04-14"),
        np.datetime64("2023-04-15"),
        np.datetime64("2023-04-16"),
        np.datetime64("2023-04-17"),
        np.datetime64("2023-04-18"),
        np.datetime64("2023-04-19"),
        np.datetime64("2023-04-20"),
    ][:NT]

    rng = np.random.default_rng()
    b1 = DataArray(
        da.from_array(
            rng.random(dtype=da.float32, size=(NT, NY, NX)), chunks=(1, 800, 800)
        ),
        coords={"x": xcoords, "y": ycoords, "time": tcoords},
        dims=["time", "y", "x"],
    )
    b2 = DataArray(
        da.from_array(
            rng.random(dtype=da.float32, size=(NT, NY, NX)), chunks=(1, 800, 800)
        ),
        coords={"x": xcoords, "y": ycoords, "time": tcoords},
        dims=["time", "y", "x"],
    )
    b3 = DataArray(
        da.from_array(
            rng.random(dtype=da.float32, size=(NT, NY, NX)), chunks=(1, 800, 800)
        ),
        coords={"x": xcoords, "y": ycoords, "time": tcoords},
        dims=["time", "y", "x"],
    )
    b4 = DataArray(
        da.from_array(
            rng.random(dtype=da.float32, size=(NT, NY, NX)), chunks=(1, 800, 800)
        ),
        coords={"x": xcoords, "y": ycoords, "time": tcoords},
        dims=["time", "y", "x"],
    )
    b5 = DataArray(
        da.from_array(
            rng.random(dtype=da.float32, size=(NT, NY, NX)), chunks=(1, 800, 800)
        ),
        coords={"x": xcoords, "y": ycoords, "time": tcoords},
        dims=["time", "y", "x"],
    )
    b6 = DataArray(
        da.from_array(
            rng.random(dtype=da.float32, size=(NT, NY, NX)), chunks=(1, 800, 800)
        ),
        coords={"x": xcoords, "y": ycoords, "time": tcoords},
        dims=["time", "y", "x"],
    )

    src = Dataset(
        data_vars={
            "b1": b1,
            "b2": b2,
            "b3": b3,
            "b4": b4,
            "b5": b5,
            "b6": b6,
        },
        coords={"x": xcoords, "y": ycoords, "time": tcoords},
    )
    result = geomedian_with_mads(
        src,
        maxiters=1000,
        num_threads=1,
        out_chunks=(-1, -1, -1),
        work_chunks=work_chunks,
    )
    assert dask.is_dask_collection(result)
    with dask.distributed.Client(
        n_workers=1,
        threads_per_worker=1,
        memory_limit=9663676416,
        processes=False,
        dashboard_address=None,
    ) as client:
        running_result = client.compute(result)
        for _ in wait_for_future(running_result, 100):
            pass
        complete_result = running_result.result()
    assert not dask.is_dask_collection(complete_result)
    assert "band" not in complete_result.data_vars
    assert "b1" in complete_result.data_vars
    assert "bcmad" in complete_result.data_vars
    assert "band" not in complete_result.dims
    assert "x" in complete_result.dims


@pytest.mark.skipif(not HAS_GEOMAD, reason="geomad is not installed")
def test_geomedian_nomads():
    # Sleep long enough to start dask console
    # time.sleep(8)
    # NT, NY, NX = 7, 3200, 3200
    # work_chunks = (400, 400)
    NT, NY, NX = 4, 1200, 1200
    work_chunks = (400, 400)

    xcoords = list(range(0, NX * 5, 5))
    ycoords = list(range(0, NY * 5, 5))
    tcoords = [
        np.datetime64("2023-04-07"),
        np.datetime64("2023-04-08"),
        np.datetime64("2023-04-09"),
        np.datetime64("2023-04-10"),
        np.datetime64("2023-04-11"),
        np.datetime64("2023-04-12"),
        np.datetime64("2023-04-13"),
        np.datetime64("2023-04-14"),
        np.datetime64("2023-04-15"),
        np.datetime64("2023-04-16"),
        np.datetime64("2023-04-17"),
        np.datetime64("2023-04-18"),
        np.datetime64("2023-04-19"),
        np.datetime64("2023-04-20"),
    ][:NT]

    rng = np.random.default_rng()
    b1 = DataArray(
        da.from_array(
            rng.random(dtype=da.float32, size=(NT, NY, NX)), chunks=(1, 800, 800)
        ),
        coords={"x": xcoords, "y": ycoords, "time": tcoords},
        dims=["time", "y", "x"],
    )
    b2 = DataArray(
        da.from_array(
            rng.random(dtype=da.float32, size=(NT, NY, NX)), chunks=(1, 800, 800)
        ),
        coords={"x": xcoords, "y": ycoords, "time": tcoords},
        dims=["time", "y", "x"],
    )
    b3 = DataArray(
        da.from_array(
            rng.random(dtype=da.float32, size=(NT, NY, NX)), chunks=(1, 800, 800)
        ),
        coords={"x": xcoords, "y": ycoords, "time": tcoords},
        dims=["time", "y", "x"],
    )
    b4 = DataArray(
        da.from_array(
            rng.random(dtype=da.float32, size=(NT, NY, NX)), chunks=(1, 800, 800)
        ),
        coords={"x": xcoords, "y": ycoords, "time": tcoords},
        dims=["time", "y", "x"],
    )
    b5 = DataArray(
        da.from_array(
            rng.random(dtype=da.float32, size=(NT, NY, NX)), chunks=(1, 800, 800)
        ),
        coords={"x": xcoords, "y": ycoords, "time": tcoords},
        dims=["time", "y", "x"],
    )
    b6 = DataArray(
        da.from_array(
            rng.random(dtype=da.float32, size=(NT, NY, NX)), chunks=(1, 800, 800)
        ),
        coords={"x": xcoords, "y": ycoords, "time": tcoords},
        dims=["time", "y", "x"],
    )

    src = Dataset(
        data_vars={
            "b1": b1,
            "b2": b2,
            "b3": b3,
            "b4": b4,
            "b5": b5,
            "b6": b6,
        },
        coords={"x": xcoords, "y": ycoords, "time": tcoords},
    )
    result = xr_geomedian(
        src,
        max_iters=1000,
        num_threads=1,
        out_chunks=(-1, -1, -1),
        work_chunks=work_chunks,
    )
    assert dask.is_dask_collection(result)
    with dask.distributed.Client(
        n_workers=1,
        threads_per_worker=1,
        memory_limit=9663676416,
        processes=False,
        dashboard_address=None,
    ) as client:
        running_result = client.compute(result)
        for _ in wait_for_future(running_result, 100):
            pass
        complete_result = running_result.result()
    assert not dask.is_dask_collection(complete_result)
    assert "band" not in complete_result.data_vars
    assert "b1" in complete_result.data_vars
    assert "bcmad" not in complete_result.data_vars
    assert "band" not in complete_result.dims
    assert "x" in complete_result.dims


def test_geomedian_missing_geomad_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "geomad", None)

    np_yxbt = np.ones((2, 2, 1, 2), dtype=np.float32)
    with pytest.raises(ImportError, match=r"odc-algo\[geomad\]"):
        xr_geomedian(np_yxbt)

    da_tyx = DataArray(
        da.from_array(np.ones((2, 2, 2), dtype=np.uint16), chunks=(2, 2, 2)),
        dims=["time", "y", "x"],
    )
    ds = Dataset({"b1": da_tyx})
    with pytest.raises(ImportError, match=r"odc-algo\[geomad\]"):
        int_geomedian(ds)

    with pytest.raises(ImportError, match=r"odc-algo\[geomad\]"):
        geomedian_with_mads(ds)

    with pytest.raises(ImportError, match=r"odc-algo\[geomad\]"):
        xr_weighted_geomedian(ds)


def test_slices():
    assert list(_slices(-1, 10)) == [slice(0, 10)]
    assert list(_slices(3, 10)) == [
        slice(0, 3),
        slice(3, 6),
        slice(6, 9),
        slice(9, 10),
    ]


def test_reshape_for_geomedian():
    coords = {"time": [0, 1], "y": [0, 1], "x": [0, 1]}
    b1 = DataArray(
        np.ones((2, 2, 2), dtype="int16"),
        dims=("time", "y", "x"),
        coords=coords,
        attrs={"nodata": -999},
    )
    b2 = b1.copy()
    ds = Dataset({"b1": b1, "b2": b2})
    xx = reshape_for_geomedian(ds)
    assert xx.dims == ("y", "x", "band", "time")
    assert xx.shape == (2, 2, 2, 2)
    assert xx.attrs["nodata"] == -999

    b2_diff = b2.copy()
    b2_diff.attrs["nodata"] = 0
    xx_diff = reshape_for_geomedian(Dataset({"b1": b1, "b2": b2_diff}))
    assert "nodata" not in xx_diff.attrs

    with pytest.raises(ValueError, match="same dimensions"):
        reshape_for_geomedian(
            Dataset(
                {
                    "b1": b1,
                    "b2": DataArray(np.ones((2, 2, 2)), dims=("x", "y", "time")),
                }
            )
        )
    with pytest.raises(ValueError, match="Expect 3 dimensions"):
        reshape_for_geomedian(
            Dataset({"b1": DataArray(np.ones((2, 2)), dims=("y", "x"))})
        )
    with pytest.raises(ValueError, match="No such axis"):
        reshape_for_geomedian(ds, axis="missing")


@pytest.mark.skipif(not HAS_GEOMAD, reason="geomad is not installed")
def test_xr_geomedian_numpy_and_where():
    rng = np.random.default_rng(0)
    arr = rng.random(size=(4, 4, 2, 3), dtype="float32")
    gm_np = xr_geomedian(arr)
    assert gm_np.shape == (4, 4, 2)

    where = np.ones((4, 4), dtype=bool)
    where[0, 0] = False
    gm_masked = xr_geomedian(arr, where=where)
    assert np.isnan(gm_masked[0, 0]).all()

    da_in = DataArray(arr, dims=("y", "x", "band", "time"))
    gm_da = xr_geomedian(da_in)
    assert gm_da.dims == ("y", "x", "band")
    np.testing.assert_allclose(gm_da.values, gm_np)

    ds_in = Dataset(
        {
            "b1": DataArray(
                arr[:, :, 0, :].transpose(2, 0, 1), dims=("time", "y", "x")
            ),
            "b2": DataArray(
                arr[:, :, 1, :].transpose(2, 0, 1), dims=("time", "y", "x")
            ),
        }
    )
    gm_ds = xr_geomedian(ds_in)
    assert set(gm_ds.data_vars) == {"b1", "b2"}

    with pytest.raises(NotImplementedError):
        xr_geomedian(da_in.chunk({"y": 2}), where=where)
    with pytest.raises(ValueError, match="Shape for `where`"):
        xr_geomedian(arr, where=np.ones((2, 2), dtype=bool))
    with pytest.raises(ValueError, match="Expect 4 dimensions"):
        xr_geomedian(np.ones((2, 2), dtype="float32"))
    with pytest.raises(ValueError, match="Can only reduce last dimension"):
        xr_geomedian(DataArray(arr, dims=("time", "y", "x", "band")), axis="time")


@pytest.mark.skipif(not HAS_GEOMAD, reason="geomad is not installed")
def test_int_geomedian():
    b1 = np.full((3, 4, 4), 1000, dtype="int16")
    b2 = np.full((3, 4, 4), 2000, dtype="int16")
    b1[0, 0, 0] = -999
    gm_np = int_geomedian_np(b1, b2, nodata=-999, scale=0.0001, wk_rows=2)
    assert gm_np.shape == (2, 4, 4)
    assert gm_np.dtype == np.int16

    coords = {"time": [0, 1, 2], "y": np.arange(4), "x": np.arange(4)}
    ds = Dataset(
        {
            "b1": DataArray(
                b1, dims=("time", "y", "x"), coords=coords, attrs={"nodata": -999}
            ),
            "b2": DataArray(
                b2, dims=("time", "y", "x"), coords=coords, attrs={"nodata": -999}
            ),
        }
    )
    gm_ds = int_geomedian(ds, scale=0.0001, wk_rows=2)
    assert set(gm_ds.data_vars) == {"b1", "b2"}

    gm_dask_arr = int_geomedian(
        ds.chunk({"time": 1, "y": 2, "x": 2}), scale=0.0001, as_array=True
    ).compute()
    assert gm_dask_arr.dims == ("band", "y", "x")
    assert gm_dask_arr.attrs["nodata"] == -999


@pytest.mark.skipif(not HAS_GEOMAD, reason="geomad is not installed")
def test_geomedian_with_mads_options():
    rng = np.random.default_rng(1)
    coords = {"time": np.arange(3), "y": np.arange(6), "x": np.arange(6)}
    ds = Dataset(
        {
            "b1": DataArray(
                da.from_array(
                    rng.integers(100, 1000, size=(3, 6, 6), dtype="int16"),
                    chunks=(1, 3, 3),
                ),
                dims=("time", "y", "x"),
                coords=coords,
                attrs={"nodata": -999},
            ),
            "b2": DataArray(
                da.from_array(
                    rng.integers(100, 1000, size=(3, 6, 6), dtype="int16"),
                    chunks=(1, 3, 3),
                ),
                dims=("time", "y", "x"),
                coords=coords,
                attrs={"nodata": -999},
            ),
        }
    )
    out = geomedian_with_mads(
        ds,
        compute_mads=False,
        compute_count=False,
        reshape_strategy="yxbt",
        scale=0.0001,
        work_chunks=(3, 3),
    ).compute()
    assert set(out.data_vars) == {"b1", "b2"}

    with pytest.raises(ValueError, match="Dask inputs"):
        geomedian_with_mads(ds.compute())
    with pytest.raises(ValueError, match="Reshape strategy"):
        geomedian_with_mads(ds, reshape_strategy="bad")


@pytest.mark.skipif(not HAS_GEOMAD, reason="geomad is not installed")
def test_xr_weighted_geomedian():
    rng = np.random.default_rng(2)
    coords = {"time": np.arange(3), "y": np.arange(6), "x": np.arange(6)}
    ds = Dataset(
        {
            "nbart_nir": DataArray(
                da.from_array(
                    rng.random(size=(3, 6, 6), dtype="float32"), chunks=(1, 3, 3)
                ),
                dims=("time", "y", "x"),
                coords=coords,
            ),
            "nbart_red": DataArray(
                da.from_array(
                    rng.random(size=(3, 6, 6), dtype="float32"), chunks=(1, 3, 3)
                ),
                dims=("time", "y", "x"),
                coords=coords,
            ),
        }
    )
    out_yxbt = xr_weighted_geomedian(
        ds, reshape_strategy="yxbt", work_chunks=(3, 3)
    ).compute()
    out_mem = xr_weighted_geomedian(
        ds, reshape_strategy="mem", work_chunks=(3, 3)
    ).compute()
    assert set(out_yxbt.data_vars) == {"nbart_nir", "nbart_red"}
    np.testing.assert_allclose(
        out_yxbt["nbart_nir"].values, out_mem["nbart_nir"].values
    )

    with pytest.raises(ValueError, match="Dask inputs"):
        xr_weighted_geomedian(ds.compute())
    with pytest.raises(ValueError, match="Reshape strategy"):
        xr_weighted_geomedian(ds, reshape_strategy="invalid")
    with pytest.raises(ValueError, match="not found"):
        xr_weighted_geomedian(ds, band1="missing_band")


@pytest.mark.skipif(not HAS_GEOMAD, reason="geomad is not installed")
@pytest.mark.parametrize(
    ("dtype", "nodata", "scale", "offset"),
    [
        ("uint16", 0, 0.0001, 0.0),  # scale != 1, offset == 0
        ("uint16", 0, 1.0, -1000.0),  # scale == 1, offset != 0
        ("uint16", 0, 1.0, 0.0),  # unscaled int with nodata
        ("uint16", None, 0.0001, 0.0),  # scale != 1, nodata=None
        ("float32", -9999.0, 1.0, 0.0),  # float with non-NaN nodata sentinel
        ("float32", np.nan, 1.0, 0.0),  # float with NaN nodata (fast path)
    ],
)
def test_geomedian_with_mads_scale_and_nodata(dtype, nodata, scale, offset):
    arr = np.full((5, 2, 1), 2000 if nodata is None else nodata, dtype=dtype)
    if nodata is None:
        arr[:, 0, 0] = [1000, 1000, 2000, 3000, 3000]
    else:
        arr[:, 0, 0] = [nodata, nodata, 1000, 2000, 3000]

    coords = {"time": np.arange(5), "y": [0, 1], "x": [0]}
    attrs = {} if nodata is None else {"nodata": nodata}
    ds = Dataset(
        {
            b: DataArray(
                da.from_array(arr.copy(), chunks=(5, 2, 1)),
                dims=("time", "y", "x"),
                coords=coords,
                attrs=attrs,
            )
            for b in ("red", "green", "blue")
        },
        attrs=attrs,
    )

    res = geomedian_with_mads(
        ds, scale=scale, offset=offset, compute_mads=True, compute_count=True
    ).compute()

    expected_count = 5 if nodata is None else 3
    assert int(res["count"].isel(y=0, x=0)) == expected_count
    np.testing.assert_allclose(res["red"].isel(y=0, x=0).values, 2000, atol=2)
    np.testing.assert_allclose(
        res["emad"].isel(y=0, x=0).values, np.sqrt(3) * 1000.0, rtol=1e-3
    )

    if nodata is not None:
        assert int(res["count"].isel(y=1, x=0)) == 0
        all_nodata_val = res["red"].isel(y=1, x=0).values
        if np.isnan(nodata):
            assert np.isnan(all_nodata_val)
        else:
            assert all_nodata_val == nodata
