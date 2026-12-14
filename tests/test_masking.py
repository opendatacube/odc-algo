# This file is part of the Open Data Cube, see https://opendatacube.org for more information
#
# Copyright (c) 2015-2026 ODC Contributors
# SPDX-License-Identifier: Apache-2.0
import dask
import dask.array as da
import numpy as np
import pandas as pd
import pytest
import xarray as xr

from odc.algo._masking import (
    _and_fuser,
    _enum_to_mask_numexpr,
    _fuse_mean_np,
    _gap_fill_np,
    _get_enum_values,
    _max_fuser,
    _min_fuser,
    _nodata_fuser,
    _or_fuser,
    binary_closing,
    binary_dilation,
    binary_erosion,
    binary_opening,
    choose_first_valid,
    enum_to_bool,
    erase_bad,
    erase_bad_np,
    fmask_to_bool,
    from_float,
    from_float_np,
    gap_fill,
    keep_good_np,
    keep_good_only,
    mask_cleanup,
    mask_cleanup_np,
    to_f32,
    to_f32_np,
    to_float,
    to_float_np,
)


def test_gap_fill():
    a = np.zeros((5,), dtype="uint8")
    b = np.empty_like(a)
    b[:] = 33

    a[0] = 11
    ab = _gap_fill_np(a, b, 0)
    assert ab.dtype == a.dtype
    assert ab.tolist() == [11, 33, 33, 33, 33]

    xa = xr.DataArray(
        a,
        name="test_a",
        dims=("t",),
        attrs={"p1": 1, "nodata": 0},
        coords={"t": np.arange(a.shape[0])},
    )
    xb = xa + 0
    xb.data[:] = b
    xab = gap_fill(xa, xb)
    assert xab.name == xa.name
    assert xab.attrs == xa.attrs
    assert xab.data.tolist() == [11, 33, 33, 33, 33]

    xa.attrs["nodata"] = 11
    assert gap_fill(xa, xb).data.tolist() == [33, 0, 0, 0, 0]

    a = np.zeros((5,), dtype="float32")
    a[1:] = np.nan
    b = np.empty_like(a)
    b[:] = 33
    ab = _gap_fill_np(a, b, np.nan)

    assert ab.dtype == a.dtype
    assert ab.tolist() == [0, 33, 33, 33, 33]

    xa = xr.DataArray(
        a,
        name="test_a",
        dims=("t",),
        attrs={"p1": 1},
        coords={"t": np.arange(a.shape[0])},
    )
    xb = xa + 0
    xb.data[:] = b
    xab = gap_fill(xa, xb)
    assert xab.name == xa.name
    assert xab.attrs == xa.attrs
    assert xab.data.tolist() == [0, 33, 33, 33, 33]

    xa = xr.DataArray(
        da.from_array(a),
        name="test_a",
        dims=("t",),
        attrs={"p1": 1},
        coords={"t": np.arange(a.shape[0])},
    )

    xb = xr.DataArray(
        da.from_array(b),
        name="test_a",
        dims=("t",),
        attrs={"p1": 1},
        coords={"t": np.arange(b.shape[0])},
    )

    assert dask.is_dask_collection(xa)
    assert dask.is_dask_collection(xb)
    xab = gap_fill(xa, xb)

    assert dask.is_dask_collection(xab)
    assert xab.name == xa.name
    assert xab.attrs == xa.attrs
    assert xab.compute().values.tolist() == [0, 33, 33, 33, 33]


def test_fmask_to_bool():
    def _fake_flags(prefix="cat_", n=65):
        return {
            "bits": list(range(8)),
            "values": {str(i): f"{prefix}{i}" for i in range(0, n)},
        }

    flags_definition = {"fmask": _fake_flags()}

    fmask = xr.DataArray(
        np.arange(0, 65, dtype="uint8"), attrs={"flags_definition": flags_definition}
    )

    mm = fmask_to_bool(fmask, ("cat_1", "cat_3"))
    (ii,) = np.where(mm)
    assert tuple(ii) == (1, 3)

    # upcast to uint16 internally
    mm = fmask_to_bool(fmask, ("cat_0", "cat_15"))
    (ii,) = np.where(mm)
    assert tuple(ii) == (0, 15)

    # upcast to uint32 internally
    mm = fmask_to_bool(fmask, ("cat_1", "cat_3", "cat_31"))
    (ii,) = np.where(mm)
    assert tuple(ii) == (1, 3, 31)

    # upcast to uint64 internally
    mm = fmask_to_bool(fmask, ("cat_0", "cat_32", "cat_37", "cat_63"))
    (ii,) = np.where(mm)
    assert tuple(ii) == (0, 32, 37, 63)

    with pytest.raises(ValueError):
        fmask_to_bool(fmask, ("cat_64"))

    mm = fmask_to_bool(fmask.chunk(3), ("cat_0",)).compute()
    (ii,) = np.where(mm)
    assert tuple(ii) == (0,)

    mm = fmask_to_bool(fmask.chunk(3), ("cat_31", "cat_63")).compute()
    (ii,) = np.where(mm)
    assert tuple(ii) == (31, 63)

    # check _get_enum_values
    flags_definition = {"cat": _fake_flags("cat_"), "dog": _fake_flags("dog_")}
    assert _get_enum_values(("cat_0",), flags_definition) == (0,)
    assert _get_enum_values(("cat_0", "cat_12"), flags_definition) == (0, 12)
    assert _get_enum_values(("dog_0", "dog_13"), flags_definition) == (0, 13)
    assert _get_enum_values(("dog_0", "dog_13"), flags_definition, flag="dog") == (
        0,
        13,
    )

    with pytest.raises(ValueError) as e:
        _get_enum_values(("cat_10", "_nope"), flags_definition)
    assert "Can not find flags definitions" in str(e)

    with pytest.raises(ValueError) as e:
        _get_enum_values(("cat_10", "bah", "dog_0"), flags_definition, flag="dog")
    assert "cat_10" in str(e)


def test_enum_to_mask():
    nmax = 129

    def _fake_flags(prefix="cat_", n=nmax + 1):
        return {
            "bits": list(range(8)),
            "values": {str(i): f"{prefix}{i}" for i in range(0, n)},
        }

    flags_definition = {"fmask": _fake_flags()}

    fmask_no_flags = xr.DataArray(np.arange(0, nmax + 1, dtype="uint16"))
    fmask = xr.DataArray(
        np.arange(0, nmax + 1, dtype="uint16"),
        attrs={"flags_definition": flags_definition},
    )

    mm = enum_to_bool(fmask, ("cat_1", "cat_3", nmax, 33))
    (ii,) = np.where(mm)
    assert tuple(ii) == (1, 3, 33, nmax)

    mm = enum_to_bool(fmask, (0, 3, 17))
    (ii,) = np.where(mm)
    assert tuple(ii) == (0, 3, 17)

    mm = enum_to_bool(fmask_no_flags, (0, 3, 17))
    (ii,) = np.where(mm)
    assert tuple(ii) == (0, 3, 17)
    assert mm.dtype == "bool"

    mm = enum_to_bool(fmask_no_flags, (0, 3, 8, 17), dtype="uint8", value_true=255)
    (ii,) = np.where(mm == 255)
    assert tuple(ii) == (0, 3, 8, 17)
    assert mm.dtype == "uint8"

    mm = enum_to_bool(
        fmask_no_flags, (0, 3, 8, 17), dtype="uint8", value_true=255, invert=True
    )
    (ii,) = np.where(mm != 255)
    assert tuple(ii) == (0, 3, 8, 17)
    assert mm.dtype == "uint8"


def test_enum_to_mask_numexpr():
    elements = (1, 4, 23)
    mm = np.asarray([1, 2, 3, 4, 5, 23], dtype="uint8")

    np.testing.assert_array_equal(
        _enum_to_mask_numexpr(mm, elements), np.isin(mm, elements)
    )
    np.testing.assert_array_equal(
        _enum_to_mask_numexpr(mm, elements, invert=True),
        np.isin(mm, elements, invert=True),
    )

    bb8 = _enum_to_mask_numexpr(mm, elements, dtype="uint8", value_true=255)
    assert bb8.dtype == "uint8"

    np.testing.assert_array_equal(
        _enum_to_mask_numexpr(mm, elements, dtype="uint8", value_true=255) == 255,
        np.isin(mm, elements),
    )


def test_fuse_mean_np():
    data = np.array(
        [
            [[255, 255], [255, 50]],
            [[30, 40], [255, 80]],
            [[25, 52], [255, 98]],
        ]
    ).astype(np.uint8)

    slices = [data[i : i + 1] for i in range(data.shape[0])]
    out = _fuse_mean_np(*slices, nodata=255)
    assert (out == np.array([[28, 46], [255, 76]])).all()


def test_mask_cleanup_np():
    mask = np.ndarray(
        shape=(3, 3),
        dtype=bool,
        buffer=np.array(
            [[True, True, False], [True, False, False], [False, False, True]]
        ),
    )

    mask_filter_with_opening_dilation = [("opening", 1), ("dilation", 1)]
    result = mask_cleanup_np(mask, mask_filter_with_opening_dilation)
    expected_result = np.array(
        [[True, True, True], [True, True, False], [True, False, False]],
    )
    assert (result == expected_result).all()

    mask_filter_opening = [("opening", 1), ("dilation", 0)]
    result = mask_cleanup_np(mask, mask_filter_opening)
    expected_result = np.array(
        [[True, True, False], [True, False, False], [False, False, False]]
    )
    assert (result == expected_result).all()

    mask_filter_with_dilation = [("opening", 0), ("dilation", 1)]
    result = mask_cleanup_np(mask, mask_filter_with_dilation)
    expected_result = np.array(
        [[True, True, True], [True, True, True], [True, True, True]]
    )
    assert (result == expected_result).all()

    mask_filter_with_closing = [("closing", 1), ("opening", 1), ("dilation", 1)]
    result = mask_cleanup_np(mask, mask_filter_with_closing)
    expected_result = np.array(
        [[True, True, True], [True, True, True], [True, True, True]]
    )
    assert (result == expected_result).all()

    mask_filter_with_all_zero = [("closing", 0), ("opening", 0), ("dilation", 0)]
    result = mask_cleanup_np(mask, mask_filter_with_all_zero)
    expected_result = np.array(
        [[True, True, False], [True, False, False], [False, False, True]]
    )
    assert (result == expected_result).all()

    invalid_mask_filter = [("oppening", 1), ("dilation", 1)]
    with pytest.raises(ValueError):
        mask_cleanup_np(mask, invalid_mask_filter)


def test_mask_cleanup():
    """Test mask_cleanup function with xarray.DataArray inputs."""
    # Create a simple binary mask as xarray DataArray
    mask_data = np.array(
        [[True, False, True], [False, True, False], [True, False, True]],
        dtype=bool,
    )
    mask = xr.DataArray(mask_data, dims=("y", "x"), name="test_mask")

    # Test with default mask_filters (opening=2, dilation=5)
    result = mask_cleanup(mask)
    assert isinstance(result, xr.DataArray)
    assert result.dims == mask.dims

    # Test with custom mask_filters
    result = mask_cleanup(mask, mask_filters=[("opening", 1)])
    assert isinstance(result, xr.DataArray)
    assert result.dims == mask.dims

    # Test with empty mask_filters list
    result = mask_cleanup(mask, mask_filters=[])
    assert isinstance(result, xr.DataArray)
    assert result.dims == mask.dims

    # Test with custom name parameter
    result = mask_cleanup(mask, name="custom_cleanup")
    assert isinstance(result, xr.DataArray)

    # Test with closing operation
    result = mask_cleanup(mask, mask_filters=[("closing", 1)])
    assert isinstance(result, xr.DataArray)
    assert result.dims == mask.dims

    # Test with dilation operation
    result = mask_cleanup(mask, mask_filters=[("dilation", 1)])
    assert isinstance(result, xr.DataArray)
    assert result.dims == mask.dims

    # Test with erosion operation
    result = mask_cleanup(mask, mask_filters=[("erosion", 1)])
    assert isinstance(result, xr.DataArray)
    assert result.dims == mask.dims

    # Test with multiple operations
    result = mask_cleanup(
        mask, mask_filters=[("opening", 1), ("dilation", 1), ("closing", 1)]
    )
    assert isinstance(result, xr.DataArray)
    assert result.dims == mask.dims

    # Test with dask array
    mask_dask = xr.DataArray(
        da.from_array(mask_data, chunks=(2, 2)), dims=("y", "x"), name="dask_mask"
    )
    result = mask_cleanup(mask_dask, mask_filters=[("opening", 1)])
    assert isinstance(result, xr.DataArray)
    # Compute result to verify it works with dask
    result_computed = result.compute()
    assert result_computed.dims == ("y", "x")

    # Test coordinates are preserved
    mask_with_coords = xr.DataArray(
        mask_data,
        dims=("y", "x"),
        coords={"y": np.arange(3), "x": np.arange(3)},
    )
    result = mask_cleanup(mask_with_coords, mask_filters=[("opening", 1)])
    assert result.dims == mask_with_coords.dims
    assert "y" in result.coords
    assert "x" in result.coords

    # Test with 3D data (time, y, x)
    mask_3d = np.array(
        [
            [[True, False], [False, True]],
            [[False, True], [True, False]],
        ],
        dtype=bool,
    )
    mask_3d_da = xr.DataArray(mask_3d, dims=("time", "y", "x"))
    result = mask_cleanup(mask_3d_da, mask_filters=[("opening", 1)])
    assert isinstance(result, xr.DataArray)
    assert result.ndim == 3


def test_binary_erosion():
    """Test binary_erosion function."""
    # Create a simple binary mask
    mask_data = np.array(
        [[False, False, False], [False, True, False], [False, False, False]],
        dtype=bool,
    )
    mask = xr.DataArray(mask_data, dims=("y", "x"))

    # Test erosion with default radius=1
    result = binary_erosion(mask)
    assert isinstance(result, xr.DataArray)
    assert result.dtype == bool
    assert result.dims == mask.dims
    # Erosion should shrink the bright region
    assert result.sum() <= mask.sum()

    # Test with larger radius
    result = binary_erosion(mask, radius=2)
    assert isinstance(result, xr.DataArray)
    assert result.dtype == bool

    # Test with dask array
    mask_dask = xr.DataArray(da.from_array(mask_data, chunks=(2, 2)), dims=("y", "x"))
    result = binary_erosion(mask_dask, radius=1)
    assert isinstance(result, xr.DataArray)
    result_computed = result.compute()
    assert result_computed.dtype == bool


def test_binary_dilation():
    """Test binary_dilation function."""
    # Create a simple binary mask
    mask_data = np.array(
        [[False, False, False], [False, True, False], [False, False, False]],
        dtype=bool,
    )
    mask = xr.DataArray(mask_data, dims=("y", "x"))

    # Test dilation with default radius=1
    result = binary_dilation(mask)
    assert isinstance(result, xr.DataArray)
    assert result.dtype == bool
    assert result.dims == mask.dims
    # Dilation should expand the bright region
    assert result.sum() >= mask.sum()

    # Test with larger radius
    result = binary_dilation(mask, radius=2)
    assert isinstance(result, xr.DataArray)
    assert result.dtype == bool

    # Test with dask array
    mask_dask = xr.DataArray(da.from_array(mask_data, chunks=(2, 2)), dims=("y", "x"))
    result = binary_dilation(mask_dask, radius=1)
    assert isinstance(result, xr.DataArray)
    result_computed = result.compute()
    assert result_computed.dtype == bool


def test_binary_opening():
    """Test binary_opening function."""
    # Create a binary mask with noise (small isolated points)
    mask_data = np.array(
        [[False, True, False], [True, True, True], [False, True, False]],
        dtype=bool,
    )
    mask = xr.DataArray(mask_data, dims=("y", "x"))

    # Test opening with default radius=1
    result = binary_opening(mask)
    assert isinstance(result, xr.DataArray)
    assert result.dtype == bool
    assert result.dims == mask.dims
    # Opening should remove small objects (erosion then dilation)

    # Test with larger radius
    result = binary_opening(mask, radius=2)
    assert isinstance(result, xr.DataArray)
    assert result.dtype == bool

    # Test with dask array
    mask_dask = xr.DataArray(da.from_array(mask_data, chunks=(2, 2)), dims=("y", "x"))
    result = binary_opening(mask_dask, radius=1)
    assert isinstance(result, xr.DataArray)
    result_computed = result.compute()
    assert result_computed.dtype == bool

    # Test with 3D data
    mask_3d = np.array(
        [
            [[True, False], [False, True]],
            [[False, True], [True, False]],
        ],
        dtype=bool,
    )
    mask_3d_da = xr.DataArray(mask_3d, dims=("time", "y", "x"))
    result = binary_opening(mask_3d_da, radius=1)
    assert isinstance(result, xr.DataArray)
    assert result.ndim == 3
    assert result.dtype == bool


def test_binary_closing():
    """Test binary_closing function."""
    # Create a binary mask with holes (small isolated zeros in bright region)
    mask_data = np.array(
        [[True, True, True], [True, False, True], [True, True, True]],
        dtype=bool,
    )
    mask = xr.DataArray(mask_data, dims=("y", "x"))

    # Test closing with default radius=1
    result = binary_closing(mask)
    assert isinstance(result, xr.DataArray)
    assert result.dtype == bool
    assert result.dims == mask.dims
    # Closing should fill small holes (dilation then erosion)
    # The center hole should be filled
    assert result[1, 1]

    # Test with larger radius
    result = binary_closing(mask, radius=2)
    assert isinstance(result, xr.DataArray)
    assert result.dtype == bool

    # Test with dask array
    mask_dask = xr.DataArray(da.from_array(mask_data, chunks=(2, 2)), dims=("y", "x"))
    result = binary_closing(mask_dask, radius=1)
    assert isinstance(result, xr.DataArray)
    result_computed = result.compute()
    assert result_computed.dtype == bool
    # The hole should be filled
    assert result_computed.values[1, 1]

    # Test with 3D data
    mask_3d = np.array(
        [
            [[True, True], [True, False]],
            [[False, True], [True, True]],
        ],
        dtype=bool,
    )
    mask_3d_da = xr.DataArray(mask_3d, dims=("time", "y", "x"))
    result = binary_closing(mask_3d_da, radius=1)
    assert isinstance(result, xr.DataArray)
    assert result.ndim == 3
    assert result.dtype == bool


def test_binary_operations_with_coords():
    """Test binary operations preserve coordinates."""
    mask_data = np.array(
        [[False, True, False], [True, True, True], [False, True, False]],
        dtype=bool,
    )
    mask = xr.DataArray(
        mask_data,
        dims=("y", "x"),
        coords={"y": np.arange(3), "x": np.arange(3)},
    )

    # Test all binary operations preserve coordinates
    for _, func in [
        ("erosion", binary_erosion),
        ("dilation", binary_dilation),
        ("opening", binary_opening),
        ("closing", binary_closing),
    ]:
        result = func(mask)
        assert result.dims == mask.dims
        assert "y" in result.coords
        assert "x" in result.coords
        assert result.dtype == bool


def test_binary_operations_edge_cases():
    """Test binary operations with edge case inputs."""
    # All False mask
    mask_all_false = xr.DataArray(np.zeros((3, 3), dtype=bool), dims=("y", "x"))
    result = binary_erosion(mask_all_false)
    assert result.dtype == bool
    assert not result.any()

    # All True mask
    mask_all_true = xr.DataArray(np.ones((3, 3), dtype=bool), dims=("y", "x"))
    result = binary_dilation(mask_all_true)
    assert result.dtype == bool
    assert result.all()

    # Single pixel mask
    mask_single = xr.DataArray(np.array([[True]], dtype=bool), dims=("y", "x"))
    for func in [binary_erosion, binary_dilation, binary_opening, binary_closing]:
        result = func(mask_single)
        assert isinstance(result, xr.DataArray)
        assert result.dtype == bool


def test_masking_with_multi_index():
    """Test binary operations with data arrays that use MultiIndex."""

    tuples = [
        (np.datetime64(f"2000-01-01T0{i}"), np.datetime64("2000-01-01"))
        for i in range(3)
    ]
    index = pd.MultiIndex.from_tuples(tuples, names=["time", "solar_day"])
    mask = xr.DataArray(np.zeros((3, 3, 3), dtype=bool), dims=("spec", "y", "x"))
    mask = mask.assign_coords(xr.Coordinates.from_pandas_multiindex(index, "spec"))

    result = binary_erosion(mask)
    assert result.dtype == bool
    assert not result.any()


def test_erase_bad_and_from_float_dataset():
    b1 = xr.DataArray(np.array([[1, 2], [3, 4]], dtype="int16"), dims=("y", "x"))
    b2 = xr.DataArray(np.array([[5, 6], [7, 8]], dtype="int16"), dims=("y", "x"))
    ds = xr.Dataset({"b1": b1, "b2": b2})
    bad = xr.DataArray(np.array([[True, False], [False, True]]), dims=("y", "x"))

    erased = erase_bad(ds, bad, nodata=-999)
    np.testing.assert_array_equal(erased["b1"].values, [[-999, 2], [3, -999]])
    np.testing.assert_array_equal(erased["b2"].values, [[-999, 6], [7, -999]])

    ds_f = xr.Dataset(
        {
            "b1": xr.DataArray(
                np.array([[1.0, np.nan], [3.0, 4.0]], dtype="float32"), dims=("y", "x")
            ),
            "b2": xr.DataArray(
                np.array([[np.nan, 2.0], [5.0, 6.0]], dtype="float32"), dims=("y", "x")
            ),
        }
    )
    out = from_float(ds_f, "float32", nodata=-1, scale=10, offset=0)
    np.testing.assert_array_equal(out["b1"].values, [[10.0, -1.0], [30.0, 40.0]])
    np.testing.assert_array_equal(out["b2"].values, [[-1.0, 20.0], [50.0, 60.0]])


def test_keep_good_only_and_erase_bad():
    arr = np.array([[1, 2], [3, 4]], dtype="int16")
    good = np.array([[True, False], [False, True]])
    out = np.empty_like(arr)
    assert keep_good_np(arr, good, -99, out=out) is out
    np.testing.assert_array_equal(out, [[1, -99], [-99, 4]])

    out2 = np.empty_like(arr)
    assert erase_bad_np(arr, ~good, -99, out=out2) is out2
    np.testing.assert_array_equal(out2, [[1, -99], [-99, 4]])

    da_arr = xr.DataArray(arr.copy(), dims=("y", "x"), attrs={"nodata": -1})
    where = xr.DataArray(good, dims=("y", "x"))

    np.testing.assert_array_equal(
        keep_good_only(da_arr, where).values, [[1, -1], [-1, 4]]
    )
    np.testing.assert_array_equal(
        keep_good_only(da_arr.chunk({"y": 1}), where.chunk({"y": 1})).compute().values,
        [[1, -1], [-1, 4]],
    )
    np.testing.assert_array_equal(
        erase_bad(da_arr.chunk({"y": 1}), (~where).chunk({"y": 1})).compute().values,
        [[1, -1], [-1, 4]],
    )

    ds = xr.Dataset({"a": da_arr.copy(), "b": da_arr.copy()})
    ds_kept = keep_good_only(ds, where, nodata=-5)
    np.testing.assert_array_equal(ds_kept["a"].values, [[1, -5], [-5, 4]])
    np.testing.assert_array_equal(ds_kept["b"].values, [[1, -5], [-5, 4]])

    da_inplace = da_arr.copy()
    keep_good_only(da_inplace, where, inplace=True)
    np.testing.assert_array_equal(da_inplace.values, [[1, -1], [-1, 4]])

    da_inplace2 = da_arr.copy()
    erase_bad(da_inplace2, ~where, inplace=True)
    np.testing.assert_array_equal(da_inplace2.values, [[1, -1], [-1, 4]])

    with pytest.raises(ValueError, match="inplace"):
        keep_good_only(da_arr.chunk({"y": 1}), where, inplace=True)
    with pytest.raises(ValueError, match="inplace"):
        erase_bad(da_arr.chunk({"y": 1}), ~where, inplace=True)


def test_float_conversions():
    arr = np.array([[0, 10], [20, -999]], dtype="int16")
    out_buf = np.empty_like(arr, dtype="float32")
    res_np = to_float_np(arr, nodata=-999, scale=0.1, offset=1.0, out=out_buf)
    assert res_np is out_buf
    np.testing.assert_allclose(res_np, [[1.0, 2.0], [3.0, np.nan]])

    res_no_nodata = to_f32_np(np.array([1, 2], dtype="int16"), scale=2.0, offset=-1.0)
    assert res_no_nodata.dtype == np.float32
    np.testing.assert_allclose(res_no_nodata, [1.0, 3.0])

    da_int = xr.DataArray(
        arr, dims=("y", "x"), attrs={"nodata": -999, "units": "reflectance"}
    )
    da_f = to_f32(da_int, scale=0.1, offset=0.0)
    assert da_f.dtype == np.float32
    assert "nodata" not in da_f.attrs
    assert da_f.attrs["units"] == "reflectance"
    np.testing.assert_allclose(da_f.values, [[0.0, 1.0], [2.0, np.nan]])

    da_f_dask = to_float(da_int.chunk({"y": 1}), scale=0.1, dtype="float64")
    assert dask.is_dask_collection(da_f_dask)
    assert da_f_dask.dtype == np.float64
    np.testing.assert_allclose(da_f_dask.compute().values, [[0.0, 1.0], [2.0, np.nan]])

    ds_f = to_f32(xr.Dataset({"a": da_int, "b": da_int}), scale=0.5)
    np.testing.assert_allclose(ds_f["a"].values, [[0.0, 5.0], [10.0, np.nan]])

    # Test from_float_np with where= and out=, and Dask from_float
    f_arr = np.array([[1.0, np.nan], [3.0, 4.0]], dtype="float32")
    mask = np.array([[True, True], [False, True]])
    int_out = np.empty_like(f_arr, dtype="int16")
    from_float_np(
        f_arr, "int16", nodata=-1, scale=10, offset=0, where=mask, out=int_out
    )
    np.testing.assert_array_equal(int_out, [[10, -1], [-1, 40]])

    da_back = from_float(
        xr.DataArray(da.from_array(f_arr, chunks=(1, 2)), dims=("y", "x")),
        "float32",
        nodata=-1,
        scale=10,
    )
    assert da_back.attrs["nodata"] == -1
    np.testing.assert_allclose(da_back.compute().values, [[10.0, -1.0], [30.0, 40.0]])


def test_fusers():
    # Include a non-dimension coordinate on time to exercise set_xindex in _fuse_with_custom_op
    coords = {
        "time": [0, 1, 2],
        "label": ("time", ["t0", "t1", "t2"]),
        "y": [0, 1],
        "x": [0, 1],
    }
    arr = xr.DataArray(
        np.array(
            [
                [[0, 2], [0, 0]],
                [[10, 0], [30, 0]],
                [[20, 40], [50, 0]],
            ],
            dtype="uint8",
        ),
        dims=("time", "y", "x"),
        coords=coords,
        attrs={"nodata": 0},
    )

    # choose_first_valid (NumPy, Dask chunk=1 flat path, Dask chunk>1 fallback path)
    first_np = choose_first_valid(arr)
    assert first_np.shape == (1, 2, 2)
    np.testing.assert_array_equal(first_np.values[0], [[10, 2], [30, 0]])
    assert list(first_np.coords["label"].values) == ["t0"]

    first_dask_flat = choose_first_valid(arr.chunk({"time": 1, "y": 1, "x": 1}))
    np.testing.assert_array_equal(first_dask_flat.compute().values, first_np.values)

    first_dask_multi = choose_first_valid(arr.chunk({"time": 2, "y": 2, "x": 2}))
    np.testing.assert_array_equal(first_dask_multi.compute().values, first_np.values)

    # Single time slice path
    single = arr.isel(time=slice(0, 1))
    np.testing.assert_array_equal(_nodata_fuser(single).values, single.values)

    # _nodata_fuser on Dataset
    ds = xr.Dataset({"a": arr, "b": arr})
    fused_ds = _nodata_fuser(ds)
    np.testing.assert_array_equal(fused_ds["a"].values, first_np.values)

    # Bitwise and min/max fusers
    bits = xr.DataArray(
        np.array([[[1, 3]], [[2, 1]]], dtype="uint8"), dims=("time", "y", "x")
    )
    np.testing.assert_array_equal(_or_fuser(bits).values[0], [[3, 3]])
    np.testing.assert_array_equal(_and_fuser(bits).values[0], [[0, 1]])
    np.testing.assert_array_equal(_min_fuser(bits).values[0], [[1, 1]])
    np.testing.assert_array_equal(_max_fuser(bits).values[0], [[2, 3]])
    np.testing.assert_array_equal(
        _max_fuser(xr.Dataset({"b": bits.chunk({"time": 1})}))["b"].compute().values[0],
        [[2, 3]],
    )
