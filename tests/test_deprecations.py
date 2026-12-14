# This file is part of the Open Data Cube, see https://opendatacube.org for more information
#
# Copyright (c) 2015-2026 ODC Contributors
# SPDX-License-Identifier: Apache-2.0
import dask.array as da
import numpy as np
import pytest
import xarray as xr
from affine import Affine

from odc.algo import save_cog
from odc.algo._tiff import COGSink, GeoRasterInfo
from odc.algo._tools import roi_shape, slice_in_out
from odc.algo.pixel import make_pixel_extractor, read_pixels


def test_tools_roi_helpers():
    assert slice_in_out(np.s_[1:-1], 10) == (1, 9)
    assert slice_in_out(np.s_[:], 8) == (0, 8)
    assert roi_shape(np.s_[2:6, 1:4]) == (4, 3)
    assert roi_shape((np.s_[1:-1], np.s_[:]), (10, 5)) == (8, 5)


def test_save_cog_deprecation_and_cogsink(tmp_path):
    info = GeoRasterInfo(
        width=32,
        height=32,
        count=1,
        dtype="uint8",
        crs="epsg:3857",
        transform=Affine.identity(),
    )
    out_path = tmp_path / "out.tif"
    sink = COGSink(info, str(out_path), blocksize=16)
    sink[0:32, 0:32] = np.zeros((32, 32), dtype="uint8")
    sink.finalise()
    assert out_path.exists()
    assert out_path.stat().st_size > 0

    arr = xr.DataArray(da.zeros((16, 16), chunks=(16, 16)), dims=("y", "x"))
    with pytest.warns(DeprecationWarning, match=r"odc\.geo\.cog"):
        try:
            save_cog(arr, ":mem:")
        except (AttributeError, ValueError):
            pass


def test_pixel_deprecation():
    with pytest.warns(DeprecationWarning, match=r"odc\.algo\.pixel is deprecated"):
        make_pixel_extractor()

    with pytest.warns(DeprecationWarning, match=r"odc\.algo\.pixel is deprecated"):
        assert read_pixels([], pixel=(0, 0)) == []
