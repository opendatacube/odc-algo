# This file is part of the Open Data Cube, see https://opendatacube.org for more information
#
# Copyright (c) 2015-2026 ODC Contributors
# SPDX-License-Identifier: Apache-2.0
"""Helpers for dealing with RGB(A) images."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from odc.geo._rgba import _np_to_rgba, is_rgb
from odc.geo.xr import colorize
from odc.geo.xr import to_rgba as _geo_to_rgba

if TYPE_CHECKING:
    import xarray as xr

__all__ = (
    "colorize",
    "is_rgb",
    "to_rgba",
    "to_rgba_np",
)


def to_rgba_np(
    r: np.ndarray,
    g: np.ndarray,
    b: np.ndarray,
    nodata: float | None,
    clamp: tuple[float, float],
) -> np.ndarray:
    return _np_to_rgba(r, g, b, nodata, clamp[0], clamp[1])


def to_rgba(
    ds: xr.Dataset,
    clamp: float | tuple[float, float] | None = None,
    bands: tuple[str, str, str] | None = None,
    *,
    vmin: float | None = None,
    vmax: float | None = None,
) -> xr.DataArray:
    """Given `xr.Dataset` with bands `red,green,blue` construct `xr.DataArray`
        containing uint8 rgba image.

    :param ds: xarray Dataset
    :param clamp: [min_intensity, max_intensity] | max_intensity == [0, max_intensity]
                  Can also supply None for non-dask array, in which case clamp is set to [0, max(r,g,b)]
    :param bands: Which bands to use, order should be red,green,blue
    :param vmin: Lower clamp bound (alternative to ``clamp``)
    :param vmax: Upper clamp bound (alternative to ``clamp``)
    """
    if clamp is not None:
        if vmin is not None or vmax is not None:
            raise ValueError("Cannot specify both clamp and vmin/vmax")
        if isinstance(clamp, tuple):
            vmin, vmax = clamp
        else:
            vmin, vmax = 0, clamp

    return _geo_to_rgba(ds, bands=bands, vmin=vmin, vmax=vmax)
