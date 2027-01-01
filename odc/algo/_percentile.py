# This file is part of the Open Data Cube, see https://opendatacube.org for more information
#
# Copyright (c) 2015-2027 ODC Contributors
# SPDX-License-Identifier: Apache-2.0
from collections import Counter
from collections.abc import Sequence
from decimal import Decimal
from functools import partial

import dask
import dask.array as da
import numpy as np
import xarray as xr
from dask.base import tokenize

from ._masking import keep_good_np


def np_percentile(xx, percentile, nodata, min_valid: int = 3):
    """Compute a percentile along axis 0, treating pixels with too few valid
    observations as nodata.

    :param min_valid: A pixel needs at least this many valid (non-nodata)
        observations along axis 0 to get a value; pixels with fewer are set
        to `nodata`. Defaults to 3, matching this function's historical,
        previously-hardcoded behaviour.
    """
    if np.isnan(nodata):
        high = True
        mask = ~np.isnan(xx)
    else:
        high = nodata >= xx.max()
        mask = xx != nodata

    valid_counts = mask.sum(axis=0)

    xx = np.sort(xx, axis=0)

    indices = np.round(percentile * (valid_counts - 1))
    if not high:
        indices += xx.shape[0] - valid_counts
        indices[valid_counts == 0] = 0

    indices = indices.astype(np.int64).flatten()
    step = xx.size // xx.shape[0]
    indices = step * indices + np.arange(len(indices))

    xx = xx.take(indices).reshape(xx.shape[1:])

    return keep_good_np(xx, (valid_counts >= min_valid), nodata)


def _percentile_labels(quantiles: Sequence) -> dict:
    """Map each quantile to its percentile as text, distinct for distinct quantiles.

    Six significant digits are used, which hides float noise such as
    `100 * 0.29 == 28.999999999999996`. Quantiles that would share a label get
    their exact decimal value instead.
    """
    labels = {quantile: f"{100 * quantile:g}" for quantile in quantiles}
    counts = Counter(labels.values())
    return {
        quantile: label
        if counts[label] == 1
        else f"{(100 * Decimal(str(float(quantile)))).normalize():f}"
        for quantile, label in labels.items()
    }


def xr_quantile_bands(
    src: xr.Dataset,
    quantiles: Sequence,
    nodata,
    min_valid: int = 3,
) -> xr.Dataset:
    """
    Calculates the quantiles of the input data along the time dimension.

    This approach is approximately 700x faster than the `numpy` and `xarray` nanpercentile functions.

    :param src: xr.Dataset, bands can be either
        float or integer with `nodata` values to indicate gaps in data.
        `nodata` must be the largest or smallest values in the dataset or NaN.

    :param quantiles: A sequence of quantiles in the [0.0, 1.0] range

    :param nodata: The `nodata` value

    :param min_valid: A pixel needs at least this many valid (non-nodata)
        observations along the time dimension to get a value; pixels with
        fewer are set to `nodata`. Defaults to 3, matching this function's
        historical, previously-hardcoded behaviour.
    """

    labels = _percentile_labels(quantiles)
    data_vars = {}
    for band, xx in src.data_vars.items():
        xx_data = xx.data

        if dask.is_dask_collection(xx_data):
            if len(xx.chunks[0]) > 1:
                xx_data = xx_data.rechunk({0: -1})

        tk = tokenize(xx_data, quantiles, nodata, min_valid)
        for quantile in quantiles:
            name = f"{band}_pc_{labels[quantile]}"
            if dask.is_dask_collection(xx_data):
                yy = da.map_blocks(
                    partial(
                        np_percentile,
                        percentile=quantile,
                        nodata=nodata,
                        min_valid=min_valid,
                    ),
                    xx_data,
                    drop_axis=0,
                    meta=np.array([], dtype=xx.dtype),
                    name=f"{name}-{tokenize(tk, quantile)}",
                )
            else:
                yy = np_percentile(
                    xx_data, percentile=quantile, nodata=nodata, min_valid=min_valid
                )
            data_vars[name] = xr.DataArray(yy, dims=xx.dims[1:], attrs=xx.attrs)

    coords = {dim: src.coords[dim] for dim in xx.dims[1:]}
    return xr.Dataset(data_vars=data_vars, coords=coords, attrs=src.attrs)


def xr_quantile(
    src: xr.Dataset,
    quantiles: Sequence,
    nodata,
    min_valid: int = 3,
) -> xr.Dataset:
    """
    Calculates the percentiles of the input data along the time dimension.

    This approach is approximately 700x faster than the `numpy` and `xarray` nanpercentile functions.

    :param src: xr.Dataset, bands can be either
        float or integer with `nodata` values to indicate gaps in data.
        `nodata` must be the largest or smallest values in the dataset or NaN.

    :param percentiles: A sequence of quantiles in the [0.0, 1.0] range

    :param nodata: The `nodata` value

    :param min_valid: A pixel needs at least this many valid (non-nodata)
        observations along the time dimension to get a value; pixels with
        fewer are set to `nodata`. Defaults to 3, matching this function's
        historical, previously-hardcoded behaviour.
    """

    data_vars = {}
    for band, xx in src.data_vars.items():
        xx_data = xx.data
        out_dims = ("quantile", *xx.dims[1:])

        if dask.is_dask_collection(xx_data):
            if len(xx.chunks[0]) > 1:
                xx_data = xx_data.rechunk({0: -1})

        tk = tokenize(xx_data, quantiles, nodata, min_valid)
        data = []
        for quantile in quantiles:
            name = f"{band}_pc_{100 * quantile:g}"
            if dask.is_dask_collection(xx_data):
                yy = da.map_blocks(
                    partial(
                        np_percentile,
                        percentile=quantile,
                        nodata=nodata,
                        min_valid=min_valid,
                    ),
                    xx_data,
                    drop_axis=0,
                    meta=np.array([], dtype=xx.dtype),
                    name=f"{name}-{tokenize(tk, quantile)}",
                )
            else:
                yy = np_percentile(
                    xx_data, percentile=quantile, nodata=nodata, min_valid=min_valid
                )
            data.append(yy)

        if dask.is_dask_collection(yy):
            data_vars[band] = (out_dims, da.stack(data, axis=0))
        else:
            data_vars[band] = (out_dims, np.stack(data, axis=0))

    coords = {dim: src.coords[dim] for dim in xx.dims[1:]}
    coords["quantile"] = np.array(quantiles)
    return xr.Dataset(data_vars=data_vars, coords=coords, attrs=src.attrs)
