# This file is part of the Open Data Cube, see https://opendatacube.org for more information
#
# Copyright (c) 2015-2026 ODC Contributors
# SPDX-License-Identifier: Apache-2.0
"""Helper methods for Geometric Median computation."""

import functools
from typing import Literal

import dask
import dask.array as da
import numpy as np
import xarray as xr

from ._dask import randomize, reshape_yxbt
from ._masking import from_float_np, to_float_np
from ._memsink import yxbt_sink


def _import_geomad():
    try:
        import geomad
    except ImportError as exc:
        raise ImportError(
            "geomad is required for geomedian functions. "
            "Install it with: pip install 'odc-algo[geomad]'"
        ) from exc
    return geomad


def reshape_for_geomedian(ds, axis="time"):
    dims = {v.dims for v in ds.data_vars.values()}
    if len(dims) != 1:
        raise ValueError("All bands should have same dimensions")

    dims = dims.pop()
    if len(dims) != 3:
        raise ValueError("Expect 3 dimensions on input")

    if axis not in dims:
        raise ValueError(f"No such axis: {axis}")

    dims = (*(d for d in dims if d != axis), "band", axis)

    nodata = {getattr(v, "nodata", None) for v in ds.data_vars.values()}
    if len(nodata) == 1:
        nodata = nodata.pop()
    else:
        nodata = None

    # xx: {y, x}, band, time
    xx = ds.to_array(dim="band").transpose(*dims)

    if nodata is not None:
        xx.attrs.update(nodata=nodata)

    return xx


def xr_geomedian(ds, axis="time", where=None, **kw):
    """

    :param ds: xr.Dataset|xr.DataArray|numpy array

    Other parameters:
    **kwargs -- passed on to pcm.gnmpcm
       maxiters   : int         1000
       eps        : float       0.0001
       num_threads: int| None   None
    """
    nangeomedian_pcm = _import_geomad().nangeomedian_pcm

    def norm_input(ds, axis):
        if isinstance(ds, xr.DataArray):
            xx = ds
            if len(xx.dims) != 4:
                raise ValueError("Expect 4 dimensions on input: y,x,band,time")
            if axis is not None and xx.dims[3] != axis:
                raise ValueError(
                    f"Can only reduce last dimension, expect: y,x,band,{axis}"
                )
            return None, xx, xx.data
        elif isinstance(ds, xr.Dataset):
            xx = reshape_for_geomedian(ds, axis)
            return ds, xx, xx.data
        else:  # assume numpy or similar
            xx_data = ds
            if xx_data.ndim != 4:
                raise ValueError("Expect 4 dimensions on input: y,x,band,time")
            return None, None, xx_data

    kw.setdefault("nocheck", True)
    kw.setdefault("num_threads", 1)
    kw.setdefault("eps", 1e-6)

    ds, xx, xx_data = norm_input(ds, axis)
    is_dask = dask.is_dask_collection(xx_data)

    if where is not None:
        if is_dask:
            raise NotImplementedError(
                "Dask version doesn't support output masking currently"
            )

        if where.shape != xx_data.shape[:2]:
            raise ValueError("Shape for `where` parameter doesn't match")
        set_nan = ~where
    else:
        set_nan = None

    if is_dask:
        if xx_data.shape[-2:] != xx_data.chunksize[-2:]:
            xx_data = xx_data.rechunk((*xx_data.chunksize[:2], -1, -1))

        data = da.map_blocks(
            lambda x: nangeomedian_pcm(x, **kw),
            xx_data,
            name=randomize("geomedian"),
            dtype=xx_data.dtype,
            drop_axis=3,
        )
    else:
        data = nangeomedian_pcm(xx_data, **kw)

    if set_nan is not None:
        data[set_nan, :] = np.nan

    if xx is None:
        return data

    dims = [dim for dim in xx.dims if dim is not axis]  # Drop `time`
    cc = {
        coord_name: coord
        for (coord_name, coord) in xx.coords.items()
        if axis not in coord.dims
    }
    xx_out = xr.DataArray(data, dims=dims, coords=cc)

    if ds is None:
        xx_out.attrs.update(xx.attrs)
        return xx_out

    ds_out = xx_out.to_dataset(dim="band")
    for b in ds.data_vars.keys():
        src, dst = ds[b], ds_out[b]
        dst.attrs.update(src.attrs)

    return ds_out


def _slices(step, n):
    if step < 0:
        yield slice(0, n)
        return

    for x in range(0, n, step):
        yield slice(x, min(x + step, n))


def int_geomedian_np(*bands, nodata=None, scale=1, offset=0, wk_rows=-1, **kw):
    """On input each band is expected to be same shape and dtype with 3 dimensions: time, y, x
    On output: band, y, x
    """
    nangeomedian_pcm = _import_geomad().nangeomedian_pcm

    nt, ny, nx = bands[0].shape
    dtype = bands[0].dtype
    nb = len(bands)
    gm_int = np.empty((nb, ny, nx), dtype=dtype)

    if wk_rows > ny or wk_rows <= 0:
        wk_rows = ny

    _wk_f32 = np.empty((wk_rows, nx, nb, nt), dtype="float32")

    for _y in _slices(wk_rows, ny):
        _ny = _y.stop - _y.start
        bb_f32 = _wk_f32[:_ny, ...]
        # extract part of the image with scaling
        for b_idx, b in enumerate(bands):
            for t_idx in range(nt):
                bb_f32[:, :, b_idx, t_idx] = to_float_np(
                    b[t_idx, _y, :],
                    nodata=nodata,
                    scale=scale,
                    offset=offset,
                    dtype="float32",
                )

        # run partial computation
        gm_f32 = nangeomedian_pcm(bb_f32, **kw)

        # extract results with scaling back
        for b_idx in range(nb):
            gm_int[b_idx, _y, :] = from_float_np(
                gm_f32[:, :, b_idx],
                dtype,
                nodata=nodata,
                scale=1 / scale,
                offset=-offset / scale,
            )

    return gm_int


def int_geomedian(ds, scale=1, offset=0, wk_rows=-1, as_array=False, **kw):
    """ds -- xr.Dataset (possibly dask) with dims: (time, y, x) for each band

        on output time dimension is removed

    :param ds: Dataset with int data variables
    :param scale: Normalize data for running computation (output is scaled back to original values)
    :param offset: ``(x*scale + offset)``
    :param wk_rows: reduce memory requirements by processing that many rows of a chunk at a time
    :param as_array: If set to True return DataArray with band dimension instead of Dataset
    :param kw: Passed on to geomad (eps=1e-4, num_threads=1, maxiters=10_000, nocheck=True)

    """
    _import_geomad()
    band_names = [dv.name for dv in ds.data_vars.values()]
    xx, *_ = ds.data_vars.values()
    nodata = getattr(xx, "nodata", None)

    is_dask = dask.is_dask_collection(xx)
    if is_dask:
        if xx.data.chunksize[0] != xx.shape[0]:
            ds = ds.chunk(chunks={xx.dims[0]: -1})
            xx, *_ = ds.data_vars.values()

    bands = [dv.data for dv in ds.data_vars.values()]
    band = bands[0]
    nb = len(bands)
    dtype = band.dtype

    kw.setdefault("nocheck", True)
    kw.setdefault("num_threads", 1)
    kw.setdefault("eps", 1e-4)
    kw.setdefault("maxiters", 10_000)

    if is_dask:
        chunks = ((nb,), *xx.chunks[1:])

        data = da.map_blocks(
            int_geomedian_np,
            *bands,
            nodata=nodata,
            scale=scale,
            offset=offset,
            wk_rows=wk_rows,
            **kw,
            name=randomize("geomedian"),
            dtype=dtype,
            chunks=chunks,
            drop_axis=[0],  # time is dropped
            new_axis=[0],
        )  # band is added on the left
    else:
        data = int_geomedian_np(
            *bands, nodata=nodata, scale=scale, offset=offset, wk_rows=wk_rows, **kw
        )

    dims = ("band", *xx.dims[1:])
    cc = {k: xx.coords[k] for k in dims[1:]}
    cc["band"] = band_names

    da_out = xr.DataArray(data, dims=dims, coords=cc)

    if as_array:
        if nodata is not None:
            da_out.attrs["nodata"] = nodata
        return da_out

    ds_out = da_out.to_dataset(dim="band")
    ds_out.attrs.update(ds.attrs)
    for b in ds.data_vars.keys():
        src, dst = ds[b], ds_out[b]
        dst.attrs.update(src.attrs)

    return ds_out


def _gm_mads_compute_f32(
    yxbt, compute_mads=True, compute_count=True, nodata=None, scale=1, offset=0, **kw
):
    """
    output axis order is:

      y, x, band

    When extra stats are compute they ar returned in the following order:
    [*bands, smad, emad, bcmad, count]

    note that when supplying non-float input, it is scaled according to scale/offset/nodata parameters,
    output is however returned in that scaled range.
    """

    geomad = _import_geomad()

    is_float = yxbt.dtype.kind == "f"
    has_scale = (abs(scale - 1) >= 1e-10) or (abs(offset) >= 1e-10)
    # geomad treats NaN as missing, so only non-NaN nodata sentinels need
    # converting to NaN on input and restoring on output.
    has_nodata = nodata is not None and not np.isnan(nodata)
    need_transform = has_scale or has_nodata

    eps = kw.pop("eps")
    if eps is None:
        eps = 1e-4 if is_float else 0.1 * scale

    # scale with scale and offset
    # it might double the memory when scale = 1 and offset = 0
    # but it's thread safe for numexpr
    # warnings: Do NOT allocate memory for to_float_np in multithreading,
    # as it will introduce race-condition
    if need_transform:
        tmp_input = to_float_np(
            yxbt,
            scale=scale,
            offset=offset,
            nodata=nodata if has_nodata else None,
        )
    elif not is_float:
        tmp_input = yxbt.astype("float32")
    else:
        tmp_input = yxbt

    gm = geomad.nangeomedian_pcm(tmp_input, nocheck=True, eps=eps, **kw)

    stats_bands = []

    if compute_mads:
        mads = [geomad.smad_pcm, geomad.emad_pcm, geomad.bcmad_pcm]

        for op in mads:
            stats_bands.append(op(tmp_input, gm, num_threads=kw.get("num_threads", 1)))
            if abs(scale - 1) >= 1e-10 and op == geomad.emad_pcm:
                stats_bands[-1] *= 1 / scale

    if compute_count:
        nbads = (
            np.isnan(tmp_input).sum(axis=2, dtype="bool").sum(axis=2, dtype="uint16")
        )
        count = tmp_input.dtype.type(tmp_input.shape[-1]) - nbads
        stats_bands.append(count)

    # compute wrt scale and offset
    # warnings: Do NOT allocate memory for from_float_np in multithreading
    # as it will introduce race-condition
    if need_transform:
        out = from_float_np(
            gm,
            gm.dtype,
            nodata if has_nodata else np.nan,
            scale=1 / scale,
            offset=-offset / scale,
        )
    else:
        out = gm

    if len(stats_bands) == 0:
        return out

    stats_bands = [a[..., np.newaxis] for a in stats_bands]

    return np.concatenate([out, *stats_bands], axis=2)


def geomedian_with_mads(
    src: xr.Dataset | xr.DataArray,
    compute_mads: bool = True,
    compute_count: bool = True,
    out_chunks: tuple[int, int, int] | None = None,
    reshape_strategy: str = "mem",
    scale: float = 1.0,
    offset: float = 0.0,
    eps: float | None = None,
    maxiters: int = 1000,
    num_threads: int = 1,
    **kw,
) -> xr.Dataset:
    """
    Compute Geomedian on Dask backed Dataset.

    NOTE: Default configuration of this code assumes that entire input can be
    loaded in to RAM on the Dask worker. It also assumes that there is only one
    worker in the cluster, or that entire task will get scheduled on one single
    worker only. See ``reshape_strategy`` parameter.

    :param src: xr.Dataset or a single array in YXBT order, bands can be either
                float or integer with `nodata` values to indicate gaps in data.

    :param compute_mads: Whether to compute smad,emad,bcmad statistics

    :param compute_count: Whether to compute count statistic (number of
                          contributing observations per output pixels)

    :param out_chunks: Advanced option, allows to rechunk output internally,
                       order is ``(ny, nx, nband)``

    :param reshape_strategy: One of ``mem`` (default) or ``yxbt``. This is only
    applicable when supplying Dataset object. It controls how Dataset is
    reshaped into DataArray in the format expected by Geomedian code. If you
    have enough RAM and use single-worker Dask cluster, then use ``mem``, it
    should be the most efficient. If there is not enough RAM to load entire
    input you can try ``yxbt`` mode, but you might still run out of RAM anyway.
    If using multi-worker Dask cluster you have to use ``yxbt`` strategy.

    :param scale, offset: Only used when input contains integer values, actual
                          Geomedian will run on scaled values
                          ``scale*X+offset``. Only affects internal
                          computation, final result is scaled back to the
                          original value range.

    :param eps: Termination criteria passed on to geomedian algorithm

    :param maxiters: Maximum number of iterations done per output pixel

    :param num_threads: Configure internal concurrency of the Geomedian
                        computation. Default is 1 as we assume that Dask will
                        run a bunch of those concurrently.

    :param work_chunks: Default is ``(100, 100)``, only applicable when input
                        is Dataset.
    """
    _import_geomad()
    if not dask.is_dask_collection(src):
        raise ValueError("This method only works on Dask inputs")

    if isinstance(src, xr.DataArray):
        yxbt = src
    else:
        # TODO: better automatic defaults for work_chunks
        ny, nx = kw.get("work_chunks", (100, 100))
        if reshape_strategy == "mem":
            yxbt = yxbt_sink(src, (ny, nx, -1, -1))
        elif reshape_strategy == "yxbt":
            yxbt = reshape_yxbt(src, yx_chunks=(ny, nx))
        else:
            raise ValueError(
                f"Reshape strategy '{reshape_strategy}' not understood use one of: mem or yxbt"
            )

    ny, nx, nb, _ = yxbt.shape
    nodata = yxbt.attrs.get("nodata", None)
    assert yxbt.chunks is not None
    if yxbt.data.numblocks[2:4] != (1, 1):
        raise ValueError("There should be one dask block along time and band dimension")

    n_extras = (3 if compute_mads else 0) + (1 if compute_count else 0)
    chunks = (*yxbt.chunks[:2], (nb + n_extras,))

    op = functools.partial(
        _gm_mads_compute_f32,
        compute_mads=compute_mads,
        compute_count=compute_count,
        nodata=nodata,
        scale=scale,
        offset=offset,
        eps=eps,
        maxiters=maxiters,
        num_threads=num_threads,
    )
    _gm = da.map_blocks(
        op,
        yxbt.data,
        dtype="float32",
        drop_axis=3,
        chunks=chunks,
        name=randomize("geomedian"),
    )

    if out_chunks is not None:
        _gm = _gm.rechunk(out_chunks)

    drop_dim = yxbt.dims[3]
    dims = yxbt.dims[:3]
    coords = {
        coord_name: coord
        for (coord_name, coord) in yxbt.coords.items()
        if drop_dim not in coord.dims
    }

    result = xr.DataArray(
        data=_gm[:, :, :nb].astype(yxbt.dtype),
        dims=dims,
        coords=coords,
        attrs=yxbt.attrs,
    ).to_dataset("band")

    for dv in result.data_vars.values():
        dv.attrs.update(yxbt.attrs)

    next_stat = nb
    if compute_mads:
        smad = _gm[:, :, next_stat + 0]
        emad = _gm[:, :, next_stat + 1]
        bcmad = _gm[:, :, next_stat + 2]
        next_stat += 3

        result["smad"] = xr.DataArray(data=smad, dims=dims[:2], coords=result.coords)
        result["emad"] = xr.DataArray(data=emad, dims=dims[:2], coords=result.coords)
        result["bcmad"] = xr.DataArray(data=bcmad, dims=dims[:2], coords=result.coords)

    if compute_count:
        count = _gm[:, :, next_stat].astype("uint16")
        next_stat += 1
        result["count"] = xr.DataArray(data=count, dims=dims[:2], coords=result.coords)

    return result


def xr_weighted_geomedian(
    src: xr.Dataset | xr.DataArray,
    band1: str = "nbart_nir",
    band2: str = "nbart_red",
    rho: float = 6.0,
    delta: float = 1.0,
    xi: float = 0.0,
    alpha: float | None = None,
    gamma: float | None = None,
    beta: float | None = None,
    sigma: float | None = None,
    out_chunks: tuple[int, int, int] | None = None,
    reshape_strategy: Literal["mem", "yxbt"] = "yxbt",
    eps: float = 0.0001,
    maxiters: int = 1000,
    num_threads: int = 1,
    **kw,
) -> xr.Dataset:
    """
    Compute a weighted geomedian composite from a time series of Earth observation data.

    This function applies Geoscience Australia's weighted geomedian algorithm
    (`geomad.nanwgeomedian_pcm`) to a Dask-backed xarray Dataset or DataArray.
    The implementation extends the standard geomedian approach by assigning a
    weight to each observation based on a normalised difference index calculated
    from two nominated bands (typically NIR and Red - NDVI). This allows the composite
    to preferentially select observations with particular spectral
    characteristics

    The underlying geomedian implementation is based on the pixel composite
    method described by Roberts et al. (2017), which uses a geometric median
    in spectral space to generate robust Earth observation composites.

    NOTE: Default parameter values are not optimised for any task, users of this
    function will need to determine the correct values for their task.

    Parameters
    ----------
    src : xr.Dataset or xr.DataArray
        Input data as a Dask-backed xarray object containing a temporal stack
        of observations. When a Dataset is supplied, bands are reshaped into
        the YXBT format expected by the geomedian implementation
        (Y=rows, X=columns, B=bands, T=time).

    band1 : str, default="nbart_nir"
        Name of the first band used to calculate the weighting index.
        Typically the near-infrared band.

    band2 : str, default="nbart_red"
        Name of the second band used to calculate the weighting index.
        Typically the red band.

    rho : float, default=6.0
        Weighting strength parameter passed to
        ``geomad.nanwgeomedian_pcm``. Larger values increase the influence
        of the weighting index on compositing behaviour, resulting in stronger
        preference for observations with extreme index values.

    delta : float, default=1.0
        Scaling parameter controlling the amplitude of the weighting function.
        Larger values increase the separation between highly weighted and
        weakly weighted observations.

    xi : float, default=0.0
        Centre point of the weighting function. For NDVI-based weighting,
        this determines the index value at which observations transition
        from being down-weighted to up-weighted.

    alpha : float, optional
        Additional weighting function parameter passed directly to the
        underlying PCM implementation.

    gamma : float, optional
        Additional weighting function parameter passed directly to the
        underlying PCM implementation.

    beta : float, optional
        Additional weighting function parameter passed directly to the
        underlying PCM implementation.

    sigma : float, optional
        Additional weighting function parameter passed directly to the
        underlying PCM implementation.

    out_chunks : tuple[int, int, int], optional
        If supplied, rechunk the output array after computation using
        ``(y, x, band)`` chunk sizes.

    reshape_strategy : {"mem", "yxbt"}, default="yxbt"
        Strategy used to reshape an input Dataset into the YXBT structure
        required by the geomedian algorithm.

        - ``"mem"``: Faster when sufficient memory is available on a
          single-worker system.
        - ``"yxbt"``: More scalable and suitable for multi-worker Dask
          deployments.

    eps : float, default=0.0001
        Convergence tolerance for the iterative geomedian solver.
        Iteration stops when successive estimates differ by less than this
        value.

    maxiters : int, default=1000
        Maximum number of iterations permitted for the geomedian solver
        for each output pixel.

    num_threads : int, default=1
        Number of worker threads used internally by the geomedian algorithm.
        When using Dask, a value of 1 is usually appropriate because
        parallelism is typically provided by Dask itself.

    Returns
    -------
    xr.Dataset
        An xarray Dataset containing the weighted geomedian composite for each
        input band.

    References
    ----------
    Roberts, D., Mueller, N., & Mcintyre, A. (2017). High-dimensional pixel
    composites from earth observation time series. IEEE Transactions
    on Geoscience and Remote Sensing, 55(11), 6254-6264.

    """

    nanwgeomedian_pcm = _import_geomad().nanwgeomedian_pcm

    # Geomedian implementation requires Dask-backed inputs.
    if not dask.is_dask_collection(src):
        raise ValueError("This method only works on Dask inputs")

    # Convert Dataset inputs into the YXBT layout expected by geomad.
    if isinstance(src, xr.DataArray):
        yxbt = src
    else:
        ny, nx = kw.get("work_chunks", (100, 100))

        if reshape_strategy == "mem":
            yxbt = yxbt_sink(src, (ny, nx, -1, -1))
        elif reshape_strategy == "yxbt":
            yxbt = reshape_yxbt(src, yx_chunks=(ny, nx))
        else:
            raise ValueError(
                f"Reshape strategy '{reshape_strategy}' not understood "
                "use one of: mem or yxbt"
            )

    _, _, nb, _ = yxbt.shape

    assert yxbt.chunks is not None

    # Geomedian expects time and band dimensions to be contained
    # within a single Dask block.
    if yxbt.data.numblocks[2:4] != (1, 1):
        raise ValueError("There should be one dask block along time and band dimension")

    chunks = (*yxbt.chunks[:2], (nb,))

    # Find the index values of the bands requested for weighting
    try:
        band_index = yxbt.get_index("band")
        bi = band_index.get_loc(band1)
        bj = band_index.get_loc(band2)

    except KeyError as e:
        raise ValueError(
            f"Band '{e.args[0]}' not found. Available bands: {list(band_index)}"
        ) from None

    # Configure the weighted geomedian operator. Band indices define
    # the normalised-difference weighting metric (e.g. NDVI).
    op = functools.partial(
        nanwgeomedian_pcm,
        bi=bi,
        bj=bj,
        rho=rho,
        delta=delta,
        xi=xi,
        alpha=alpha,
        gamma=gamma,
        beta=beta,
        sigma=sigma,
        eps=eps,
        maxiters=maxiters,
        num_threads=num_threads,
    )

    # Apply the weighted geomedian independently to each spatial block.
    _wgm = da.map_blocks(
        op,
        yxbt.data,
        dtype="float32",
        drop_axis=3,
        chunks=chunks,
        name=randomize("wgeomedian"),
    )

    if out_chunks is not None:
        _wgm = _wgm.rechunk(out_chunks)

    # Reconstruct xarray coordinates and metadata, dropping the
    # temporal dimension collapsed during compositing.
    drop_dim = yxbt.dims[3]
    dims = yxbt.dims[:3]

    coords = {
        coord_name: coord
        for coord_name, coord in yxbt.coords.items()
        if drop_dim not in coord.dims
    }

    # Construct xarray
    result = xr.DataArray(
        data=_wgm[:, :, :nb].astype(yxbt.dtype),
        dims=dims,
        coords=coords,
        attrs=yxbt.attrs,
    ).to_dataset("band")

    # Propagate source metadata to each output band.
    for dv in result.data_vars.values():
        dv.attrs.update(yxbt.attrs)

    return result
