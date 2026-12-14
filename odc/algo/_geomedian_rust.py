# This file is part of the Open Data Cube, see https://opendatacube.org for more information
#
# Copyright (c) 2015-2026 ODC Contributors
# SPDX-License-Identifier: Apache-2.0
"""Rust-backed Geometric Median helpers powered by datacube-compute."""

from typing import Any

import numpy as np
import xarray as xr


def _import_datacube_compute() -> Any:
    try:
        import datacube_compute
    except ImportError as exc:
        raise ImportError(
            "datacube-compute is required for Rust geomedian functions. "
            "Install it with: pip install 'odc-algo[rust]'"
        ) from exc
    return datacube_compute


def rust_geomedian(
    in_array: np.ndarray,
    nodata: int | float | None = None,
    scale: float = 1.0,
    offset: float = 0.0,
    eps: float = 1e-6,
    maxiters: int = 1000,
    num_threads: int = 1,
    **kw: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the geometric median and MADs for a 4D NumPy array using ``datacube-compute``.

    :param in_array: Input NumPy array with shape ``(y, x, band, time)`` and dtype
                     ``float32``, ``int16``, or ``uint16``.
    :param nodata: Nodata value for integer arrays (defaults to ``datacube-compute``'s
                   dtype-specific default when ``None``).
    :param scale: Scaling factor applied before computation on integer inputs.
    :param offset: Offset applied before computation on integer inputs.
    :param eps: Convergence tolerance for the iterative solver.
    :param maxiters: Maximum number of iterations per output pixel.
    :param num_threads: Number of Rust worker threads to use.
    :return: Tuple ``(geomedian, mads)`` with shapes ``(y, x, band)`` and ``(y, x, 3)``
             containing ``[emad, smad, bcmad]``.
    """
    dc = _import_datacube_compute()
    params: dict[str, Any] = {
        "scale": scale,
        "offset": offset,
        "eps": eps,
        "maxiters": maxiters,
        "num_threads": num_threads,
        **kw,
    }
    # datacube_compute.geomedian uses setdefault() for dtype-specific nodata defaults,
    # so avoid passing nodata=None explicitly.
    if nodata is not None:
        params["nodata"] = nodata
    return dc.geomedian(in_array, **params)


def rust_geomedian_with_mads(
    src: xr.Dataset,
    scale: float = 1.0,
    offset: float = 0.0,
    eps: float | None = None,
    maxiters: int = 1000,
    num_threads: int = 1,
    work_chunks: tuple[int, int] = (100, 100),
    nodata: int | float | None = None,
    **kw: Any,
) -> xr.Dataset:
    """
    Compute geometric median, MADs, and valid observation count on an ``xr.Dataset``
    using ``datacube-compute``.

    Supports Dask-backed or in-memory ``xr.Dataset`` inputs with dimensions
    ``(time, y, x)`` or ``(spec, y, x)`` and dtypes ``float32``, ``int16``, or ``uint16``.
    The returned Dataset always includes all input bands plus ``emad``, ``smad``,
    ``bcmad``, and ``count``.

    :param src: Input Dataset with ``y``, ``x``, and ``time`` (or ``spec``) dimensions.
    :param scale: Scaling factor applied internally for integer inputs.
    :param offset: Offset applied internally for integer inputs.
    :param eps: Convergence tolerance passed to the geomedian solver.
    :param maxiters: Maximum number of iterations per output pixel.
    :param num_threads: Number of threads used inside each Dask block.
    :param work_chunks: Spatial ``(y, x)`` chunk size used for ``map_blocks``.
    :param nodata: Nodata value; inferred from input attrs when ``None``.
    """
    dc = _import_datacube_compute()
    return dc.geomedian_with_mads(
        src,
        scale=scale,
        offset=offset,
        eps=eps,
        maxiters=maxiters,
        num_threads=num_threads,
        work_chunks=work_chunks,
        nodata=nodata,
        **kw,
    )
