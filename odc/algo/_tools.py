# This file is part of the Open Data Cube, see https://opendatacube.org for more information
#
# Copyright (c) 2015-2026 ODC Contributors
# SPDX-License-Identifier: Apache-2.0
"""Various utilities."""

from __future__ import annotations

from odc.geo.roi import roi_normalise
from odc.geo.roi import roi_shape as _geo_roi_shape
from odc.geo.types import NdROI

ROI = NdROI

__all__ = (
    "ROI",
    "roi_shape",
    "slice_in_out",
)


def slice_in_out(s: slice, n: int) -> tuple[int, int]:
    ns = roi_normalise(s, n)
    return (ns.start, ns.stop)


def roi_shape(roi: ROI, shape: int | tuple[int, ...] | None = None) -> tuple[int, ...]:
    if shape is not None:
        roi = roi_normalise(roi, shape)
    return _geo_roi_shape(roi)
