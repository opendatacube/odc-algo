# This file is part of the Open Data Cube, see https://opendatacube.org for more information
#
# Copyright (c) 2015-2026 ODC Contributors
# SPDX-License-Identifier: Apache-2.0
import numpy as np
from odc.geo.types import Nodata as NodataType

NumpyIndex1 = int | slice
NumpyIndex2 = tuple[NumpyIndex1, NumpyIndex1]
NumpyIndex = tuple[NumpyIndex1, ...]
ShapeLike = int | tuple[int, ...]
DtypeLike = str | np.dtype

__all__ = (
    "DtypeLike",
    "NodataType",
    "NumpyIndex",
    "NumpyIndex1",
    "NumpyIndex2",
    "ShapeLike",
)
