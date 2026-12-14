# Open Data Cube Algorithms (`odc-algo`)

[Xarray] and [Dask]-friendly Earth Observation processing algorithms and utilities.

> **Note:** This package provides lower-level algorithm building blocks. If you want an end-to-end CLI/workflow runner for EO composites and statistics, you may find [odc-stats] simpler.

## Features

- **Cloud & pixel masking:** `enum_to_bool`, `fmask_to_bool`, `mask_cleanup`, binary morphology (`binary_erosion`, `binary_dilation`, `binary_opening`, `binary_closing`), `keep_good_only`, `erase_bad`, `gap_fill`, `choose_first_valid`, and float/int scaling (`to_float`, `to_f32`, `from_float`).
- **Geometric median & MADs** *(optional `[geomad]` or `[rust]` extra)*: `xr_geomedian`, `int_geomedian`, `geomedian_with_mads`, `xr_weighted_geomedian`, plus Rust-backed `rust_geomedian_with_mads` and `rust_geomedian` (via `datacube-compute`).
- **Fast quantiles / percentiles:** `xr_quantile`.
- **Fast band math with `numexpr`:** `apply_numexpr`, `expr_eval`, `safe_div`.
- **Dask & memory-sink helpers:** `reshape_yxbt`, `yxbt_sink`, `yxt_sink`, `da_mem_sink`, `chunked_persist`, `wait_for_future`, `dask_compute_stream`, `pool_broadcast`.
- **RGB & colormapping** *(delegated to [odc-geo])*: `to_rgba`, `colorize`, `is_rgb`.

## Installation

```bash
pip install odc-algo
```

Optional extras:

- `rust` (Rust-backed geometric median via `datacube-compute`, shipping pre-built wheels for macOS, Linux, and Windows on Python 3.11+):
  ```bash
  pip install "odc-algo[rust]"
  ```
- `geomad` (required for `xr_geomedian`, `int_geomedian`, `geomedian_with_mads`, and `xr_weighted_geomedian`; note `geomad` publishes Linux and Windows wheels, so other platforms require build tooling):
  ```bash
  pip install "odc-algo[geomad]"
  ```
- `s3` (only needed for the deprecated `save_cog(..., dst="s3://...")` helper):
  ```bash
  pip install "odc-algo[s3]"
  ```
- `all` (installs `geomad`, `rust`, and `s3`):
  ```bash
  pip install "odc-algo[all]"
  ```

## Usage

### Masking & Float Scaling

```python
from odc.algo import enum_to_bool, keep_good_only, mask_cleanup, to_f32

# Convert enumerated QA/fmask band to a boolean mask
good_pixels = enum_to_bool(ds.fmask, ("valid", "snow", "water"))

# Clean up noisy cloud masks with morphological opening + dilation
cloud_mask = enum_to_bool(ds.fmask, ("cloud", "shadow"))
clean_cloud = mask_cleanup(cloud_mask, mask_filters=[("opening", 2), ("dilation", 5)])

# Mask out bad pixels and convert scaled integer bands to float32 with NaNs
ds_clean = keep_good_only(ds.drop_vars("fmask"), good_pixels & ~clean_cloud)
ds_f32 = to_f32(ds_clean, scale=0.0001)
```

### Geometric Median & Quantiles

```python
import numpy as np
from odc.algo import (
    geomedian_with_mads,
    rust_geomedian_with_mads,
    xr_geomedian,
    xr_quantile,
)
from odc.algo._geomedian import xr_weighted_geomedian

# Rust-backed geomedian + MADs + observation count (requires `odc-algo[rust]`)
gm_rust = rust_geomedian_with_mads(ds_f32)

# Standard geomedian (requires `odc-algo[geomad]`)
gm = xr_geomedian(ds_f32)

# Geomedian + spectral/Euclidean/Bray-Curtis MADs + observation count (Dask input)
gm_mads = geomedian_with_mads(ds_f32, compute_mads=True, compute_count=True)

# NDVI-weighted geomedian (Dask input)
wgm = xr_weighted_geomedian(ds_f32, band1="nbart_nir", band2="nbart_red")

# Fast quantiles along time (700x+ faster than numpy/xarray nanpercentile)
q = xr_quantile(ds_f32, quantiles=[0.1, 0.5, 0.9], nodata=np.nan)
```

### Band Math with `numexpr`

```python
import numpy as np
from odc.algo import apply_numexpr, safe_div

ndvi = apply_numexpr(
    "(_1f * nir - red) / (_1f * nir + red)",
    ds,
    dtype="float32",
    _1f=np.float32(1),
)
ratio = safe_div(ds.nir, ds.red)  # division by zero returns NaN
```

### Dask Helpers & RGB

```python
from odc.algo import chunked_persist, reshape_yxbt, to_rgba, wait_for_future

# Reshape Dask Dataset (time, y, x) -> DataArray (y, x, band, time)
yxbt = reshape_yxbt(ds, yx_chunks=(256, 256))

# Limit concurrent tasks when persisting large graphs
persisted = chunked_persist(yxbt.data, n_concurrent=4, client=client)

# Convert red/green/blue bands to uint8 RGBA (delegates to odc-geo)
rgba = to_rgba(ds, clamp=(0, 3000), bands=("red", "green", "blue"))
```

## Relationship to `odc-geo` & Deprecations

Spatial types, `GeoBox`, raster reprojection, COG export, and RGB/colormapping utilities now live in [odc-geo]:

- **`save_cog` (`odc.algo._tiff`):** Deprecated — use `odc.geo.cog.save_cog_with_dask`, `odc.geo.cog.write_cog`, or `da.odc.write_cog(...)` instead.
- **`to_rgba`, `colorize`, `is_rgb`:** Kept in `odc.algo` as thin wrappers/re-exports backed by `odc.geo.xr` / `odc.geo._rgba`.
- **Reprojection:** Use `da.odc.reproject(...)` / `odc.geo.xr.xr_reproject(...)`.
- **`odc.algo.pixel`:** Deprecated — use `rasterio.sample` or `odc-loader` / `odc-stac` instead.

## Development & Testing

```bash
uv sync
uv run ruff check .
uv run pytest
```

To also run the Rust (`datacube-compute`) or `geomad` tests:

```bash
uv run --extra rust pytest
uv run --extra geomad pytest
```

To build distributions:

```bash
python -m pip install build
python -m build
```

[Dask]: https://www.dask.org/
[Xarray]: https://docs.xarray.dev/en/stable/
[odc-geo]: https://github.com/opendatacube/odc-geo
[odc-stats]: https://github.com/opendatacube/odc-stats
