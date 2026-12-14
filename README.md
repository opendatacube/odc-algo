## Open Data Cube Algorithms

[Xarray] and [Dask] friendly EO Processing Algorithms and Utilities.

> **Note:** This package only contains algorithms. If you want to use them for processing
> EO data, you'll find using [odc-stats] much simpler.


- Cloud Masking
- Geometric Median
- Percentiles
- Dask Aware Raster Reprojection
- Efficiently generating and saving Cloud Optimized GeoTIFFs (deprecated; prefer `odc.geo.cog`)
- Reshaping Dask Arrays for Efficient Computation
- Converting between Floats with NaNs and Ints with nodata values


[Dask]: https://www.dask.org/
[Xarray]: https://docs.xarray.dev/en/stable/
[odc-stats]: https://github.com/opendatacube/odc-stats

## Installation

```bash
pip install odc-algo
```

Optional extras:

- `geomad` (required for `xr_geomedian`, `int_geomedian`, `int_geomedian_np`, `geomedian_with_mads`, and `xr_weighted_geomedian`):
  ```bash
  pip install "odc-algo[geomad]"
  ```
- `s3` (required for writing COGs directly to S3 via deprecated `save_cog` / `COGSink.dump_to_s3`; new code should use `odc.geo.cog`):
  ```bash
  pip install "odc-algo[s3]"
  ```

## Building

1. Install the Python build tool: `python -m pip install build`
2. Build this package: `python -m build`

## Development

```bash
uv sync
uv run pytest
```

To also run geomedian tests (on platforms with `geomad` wheels or build tooling):

```bash
uv run --extra geomad pytest
```
