"""Small xarray helpers for monthly GISTEMP anomaly analysis.

Inputs use Gregorian datetime64 timestamps and one-dimensional ``lat`` and
``lon`` coordinates in degrees. Temperature anomalies keep their input units;
an anomaly difference in kelvin is numerically identical to degrees Celsius.
"""

import numpy as np
import pandas as pd
import xarray as xr


def subset_region(data, lat_bounds, lon_bounds, start, end):
    """Select inclusive grid centers and calendar months from a DataArray.

    Latitude bounds must be ordered within [-90, 90]; longitude bounds within
    [-180, 180] must be ordered and must not cross the dateline. Longitudes are
    normalized to [-180, 180), then coordinates are sorted. ``start``/``end``
    identify inclusive months (e.g. '1980-01', '2025-12'). Returns a DataArray
    with the original units. Raises ValueError for invalid bounds, duplicate
    spatial centers, missing coordinates, invalid dates, or an empty selection.
    Full monthly coverage is validated separately by annual_mean.
    """
    for name, bounds, limits in (
        ("lat", lat_bounds, (-90, 90)),
        ("lon", lon_bounds, (-180, 180)),
    ):
        if len(bounds) != 2 or not np.isfinite(bounds).all():
            raise ValueError(f"{name} bounds must contain two finite numbers")
        if not limits[0] <= bounds[0] <= bounds[1] <= limits[1]:
            raise ValueError(f"Invalid ordered {name} bounds: {bounds}")
        if name not in data.dims or data[name].dims != (name,):
            raise ValueError(f"Expected a one-dimensional {name} coordinate")
        if not np.isfinite(data[name]).all():
            raise ValueError(f"Nonfinite {name} coordinates")
    if "time" not in data.dims or data.time.dims != ("time",):
        raise ValueError("Expected a one-dimensional time coordinate")
    try:
        first, last = pd.Period(start, freq="M"), pd.Period(end, freq="M")
    except (ValueError, TypeError) as exc:
        raise ValueError("Invalid start/end month") from exc
    if pd.isna(first) or pd.isna(last) or first > last:
        raise ValueError("Start month must be on or before end month")

    ordered = data.assign_coords(lon=((data.lon + 180) % 360) - 180)
    for name in ("lat", "lon"):
        if not ordered.get_index(name).is_unique:
            raise ValueError(f"Duplicate {name} centers after normalization")
    ordered = ordered.sortby(["lat", "lon", "time"])
    selected = ordered.sel(
        lat=slice(*lat_bounds), lon=slice(*lon_bounds),
        time=slice(str(first), str(last)),
    )
    if any(selected.sizes[name] == 0 for name in ("lat", "lon", "time")):
        raise ValueError("Region or date selection is empty")
    return selected


def annual_mean(data):
    """Return equal-month annual means, retaining all non-time dimensions.

    ``data`` must have one timestamp per month in consecutive complete calendar
    years. Raises ValueError for missing/duplicate/unsorted months or partial
    years. A cell-year with any NaN or infinity returns NaN, rather than a mean
    of fewer than 12 months. Uses float64 accumulation and retains input units.
    """
    if "time" not in data.dims or data.sizes["time"] == 0:
        raise ValueError("A nonempty time dimension is required")
    months = pd.DatetimeIndex(data.time.values).to_period("M")
    if months.hasnans or not months.is_unique or not months.is_monotonic_increasing:
        raise ValueError("Monthly timestamps must be finite, unique and ordered")
    expected = pd.period_range(f"{months[0].year}-01", f"{months[-1].year}-12", freq="M")
    if not months.equals(expected):
        raise ValueError("Require consecutive months in complete calendar years")
    finite = data.astype("float64").where(np.isfinite(data))
    counts = finite.groupby("time.year").count("time")
    result = finite.groupby("time.year").mean("time", skipna=False).where(counts == 12)
    result.attrs = dict(data.attrs)
    result.attrs["cell_methods"] = "time: mean (equal monthly weights; 12 valid months required)"
    return result


def regional_mean(data):
    """Return a cosine(latitude) weighted mean over ``lat`` and ``lon``.

    Accepts a DataArray on a regular latitude/longitude grid; preserves other
    dimensions and input anomaly units. Raises ValueError for absent/invalid
    spatial coordinates. NaN cells are excluded and weights renormalized per
    slice; an entirely missing slice returns NaN. The caller must apply a
    fixed spatial mask before comparing time slices with incomplete coverage.
    """
    for name in ("lat", "lon"):
        if name not in data.dims or data.sizes[name] == 0 or data[name].dims != (name,):
            raise ValueError(f"A nonempty one-dimensional {name} coordinate is required")
        if not np.isfinite(data[name]).all() or not data.get_index(name).is_unique:
            raise ValueError(f"Invalid {name} coordinates")
    if bool((abs(data.lat) >= 90).any()):
        raise ValueError("Latitude centers must lie strictly between -90 and 90")
    weights = np.cos(np.deg2rad(data.lat.astype("float64")))
    result = data.where(np.isfinite(data)).weighted(weights).mean(("lat", "lon"), skipna=True)
    result.attrs = dict(data.attrs)
    return result
