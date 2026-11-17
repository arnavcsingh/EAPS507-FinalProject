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
