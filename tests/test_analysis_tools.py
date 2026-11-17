"""Deterministic unit tests; no network or NASA files required."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from numpy.testing import assert_allclose, assert_array_equal

from analysis_tools import subset_region


def monthly_grid(years=1):
    """A small grid with known values and conventional coordinates."""
    return xr.DataArray(
        np.arange(12 * years * 4, dtype=float).reshape(12 * years, 2, 2),
        dims=("time", "lat", "lon"),
        coords={"time": pd.date_range("2000-01-01", periods=12 * years, freq="MS"),
                "lat": [0.0, 60.0], "lon": [-100.0, -80.0]},
        attrs={"units": "K"},
    )


def test_subset_normalizes_longitude_and_descending_latitude():
    data = monthly_grid().assign_coords(lon=[260.0, 280.0]).sortby("lat", ascending=False)
    selected = subset_region(data, (0, 60), (-100, -80), "2000-01", "2000-12")
    xr.testing.assert_equal(selected, monthly_grid())


@pytest.mark.parametrize("lat,lon,start,end", [
    ((60, 0), (-100, -80), "2000-01", "2000-12"),
    ((0, 60), (-80, -100), "2000-01", "2000-12"),
    ((0, 60), (-100, -80), "2001-01", "2000-12"),
    ((10, 20), (-100, -80), "2000-01", "2000-12"),
    ((0, 60), (-100, -80), "1900-01", "1900-12"),
    ((-91, 60), (-100, -80), "2000-01", "2000-12"),
    ((0, 60), (-100, -80), "bad", "2000-12"),
])
def test_subset_invalid_or_empty_selection(lat, lon, start, end):
    with pytest.raises(ValueError):
        subset_region(monthly_grid(), lat, lon, start, end)


def test_subset_duplicate_normalized_longitudes():
    data = monthly_grid().assign_coords(lon=[0.0, 360.0])
    with pytest.raises(ValueError, match="Duplicate lon"):
        subset_region(data, (0, 60), (-180, 180), "2000-01", "2000-12")
