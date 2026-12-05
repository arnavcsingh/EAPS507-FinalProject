"""Deterministic unit tests; no network or NASA files required."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from numpy.testing import assert_allclose, assert_array_equal

from analysis_tools import annual_mean, period_difference, regional_mean, subset_region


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


def test_annual_mean_known_values_and_dimensions():
    data = monthly_grid(years=2)
    annual = annual_mean(data)
    # At the first cell, 0,4,...,44 average to 22, then 48,...,92 to 70.
    assert_allclose(annual.values, [[[22, 23], [24, 25]], [[70, 71], [72, 73]]])
    assert annual.dims == ("year", "lat", "lon")
    assert_array_equal(annual.year, [2000, 2001])
    assert annual.attrs["units"] == "K"


@pytest.mark.parametrize("indices", [
    list(range(11)),                         # partial calendar year
    [0, 0] + list(range(2, 12)),              # duplicate January, missing February
    list(range(12, 24)) + list(range(12)),    # unordered years
    list(range(12)) + list(range(24, 36)),    # missing entire calendar year
])
def test_annual_mean_rejects_incomplete_or_duplicate_calendar(indices):
    with pytest.raises(ValueError):
        annual_mean(monthly_grid(years=3).isel(time=indices))


def test_annual_mean_missing_cell_month_is_nan():
    data = monthly_grid(years=2)
    data.values[2, 0, 0] = np.nan
    data.values[3, 1, 0] = np.inf
    annual = annual_mean(data)
    assert np.isnan(annual.sel(year=2000).values[0, 0])
    assert np.isnan(annual.sel(year=2000).values[1, 0])
    assert_allclose(annual.sel(year=2001), [[70, 71], [72, 73]])
    assert annual.sel(year=2000).values[0, 1] == 23


def test_regional_mean_vectorized_unequal_latitude_weights():
    data = xr.DataArray(
        [[[0., 0.], [6., 6.]], [[3., 3.], [9., 9.]]],
        dims=("year", "lat", "lon"),
        coords={"year": [2000, 2001], "lat": [0., 60.], "lon": [-100., -80.]},
    )
    # Latitude 60 has half the weight of latitude 0: expected means 2 and 5.
    result = regional_mean(data)
    assert_allclose(result, [2, 5], atol=1e-12)
    assert result.dims == ("year",)
    assert_array_equal(result.year, [2000, 2001])


def test_regional_mean_nan_renormalizes_and_all_missing_stays_nan():
    data = monthly_grid().isel(time=slice(0, 2))
    data.values[0] = [[np.nan, np.nan], [6., 6.]]
    data.values[1] = np.nan
    result = regional_mean(data)
    assert result.values[0] == 6
    assert np.isnan(result.values[1])


def test_regional_mean_invalid_latitude():
    with pytest.raises(ValueError, match="Latitude centers"):
        regional_mean(monthly_grid().assign_coords(lat=[0, 91]))


def annual_grid():
    return xr.DataArray(
        [[[0., 1.], [2., 3.]], [[2., 3.], [4., 5.]],
         [[5., 8.], [11., 14.]], [[7., 10.], [13., 16.]]],
        dims=("year", "lat", "lon"),
        coords={"year": [2000, 2001, 2002, 2003], "lat": [0., 60.], "lon": [-100., -80.]},
        attrs={"units": "K"},
    )


def test_period_difference_known_grid_and_coordinates():
    result = period_difference(annual_grid(), (2000, 2001), (2002, 2003))
    assert_allclose(result, [[5., 7.], [9., 11.]])
    assert result.dims == ("lat", "lon")
    xr.testing.assert_equal(result.lat, annual_grid().lat)
    xr.testing.assert_equal(result.lon, annual_grid().lon)
    assert result.attrs["units"] == "K"


@pytest.mark.parametrize("early,late", [
    ((2001, 2000), (2002, 2003)),
    ((1999, 2000), (2002, 2003)),
    ((2000.0, 2001), (2002, 2003)),
])
def test_period_difference_invalid_year_bounds(early, late):
    with pytest.raises(ValueError):
        period_difference(annual_grid(), early, late)


def test_period_difference_missing_internal_year_and_duplicate():
    with pytest.raises(ValueError, match="Missing required years"):
        period_difference(annual_grid().isel(year=[0, 2, 3]), (2000, 2001), (2002, 2003))
    with pytest.raises(ValueError, match="Duplicate"):
        period_difference(annual_grid().assign_coords(year=[2000, 2000, 2002, 2003]), (2000, 2001), (2002, 2003))


def test_period_difference_missing_value_propagates():
    data = annual_grid()
    data.values[0, 0, 0] = np.nan
    result = period_difference(data, (2000, 2001), (2002, 2003))
    assert np.isnan(result.values[0, 0])
    assert_allclose(result.values[1], [9., 11.])
