"""Tests for sanitizing grid attributes before netCDF writing"""

import numpy as np
import pytest
import xarray
from smmregrid import CdoGenerate


def _grid():
    lat = xarray.DataArray(np.linspace(-90, 90, 5), dims="lat", name="lat", attrs={
        "units": "degrees_north",
        "preferred_chunks": {"lat": 5},
        "fletcher32": False,
        "shuffle": np.bool_(True),
        "source": object(),
    })
    lon = xarray.DataArray(np.linspace(0, 350, 10), dims="lon", name="lon",
                           attrs={"units": "degrees_east", "chunks": [5, 10]})
    var = xarray.DataArray(np.zeros((5, 10)), dims=("lat", "lon"), name="tas",
                           coords={"lat": lat, "lon": lon}, attrs={"flag": True})
    return var.to_dataset()


def test_sanitize_attrs(caplog):
    """dict->str, bool->int, unwritable dropped, input untouched"""
    ds = _grid()
    gen = CdoGenerate(ds, loglevel="info")
    clean = gen._sanitize_attrs(ds)

    assert clean.lat.attrs["preferred_chunks"] == "{'lat': 5}"
    assert clean.lat.attrs["fletcher32"] == 0
    assert clean.lat.attrs["shuffle"] == 1
    assert "source" not in clean.lat.attrs
    assert clean.lat.attrs["units"] == "degrees_north"
    assert clean.lon.attrs["chunks"] == [5, 10]
    assert clean.tas.attrs["flag"] == 1

    # original is unchanged
    assert isinstance(ds.lat.attrs["preferred_chunks"], dict)
    assert "source" in ds.lat.attrs


def test_sanitize_dataarray():
    """DataArray input is supported"""
    da = _grid().tas
    clean = CdoGenerate(da)._sanitize_attrs(da)
    assert clean.lat.attrs["fletcher32"] == 0
    assert isinstance(da.lat.attrs["preferred_chunks"], dict)


def test_prepare_grid_writes_netcdf():
    """_prepare_grid no longer fails on encoding-like attributes"""
    ds = _grid()
    gen = CdoGenerate(ds)
    with pytest.raises(TypeError):
        ds.to_netcdf("/dev/null")
    path = gen._prepare_grid(ds)
    reread = xarray.open_dataset(path)
    assert reread.lat.attrs["units"] == "degrees_north"
