from __future__ import annotations

import datetime
import functools
import math
import numbers
import operator
import typing
from collections.abc import Mapping

import pandas as pd
import numpy as np
import xarray as xr
from xarray.core.variable import MissingDimensionsError

if typing.TYPE_CHECKING:
    import geopandas as gpd

from .dclimate_zarr_errors import (
    InvalidForecastRequestError,
)
from . import dclimate_zarr_errors as errors

# Users should not select more than this number of data points and coordinates
DEFAULT_POINT_LIMIT = 40 * 40 * 50_000
# Dimension names spatial_aggregation reduces over
_SPATIAL_DIMS = frozenset({"latitude", "lat", "y", "longitude", "lon", "lng", "x"})
BoundsSelection = typing.Union[typing.Sequence[float], Mapping[str, typing.Any]]
GeoSelectionOptions = Mapping[str, typing.Any]


class GeotemporalData:
    """Wrapper for an Xarray dataset with extensions for geotemporal data

    Parameters
    ----------
    data: xr.Dataset
        The Xarray dataset to wrap.
    var_name: str
        The name of the data variable to use with methods that operate on a specific
        data variable.
    """

    def __init__(
        self,
        data: xr.Dataset,
        dataset_name: str,
        data_var: typing.Optional[str] = None,
    ):
        self.data = data
        self.dataset_name = dataset_name
        self._data_var = data_var

    def use(self, data_var: str) -> "GeotemporalData":
        """Set the data variable to use.

        If a dataset only has one data variable, that one will be used by default.
        Otherwise this method must be called before any operation that needs a specific
        data variable.

        Parameters
        ----------

        var_name: str
            The name of the data variable to use.

        Returns
        -------
        GeotemporalData
            A new :class:`GeotemporalData` that uses the named data variable for methods
            that operate on a specific data variable.

        Raises
        ------
        KeyError
            If the named variable is not present.
        """
        if data_var not in self.data.data_vars:
            raise KeyError(data_var)

        return type(self)(self.data, dataset_name=self.dataset_name, data_var=data_var)

    @property
    def data_var(self) -> xr.DataArray:
        """Get the current, in use data variable.

        Returns
        -------
        xr.DataArray
            The current data variable from the wrapped dataset.

        Raises
        ------
        AmbiguousDataVariableError
            If the wrapped dataset contains more than one data variable and
            :meth:`GeotemporalData.use` hasn't been called to select one.
        """
        if self._data_var is None:
            if len(self.data.data_vars) == 1:
                return next(iter(self.data.data_vars.values()))

            raise errors.AmbiguousDataVariableError

        return self.data.data_vars[self._data_var]

    @property
    def point_count(self) -> int:
        """Number of coordinate combinations, independent of variable count."""
        return functools.reduce(operator.mul, self.data.sizes.values(), 1)

    def check_dataset_size(self, point_limit: int = DEFAULT_POINT_LIMIT):
        """Checks how many data points are in a dataset

        Parameters
        ----------
        point_limit, optional: limit for dataset size. Defaults to DEFAULT_POINT_LIMIT.

        Raises
        ------
        SelectionTooLargeError
            When dataset size limit is violated
        """
        num_points = self.point_count
        if num_points > point_limit:
            raise errors.SelectionTooLargeError(
                f"Selection of {num_points} data points is more than limit of {point_limit}"
            )

    def check_has_data(self):
        """Checks if data is all NA

        Raises
        ------
        NoDataFoundError
            When data is all NA
        """
        if self.data_var.isnull().all():
            raise errors.NoDataFoundError("Selection is empty or all NA")

    def forecast(
        self, forecast_reference_time: typing.Union[str, datetime.datetime]
    ) -> "GeotemporalData":
        """
        Filter a 4D forecast dataset to a 3D dataset ready for analysis

        Parameters
        ----------

        forecast_reference_time, str
            Isoformatted string representing the desire date to return all available
            forecasts for

        Returns
        -------
        GeotemporalData
            3D dataset with forecast hour added to time dimension
        """
        if not {"forecast_reference_time", "step"}.issubset(self.data.coords):
            raise errors.InvalidSelectionError(
                "Forecasts are not available for this dataset"
            )
        try:
            requested = pd.Timestamp(forecast_reference_time)
            if requested.tzinfo is not None:
                requested = requested.tz_convert("UTC").tz_localize(None)
            requested = requested.to_datetime64()
            indices = np.flatnonzero(
                self.data.forecast_reference_time.values == requested
            )
            if len(indices) == 0:
                raise ValueError("No exact forecast run")
        except (TypeError, ValueError, OverflowError) as exc:
            raise errors.InvalidSelectionError(
                f"Forecast reference time {forecast_reference_time} is not in the dataset"
            ) from exc
        data = self.data.isel(forecast_reference_time=int(indices[0]), drop=True)
        steps = data.step
        if np.issubdtype(steps.dtype, np.timedelta64):
            leads = steps.values
        else:
            units = str(steps.attrs.get("units", "hours")).lower()
            unit_map = {
                "d": "D",
                "day": "D",
                "days": "D",
                "h": "h",
                "hour": "h",
                "hours": "h",
                "m": "m",
                "min": "m",
                "minute": "m",
                "minutes": "m",
                "s": "s",
                "second": "s",
                "seconds": "s",
            }
            if units not in unit_map:
                raise errors.InvalidSelectionError(
                    f"Unsupported forecast step units: {units}"
                )
            leads = pd.to_timedelta(steps.values, unit=unit_map[units]).to_numpy()
        data = data.assign_coords(step=requested + leads).rename({"step": "time"})
        return self._new(data)

    def reindex_forecast(self) -> "GeotemporalData":
        """
        Fill in missing forecast hours so the API call returns a full time series
        with None for missing (not forecasted) hours.
        This ensures backwards compatibility with the v3 API.

        Args:
            xr.Dataset: 3D Xarray dataset with forecast hour added to time dimension

        Returns:
            xr.Dataset: 3D Xarray dataset with the time dimension reindexed to include hours
                not forecasted
        """
        trange = pd.date_range(
            start=self.data.time[0].values, end=self.data.time[-1].values, freq="1h"
        )
        return self._new(self.data.reindex(time=trange))

    def point(
        self,
        latitude: float,
        longitude: float,
        snap_to_grid: bool = True,
        latitude_key: str = "latitude",
        longitude_key: str = "longitude",
    ) -> "GeotemporalData":
        """Gets a dataset corresponding to the full time series for a single point

        Parameters
        ----------
        latitude: float
            Latitude coordinate
        longitude: float
            Longitude coordinate
        snap_to_grid: bool, optional
            When ``True``, find nearest point to lat, lon in dataset. When ``False``,
            error out when exact lat, lon is not on dataset grid.
        latitude_key: str, optional
            Name of the latitude coordinate in the dataset.
        longitude_key: str, optional
            Name of the longitude coordinate in the dataset.

        Returns
        -------
        GeotemporalData
            New dataset restricted to single point
        """
        selection = {latitude_key: latitude, longitude_key: longitude}
        if snap_to_grid:
            data = self.data.sel(selection, method="nearest")
        else:
            try:
                data = self.data.sel(selection, method="nearest", tolerance=1e-5)
            except KeyError:
                raise errors.NoDataFoundError(
                    "User requested not to snap_to_grid, but exact coord not in dataset"
                )

        return self._new(data)

    def points(
        self,
        points_mask: gpd.array.GeometryArray,
        epsg_crs: int,
        snap_to_grid: bool = True,
    ) -> "GeotemporalData":
        import geopandas as gpd

        series = gpd.GeoSeries(points_mask).set_crs(epsg_crs).to_crs(4326)
        if series.isna().any():
            # GeoSeries.y maps missing geometries to NaN, which .sel would
            # silently snap to an arbitrary grid cell.
            raise errors.InvalidSelectionError(
                "points_mask contains missing geometries"
            )
        if series.is_empty.any():
            raise errors.InvalidSelectionError("points_mask contains empty geometries")
        lat_values = series.y.to_numpy()
        lon_values = series.x.to_numpy()
        if not np.isfinite(lat_values).all() or not np.isfinite(lon_values).all():
            raise errors.InvalidSelectionError(
                "points_mask contains non-finite coordinates"
            )
        lats = xr.DataArray(lat_values, dims="point")
        lons = xr.DataArray(lon_values, dims="point")

        if snap_to_grid:
            data = self.data.sel(latitude=lats, longitude=lons, method="nearest")
        else:
            try:
                data = self.data.sel(
                    latitude=lats, longitude=lons, method="nearest", tolerance=1e-5
                )
            except KeyError:
                raise errors.NoDataFoundError(
                    "User requested not to snap_to_grid, but at least one coord not in dataset"
                )

        # Aggregations pull whole dataset when ds is structured as multiple points.
        # Forcing xarray to do subsetting before aggregation drastically speeds up agg
        data = data.compute()

        return self._new(data)

    def circle(
        self,
        lat: float,
        lon: float,
        radius: float,
    ) -> "GeotemporalData":
        """Reduces dataset to points within radius of given center coordinates

        Parameters
        ----------

        lat: float
            Latitude coordinate of center
        lon: float
            Longitude coordinate of center
        radius: float)
            Radius of circle in kilometers

        Returns
        -------
        GeotemporalData
            New dataset
        """
        latitudes = self.data["latitude"]
        longitudes = self.data["longitude"]
        data = self.data

        # Pre-crop only for well-behaved grids; exotic layouts (non-index,
        # non-monotonic, NaN coords, 0-360 longitudes) skip the crop and get
        # the original full-grid haversine mask below.
        bounds = None
        if _sliceable_coordinate(self.data, "latitude") and _sliceable_coordinate(
            self.data, "longitude"
        ):
            bounds = _circle_bounding_box(lat, lon, radius, latitudes, longitudes)
        if bounds is not None:
            min_lat, min_lon, max_lat, max_lon = bounds
            data = data.sel(
                {
                    "latitude": _coordinate_slice(latitudes, min_lat, max_lat),
                    "longitude": _coordinate_slice(longitudes, min_lon, max_lon),
                }
            )

        distances = _haversine(lat, lon, data["latitude"], data["longitude"])
        data = data.where(distances < radius, drop=True)
        return self._new(data)

    def rectangle(
        self,
        min_lat: float,
        min_lon: float,
        max_lat: float,
        max_lon: float,
        latitude_key: str = "latitude",
        longitude_key: str = "longitude",
    ) -> "GeotemporalData":
        """Reduce dataset to points in rectangle

        Parameters
        ----------

        min_lat: float
            Southern limit of rectangle
        min_lon: float
            Western limit of rectangle
        max_lat: float
            Northern limit of rectangle
        max_lon: float
            Eastern limit of rectangle
        latitude_key: str, optional
            Name of the latitude coordinate in the dataset.
        longitude_key: str, optional
            Name of the longitude coordinate in the dataset.

        Returns
        -------
        GeotemporalData
            New dataset. For regular (1-D monotonic) grids this is a
            zero-copy view of the parent dataset, and integer data
            variables keep their dtype (the old mask-based selection
            upcast them to float64).
        """
        try:
            latitudes = self.data[latitude_key]
            longitudes = self.data[longitude_key]
        except KeyError as exc:
            raise errors.InvalidSelectionError(
                "Latitude/longitude coordinates were not found in the dataset."
            ) from exc

        if not (
            _sliceable_coordinate(self.data, latitude_key)
            and _sliceable_coordinate(self.data, longitude_key)
        ):
            # Legacy mask path for exotic layouts: non-index or
            # non-monotonic coordinates, NaNs, curvilinear grids.
            data = self.data.where(
                (latitudes >= min_lat)
                & (latitudes <= max_lat)
                & (longitudes >= min_lon)
                & (longitudes <= max_lon),
                drop=True,
            )
            return self._new(data)

        data = self.data.sel(
            {
                latitude_key: _coordinate_slice(latitudes, min_lat, max_lat),
                longitude_key: _coordinate_slice(longitudes, min_lon, max_lon),
            }
        )
        if data[latitude_key].size == 0 or data[longitude_key].size == 0:
            data = data.isel(
                {
                    latitudes.dims[0]: slice(0, 0),
                    longitudes.dims[0]: slice(0, 0),
                }
            )
        return self._new(data)

    def polygons(
        self,
        polygons_mask: gpd.array.GeometryArray,
        epsg_crs: int = 4326,
        point_limit=DEFAULT_POINT_LIMIT,
    ) -> "GeotemporalData":
        """Reduces dataset to the grid cells whose centres fall inside a shape.

        Cells in the shape's bounding box but outside the shape are set to NaN,
        and rows and columns with no cell inside are dropped. Pair with
        ``spatial_aggregation`` to get one value per timestep for the area.

        A shape too small to contain any cell centre falls back to the single
        cell nearest a point inside it (see ``reduce_polygon_to_point``).

        The result's attrs record what was selected, counted in grid cells
        rather than data points:

        - ``polygon_cells_inside``: cells whose centre lies inside the shape
        - ``polygon_cells_in_bounds``: cells in the shape's bounding box
        - ``polygon_fallback``: ``"nearest_cell"``, set only for the fallback

        Parameters
        ----------
        polygons_mask: gpd.array.GeometryArray[shapely.geometry.multipolygon.MultiPolygon]
            Array of MultiPolygon shapes defining the area of interest
        epsg_crs: int
          EPSG code for polygons_mask (see
            https://en.wikipedia.org/wiki/EPSG_Geodetic_Parameter_Dataset)
        point_limit: int
            Limit on the number of data points in the shape's bounding box.

        Returns
        -------
        GeotemporalData
            New dataset
        """
        import geopandas as gpd
        import shapely

        # Normalize the mask before testing cells or selecting a fallback
        # point. Dataset coordinates are WGS84; projected coordinates would
        # otherwise pass metre-valued positions to latitude/longitude tests.
        mask = gpd.GeoSeries(polygons_mask, crs=epsg_crs).to_crs(4326)
        if mask.empty or mask.is_empty.any() or mask.isna().any():
            raise errors.InvalidSelectionError(
                "Polygon input must contain nonempty polygons"
            )
        for geometry in mask:
            parts = (
                list(geometry.geoms)
                if geometry.geom_type == "MultiPolygon"
                else [geometry]
            )
            for part in parts:
                if part.geom_type != "Polygon" or not part.is_valid:
                    raise errors.InvalidSelectionError(
                        "Polygon input must contain valid polygons"
                    )
                for ring in [part.exterior, *part.interiors]:
                    coordinates = np.asarray(ring.coords)
                    if (np.abs(np.diff(coordinates[:, 0])) > 180).any():
                        raise errors.InvalidSelectionError(
                            "Polygon crosses the antimeridian; split it first"
                        )
        normalized_polygons = mask.array

        min_lon, min_lat, max_lon, max_lat = mask.total_bounds
        box_ds = self.rectangle(min_lat, min_lon, max_lat, max_lon).data
        lon_grid, lat_grid = np.meshgrid(
            box_ds["longitude"].values, box_ds["latitude"].values
        )
        inside = xr.DataArray(
            shapely.contains_xy(mask.union_all(), lon_grid, lat_grid),
            dims=("latitude", "longitude"),
            coords={
                "latitude": box_ds["latitude"],
                "longitude": box_ds["longitude"],
            },
        )
        cells_in_bounds = int(inside.size)
        cells_inside = int(inside.sum())

        # A shape smaller than one grid cell often contains no cell centre at
        # all. Return the nearest cell rather than no data.
        if cells_inside == 0:
            point = self.reduce_polygon_to_point(normalized_polygons).data
            return self._new(
                point.assign_attrs(
                    polygon_cells_inside=0,
                    polygon_cells_in_bounds=cells_in_bounds,
                    polygon_fallback="nearest_cell",
                )
            )

        self._new(box_ds).check_dataset_size(point_limit=point_limit)
        rows = inside.any("longitude").values
        columns = inside.any("latitude").values
        box_ds = box_ds.isel(latitude=rows, longitude=columns)
        inside = inside.isel(latitude=rows, longitude=columns)

        shaped_ds = box_ds.copy()
        shaped_ds.attrs = {
            k: v for k, v in shaped_ds.attrs.items() if k != "polygon_fallback"
        }
        for name, variable in box_ds.data_vars.items():
            if "latitude" in variable.dims and "longitude" in variable.dims:
                shaped_ds[name] = variable.where(inside)
        return self._new(
            shaped_ds.assign_attrs(
                polygon_cells_inside=cells_inside,
                polygon_cells_in_bounds=cells_in_bounds,
            )
        )

    def time_range(
        self, start_time: datetime.datetime, end_time: datetime.datetime
    ) -> "GeotemporalData":
        """Select data within a contiguous time range.

        Can be combined with spatial selectors defined above

        Parameters
        ----------

        start_time, datetime.datetime
            Beginning of time range.
        end_time, datetime.datetime
            End of time range

        Returns
        -------
        GeotemporalData
            A new dataset
        """
        data = self.data.sel(time=slice(start_time, end_time))
        return self._new(data)

    def select(self, selection: GeoSelectionOptions) -> "GeotemporalData":
        """Apply a combined point or bounds selection and optional time range.

        The selection mapping accepts:

        - ``point``: ``{"latitude": float, "longitude": float, "options": {...}}``
        - ``bounds``: ``[west, south, east, north]`` or a mapping with those keys
        - ``time_range``/``timeRange``: ``[start, end]`` or
          ``{"start": start, "end": end}``
        """
        _ensure_mapping(selection, "Selection")
        current = self

        point = _get_selection_value(selection, "point")
        bounds = _get_selection_value(selection, "bounds")
        if point is not None and bounds is not None:
            raise errors.InvalidSelectionError(
                "Use either point or bounds selection, not both."
            )

        if point is not None:
            current = current.point(**_normalize_point_selection(point))

        time_range = _get_selection_value(selection, "time_range", "timeRange")
        if time_range is not None:
            current = current.time_range(*_normalize_time_range_selection(time_range))

        if bounds is not None:
            bounds_options = _get_selection_value(
                selection, "bounds_options", "boundsOptions"
            )
            min_lat, min_lon, max_lat, max_lon, coordinate_options = (
                _normalize_bounds_selection(bounds, bounds_options)
            )
            current = current.rectangle(
                min_lat,
                min_lon,
                max_lat,
                max_lon,
                **coordinate_options,
            )

        return current

    def reduce_polygon_to_point(
        self, polygons_mask: gpd.array.GeometryArray
    ) -> "GeotemporalData":
        """Reduce data to a representative point

        Reduce data to a representative point approximately at the center of an arbitrary
        shape.

        Returns data from the nearest grid cell to this pont. NOTE a more involved
        alternative would be to return the average for values in the entire polygon at
        this point

        Parameters
        ----------
        polygons_mask: gpd.array.GeometryArray[shapely.geometry.multipolygon.MultiPolygon]
            Array of MultiPolygon shapes defining the area of interest

        Returns
        -------
        GeotemporalData
            A new dataset
        """
        # Use the same widest interior scan-line segment as the JS helper.
        best_width = -1.0
        point = None
        for geometry in polygons_mask:
            parts = (
                list(geometry.geoms)
                if geometry.geom_type == "MultiPolygon"
                else [geometry]
            )
            for polygon in parts:
                _, south, _, north = polygon.bounds
                latitude = (south + north) / 2
                crossings = []
                for ring in [polygon.exterior, *polygon.interiors]:
                    positions = list(ring.coords)
                    for (xi, yi), (xj, yj) in zip(positions, positions[1:]):
                        if (yi > latitude) != (yj > latitude):
                            crossings.append(
                                xi + (latitude - yi) * (xj - xi) / (yj - yi)
                            )
                crossings.sort()
                for index in range(0, len(crossings) - 1, 2):
                    width = crossings[index + 1] - crossings[index]
                    if width > best_width:
                        best_width = width
                        point = (
                            (crossings[index] + crossings[index + 1]) / 2,
                            latitude,
                        )
        if point is None:
            raise errors.InvalidSelectionError("Polygon has no interior point")
        longitude, latitude = point
        data = self.data.sel(latitude=latitude, longitude=longitude, method="nearest")
        return self._new(data)

    def spatial_aggregation(
        self,
        agg_method: str,
        variables: typing.Optional[list[str]] = None,
    ) -> "GeotemporalData":
        """Reduces data using spatial aggregation

        Reduces the latitude/longitude grid for every time period according to the
        specified aggregation method. Other dimensions, such as ensemble members,
        are kept. NaN cells, including those ``polygons`` excluded, are skipped.

        For a more nuanced treatment of spatial units use the `get_points_in_polygons`
        method.

        Parameters
        ----------
        agg_method: str
            Method to aggregate by

        Returns
        -------
        GeotemporalData
            A new dataset
        """
        _check_input_parameters(agg_method=agg_method)
        # Only the grid collapses. Time, ensemble members and levels keep
        # their own values, as in the JavaScript client.
        spatial_dims = [
            dim for dim in self.data.dims if str(dim).lower() in _SPATIAL_DIMS
        ]
        targets = list(self.data.data_vars) if variables is None else variables
        unknown = set(targets) - set(self.data.data_vars)
        if unknown:
            raise errors.InvalidSelectionError(f"Unknown variables: {sorted(unknown)}")
        result = self.data.copy()
        for name in targets:
            variable = self.data[name]
            dims = [dim for dim in variable.dims if dim in spatial_dims]
            if dims:
                finite = variable.where(np.isfinite(variable))
                reduced = getattr(finite, agg_method)(
                    dim=dims, skipna=True, keep_attrs=True
                )
                result[name] = reduced.where(finite.count(dim=dims) > 0)
        # Rebuild so reduced spatial coordinates do not remain as unused dimensions.
        return self._new(
            xr.Dataset(
                {name: result[name] for name in result.data_vars}, attrs=self.data.attrs
            )
        )

    def temporal_aggregation(
        self,
        time_period: str,
        agg_method: str,
        time_unit: int = 1,
    ) -> "GeotemporalData":
        """Reduces data using temporatl aggregation.

        Reduces data according to a specified combination of time period, units of time,
        aggregation method, and/or desired spatial unit. Time-based inputs defualt to
        the entire time range and 1 unit of time, respectively. Spatial units default to
        points, i.e. every combination of latitudes/longitudes. The only alternative is
        "all". For a more nuanced treatment of spatial units use the
        `get_points_in_polygons` method.

        Parameters
        ----------

        time_period: str
            Time period to aggregate by, parsed into DateOffset objects as per
            https://pandas.pydata.org/pandas-docs/stable/user_guide/timeseries.html#dateoffset-objects
        agg_method:str
            Method to aggregate by
        time_unit: int
            Number of time periods to aggregate by. Default is 1. Ignored if "all" time
            periods specified.

        Returns
        -------
        GeotemporalData
            A new dataset
        """
        _check_input_parameters(time_period=time_period, agg_method=agg_method)
        if time_period == "all":
            aggregator = getattr(xr.Dataset, agg_method)
            resampled_agg = aggregator(self.data, dim="time", keep_attrs=True)
        else:
            period_strings = {
                "hour": f"{time_unit}h",
                "day": f"{time_unit}D",
                "week": f"{time_unit}W",
                "month": f"{time_unit}ME",
                "quarter": f"{time_unit}QE",
                "year": f"{time_unit}YE",
            }
            # Resample by the specified time period and aggregate by the specified method
            resampled = self.data.resample(time=period_strings[time_period])
            aggregator = getattr(xr.core.resample.DatasetResample, agg_method)
            resampled_agg = aggregator(resampled, keep_attrs=True)

        return self._new(resampled_agg)

    def rolling_aggregation(
        self,
        window_size: int,
        agg_method: str,
    ) -> "GeotemporalData":
        """Reduces data using rolling aggregation.

        Reduces data to a rolling aggregate of data values along a dataset's "time"
        dimension. The size of the window and the aggregation method are specified by
        the user. Method must be one of "min", "max", "median", "mean", "std", or "sum".

        Parameters
        ----------
        window_size: int
            Size of rolling window to apply
        agg_method: str
            Method to aggregate by

        Returns
        -------
        GeotemporalData
            A new dataset
        """
        _check_input_parameters(agg_method=agg_method)
        # Aggregate by the specified method over the specified rolling window length
        rolled = self.data.rolling(time=window_size)
        # Trim incomplete leading windows while preserving spatial NAs.
        rolled_agg = getattr(rolled, agg_method)(keep_attrs=True).isel(
            time=slice(window_size - 1, None)
        )

        return self._new(rolled_agg)

    def to_netcdf(self, *args, **kwargs):
        """Serialize dataset to NetCDF byte format.

        Drops nested attributes from zarr and sets 'updating date range' if the dataset
        is currently undergoing a historical update,  then calls
        ``xarray.Dataset.to_netcdf`` with passed arguments.

        See `Xarray documentation
        <https://docs.xarray.dev/en/stable/generated/xarray.Dataset.to_netcdf.html#xarray.Dataset.to_netcdf>`
        for parameters and return types.

        If no arguments are passed, a bytes object is returned.
        """
        ds = self.data.copy()

        try:
            if ds.update_in_progress and not ds.update_is_append_only:
                update_date_range = ds.attrs["update_date_range"]
                ds.attrs["updating date range"] = (
                    f"{update_date_range[0]}-{update_date_range[1]}"
                )
        except AttributeError:
            pass

        # remove nested and None attributes, which to_netcdf to bytes doesn't support
        for bad_key in [
            "bbox",
            "date range",
            "tags",
            "finalization date",
            "update_date_range",
        ]:
            if bad_key in ds.attrs:
                del ds.attrs[bad_key]

        serialized = ds.to_netcdf(*args, **kwargs)
        # xarray 2025.09+ returns a memoryview for in-memory serialization,
        # while this public wrapper has always promised bytes.
        if isinstance(serialized, memoryview):
            return serialized.tobytes()
        return serialized

    def as_dict(self) -> dict:
        """Prepares dict containing metadata and values from dataset

        Returns
        -------
        dict
            Dict with metadata and data values included
        """
        vals = self.data_var.values
        ret_dict = {}
        dimensions: list[typing.Any] = []
        missing_value: typing.Any = None
        ret_dict["units"] = self.data_var.attrs.get("units", "unknown")
        if "time" in self.data:
            ret_dict["times"] = (
                np.datetime_as_string(self.data.time.values, unit="s")
                .flatten()
                .tolist()
            )
            dimensions.append("time")
        if "point" in self.data.dims:
            ret_dict["points"] = list(
                zip(self.data.latitude.values, self.data.longitude.values)
            )
            ret_dict["point_coords_order"] = ["latitude", "longitude"]
            dimensions.insert(0, "point")
            ret_dict["data"] = np.where(
                ~np.isfinite(vals), missing_value, vals
            ).T.tolist()
        else:
            for dim in self.data_var.dims:
                if dim != "time":
                    ret_dict[f"{dim}s"] = self.data[dim].values.flatten().tolist()
                    dimensions.append(dim)
            ret_dict["data"] = np.where(
                ~np.isfinite(vals), missing_value, vals
            ).tolist()
        ret_dict["dimensions_order"] = dimensions
        try:
            if self.data.update_in_progress and not self.data.update_is_append_only:
                ret_dict["update_date_range"] = self.data.attrs["update_date_range"]
        except AttributeError:
            pass
        return ret_dict

    def query(
        self,
        forecast_reference_time: typing.Union[str, datetime.datetime, None] = None,
        point_kwargs: typing.Optional[dict] = None,
        circle_kwargs: typing.Optional[dict] = None,
        rectangle_kwargs: typing.Optional[dict] = None,
        polygon_kwargs: typing.Optional[dict] = None,
        multiple_points_kwargs: typing.Optional[dict] = None,
        bounds: typing.Optional[BoundsSelection] = None,
        bounds_options: typing.Optional[dict] = None,
        spatial_agg_kwargs: typing.Optional[dict] = None,
        temporal_agg_kwargs: typing.Optional[dict] = None,
        rolling_agg_kwargs: typing.Optional[dict] = None,
        time_range: typing.Optional[typing.List[datetime.datetime]] = None,
        point_limit: int = DEFAULT_POINT_LIMIT,
    ) -> "GeotemporalData":
        if point_kwargs is not None:
            missing = [
                key
                for key in ("latitude", "longitude")
                if key not in point_kwargs or point_kwargs[key] is None
            ]
            if missing:
                raise errors.InvalidSelectionError(
                    f"point_kwargs missing required key(s): {', '.join(missing)}"
                )

        if circle_kwargs is not None:
            missing = []
            if "lat" in circle_kwargs:
                if circle_kwargs["lat"] is None:
                    missing.append("lat")
            elif circle_kwargs.get("center_lat") is None:
                missing.append("center_lat" if "center_lat" in circle_kwargs else "lat")
            if "lon" in circle_kwargs:
                if circle_kwargs["lon"] is None:
                    missing.append("lon")
            elif circle_kwargs.get("center_lon") is None:
                missing.append("center_lon" if "center_lon" in circle_kwargs else "lon")
            if circle_kwargs.get("radius") is None:
                missing.append("radius")
            if missing:
                raise errors.InvalidSelectionError(
                    f"circle_kwargs missing required key(s): {', '.join(missing)}"
                )

        if rectangle_kwargs is not None:
            missing = [
                key
                for key in ("min_lat", "min_lon", "max_lat", "max_lon")
                if key not in rectangle_kwargs or rectangle_kwargs[key] is None
            ]
            if missing:
                raise errors.InvalidSelectionError(
                    f"rectangle_kwargs missing required key(s): {', '.join(missing)}"
                )

        if polygon_kwargs == {}:
            raise errors.InvalidSelectionError("polygon_kwargs must not be empty")
        if multiple_points_kwargs == {}:
            raise errors.InvalidSelectionError(
                "multiple_points_kwargs must not be empty"
            )

        # Filter data down temporally, then spatially, and check that the size of
        # resulting dataset fits within the limit. While a user can get the entire DS by
        # providing no filters, this will almost certainly cause the size checks to fail
        data = self
        if time_range:
            data = data.time_range(*time_range)
        if point_kwargs:
            data = data.point(**point_kwargs)
        elif circle_kwargs:
            lat = (
                circle_kwargs["lat"]
                if "lat" in circle_kwargs
                else circle_kwargs["center_lat"]
            )
            lon = (
                circle_kwargs["lon"]
                if "lon" in circle_kwargs
                else circle_kwargs["center_lon"]
            )
            radius = circle_kwargs["radius"]
            data = data.circle(lat=lat, lon=lon, radius=radius)
        elif rectangle_kwargs:
            data = data.rectangle(**rectangle_kwargs)
        elif bounds is not None:
            min_lat, min_lon, max_lat, max_lon, coordinate_options = (
                _normalize_bounds_selection(bounds, bounds_options)
            )
            data = data.rectangle(
                min_lat,
                min_lon,
                max_lat,
                max_lon,
                **coordinate_options,
            )
        elif polygon_kwargs:
            data = data.polygons(**polygon_kwargs, point_limit=point_limit)
        elif multiple_points_kwargs:
            data = data.points(**multiple_points_kwargs)

        # Filter down forecast data and fill in any missing forecast dates
        if "forecast_reference_time" in data.data and not forecast_reference_time:
            raise InvalidForecastRequestError(
                "Forecast dataset requested without forecast reference time. "
                "Provide a forecast reference time or request to a different dataset if "
                "you desire observations, not projections."
            )
        if forecast_reference_time:
            if "forecast_reference_time" in data.data:
                data = data.forecast(forecast_reference_time)
                data = data.reindex_forecast()
            else:
                raise MissingDimensionsError(
                    f"Forecasts are not available for the requested dataset {data.dataset_name}"
                )

        # Check that size of reduced data won't prove too expensive to request and
        # process, according to specified limits
        data.check_dataset_size(point_limit)
        data.check_has_data()

        # Perform all requested valid aggregations. First aggregate data spatially, then
        # temporally or on a rolling basis.
        if spatial_agg_kwargs:
            data = data.spatial_aggregation(**spatial_agg_kwargs)
        if temporal_agg_kwargs:
            data = data.temporal_aggregation(**temporal_agg_kwargs)
        elif rolling_agg_kwargs:
            data = data.rolling_aggregation(**rolling_agg_kwargs)

        return data

    def _new(self, data):
        return type(self)(data, dataset_name=self.dataset_name, data_var=self._data_var)


def _ensure_mapping(value: typing.Any, label: str) -> Mapping[str, typing.Any]:
    if not isinstance(value, Mapping):
        raise errors.InvalidSelectionError(f"{label} must be a mapping.")
    return value


def _get_selection_value(
    selection: Mapping[str, typing.Any],
    *keys: str,
) -> typing.Any:
    for key in keys:
        if key in selection:
            return selection[key]
    return None


def _get_required_mapping_value(
    selection: Mapping[str, typing.Any],
    key: str,
    label: str,
) -> typing.Any:
    if key not in selection:
        raise errors.InvalidSelectionError(f"{label} must include '{key}'.")
    return selection[key]


def _coerce_finite_number(value: typing.Any, label: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, numbers.Real)
        or not math.isfinite(value)
    ):
        raise errors.InvalidSelectionError(
            "Bounds selection must use finite west, south, east, and north numbers."
        )
    return float(value)


def _normalize_coordinate_options(
    options: typing.Optional[Mapping[str, typing.Any]],
) -> dict[str, str]:
    if options is None:
        return {}
    _ensure_mapping(options, "Selection options")

    normalized: dict[str, str] = {}
    latitude_key = _get_selection_value(options, "latitude_key", "latitudeKey")
    longitude_key = _get_selection_value(options, "longitude_key", "longitudeKey")

    if latitude_key is not None:
        if not isinstance(latitude_key, str):
            raise errors.InvalidSelectionError("latitude_key must be a string.")
        normalized["latitude_key"] = latitude_key
    if longitude_key is not None:
        if not isinstance(longitude_key, str):
            raise errors.InvalidSelectionError("longitude_key must be a string.")
        normalized["longitude_key"] = longitude_key

    return normalized


def _normalize_bounds_selection(
    bounds: BoundsSelection,
    fallback_options: typing.Optional[Mapping[str, typing.Any]] = None,
) -> tuple[float, float, float, float, dict[str, str]]:
    if isinstance(bounds, Mapping):
        west = _get_required_mapping_value(bounds, "west", "Bounds selection")
        south = _get_required_mapping_value(bounds, "south", "Bounds selection")
        east = _get_required_mapping_value(bounds, "east", "Bounds selection")
        north = _get_required_mapping_value(bounds, "north", "Bounds selection")
        options = bounds.get("options", fallback_options)
    elif isinstance(bounds, (str, bytes)):
        raise errors.InvalidSelectionError(
            "Bounds selection must be [west, south, east, north]."
        )
    else:
        try:
            west, south, east, north = bounds
        except (TypeError, ValueError) as exc:
            raise errors.InvalidSelectionError(
                "Bounds selection must be [west, south, east, north]."
            ) from exc
        options = fallback_options

    west = _coerce_finite_number(west, "west")
    south = _coerce_finite_number(south, "south")
    east = _coerce_finite_number(east, "east")
    north = _coerce_finite_number(north, "north")

    if west >= east:
        raise errors.InvalidSelectionError(
            f"west ({west}) must be less than east ({east})."
        )
    if south >= north:
        raise errors.InvalidSelectionError(
            f"south ({south}) must be less than north ({north})."
        )

    return (
        south,
        west,
        north,
        east,
        _normalize_coordinate_options(options),
    )


def _normalize_point_selection(
    point: Mapping[str, typing.Any],
) -> dict[str, typing.Any]:
    point = _ensure_mapping(point, "Point selection")
    latitude = _get_required_mapping_value(point, "latitude", "Point selection")
    longitude = _get_required_mapping_value(point, "longitude", "Point selection")
    options = point.get("options") or {}
    coordinate_options = _normalize_coordinate_options(options)

    snap_to_grid = _get_selection_value(options, "snap_to_grid", "snapToGrid")
    if snap_to_grid is None:
        snap_to_grid = True

    return {
        "latitude": latitude,
        "longitude": longitude,
        "snap_to_grid": snap_to_grid,
        **coordinate_options,
    }


def _normalize_time_range_selection(
    time_range: typing.Any,
) -> tuple[typing.Any, typing.Any]:
    if isinstance(time_range, Mapping):
        return (
            _get_required_mapping_value(time_range, "start", "Time range selection"),
            _get_required_mapping_value(time_range, "end", "Time range selection"),
        )
    if isinstance(time_range, (str, bytes)):
        raise errors.InvalidSelectionError(
            "Time range selection must be [start, end] or {'start': ..., 'end': ...}."
        )
    try:
        start, end = time_range
    except (TypeError, ValueError) as exc:
        raise errors.InvalidSelectionError(
            "Time range selection must be [start, end] or {'start': ..., 'end': ...}."
        ) from exc
    return start, end


def _sliceable_coordinate(data: xr.Dataset, key: str) -> bool:
    """True when ``key`` is a 1-D, NaN-free, monotonic dimension index.

    Only such coordinates can be selected with ``.sel(slice)``; anything
    else (non-index coords, curvilinear grids, unsorted or NaN-holding
    coords) must go through the mask-based fallback paths.
    """
    coord = data[key]
    if coord.ndim != 1 or coord.dims[0] != key or key not in data.xindexes:
        return False
    index = data.indexes[key]
    if index.hasnans:
        return False
    return bool(index.is_monotonic_increasing or index.is_monotonic_decreasing)


def _coordinate_slice(
    coordinate: xr.DataArray, minimum: float, maximum: float
) -> slice:
    if coordinate.size == 0:
        return slice(minimum, maximum)

    dimension = coordinate.dims[0]
    first = coordinate.isel({dimension: 0}).values.item()
    last = coordinate.isel({dimension: -1}).values.item()
    if first <= last:
        return slice(minimum, maximum)
    return slice(maximum, minimum)


def _circle_bounding_box(
    lat: float,
    lon: float,
    radius: float,
    latitudes: xr.DataArray,
    longitudes: xr.DataArray,
) -> typing.Optional[tuple[float, float, float, float]]:
    values = (lat, lon, radius)
    if not all(isinstance(value, numbers.Real) for value in values):
        return None
    if not all(math.isfinite(value) for value in values) or radius < 0:
        return None
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    if latitudes.size == 0 or longitudes.size == 0:
        return None

    latitude_dimension = latitudes.dims[0]
    longitude_dimension = longitudes.dims[0]
    coordinate_endpoints: tuple[typing.Any, ...] = (
        latitudes.isel({latitude_dimension: 0}).values.item(),
        latitudes.isel({latitude_dimension: -1}).values.item(),
        longitudes.isel({longitude_dimension: 0}).values.item(),
        longitudes.isel({longitude_dimension: -1}).values.item(),
    )
    if not all(
        isinstance(value, numbers.Real) and math.isfinite(value)
        for value in coordinate_endpoints
    ):
        return None
    if not all(-90 <= value <= 90 for value in coordinate_endpoints[:2]):
        return None
    if not all(-180 <= value <= 180 for value in coordinate_endpoints[2:]):
        return None

    angular_radius = radius / 6371
    angular_radius_degrees = math.degrees(angular_radius)
    pad = 1e-9  # ~0.1 mm; dwarfs haversine float error (~1e-11 degrees)
    min_lat = max(-90, lat - angular_radius_degrees - pad)
    max_lat = min(90, lat + angular_radius_degrees + pad)

    latitude_radians = math.radians(lat)
    if angular_radius >= math.pi / 2 - abs(latitude_radians):
        return min_lat, -180, max_lat, 180

    longitude_radius = math.degrees(
        math.asin(math.sin(angular_radius) / math.cos(latitude_radians))
    )
    min_lon = lon - longitude_radius - pad
    max_lon = lon + longitude_radius + pad
    if min_lon < -180 or max_lon > 180:
        return None
    return min_lat, min_lon, max_lat, max_lon


def _haversine(
    lat1: typing.Union[np.ndarray, xr.DataArray, float],
    lon1: typing.Union[np.ndarray, xr.DataArray, float],
    lat2: typing.Union[np.ndarray, xr.DataArray, float],
    lon2: typing.Union[np.ndarray, xr.DataArray, float],
) -> typing.Union[np.ndarray, xr.DataArray, float]:
    """Calculates arclength distance in km between coordinate pairs,
        assuming the earth is a perfect sphere

    Args:
        lat1 (typing.Union[np.ndarray, float]): latitude coordinate for first point
        lon1 (typing.Union[np.ndarray, float]): longitude coordinate for first point
        lat2 (typing.Union[np.ndarray, float]): latitude coordinate for second point
        lon2 (typing.Union[np.ndarray, float]): longitude coordinate for second point

    Returns:
        typing.Union[np.ndarray, float]: distance between coordinate pairs in km
    """
    # convert decimal degrees to radians
    lon1 = np.deg2rad(lon1)
    lon2 = np.deg2rad(lon2)
    lat1 = np.deg2rad(lat1)
    lat2 = np.deg2rad(lat2)

    # haversine formula
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    # this formula sometimes produces negative values for very small distances, so we take abs
    abs_a = abs(a)
    c = 2 * np.arcsin(np.sqrt(abs_a))

    # radius of earth in km
    r = 6371
    return c * r


def _check_input_parameters(time_period=None, agg_method=None):
    """Check input parameters

    Checks whether input parameters align with permitted time periods and aggregation
    methods.

    Args:
        time_period (str, optional): a string specifying the time period to resample a
            dataset by
        agg_method (str, optional): a string specifying the aggregation method to use on
            a dataset

    Raises:
        InvalidTimePeriodError: Raised when the specified time period is not accepted
        InvalidAggregationMethodError: Raised when the specified aggregation method is
            not accepted
    """
    if time_period and time_period not in [
        "hour",
        "day",
        "week",
        "month",
        "quarter",
        "year",
        "all",
    ]:
        raise errors.InvalidTimePeriodError(
            f"Specified time period {time_period} not among permitted periods: "
            "'hour', 'day', 'week', 'month', 'quarter', 'year', 'all'"
        )
    if agg_method and agg_method not in ["min", "max", "median", "mean", "std", "sum"]:
        raise errors.InvalidAggregationMethodError(
            f"Specified method {agg_method} not among permitted methods: "
            "'min', 'max', 'median', 'mean', 'std', 'sum'"
        )
