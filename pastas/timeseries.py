"""TimeSeries class for handling time series in Pastas.

Examples
--------
Create a TimeSeries object::

    series = pd.read_csv("rain.csv", index_col=[0], parse_dates=True).squeeze("columns")
    ts = ps.TimeSeries(series)

"""

from copy import deepcopy
from logging import getLogger
from typing import Any, Self

import pandas as pd
from packaging.version import parse as parse_version
from pandas import Series, Timedelta
from pandas.tseries.frequencies import to_offset

from pastas.typing import OseriesSettingsDict, StressSettingsDict

from .io.base import _unpack_series
from .timeseries_utils import (
    _get_dt,
    _get_sim_index,
    _get_stress_dt,
    _get_time_offset,
    _infer_fixed_freq,
    _offset_to_timedelta,
    get_sample,
    resample,
)
from .utils import validate_name

logger = getLogger(__name__)

settings = {
    "oseries": OseriesSettingsDict(
        fill_nan="drop",
        sample_down="drop",
    ),
    "prec": StressSettingsDict(
        sample_up="bfill",
        sample_down="mean",
        fill_nan=0.0,
        fill_before="mean",
        fill_after="mean",
    ),
    "evap": StressSettingsDict(
        sample_up="bfill",
        sample_down="mean",
        fill_before="mean",
        fill_after="mean",
        fill_nan="interpolate",
    ),
    "well": StressSettingsDict(
        sample_up="bfill",
        sample_down="mean",
        fill_nan=0.0,
        fill_before=0.0,
        fill_after=0.0,
    ),
    "waterlevel": StressSettingsDict(
        sample_up="interpolate",
        sample_down="mean",
        fill_before="mean",
        fill_after="mean",
        fill_nan="interpolate",
    ),
    "level": StressSettingsDict(
        sample_up="interpolate",
        sample_down="mean",
        fill_before="mean",
        fill_after="mean",
        fill_nan="interpolate",
    ),
    "flux": StressSettingsDict(
        sample_up="bfill",
        sample_down="mean",
        fill_before="mean",
        fill_after="mean",
        fill_nan=0.0,
    ),
    "quantity": StressSettingsDict(
        sample_up="divide",
        sample_down="sum",
        fill_before="mean",
        fill_after="mean",
        fill_nan=0.0,
    ),
}


class TimeSeries:
    """Class that deals with all user-provided time series.

    Parameters
    ----------
    series: pandas.Series
        pandas.Series with pandas.DatetimeIndex.
    name: str, optional
        String with the name of the time series, if None is provided, pastas will try
        to derive the name from the series.
    settings: str or dict, optional
        The settings of the stress. This can be a string referring to a predefined
        settings dictionary (defined in ps.timeseries.settings), or a dictionary with
        the settings to apply. For more information refer to Time series settings
        section below.
    metadata: dict, optional
        Dictionary with metadata of the time series.

    Returns
    -------
    series: pastas.TimeSeries
        Returns a pastas.TimeSeries object.

    Other Parameters
    ----------------
    Time series settings

    fill_nan : {"drop", "mean", "interpolate"} or float
        Method for filling NaNs.
           * `drop`: drop NaNs from time series
           * `mean`: fill NaNs with mean value of time series
           * `interpolate`: fill NaNs by interpolating between finite values
           * `float`: fill NaN with provided value, e.g. 0.0
    fill_before : {"mean", "bfill"} or float
        Method for extending time series into past.
           * `mean`: extend time series into past with mean value of time series
           * `bfill`: extend time series into past by back-filling first value
           * `float`: extend time series into past with provided value, e.g. 0.0
    fill_after : {"mean", "ffill"} or float
        Method for extending time series into future.
           * `mean`: extend time series into future with mean value of time series
           * `ffill`: extend time series into future by forward-filling last value
           * `float`: extend time series into future with provided value, e.g. 0.0
    sample_up : {"mean", "interpolate", "divide"} or float
        Method for up-sampling time series (increasing frequency, e.g. going from weekly
        to daily values).
           * `bfill` or `backfill`: fill up-sampled time steps by back-filling current
             values
           * `ffill` or `pad`: fill up-sampled time steps by forward-filling current
             values
           * `mean`: fill up-sampled time steps with mean of timeseries
           * `interpolate`: fill up-sampled time steps by interpolating between current
             values
           * `divide`: fill up-sampled steps with current value divided by length of
             current time steps (i.e. spread value over new time steps).
    sample_down : {"mean", "drop", "sum", "min", "max"}
        Method for down-sampling time series (decreasing frequency, e.g. going from
        daily to weekly values).
           * `mean`: resample time series by taking the mean
           * `drop`: resample the time series by taking the mean, dropping any
             NaN-values
           * `sum`: resample time series by summing values
           * `max`: resample time series with maximum value
           * `min`: resample time series with minimum value

    See Also
    --------
    pastas.timeseries.TimeSeries.update_series
        For the individual options for the different settings.

    Examples
    --------
    To obtain the predefined TimeSeries settings, you can run the following line of
    code:

    >>> ps.timeseries.settings

    """

    _timeseries_settings = deepcopy(settings)

    def __init__(
        self,
        series: Series,
        name: str | None = None,
        settings: str | OseriesSettingsDict | StressSettingsDict | None = None,
        metadata: dict | None = None,
    ) -> None:
        # Make sure we have a Pandas Series and not a 1D-DataFrame
        if isinstance(series, pd.DataFrame):
            if len(series.columns) == 1:
                series = series.iloc[:, 0]
                logger.info(
                    "1D-DataFrame was provided, automatically transformed to "
                    "pandas.Series."
                )
        elif isinstance(series, TimeSeries):
            if name is None and series.name is not None:
                name = series.name
            if settings is None and series.settings is not None:
                settings = series.settings
            if metadata is None and series.metadata is not None:
                metadata = series.metadata
            series = series.series

        # for pandas 3.0, make sure the unit of the datetime index is in microseconds
        # as this is the default for pandas 3.0 (and therefore used for the simulation)
        # for pandas 2.x, the unit is always nanoseconds, and cannot be changed
        if hasattr(series.index, "as_unit"):  # pandas >= 3.0
            series.index = series.index.as_unit("us")

        # Store a copy of the original series
        self._series_original = series.copy()  # copy of the original series
        self._series = None
        self.freq_original = _infer_fixed_freq(self._series_original.index)
        self.settings = {
            "freq": self.freq_original,
            "sample_up": None,
            "sample_down": None,
            "fill_nan": "interpolate",
            "fill_before": None,
            "fill_after": None,
            "tmin": series.first_valid_index(),
            "tmax": series.last_valid_index(),
            "time_offset": pd.Timedelta(0),
        }
        self.metadata = {"x": 0.0, "y": 0.0, "z": 0.0, "projection": None}

        # Use user provided name or set from series
        if name is None:
            name = series.name

        name = validate_name(name)
        self.name = name
        self._series_original.name = name

        if metadata is not None:
            self.metadata.update(metadata)

        # Update the settings with user-provided values, if any.
        if settings:
            if isinstance(settings, str):
                if settings in self._timeseries_settings:
                    settings: StressSettingsDict | OseriesSettingsDict = (
                        self._timeseries_settings[settings]
                    )
                else:
                    msg = (
                        "Settings shortcut code '%s' is not in the timeseries.settings "
                        "dictionary. Please choose from %s."
                    )

                    raise KeyError(msg, settings, self._timeseries_settings.keys())
            self._update_settings(**settings)

        # Make sure we have a workable Pandas Series, depends on type of time series
        self._validate_series()
        # Update the time series by calculating the attribute _series
        self.update_series(force_update=True, **self.settings)

    def __repr__(self) -> str:
        """Print a simple string representation of the time series."""
        return (
            f"{self.__class__.__name__}"
            f"(name={self.name}, "
            f"freq={self.settings['freq']}, "
            f"freq_original={self.freq_original}, "
            f"tmin={self.settings['tmin']}, "
            f"tmax={self.settings['tmax']})"
        )

    @property
    def series_original(self) -> Series:
        """Original series."""
        return self._series_original

    @series_original.setter
    def series_original(self, series: Series) -> None:
        """Set a new freq_original for the TimeSeries."""
        validate_stress(series)
        self._series_original = series.copy()
        self.freq_original = pd.infer_freq(self._series_original.index)
        self.settings["tmin"] = series.index.min()  # reset tmin
        self.settings["tmax"] = series.index.max()  # reset tmax
        self.update_series(force_update=True, **self.settings)

    @property
    def series(self) -> Series:
        """Series with the applied settings."""
        return self._series

    @series.setter
    def series(self, value):
        raise AttributeError(
            "You cannot set series by yourself, as it is calculated from "
            "series_original. Please set series_original to update the series."
        )

    def update_series(self, force_update: bool = False, **kwargs):
        """Update the series with new options.

        Parameters
        ----------
        force_update: bool, optional
            argument that is used to force an update, even when no changes are found.
            Internally used by the __init__ method. Default is False.
        freq: str, optional
            String representing the desired frequency of the time series. Must be one
            of the following: (D, h, m, s, ms, us, ns) or a multiple of that e.g. "7D".
        sample_up: str or float, optional
            String with the method to use when the frequency is increased (e.g.,
            Weekly to daily). Possible values are: "backfill", "bfill", "pad",
            "ffill", "mean", "interpolate", "divide" or a float value to fill the gaps.
        sample_down: str, optional
            String with the method to use when the frequency decreases (e.g., from
            daily to weekly values). Possible values are: "mean", "drop", "sum",
            "min", "max".
        fill_nan: str or float, optional
            Method to use when there ar nan-values in the time series. Possible
            values are: "mean", "drop", "interpolate" (default) or a float value.
        fill_before: str or float, optional
            Method used to extend a time series before any measurements are
            available. possible values are: "mean" or a float value.
        fill_after: str or float, optional
            Method used to extend a time series after any measurements are available.
            Possible values are: "mean" or a float value.
        tmin: pandas.Timestamp or str, optional
            A string or pandas.Timestamp with the minimum time of the series
            (E.g. '1980-01-01 00:00:00').
        tmax: pandas.Timestamp or str, optional
            A string or pandas.Timestamp with the maximum time of the series
            (E.g. '2020-01-01 00:00:00'). Strings are converted to

            pandas.Timestamp internally.

        Notes
        -----
        The method will validate if any of the settings is changed to determine if
        the series need to be updated.
        """
        if self._update_settings(**kwargs) or force_update:
            settings_ = self.settings
            tmin = settings_["tmin"]
            freq = settings_["freq"]
            if tmin is not None and freq is not None:
                settings_["time_offset"] = _get_time_offset(tmin, freq)

            # Get the original series to start with
            series = self._series_original.copy(deep=True)

            # Only fill_nans if necessary
            if series.hasnans:
                series = self._fill_nan(series)

            # Update the series with the new settings
            series = self._change_frequency(series)
            series = self._fill_before(series)
            series = self._fill_after(series)
            series.name = self._series_original.name

            self._series = series

    def _update_settings(self, **kwargs) -> bool:
        """Check if an update is actually necessary.

        Returns
        -------
        bool
            True if settings are changed and series need to be updated.
        """
        update = False
        for key, value in kwargs.items():
            if key in ["tmin", "tmax"] and value is not None:
                value = pd.Timestamp(value)
            if (value != self.settings[key]) and (value is not None):
                self.settings[key] = value
                update = True
        return update

    def _validate_series(self):
        """Validate the time series."""
        if self.settings["fill_nan"] == "drop":
            raise UserWarning(
                "The fill_nan setting 'drop' for a stress is not allowed "
                "because the stress time series need to be equidistant. "
                "Please change this."
            )
        return validate_stress(self.series_original)

    def _change_frequency(self, series: Series) -> Series:
        """Change the frequency of the time series."""
        freq = self.settings["freq"]

        # 1. If no freq string is present or is provided (e.g. Oseries)
        if not freq or freq == self.freq_original:
            return series
        # 3. If new frequency is required (only up or down sampling allowed)
        else:
            dt_new = _get_dt(freq)
            dt_org = _get_dt(self.freq_original)

            # If new frequency is lower than its original
            if dt_new < dt_org:
                series = self._sample_up(series)
            # If new frequency is higher than its original
            elif dt_new > dt_org:
                series = self._sample_down(series)

            # Drop nan-values at the beginning and end of the time series
            series = series.loc[series.first_valid_index() : series.last_valid_index()]

            return series

    def _sample_up(self, series: Series) -> Series:
        """Resample the time series when the frequency increases.

        For example from 14 days to daily frequency.

        """
        method = self.settings["sample_up"]
        freq = self.settings["freq"]

        success = True
        if method in ["backfill", "bfill", "pad", "ffill"]:
            series = series.asfreq(freq, method=method)
        elif method is None:
            success = False
        else:
            if method == "mean":
                series = series.asfreq(freq).fillna(series.mean())
            elif method == "interpolate":
                series = series.asfreq(freq).interpolate(method="time")
            elif method == "divide":
                if parse_version(pd.__version__) >= parse_version("3.0.0"):
                    dt = series.index.to_series().diff() / _offset_to_timedelta(
                        to_offset(freq)
                    )
                else:
                    dt = series.index.to_series().diff() / Timedelta(
                        _get_stress_dt(freq), "D"
                    )
                series = series / dt
                series = series.asfreq(freq, method="bfill")
            elif isinstance(method, float):
                series = series.asfreq(freq).fillna(method)
            else:
                success = False

        if success:
            logger.info("Time Series '%s' were sampled up using %s.", self.name, method)
        else:
            logger.warning(
                "Time Series '%s': User-defined option for sample_up %s is not "
                "supported",
                self.name,
                method,
            )

        return series

    def _sample_down(self, series: Series) -> Series:
        """Resample the time series when the frequency decreases.

        For example from daily to 14 daily values.

        Notes
        -----
        Make sure the labels are still at the end of each period, and data at the
        right-side of the bucket is included (see
        http://pandas.pydata.org/pandas-docs/stable/generated/pandas.Series.resample.html).

        """
        method = self.settings["sample_down"]
        freq = self.settings["freq"]

        # when a multiple freq is used (like '7D') make sure the first record
        # has a rounded index
        # TODO: check if we can replace this with origin with pandas 1.1.0
        start_time = series.index[0].ceil(freq) + self.settings["time_offset"]
        series = series.loc[start_time:]

        # TODO: replace by adding offset to resample method with pandas 1.1.0
        # Shift time series back by offset so resample can take it into account
        if self.settings["time_offset"] > pd.Timedelta(0):
            series = series.shift(-1, freq=self.settings["time_offset"])

        success = True
        if method == "mean":
            series = resample(series, freq).mean()
        elif method == "drop":
            series = resample(series, freq).mean().dropna()
        elif method == "sum":
            series = resample(series, freq).sum()
        elif method == "min":
            series = resample(series, freq).min()
        elif method == "max":
            series = resample(series, freq).max()
        else:
            success = False

        # TODO: replace by adding offset to resample method with pandas 1.1.0
        if self.settings["time_offset"] > pd.Timedelta(0):
            # The offset is removed by the resample-method, so we add it again
            series = series.shift(1, freq=self.settings["time_offset"])

        if success:
            logger.info(
                "Time Series '%s' was sampled down to freq %s with method %s.",
                self.name,
                freq,
                method,
            )
        else:
            logger.warning(
                "Time Series '%s': User-defined option for sample down %s is not "
                "supported",
                self.name,
                method,
            )

        return series

    def _fill_nan(self, series: Series) -> Series:
        """Fill up the nan-values when present."""
        method = self.settings["fill_nan"]
        n = series.isnull().values.sum()

        success = True
        if method == "drop":
            series = series.dropna()
        elif method == "mean":
            series = series.fillna(series.mean())
        elif method == "interpolate":
            series = series.interpolate(method="time")
        elif isinstance(method, float):
            series = series.fillna(method)
        else:
            success = False

        if success:
            logger.info(
                "Time Series '%s': %s nan-value(s) was/were found and filled with: %s.",
                self.name,
                n,
                method,
            )
        else:
            logger.warning(
                "Time Series '%s': User-defined option for fill_nan %s is not supported.",
                self.name,
                method,
            )

        return series

    def _fill_before(self, series: Series) -> Series:
        """Add a period in front of the available time series."""
        freq = self.settings["freq"]
        method = self.settings["fill_before"]
        tmin = self.settings["tmin"]

        if tmin is None:
            pass
        elif pd.Timestamp(tmin) > series.index.max():
            msg = (
                "The tmin is later than the last value of the time series. Pastas "
                "does not support this. Please extend time series manually."
            )
            logger.error(msg)
            raise ValueError(msg)
        elif pd.Timestamp(tmin) >= series.index.min():
            series = series.loc[pd.Timestamp(tmin) :]
        else:
            index_extend = pd.date_range(
                start=pd.Timestamp(tmin), end=series.index.min(), freq=freq
            )
            series = series.reindex(series.index.union(index_extend[:-1]))

            if method == "mean":
                mean_value = series.mean()
                series = series.fillna(mean_value)  # Default option
                logger.info(
                    "Time Series '%s' was extended in the past to %s with the mean "
                    "value (%.2g) of the time series.",
                    self.name,
                    series.index.min(),
                    mean_value,
                )
            elif method == "bfill":
                first_value = series.at[series.first_valid_index()]
                series = series.bfill()  # Default option
                logger.info(
                    "Time Series '%s' was extended in the past to %s with the first "
                    "value (%.2g) of the time series.",
                    self.name,
                    series.index.min(),
                    first_value,
                )
            elif isinstance(method, float):
                series = series.fillna(method)
                logger.info(
                    "Time Series '%s' was extended in the past to %s by adding %s "
                    "values.",
                    self.name,
                    series.index.min(),
                    method,
                )
            elif method is None:
                msg = (
                    "Time Series '%s': cannot be extended into past to %s as "
                    "'fill_before' method is 'None'. Provide settings to stress model,"
                    "e.g. `ps.StressModel(stress, settings='prec')`."
                )
                logger.error(msg, self.name, series.index.min())
                raise ValueError(msg % (self.name, series.index.min()))
            else:
                logger.info(
                    "Time Series '%s': User-defined option for fill_before '%s' is not "
                    "supported.",
                    self.name,
                    method,
                )

        return series

    def _fill_after(self, series: Series) -> Series:
        """Add a period in front of the available time series."""
        freq = self.settings["freq"]
        method = self.settings["fill_after"]
        tmax = self.settings["tmax"]

        if tmax is None:
            pass
        elif pd.Timestamp(tmax) <= series.index.min():
            msg = (
                "The tmax is before the first value of the time series. Pastas does "
                "not support this. Please extend time series manually."
            )
            logger.error(msg)
            raise ValueError(msg)
        elif pd.Timestamp(tmax) <= series.index.max():
            series = series.loc[: pd.Timestamp(tmax)]
        else:
            index_extend = pd.date_range(
                start=series.index.max(), end=pd.Timestamp(tmax), freq=freq
            )
            series = series.reindex(series.index.union(index_extend))

            if method == "mean":
                mean_value = series.mean()
                series = series.fillna(mean_value)  # Default option
                logger.info(
                    "Time Series '%s' was extended in the future to %s with the mean "
                    "value (%.2g) of the time series.",
                    self.name,
                    series.index.max(),
                    mean_value,
                )
            elif method == "ffill":
                last_value = series.at[series.last_valid_index()]
                series = series.ffill()
                logger.info(
                    "Time Series '%s' was extended in the future to %s with the last "
                    "value (%.2g) of the time series.",
                    self.name,
                    series.index.max(),
                    last_value,
                )
            elif isinstance(method, float):
                series = series.fillna(method)
                logger.info(
                    "Time Series '%s' was extended in the future to %s by adding %s "
                    "values.",
                    self.name,
                    series.index.max(),
                    method,
                )
            elif method is None:
                msg = (
                    "Time Series '%s': cannot be extended into future to %s as "
                    "'fill_after' method is 'None'. Provide settings to stress model, "
                    "e.g. `ps.StressModel(stress, settings='prec')`."
                )
                logger.error(msg, self.name, series.index.max())
                raise ValueError(msg % (self.name, series.index.max()))
            else:
                logger.warning(
                    "Time Series '%s': User-defined option for fill_after '%s' is not "
                    "supported",
                    self.name,
                    method,
                )

        return series

    def to_dict(self, series: bool | None = True) -> dict:
        """Export the Time Series to a json format.

        Parameters
        ----------
        series: bool, optional
            True to export the original time series, False to only export the
            TimeSeries object"s name.

        Returns
        -------
        data: dict
            dictionary with the necessary information to recreate the TimeSeries
            object completely.
        """
        data = {}

        if series is True or series == "original":
            data["series"] = self.series_original
        elif series == "modified":
            data["series"] = self

        data["name"] = self.name
        data["settings"] = self.settings
        data["metadata"] = self.metadata

        return data

    def copy(self, name: str | None = None) -> Self:
        """Copy a TimeSeries.

        Parameters
        ----------
        name: str, optional
            String with the name of the model. If no name is provided, use the old name.

        Returns
        -------
        ts: pastas.timeseries.TimeSeries
            Copy of the original TimeSeries with no references to the old TimeSeries.

        Examples
        --------
        >>> ts_copy = ts.copy(name="new_name")
        """
        if name is None:
            name = self.name

        series, metadata, settings = _unpack_series(self.to_dict())
        ts = type(self)(series=series, name=name, settings=settings, metadata=metadata)
        return ts


class ObservationSeries(TimeSeries):
    """TimeSeries class that deals with observation data."""

    def __init__(
        self,
        series: Series,
        name: str | None = None,
        settings: str | dict[str, Any] | None = "oseries",
        metadata: dict | None = None,
    ) -> None:
        super().__init__(series=series, name=name, settings=settings, metadata=metadata)

    @property
    def series_original(self) -> Series:
        """Original series."""
        return self._series_original

    @series_original.setter
    def series_original(self, series: Series) -> None:
        """Set a new freq_original for the TimeSeries."""
        validate_oseries(series)
        self._series_original = series.copy()
        self.freq_original = pd.infer_freq(self._series_original.index)
        self.settings["tmin"] = series.index.min()  # reset tmin
        self.settings["tmax"] = series.index.max()  # reset tmax
        self.update_series(force_update=True, **self.settings)

    def update_series(self, force_update: bool = False, **kwargs) -> None:
        """Update the series with new options.

        Parameters
        ----------
        force_update: bool, optional
            argument that is used to force an update, even when no changes are found.
            Internally used by the __init__ method. Default is False.
        freq: str, optional
            String representing the desired frequency of the time series. Must be one
            of the following: (D, h, m, s, ms, us, ns) or a multiple of that e.g. "7D".
        tmin: pandas.Timestamp or str, optional
            A string or pandas.Timestamp with the minimum time of the series
            (E.g. '1980-01-01 00:00:00').
        tmax: pandas.Timestamp or str, optional
            A string or pandas.Timestamp with the maximum time of the series
            (E.g. '2020-01-01 00:00:00'). Strings are converted to

            pandas.Timestamp internally.

        Notes
        -----
        The method will validate if any of the settings is changed to determine if
        the series need to be updated.
        """
        if self._update_settings(**kwargs) or force_update:
            tmin = self.settings["tmin"]
            tmax = self.settings["tmax"]
            freq = self.settings["freq"]
            time_offset = self.settings["time_offset"]

            # Get the original series to start with
            series = self._series_original.copy(deep=True)
            series = series.loc[tmin:tmax]

            # Only fill_nans if necessary
            if series.hasnans:
                series = self._fill_nan(series)

            if freq is not None and not series.empty:
                # Sample the measurements so that the observation frequency does not
                # exceed the model frequency. Make sure to retain the original
                # timestamps, as they will be used for interpolation of the simulation.
                sim_index = _get_sim_index(tmin, tmax, freq, time_offset)
                index = get_sample(series.index, sim_index)
                series = series.loc[index]
            # Update the series with the new settings
            series.name = self._series_original.name

            self._series = series

    def _validate_series(self):
        """Validate the time series."""
        return validate_oseries(self.series_original)


def validate_stress(series: Series, verbose: bool = False) -> bool:
    """Validate user-provided stress input time series.

    Parameters
    ----------
    series: pandas.Series
        Pandas.Series object containing the series time series.
    verbose : bool, optional
        Whether to print the results of the checks in the validation process.

    Returns
    -------
    bool:
        True if the series is valid. If not, an error is raised.

    Notes
    -----
    The Series are validated for the following cases:

    0. Make sure the series is a Pandas.Series
    1. Make sure the values are floats
    2. Make sure the index is a DatetimeIndex
    3. Make sure the indices are datetime64 (and tz naive)
    4. Make sure the index has no NaT-values
    5. Make sure the index is monotonically increasing
    6. Make sure there are no duplicate indices
    7. Detect if the time series has nan-values (filled with `fill_nan` TimeSeries' settings)
    8. Make sure the time series has equidistant time steps

    If any of these checks are not passed the method will throw an error that needs
    to be fixed by the user.

    Examples
    --------
    >>> ps.validate_stress(series)
    """
    return _validate_series(series, verbose=verbose, equidistant=True)


def validate_oseries(series: Series, verbose: bool = False) -> bool:
    """Validate user-provided oseries input time series.

    Parameters
    ----------
    series: pandas.Series
        Pandas.Series object containing the series time series.
    verbose : bool, optional
        Whether to print the results of the checks in the validation process.

    Returns
    -------
    bool:
        True if the series is valid. If not, an error is raised.

    Notes
    -----
    The Series are validated for the following cases:

    0. Make sure the series is a Pandas.Series
    1. Make sure the values are floats
    2. Make sure the index is a DatetimeIndex
    3. Make sure the indices are datetime64 (and tz naive)
    4. Make sure the index has no NaT-values
    5. Make sure the index is monotonically increasing
    6. Make sure there are no duplicate indices
    7. Detect if the time series has nan-values (filled with `fill_nan` TimeSeries' settings)

    If any of these checks are not passed the method will throw an error that needs
    to be fixed by the user.

    Examples
    --------
    >>> ps.validate_oseries(series)
    """
    return _validate_series(series, verbose=verbose, equidistant=False)


def _validate_series(
    series: Series, verbose: bool = False, equidistant: bool = True
) -> bool:
    """Validate user-provided input time series.

    Parameters
    ----------
    series: pandas.Series
        Pandas.Series object containing the series time series.
    verbose : bool, optional
        Whether to print the results of the checks in the validation process.
    equidistant: bool, optional
        Whether the time series should have equidistant time step or not.

    Returns
    -------
    bool:
        True if the series is valid. If not, an error is raised.

    Notes
    -----
    If any of these checks are not passed the method will throw an error that needs
    to be fixed by the user.
    """
    check = True

    # Because we are friendly and allow 1D DataFrames
    if isinstance(series, pd.DataFrame):
        if len(series.columns) == 1:
            series = series.iloc[:, 0]
        elif len(series.columns) > 1:
            # helpful specific message for multi-column DataFrames
            msg = "DataFrame with multiple columns. Please select one."
            logger.error(msg)
            if verbose:
                print("❌ " + msg)
                check = False
                return check
            else:
                raise ValueError(msg)

    if isinstance(series, TimeSeries):
        series = series.series

    # 0. Make sure it is a Series and not something else (e.g., DataFrame)
    if not isinstance(series, pd.Series):
        msg = f"Expected a Pandas.Series, got {type(series)}."
        logger.error(msg)
        if verbose:
            print("❌ " + msg)
            check = False
        else:
            raise ValueError(msg)
    elif verbose:
        print("✅ series is a pandas.Series.")

    name = series.name  # Only Series have a name, DateFrame do not

    # 1. Make sure the values are float
    if not pd.api.types.is_float_dtype(series):
        msg = (
            "The dtype of the values of the series "
            f"'{name}' is not float, but {series.dtype}."
        )
        logger.error(msg)
        if verbose:
            print("❌ " + msg)
            check = False
        else:
            raise ValueError(msg)
    elif verbose:
        print("✅ series values are floats.")

    # 2. Make sure the index is a DatetimeIndex
    if not isinstance(series.index, pd.DatetimeIndex):
        msg = (
            f"Index of series '{name}' is not a "
            f"pandas.DatetimeIndex, but {type(series.index)}."
        )
        logger.error(msg)
        if verbose:
            print("❌ " + msg)
            check = False
        else:
            raise ValueError(msg)
    elif verbose:
        print("✅ series index is a pandas.DatetimeIndex.")

    # 3. Make sure the indices are datetime64
    if not pd.api.types.is_datetime64_dtype(series.index):
        if isinstance(series.index.dtype, pd.DatetimeTZDtype):
            msg = (
                f"The index of series '{name}' is timezone aware. Please "
                "convert the series to timezone naive. Try using "
                "`series.index = series.index.tz_localize(None)`."
            )
        else:
            msg = (
                f"Indices of series '{name}' are not numpy.datetime64,"
                f"but {series.index.dtype}."
            )
        logger.error(msg)
        if verbose:
            print("❌ " + msg)
            check = False
        else:
            raise ValueError(msg)
    elif verbose:
        print("✅ series index dtype is numpy.datetime64.")

    # 4. Make sure there are no NaT in index
    if series.index.hasnans:
        msg = (
            f"The index of series '{name}' contains NaNs/NaTs. "
            "Try to remove these with `series.loc[series.index.dropna()]`."
        )
        logger.error(msg)
        if verbose:
            print("❌ " + msg)
            check = False
        else:
            raise ValueError(msg)
    elif verbose:
        print("✅ series index has no NaNs/NaTs.")

    # 5. Make sure the index is monotonically increasing
    if not series.index.is_monotonic_increasing:
        msg = (
            f"The datetimes in the index of series '{name}' are not monotonically "
            "increasing. Try to use `series.sort_index()` to fix it."
        )
        logger.error(msg)
        if verbose:
            print("❌ " + msg)
            check = False
        else:
            raise ValueError(msg)
    elif verbose:
        print("✅ series index is monotonically increasing.")

    # 6. Make sure there are no duplicate indices
    if not series.index.is_unique:
        msg = (
            f"Duplicate indices were found in the series '{name}'. Try and fix by"
            " `grouped = series.groupby(level=0); series = grouped.mean()` "
            "or `series = series.loc[~series.index.duplicated(keep='first/last')].`"
        )
        logger.error(msg)
        if verbose:
            print("❌ " + msg)
            check = False
        else:
            raise ValueError(msg)
    elif verbose:
        print("✅ series index has no duplicate indices.")

    # 7. Check if the time series has nan-values
    if series.hasnans:
        msg = (
            f"The series '{name}' has nan-values. Pastas will use the `fill_nan` "
            "from the StressModel's settings (ps.timeseries.settings) parsed to the "
            "TimeSeries settings to fill up the nan-values."
        )
        logger.warning(msg)
        if verbose:
            print("❌ " + msg)
            check = False
    elif verbose:
        print("✅ series values have no NaNs.")

    # 8. Make sure the time series has equidistant time steps
    if equidistant:
        try:
            inferred_freq = pd.infer_freq(series.index)
            if not inferred_freq:
                msg = (
                    f"The frequency of the index of time series '{name}' could not be "
                    "inferred. This indicates that there are gaps or duplicates in "
                    "your time series. Please resample your time series to an "
                    "equidistant time step."
                )
                logger.error(msg)
                if verbose:
                    print("❌ " + msg)
                    check = False
                else:
                    raise ValueError(msg)
            elif verbose:
                print("✅ series has equidistant time steps.")
        except TypeError:
            msg = (
                f"The frequency of the index of time series '{name}' could not be "
                "inferred. Unable to check for equidistant time steps."
            )
            logger.error(msg)
            if verbose:
                print("❌ " + msg)
                check = False
            else:
                raise ValueError(msg)

    # If all checks are passed, return True
    return check
