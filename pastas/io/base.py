"""Functions to load and save Pastas models.

Examples
--------
Load and save models::

    ml.to_file("model.pas")
    ml = ps.io.load("model.pas")

"""

from importlib import import_module
from logging import getLogger
from os import path
from pathlib import Path

from numpy import log
from packaging.version import parse as parse_version

import pastas as ps
from pastas.typing import Model

logger = getLogger(__name__)


def load(fname: str | Path, **kwargs) -> Model:
    """Load a Pastas Model from file.

    Parameters
    ----------
    fname: str | Path
        string with the name of the file to be imported
        including the file extension.
    kwargs:
        extension specific keyword arguments

    Returns
    -------
    model: pastas.model.Model
        Pastas Model instance.

    Examples
    --------
    >>> import pastas as ps
    >>> model = ps.io.load("model.pas")

    """
    if not path.exists(fname):
        msg = "File not found: %s"
        logger.error(msg, fname)
        raise FileNotFoundError(msg % fname)

    # Dynamic import of the export module
    load_mod = import_module(f"pastas.io{path.splitext(fname)[1]}")

    # Get dicts for all data sources
    data = load_mod.load(fname, **kwargs)

    file_version = parse_version(data["file_info"]["pastas_version"])

    # A single catch for old pas-files, no longer supported
    if file_version < parse_version("0.23.0"):
        msg = (
            "This file was created with a Pastas version prior to 0.23 "
            "and cannot be loaded with Pastas >= 1.0. Please load and "
            "save the file with Pastas 0.23 first to update the file "
            "format."
        )
        logger.error(msg)
        raise ValueError(msg)

    ml = _load_model(data)

    logger.info(
        "Pastas Model from file %s successfully loaded. This file was created with "
        "Pastas %s. Your current version of Pastas is: %s",
        fname,
        file_version,
        ps.__version__,
    )
    return ml


def _load_model(data: dict) -> Model:
    """Create a model from a dictionary."""
    # Get version with which the Pastas Model was created
    file_version = parse_version(data["file_info"]["pastas_version"])

    # Create model
    oseries = data["oseries"]["series"]
    metadata = data["oseries"]["metadata"]

    constant = data.get("constant", False)
    name = data.get("name", None)

    ml = ps.Model(
        oseries=oseries,
        constant=constant,
        name=name,
        metadata=metadata,
    )

    if "settings" in data:
        if data.get("settings", {}).get("noise") is False and "noisemodel" in data:
            # file is saved before pastas 1.5, and solved with ml.solve(noise=False)
            # remove noisemodel from data
            data.pop("noisemodel")
        ml._settings.update(data["settings"])

    if "file_info" in data:
        ml.file_info.update(data["file_info"])

    # Copy parameters from file to avoid modifying the original data when renaming parameters
    file_parameters = data["parameters"].copy()

    # Migrate legacy TarsoModel d0 parameter to model constant
    for name, smdata in data["stressmodels"].items():
        if smdata.get("class") == "TarsoModel":
            old_d0 = f"{name}_d0"
            if old_d0 in file_parameters.index:
                if ml.constant is None:
                    ps.Constant(
                        model=ml,
                        initial=file_parameters.at[old_d0, "initial"],
                    )
                const_param = f"{ml.constant.name}_d"
                if const_param not in file_parameters.index:
                    logger.warning(
                        "Migrating parameter %s of TarsoModel to model constant %s.",
                        old_d0,
                        const_param,
                    )
                    file_parameters = file_parameters.rename(
                        index={old_d0: const_param}
                    )
                    file_parameters.at[const_param, "name"] = ml.constant.name

    # Add stressmodels
    rfunc_one_sm_names = []
    for name, smdata in data["stressmodels"].items():
        sm = _load_stressmodel(smdata, model=ml)
        if sm.rfunc is not None and sm.rfunc._name == "One":
            rfunc_one_sm_names.append(name)

    # Add transform
    if "transform" in data:
        if data["transform"]["class"] == "ThresholdTransform":
            # the parameters of ThresholdTransform were renamed from 1 and 2 to d and f in pastas 2.0.0,
            # so we need to check if the old parameter names are present and rename them to the new ones
            # TODO: remove this check if pas files < 2.0 are no longer supported
            transform_name = data["transform"]["name"]
            if (
                f"{transform_name}_1" in file_parameters.index
                or f"{transform_name}_2" in file_parameters.index
            ):
                rename_map = {
                    f"{transform_name}_1": f"{transform_name}_d",
                    f"{transform_name}_2": f"{transform_name}_f",
                }
                logger.warning(
                    "Renaming ThresholdTransform parameters to Pastas 2.0 naming convention: %s",
                    ", ".join(
                        f"{old_name} -> {new_name}"
                        for old_name, new_name in rename_map.items()
                    ),
                )
                file_parameters = file_parameters.rename(index=rename_map)

        transform = getattr(ps.transform, data["transform"].pop("class"))
        data["transform"]["model"] = ml
        transform = transform(**data["transform"])

    # Add noisemodel if present
    if "noisemodel" in data:
        # Fixes to read pas-files from before pastas version 1.5
        # TODO: Deprecate if pas-files < 2.0 are no longer supported
        if data["noisemodel"]["class"] == "NoiseModel":
            data["noisemodel"]["class"] = "ArNoiseModel"
        elif data["noisemodel"]["class"] == "ArmaModel":
            data["noisemodel"]["class"] = "ArmaNoiseModel"
        data["noisemodel"]["model"] = ml
        getattr(ps.noisemodels, data["noisemodel"].pop("class"))(**data["noisemodel"])

    solver_name = None
    for solver_key in ("fit", "solver"):
        if solver_key not in data:
            continue
        if solver_key == "fit":
            # TODO: Deprecate if pas-files < 1.3 are no longer supported
            logger.error(
                "The solver object is stored in the model.solver attribute since Pastas "
                "1.3. Please update your pas-file to the new format by loading and saving "
                "the file with Pastas 1.3."
            )
        solver_name = data[solver_key].pop("class")
        solver_name = "Lmfit" if solver_name == "LmfitSolve" else solver_name
        solver_name = "Emcee" if solver_name == "EmceeSolve" else solver_name

        data[solver_key]["model"] = ml
        getattr(ps.solver, solver_name)(**data[solver_key])

    # Fix old parameter names for One response functions to match the naming convention from Pastas 2.0
    # TODO: Deprecate if pas-files < 2.0 are no longer supported
    for rfunc_one_sm_name in rfunc_one_sm_names:
        if f"{rfunc_one_sm_name}_d" in file_parameters.index:
            logger.warning(
                f"Renaming parameter {rfunc_one_sm_name}_d to {rfunc_one_sm_name}_A to match"
                " the naming convention of the ps.One() response function in Pastas 2.0."
            )
            file_parameters = file_parameters.rename(
                index={f"{rfunc_one_sm_name}_d": f"{rfunc_one_sm_name}_A"}
            )

    # Remove columns that are no longer used by default in the parameters table since 2.0
    if "dist" in file_parameters.columns and solver_name != "EmceeSolve":
        file_parameters = file_parameters.drop(columns=["dist"])

    # Remove stderr column if it is empty, as this column is no longer used by default in the parameters table since 2.0
    if "stderr" in file_parameters.columns and file_parameters["stderr"].isnull().all():
        file_parameters = file_parameters.drop(columns=["stderr"])

    # Merge defaults with file parameters: file values win, defaults fill gaps.
    # Populate the model parameters with the file parameters, keeping defaults for missing parameters
    init_parameters = ml.get_init_parameters()
    ml._parameters = init_parameters.reindex(
        columns=init_parameters.columns.union(file_parameters.columns, sort=False)
    )
    ml._parameters.loc[file_parameters.index, file_parameters.columns] = file_parameters

    # Convert parameters to numeric
    ml._parameters = ml._parameters.infer_objects()

    # When parameter initial values and bounds changed
    # set it as well in the stressmodel, noisemodel
    # and solver instances
    for pname, pdata in ml.parameters.iterrows():
        ml.set_parameter(
            name=pname,
            initial=pdata.at["initial"],
            vary=pdata.at["vary"],
            pmin=pdata.at["pmin"],
            pmax=pdata.at["pmax"],
        )

    if file_version < parse_version("2.0.0"):
        # Transform parameter b of WellModel
        # In Pastas 1.0 it was log_e scaled, in Pastas 2.0 it is log_10 scaled
        wellmodel_names = [
            sm_name
            for sm_name, sm in ml.stressmodels.items()
            if sm._name == "WellModel"
        ]
        if wellmodel_names:
            trans_value = log(10)
            b_names = [f"{sm_name}_b" for sm_name in wellmodel_names]
            scale_cols = [
                col
                for col in ("initial", "pmin", "pmax", "optimal", "stderr")
                if col in ml.parameters.columns
            ]
            scaled_pars = ml.parameters.loc[b_names, scale_cols] / trans_value
            for sm_name in wellmodel_names:
                pname = f"{sm_name}_b"
                ml.set_parameter(name=pname, **scaled_pars.loc[pname].to_dict())
                logger.info(
                    f"The parameter b of the WellModel {sm_name} was transformed from log_e to log_10 scale."
                    " This behavior changed in Pastas 2.0: https://github.com/pastas/pastas/pull/1134."
                )

    return ml


def _load_stressmodel(ts, model):
    # Create and add stress model
    stressmodel = getattr(ps.stressmodels, ts.pop("class"))

    for key in [k for k in ts if k in ("rfunc", "rfunc1", "rfunc2")]:
        rfunc_class = ts[key].pop("class")  # Determine response class
        rfunc_up = ts[key].pop("up", None)  # get up value
        rfunc_gsf = ts[key].pop("gain_scale_factor", None)  # get gain_scale_factor
        rfunc = getattr(ps.rfunc, rfunc_class)(**ts[key])
        rfunc.update_rfunc_settings(up=rfunc_up, gain_scale_factor=rfunc_gsf)
        ts[key] = rfunc

    if "recharge" in ts:
        recharge_class = ts["recharge"].pop("class")
        ts["recharge"] = getattr(ps.recharge, recharge_class)(**ts["recharge"])

    metadata = []
    settings = []

    # Unpack the stress time series
    if "stress" in ts:
        # Only in the case of the wellmodel stresses are a list
        if isinstance(ts["stress"], list):
            for i, stress in enumerate(ts["stress"]):
                series, meta, setting = _unpack_series(stress)
                ts["stress"][i] = series
                metadata.append(meta)
                settings.append(setting)
        else:
            series, meta, setting = _unpack_series(ts["stress"])
            ts["stress"] = series
            metadata.append(meta)
            settings.append(setting)

    if "prec" in ts:
        series, meta, setting = _unpack_series(ts["prec"])
        ts["prec"] = series
        metadata.append(meta)
        settings.append(setting)

    if "evap" in ts:
        series, meta, setting = _unpack_series(ts["evap"])
        ts["evap"] = series
        metadata.append(meta)
        settings.append(setting)

    if "temp" in ts and ts["temp"] is not None:
        series, meta, setting = _unpack_series(ts["temp"])
        ts["temp"] = series
        metadata.append(meta)
        settings.append(setting)

    if metadata:
        ts["metadata"] = metadata if len(metadata) > 1 else metadata[0]
    if settings:
        ts["settings"] = settings if len(settings) > 1 else settings[0]
    if "model" not in ts:
        ts["model"] = model

    sm = stressmodel(**ts)
    return sm


def _unpack_series(data: dict):
    """Unpack series data from a dictionary.

    Parameters
    ----------
    data: dict
        Dictionary defining the TimeSeries

    Returns
    -------
    series, metadata, settings: dict

    """
    series = data["series"]
    metadata = data["metadata"]
    settings = data["settings"]

    return series, metadata, settings


def dump(fname: str, data: dict, **kwargs):
    """Save a pastas-model to a file.

    Parameters
    ----------
    fname: str
        string with the name of the file, including a supported file-extension.
        Currently supported extension are: .pas.
    data: dict
        dictionary with the information to store.
    kwargs:
        extension specific keyword arguments can be provided using kwargs.

    Returns
    -------
    message:
        Message if the file-saving was successful.

    Notes
    -----
    The specific dump-module is automatically chosen based on the provided file
    extension.
    """
    ext = path.splitext(fname)[1]
    dump_mod = import_module("pastas.io" + ext)
    return dump_mod.dump(fname, data, **kwargs)
