"""Module containing the objective function for solvers.

This contains the misfit which calculates the calculate residuals or noise.
"""

from collections.abc import Callable

from pandas import Series

from pastas.typing import ArrayLike, Model


def misfit(
    model: Model,
    p: ArrayLike,
    noise: bool,
    weights: Series | None = None,
    callback: Callable | None = None,
    returnseparate: bool = False,
) -> Series | tuple[Series, Series, Series]:
    """
    Shared objective function for solvers to calculate residuals or noise.

    .. deprecated:: 2.1.0
        The returned value is now a pandas Series, not a numpy Array.

    Parameters
    ----------
    model: object
        The model instance containing residuals and noise methods.
    p: np.ndarray
        Array of parameter values.
    noise: bool
        If True, minimizes the sum of squared noise computed by the NoiseModel.
    weights: pandas.Series, optional
        Weights to scale the residuals or noise.
    callback: Callable, optional
        Function to call after each iteration.
    returnseparate: bool, optional
        If True, returns residuals, noise, and noise weights separately.
        Deprecated since version 2.1.0.

    Returns
    -------
    pandas.Series or tuple[pandas.Series, pandas.Series, pandas.Series]
        The calculated residuals or noise, optionally with separate components.
    """
    # Get the residuals or the noise
    res = model.residuals(p)
    if noise:
        res = model.noise(p=p, res=res) * model._noise_weights(p=p, res=res)

    # Apply weights if provided
    if weights is not None:
        weights = weights.reindex(res.index)
        weights.fillna(1.0, inplace=True)
        res = res.multiply(weights)

    # Call the callback function if provided
    if callback is not None:
        callback(p)

    # Return separate components if requested
    if returnseparate:
        noise_weights = Series(model._noise_weights(p=p, res=res), index=res.index)
        noise_values = model.noise(p=p, res=res)
        return res, noise_values, noise_weights

    return res
