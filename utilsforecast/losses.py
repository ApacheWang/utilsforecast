"""Loss functions for model evaluation."""

__all__ = [
    "Loss",
    "mae",
    "mse",
    "rmse",
    "bias",
    "cfe",
    "pis",
    "spis",
    "mape",
    "wape",
    "smape",
    "mase",
    "rmae",
    "nd",
    "msse",
    "rmsse",
    "quantile_loss",
    "scaled_quantile_loss",
    "mqloss",
    "scaled_mqloss",
    "coverage",
    "winkler_score",
    "calibration",
    "scaled_crps",
    "tweedie_deviance",
    "linex",
    "excess_volatility",
    "forecast_percentage_change",
]

import warnings
from typing import Callable, Dict, List, Optional, Union

import narwhals.stable.v2 as nw
import numpy as np
from narwhals.stable.v2.typing import IntoDataFrameT

from ._loss_base import (
    _DEFAULT,
    Baseline,
    InSampleMean,
    Loss,
    SeasonalNaive,
    _get_group_cols,
    safe_div,
)


def _base_docstring(*args, **kwargs) -> Callable:
    base_docstring = """

    Args:
        df (pandas or polars DataFrame): Input dataframe with id, actual values and predictions.
        models (list of str): Columns that identify the models predictions.
        id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
        target_col (str, optional): Column that contains the target. Defaults to 'y'.
        cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

    Returns:
        pandas or polars DataFrame: dataframe with one row per id and one column per model.
    """

    def docstring_decorator(f: Callable):
        if f.__doc__ is not None:
            f.__doc__ += base_docstring
        return f

    return docstring_decorator(*args, **kwargs)


def _nw_agg_expr(
    df: IntoDataFrameT,
    models: Union[list[str], list[tuple[str, str]]],
    id_col: str,
    cutoff_col: str,
    gen_expr: Callable[[Union[str, tuple[str, str]]], nw.Expr],
    agg: str = "mean",
) -> IntoDataFrameT:
    exprs = [gen_expr(model) for model in models]
    group_cols = _get_group_cols(df=df, id_col=id_col, cutoff_col=cutoff_col)
    return (
        nw.from_native(df)
        .select([*group_cols, *exprs])
        .group_by(*group_cols)
        .agg(getattr(nw.all(), agg)())
        .sort(*group_cols)
        .to_native()
    )


def _create_train_with_cutoffs(
    train_df: IntoDataFrameT,
    df: IntoDataFrameT,
    id_col: str,
    time_col: str,
    cutoff_col: str,
) -> IntoDataFrameT:
    group_cols = _get_group_cols(df=df, id_col=id_col, cutoff_col=cutoff_col)
    train_df = nw.from_native(train_df)

    if cutoff_col in group_cols:
        cutoffs_df = nw.from_native(df).select(*group_cols).unique()
        train_df = train_df.join(cutoffs_df, on=id_col, how="inner").filter(
            nw.col(time_col) <= nw.col(cutoff_col)
        )

    return train_df


def _scale_loss(
    df: IntoDataFrameT,
    models: List[str],
    scales: IntoDataFrameT,
    id_col: str,
    cutoff_col: str,
) -> IntoDataFrameT:
    exprs = [(nw.col(m) / nw.col("scale")).alias(m) for m in models]
    group_cols = _get_group_cols(df=df, id_col=id_col, cutoff_col=cutoff_col)
    return (
        nw.from_native(df)
        .join(nw.from_native(scales), on=group_cols)
        .select([*group_cols, *exprs])
        .to_native()
    )


class MAE(Loss):
    name = "mae"

    @_base_docstring
    def __call__(
        self,
        df: IntoDataFrameT,
        models: List[str],
        id_col: str = "unique_id",
        target_col: str = "y",
        cutoff_col: str = "cutoff",
        *,
        skipna: bool = _DEFAULT,
    ) -> IntoDataFrameT:
        """Mean Absolute Error (MAE)

        MAE measures the relative prediction
        accuracy of a forecasting method by calculating the
        deviation of the prediction and the true
        value at a given time and averages these devations
        over the length of the series."""
        return self._call(
            df,
            models,
            id_col=id_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            skipna=skipna,
        )

    def _rows(self, y, pred, params):  # noqa: ARG002
        return {"value": (y - pred).abs()}


mae = MAE()


class MSE(Loss):
    name = "mse"

    @_base_docstring
    def __call__(
        self,
        df: IntoDataFrameT,
        models: List[str],
        id_col: str = "unique_id",
        target_col: str = "y",
        cutoff_col: str = "cutoff",
        *,
        skipna: bool = _DEFAULT,
    ) -> IntoDataFrameT:
        """Mean Squared Error (MSE)

        MSE measures the relative prediction
        accuracy of a forecasting method by calculating the
        squared deviation of the prediction and the true
        value at a given time, and averages these devations
        over the length of the series."""
        return self._call(
            df,
            models,
            id_col=id_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            skipna=skipna,
        )

    def _rows(self, y, pred, params):  # noqa: ARG002
        return {"value": (y - pred) ** 2}


mse = MSE()


class RMSE(MSE):
    name = "rmse"

    @_base_docstring
    def __call__(
        self,
        df: IntoDataFrameT,
        models: List[str],
        id_col: str = "unique_id",
        target_col: str = "y",
        cutoff_col: str = "cutoff",
        *,
        skipna: bool = _DEFAULT,
    ) -> IntoDataFrameT:
        """Root Mean Squared Error (RMSE)

        RMSE measures the relative prediction
        accuracy of a forecasting method by calculating the squared deviation
        of the prediction and the observed value at a given time and
        averages these devations over the length of the series.
        Finally the RMSE will be in the same scale
        as the original time series so its comparison with other
        series is possible only if they share a common scale.
        RMSE has a direct connection to the L2 norm."""
        return self._call(
            df,
            models,
            id_col=id_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            skipna=skipna,
        )

    def _finalize(self, g, params):  # noqa: ARG002
        return g["value"].sqrt()


rmse = RMSE()


class Bias(Loss):
    name = "bias"

    @_base_docstring
    def __call__(
        self,
        df: IntoDataFrameT,
        models: List[str],
        id_col: str = "unique_id",
        target_col: str = "y",
        cutoff_col: str = "cutoff",
        *,
        skipna: bool = _DEFAULT,
    ) -> IntoDataFrameT:
        """Forecast estimator bias.

        Defined as prediction - actual"""
        return self._call(
            df,
            models,
            id_col=id_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            skipna=skipna,
        )

    def _rows(self, y, pred, params):  # noqa: ARG002
        return {"value": pred - y}


bias = Bias()


class CFE(Loss):
    name = "cfe"
    agg = "sum"

    @_base_docstring
    def __call__(
        self,
        df: IntoDataFrameT,
        models: List[str],
        id_col: str = "unique_id",
        target_col: str = "y",
        cutoff_col: str = "cutoff",
        *,
        skipna: bool = _DEFAULT,
    ) -> IntoDataFrameT:
        """
        Cumulative Forecast Error (CFE)

        Total signed forecast error per series. Positive values mean under forecast; negative mean over forecast.
        """
        return self._call(
            df,
            models,
            id_col=id_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            skipna=skipna,
        )

    def _rows(self, y, pred, params):  # noqa: ARG002
        return {"value": pred - y}


cfe = CFE()


class PIS(Loss):
    name = "pis"
    agg = "sum"

    @_base_docstring
    def __call__(
        self,
        df: IntoDataFrameT,
        models: List[str],
        id_col: str = "unique_id",
        target_col: str = "y",
        cutoff_col: str = "cutoff",
        *,
        skipna: bool = _DEFAULT,
    ) -> IntoDataFrameT:
        """
        Compute the raw Absolute Periods In Stock (PIS) for one or multiple models.

        The PIS metric sums the absolute forecast errors per series without any scaling,
        yielding a scale-dependent measure of bias.
        """
        return self._call(
            df,
            models,
            id_col=id_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            skipna=skipna,
        )

    def _rows(self, y, pred, params):  # noqa: ARG002
        return {"value": (pred - y).abs()}


pis = PIS()


class SPIS(Loss):
    name = "spis"
    agg = "sum"
    _rows = PIS._rows
    needs_train = True
    ratio = True
    scale = InSampleMean()

    def __call__(
        self,
        df: IntoDataFrameT,
        models: List[str],
        train_df: IntoDataFrameT,
        id_col: str = "unique_id",
        target_col: str = "y",
        cutoff_col: str = "cutoff",
        time_col: str = "ds",
        *,
        skipna: bool = _DEFAULT,
        zero_division: Optional[float] = _DEFAULT,
    ) -> IntoDataFrameT:
        """
        Compute the scaled Absolute Periods In Stock (sAPIS) for one or multiple models.

        The sPIS metric scales the sum of absolute forecast errors by the mean in-sample demand,
        yielding a scale-independent bias measure that can be aggregated across series.

        Args:
            df (pandas or polars DataFrame): Input dataframe with id, actuals and predictions.
            models (list of str): Columns that identify the models predictions.
            train_df (pandas or polars DataFrame): Training dataframe with id and actual values. Must be sorted by time.
            id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
            target_col (str, optional): Column that contains the target. Defaults to 'y'.
            cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

        Returns:
            pandas or polars DataFrame: dataframe with one row per id and one column per model.
        """
        return self._call(
            df,
            models,
            id_col=id_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            time_col=time_col,
            train_df=train_df,
            skipna=skipna,
            zero_division=zero_division,
        )


spis = SPIS()


def _zero_to_nan(series):
    return nw.when(series == 0).then(float("nan")).otherwise(series)


class MAPE(Loss):
    name = "mape"
    ratio = True

    @_base_docstring
    def __call__(
        self,
        df: IntoDataFrameT,
        models: List[str],
        id_col: str = "unique_id",
        target_col: str = "y",
        cutoff_col: str = "cutoff",
        *,
        skipna: bool = _DEFAULT,
        zero_division: Optional[float] = _DEFAULT,
    ) -> IntoDataFrameT:
        """Mean Absolute Percentage Error (MAPE)

        MAPE measures the relative prediction
        accuracy of a forecasting method by calculating the percentual deviation
        of the prediction and the observed value at a given time and
        averages these devations over the length of the series.
        The closer to zero an observed value is, the higher penalty MAPE loss
        assigns to the corresponding error."""
        return self._call(
            df,
            models,
            id_col=id_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            skipna=skipna,
            zero_division=zero_division,
        )

    def _rows(self, y, pred, params):
        return {"value": safe_div((y - pred).abs(), y.abs(), params["zero_division"])}


mape = MAPE()


class SMAPE(Loss):
    name = "smape"
    ratio = True

    @_base_docstring
    def __call__(
        self,
        df: IntoDataFrameT,
        models: List[str],
        id_col: str = "unique_id",
        target_col: str = "y",
        cutoff_col: str = "cutoff",
        *,
        skipna: bool = _DEFAULT,
        zero_division: Optional[float] = _DEFAULT,
    ) -> IntoDataFrameT:
        """Symmetric Mean Absolute Percentage Error (SMAPE)

        SMAPE measures the relative prediction
        accuracy of a forecasting method by calculating the relative deviation
        of the prediction and the observed value scaled by the sum of the
        absolute values for the prediction and observed value at a
        given time, then averages these devations over the length
        of the series. This allows the SMAPE to have bounds between
        0% and 100% which is desirable compared to normal MAPE that
        may be undetermined when the target is zero."""
        return self._call(
            df,
            models,
            id_col=id_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            skipna=skipna,
            zero_division=zero_division,
        )

    def _rows(self, y, pred, params):
        den = pred.abs() + y.abs()
        return {"value": safe_div((pred - y).abs(), den, params["zero_division"])}


smape = SMAPE()


class MASE(Loss):
    name = "mase"
    _rows = MAE._rows
    needs_train = True
    ratio = True
    scale = SeasonalNaive(mae)

    def __call__(
        self,
        df: IntoDataFrameT,
        models: List[str],
        seasonality: int,
        train_df: IntoDataFrameT,
        id_col: str = "unique_id",
        target_col: str = "y",
        cutoff_col: str = "cutoff",
        time_col: str = "ds",
        *,
        skipna: bool = _DEFAULT,
        zero_division: Optional[float] = _DEFAULT,
    ) -> IntoDataFrameT:
        """Mean Absolute Scaled Error (MASE)

        MASE measures the relative prediction
        accuracy of a forecasting method by comparinng the mean absolute errors
        of the prediction and the observed value against the mean
        absolute errors of the seasonal naive model.
        The MASE partially composed the Overall Weighted Average (OWA),
        used in the M4 Competition.

        Args:
            df (pandas or polars DataFrame): Input dataframe with id, actuals and predictions.
            models (list of str): Columns that identify the models predictions.
            seasonality (int): Main frequency of the time series;
                Hourly 24, Daily 7, Weekly 52, Monthly 12, Quarterly 4, Yearly 1.
            train_df (pandas or polars DataFrame): Training dataframe with id and actual values. Must be sorted by time.
            id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
            target_col (str, optional): Column that contains the target. Defaults to 'y'.
            cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

        Returns:
            pandas or polars DataFrame: dataframe with one row per id and one column per model.

        References:
            [1] https://robjhyndman.com/papers/mase.pdf
        """
        return self._call(
            df,
            models,
            id_col=id_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            time_col=time_col,
            train_df=train_df,
            skipna=skipna,
            zero_division=zero_division,
            seasonality=seasonality,
        )


mase = MASE()


class RMAE(Loss):
    name = "rmae"
    _rows = MAE._rows
    ratio = True
    scale = Baseline(mae)

    def __call__(
        self,
        df: IntoDataFrameT,
        models: List[str],
        baseline: str,
        id_col: str = "unique_id",
        target_col: str = "y",
        cutoff_col: str = "cutoff",
        *,
        skipna: bool = _DEFAULT,
        zero_division: Optional[float] = _DEFAULT,
    ) -> IntoDataFrameT:
        """Relative Mean Absolute Error (RMAE)

        Calculates the RAME between two sets of forecasts (from two different forecasting methods).
        A number smaller than one implies that the forecast in the
        numerator is better than the forecast in the denominator.

        Args:
            df (pandas or polars DataFrame): Input dataframe with id, times, actuals and predictions.
            models (list of str): Columns that identify the models predictions.
            baseline (str): Column that identifies the baseline model predictions.
            id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
            target_col (str, optional): Column that contains the target. Defaults to 'y'.
            cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

        Returns:
            pandas or polars DataFrame: dataframe with one row per id and one column per model.
        """
        return self._call(
            df,
            models,
            id_col=id_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            skipna=skipna,
            zero_division=zero_division,
            baseline=baseline,
        )

    def _validate(self, df, cols, ctx, params):  # noqa: ARG002
        baseline = df[params["baseline"]]
        nan = baseline.dtype.is_float() and baseline.is_nan().any()
        if baseline.is_null().any() or nan:
            raise ValueError(f"baseline model ({params['baseline']}) contains NaNs.")


rmae = RMAE()


class ND(Loss):
    name = "nd"
    agg = "sum"
    ratio = True

    @_base_docstring
    def __call__(
        self,
        df: IntoDataFrameT,
        models: List[str],
        id_col: str = "unique_id",
        target_col: str = "y",
        cutoff_col: str = "cutoff",
        *,
        skipna: bool = _DEFAULT,
        zero_division: Optional[float] = _DEFAULT,
    ) -> IntoDataFrameT:
        """Normalized Deviation (ND)

        ND measures the relative prediction
        accuracy of a forecasting method by calculating the
        sum of the absolute deviation of the prediction and the true
        value at a given time and dividing it by the sum of the absolute
        value of the ground truth."""
        return self._call(
            df,
            models,
            id_col=id_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            skipna=skipna,
            zero_division=zero_division,
        )

    def _rows(self, y, pred, params):  # noqa: ARG002
        return {"num": (y - pred).abs(), "den": y.abs()}

    def _finalize(self, g, params):  # noqa: ARG002
        return safe_div(g["num"], g["den"], g.ctx.zero_division)


nd = ND()


class WAPE(ND):
    name = "wape"

    @_base_docstring
    def __call__(
        self,
        df: IntoDataFrameT,
        models: List[str],
        id_col: str = "unique_id",
        target_col: str = "y",
        cutoff_col: str = "cutoff",
        *,
        skipna: bool = _DEFAULT,
        zero_division: Optional[float] = _DEFAULT,
    ) -> IntoDataFrameT:
        """Weighted Absolute Percentage Error (WAPE)

        WAPE = sum(|y - ŷ|) / sum(|y|)

        Unlike MAPE, which averages per-point percentage errors, WAPE normalizes
        the total absolute error by the total absolute value of the actuals. This
        makes it robust to zero actuals and gives more weight to higher-volume
        points.

        WAPE is mathematically identical to the Normalized Deviation (`nd`); it is
        also known as wMAPE or the MAD/Mean ratio. It is exposed under the WAPE
        name, the most common name for this metric in business forecasting."""
        return self._call(
            df,
            models,
            id_col=id_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            skipna=skipna,
            zero_division=zero_division,
        )


wape = WAPE()


class MSSE(Loss):
    name = "msse"
    _rows = MSE._rows
    needs_train = True
    ratio = True
    scale = SeasonalNaive(mse)

    def __call__(
        self,
        df: IntoDataFrameT,
        models: List[str],
        seasonality: int,
        train_df: IntoDataFrameT,
        id_col: str = "unique_id",
        target_col: str = "y",
        cutoff_col: str = "cutoff",
        time_col: str = "ds",
        *,
        skipna: bool = _DEFAULT,
        zero_division: Optional[float] = _DEFAULT,
    ) -> IntoDataFrameT:
        """Mean Squared Scaled Error (MSSE)

        MSSE measures the relative prediction
        accuracy of a forecasting method by comparinng the mean squared errors
        of the prediction and the observed value against the mean
        squared errors of the seasonal naive model.

        Args:
            df (pandas or polars DataFrame): Input dataframe with id, actuals and predictions.
            models (list of str): Columns that identify the models predictions.
            seasonality (int): Main frequency of the time series;
                Hourly 24, Daily 7, Weekly 52, Monthly 12, Quarterly 4, Yearly 1.
            train_df (pandas or polars DataFrame): Training dataframe with id and actual values. Must be sorted by time.
            id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
            target_col (str, optional): Column that contains the target. Defaults to 'y'.
            cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

        Returns:
            pandas or polars DataFrame: dataframe with one row per id and one column per model.

        References:
            [1] https://otexts.com/fpp3/accuracy.html
        """
        return self._call(
            df,
            models,
            id_col=id_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            time_col=time_col,
            train_df=train_df,
            skipna=skipna,
            zero_division=zero_division,
            seasonality=seasonality,
        )


msse = MSSE()


class RMSSE(MSSE):
    name = "rmsse"

    def __call__(
        self,
        df: IntoDataFrameT,
        models: List[str],
        seasonality: int,
        train_df: IntoDataFrameT,
        id_col: str = "unique_id",
        target_col: str = "y",
        cutoff_col: str = "cutoff",
        time_col: str = "ds",
        *,
        skipna: bool = _DEFAULT,
        zero_division: Optional[float] = _DEFAULT,
    ) -> IntoDataFrameT:
        """Root Mean Squared Scaled Error (RMSSE)

        MSSE measures the relative prediction
        accuracy of a forecasting method by comparinng the mean squared errors
        of the prediction and the observed value against the mean
        squared errors of the seasonal naive model.

        Args:
            df (pandas or polars DataFrame): Input dataframe with id, actuals and predictions.
            models (list of str): Columns that identify the models predictions.
            seasonality (int): Main frequency of the time series;
                Hourly 24, Daily 7, Weekly 52, Monthly 12, Quarterly 4, Yearly 1.
            train_df (pandas or polars DataFrame): Training dataframe with id and actual values. Must be sorted by time.
            id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
            target_col (str, optional): Column that contains the target. Defaults to 'y'.
            cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

        Returns:
            pandas or polars DataFrame: dataframe with one row per id and one column per model.

        References:
            [1] https://otexts.com/fpp3/accuracy.html
        """
        return self._call(
            df,
            models,
            id_col=id_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            time_col=time_col,
            train_df=train_df,
            skipna=skipna,
            zero_division=zero_division,
            seasonality=seasonality,
        )

    def _finalize(self, g, params):  # noqa: ARG002
        # sqrt the ratio, not the zero_division fill: that is used as-is
        return safe_div(g["value"].sqrt(), g.scale.sqrt(), g.ctx.zero_division)


rmsse = RMSSE()


class QuantileLoss(Loss):
    name = "quantile_loss"
    input_kind = "quantile"

    def __call__(
        self,
        df: IntoDataFrameT,
        models: Dict[str, str],
        q: float = 0.5,
        id_col: str = "unique_id",
        target_col: str = "y",
        cutoff_col: str = "cutoff",
        *,
        skipna: bool = _DEFAULT,
    ) -> IntoDataFrameT:
        """Quantile Loss (QL)

        QL measures the deviation of a quantile forecast.
        By weighting the absolute deviation in a non symmetric way, the
        loss pays more attention to under or over estimation.
        A common value for q is 0.5 for the deviation from the median.

        Args:
            df (pandas or polars DataFrame): Input dataframe with id, times, actuals and predictions.
            models (dict from str to str): Mapping from model name to the model predictions for the specified quantile.
            q (float, optional): Quantile for the predictions' comparison. Defaults to 0.5.
            id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
            target_col (str, optional): Column that contains the target. Defaults to 'y'.
            cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

        Returns:
            pandas or polars DataFrame: dataframe with one row per id and one column per model.
        """
        return self._call(
            df,
            models,
            id_col=id_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            skipna=skipna,
            q=q,
        )

    def _rows(self, y, pred, params):
        return {"value": _pinball_expr(y, pred, params["q"])}


quantile_loss = QuantileLoss()


class ScaledQuantileLoss(Loss):
    name = "scaled_quantile_loss"
    input_kind = "quantile"
    _rows = QuantileLoss._rows
    needs_train = True
    ratio = True
    scale = SeasonalNaive(mae)

    def __call__(
        self,
        df: IntoDataFrameT,
        models: Dict[str, str],
        seasonality: int,
        train_df: IntoDataFrameT,
        q: float = 0.5,
        id_col: str = "unique_id",
        target_col: str = "y",
        cutoff_col: str = "cutoff",
        time_col: str = "ds",
        *,
        skipna: bool = _DEFAULT,
        zero_division: Optional[float] = _DEFAULT,
    ) -> IntoDataFrameT:
        """Scaled Quantile Loss (SQL)

        SQL measures the deviation of a quantile forecast scaled by
        the mean absolute errors of the seasonal naive model.
        By weighting the absolute deviation in a non symmetric way, the
        loss pays more attention to under or over estimation.
        A common value for q is 0.5 for the deviation from the median.
        This was the official measure used in the M5 Uncertainty competition
        with seasonality = 1.

        Args:
            df (pandas or polars DataFrame): Input dataframe with id, times, actuals and predictions.
            models (dict from str to str): Mapping from model name to the model predictions for the specified quantile.
            seasonality (int): Main frequency of the time series;
                Hourly 24, Daily 7, Weekly 52, Monthly 12, Quarterly 4, Yearly 1.
            train_df (pandas or polars DataFrame): Training dataframe with id and actual values. Must be sorted by time.
            q (float, optional): Quantile for the predictions' comparison. Defaults to 0.5.
            id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
            target_col (str, optional): Column that contains the target. Defaults to 'y'.
            cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

        Returns:
            pandas or polars DataFrame: dataframe with one row per id and one column per model.

        References:
            [1] https://www.sciencedirect.com/science/article/pii/S0169207021001722
        """
        return self._call(
            df,
            models,
            id_col=id_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            time_col=time_col,
            train_df=train_df,
            skipna=skipna,
            zero_division=zero_division,
            seasonality=seasonality,
            q=q,
        )


scaled_quantile_loss = ScaledQuantileLoss()


class MQLoss(Loss):
    name = "mqloss"
    input_kind = "quantiles"
    mask_by_component = True

    def __call__(
        self,
        df: IntoDataFrameT,
        models: Dict[str, List[str]],
        quantiles: np.ndarray,
        id_col: str = "unique_id",
        target_col: str = "y",
        cutoff_col: str = "cutoff",
        *,
        skipna: bool = _DEFAULT,
    ) -> IntoDataFrameT:
        """Multi-Quantile loss (MQL)

        MQL calculates the average multi-quantile Loss for
        a given set of quantiles, based on the absolute
        difference between predicted quantiles and observed values.

        The limit behavior of MQL allows to measure the accuracy
        of a full predictive distribution with
        the continuous ranked probability score (CRPS). This can be achieved
        through a numerical integration technique, that discretizes the quantiles
        and treats the CRPS integral with a left Riemann approximation, averaging over
        uniformly distanced quantiles.

        Args:
            df (pandas or polars DataFrame): Input dataframe with id, times, actuals and predictions.
            models (dict from str to list of str): Mapping from model name to the model predictions for each quantile.
            quantiles (numpy array): Quantiles to compare against.
            id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
            target_col (str, optional): Column that contains the target. Defaults to 'y'.
            cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

        Returns:
            pandas or polars DataFrame: dataframe with one row per id and one column per model.

        References:
            [1] https://www.jstor.org/stable/2629907
        """
        return self._call(
            df,
            models,
            id_col=id_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            skipna=skipna,
            quantiles=quantiles,
        )

    def _rows(self, y, pred, params):
        # one component per quantile, each averaged over its own valid rows
        quantiles = np.asarray(params["quantiles"])
        return {
            f"q{i}": _pinball_expr(y, p, q)
            for i, (p, q) in enumerate(zip(pred, quantiles))
        }

    def _finalize(self, g, params):
        return nw.mean_horizontal(
            *(g[f"q{i}"] for i in range(len(params["quantiles"])))
        )


mqloss = MQLoss()


class ScaledMQLoss(Loss):
    name = "scaled_mqloss"
    input_kind = "quantiles"
    mask_by_component = True
    _rows = MQLoss._rows
    needs_train = True
    ratio = True
    scale = SeasonalNaive(mae)

    def __call__(
        self,
        df: IntoDataFrameT,
        models: Dict[str, List[str]],
        quantiles: np.ndarray,
        seasonality: int,
        train_df: IntoDataFrameT,
        id_col: str = "unique_id",
        target_col: str = "y",
        cutoff_col: str = "cutoff",
        time_col: str = "ds",
        *,
        skipna: bool = _DEFAULT,
        zero_division: Optional[float] = _DEFAULT,
    ) -> IntoDataFrameT:
        """Scaled Multi-Quantile loss (SMQL)

        SMQL calculates the average multi-quantile Loss for
        a given set of quantiles, based on the absolute
        difference between predicted quantiles and observed values
        scaled by the mean absolute errors of the seasonal naive model.
        The limit behavior of MQL allows to measure the accuracy
        of a full predictive distribution with
        the continuous ranked probability score (CRPS). This can be achieved
        through a numerical integration technique, that discretizes the quantiles
        and treats the CRPS integral with a left Riemann approximation, averaging over
        uniformly distanced quantiles.
        This was the official measure used in the M5 Uncertainty competition
        with seasonality = 1.

        Args:
            df (pandas or polars DataFrame): Input dataframe with id, times, actuals and predictions.
            models (dict from str to list of str): Mapping from model name to the model predictions for each quantile.
            quantiles (numpy array): Quantiles to compare against.
            seasonality (int): Main frequency of the time series;
                Hourly 24, Daily 7, Weekly 52, Monthly 12, Quarterly 4, Yearly 1.
            train_df (pandas or polars DataFrame): Training dataframe with id and actual values. Must be sorted by time.
            id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
            target_col (str, optional): Column that contains the target. Defaults to 'y'.
            cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

        Returns:
            pandas or polars DataFrame: dataframe with one row per id and one column per model.

        References:
            [1] https://www.sciencedirect.com/science/article/pii/S0169207021001722
        """
        return self._call(
            df,
            models,
            id_col=id_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            time_col=time_col,
            train_df=train_df,
            skipna=skipna,
            zero_division=zero_division,
            quantiles=quantiles,
            seasonality=seasonality,
        )

    def _finalize(self, g, params):
        mean = MQLoss._finalize(self, g, params)
        return safe_div(mean, g.scale, g.ctx.zero_division)


scaled_mqloss = ScaledMQLoss()


class Coverage(Loss):
    name = "coverage"
    input_kind = "interval"

    def __call__(
        self,
        df: IntoDataFrameT,
        models: List[str],
        level: int,
        id_col: str = "unique_id",
        target_col: str = "y",
        cutoff_col: str = "cutoff",
        *,
        skipna: bool = _DEFAULT,
    ) -> IntoDataFrameT:
        """Coverage of y with y_hat_lo and y_hat_hi.

        Args:
            df (pandas or polars DataFrame): Input dataframe with id, times, actuals and predictions.
            models (list of str): Columns that identify the models predictions.
            level (int): Confidence level used for intervals.
            id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
            target_col (str, optional): Column that contains the target. Defaults to 'y'.
            cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

        Returns:
            pandas or polars DataFrame: dataframe with one row per id and one column per model.

        References:
            [1] https://www.jstor.org/stable/2629907
        """
        return self._call(
            df,
            models,
            id_col=id_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            skipna=skipna,
            level=level,
        )

    def _rows(self, y, pred, params):  # noqa: ARG002
        lo, hi = pred
        return {"value": y.is_between(lo, hi).cast(nw.Float64)}


coverage = Coverage()


class WinklerScore(Loss):
    name = "winkler_score"
    input_kind = "interval"

    def __call__(
        self,
        df: IntoDataFrameT,
        models: List[str],
        level: int,
        id_col: str = "unique_id",
        target_col: str = "y",
        cutoff_col: str = "cutoff",
        *,
        skipna: bool = _DEFAULT,
    ) -> IntoDataFrameT:
        """Winkler Score

        The Winkler score evaluates a prediction interval by rewarding narrow
        intervals and penalizing observations that fall outside them. For a
        100(1-alpha)% prediction interval [lo, hi] and an observation y, with
        alpha = 1 - level/100, it is defined as:

        - The interval width (hi - lo), if the observation lies within the interval
          (between lo and hi, inclusive).
        - (hi - lo) + (2/alpha)(lo - y), if the observation lies below the interval.
        - (hi - lo) + (2/alpha)(y - hi), if the observation lies above the interval.

        Lower scores are better. Intervals that are both narrow and well calibrated
        are rewarded, while observations outside the interval incur on a penalty.

        Args:
            df (pandas or polars DataFrame): Input dataframe with id, times, actuals and predictions.
            models (list of str): Columns that identify the models predictions.
            level (int): Confidence level used for intervals. Must satisfy 0 < level < 100.
            id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
            target_col (str, optional): Column that contains the target. Defaults to 'y'.
            cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

        Returns:
            pandas or polars DataFrame: dataframe with one row per id and one column per model.

        References:
            [1] https://otexts.com/fpppy/05-toolbox.html#winkler-score
            [2] Winkler, R. L. (1972). A decision-theoretic approach to interval estimation.
        """
        return self._call(
            df,
            models,
            id_col=id_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            skipna=skipna,
            level=level,
        )

    def _validate(self, df, cols, ctx, params):  # noqa: ARG002
        level = params["level"]
        if level <= 0 or level >= 100:
            raise ValueError(f"`level` must satisfy 0 < level < 100, but got {level}.")

    def _rows(self, y, pred, params):
        lo, hi = pred
        alpha = (100 - params["level"]) / 100
        penalty = (
            nw.when(y < lo)
            .then((2 / alpha) * (lo - y))
            .otherwise(nw.when(y > hi).then((2 / alpha) * (y - hi)).otherwise(0.0))
        )
        return {"value": hi - lo + penalty}


winkler_score = WinklerScore()


class Calibration(Loss):
    name = "calibration"
    input_kind = "quantile"

    def __call__(
        self,
        df: IntoDataFrameT,
        models: Dict[str, str],
        id_col: str = "unique_id",
        target_col: str = "y",
        cutoff_col: str = "cutoff",
        *,
        skipna: bool = _DEFAULT,
    ) -> IntoDataFrameT:
        """
        Fraction of y that is lower than the model's predictions.

        Args:
            df (pandas or polars DataFrame): Input dataframe with id, times, actuals and predictions.
            models (dict from str to str): Mapping from model name to the model predictions.
            id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
            target_col (str, optional): Column that contains the target. Defaults to 'y'.
            cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

        Returns:
            pandas or polars DataFrame: dataframe with one row per id and one column per model.

        References:
            [1] https://www.jstor.org/stable/2629907
        """
        return self._call(
            df,
            models,
            id_col=id_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            skipna=skipna,
        )

    def _rows(self, y, pred, params):  # noqa: ARG002
        return {"value": (y <= pred).cast(nw.Float64)}


calibration = Calibration()


class ScaledCRPS(Loss):
    name = "scaled_crps"
    input_kind = "quantiles"
    agg = "sum"
    ratio = True

    def __call__(
        self,
        df: IntoDataFrameT,
        models: Dict[str, List[str]],
        quantiles: np.ndarray,
        id_col: str = "unique_id",
        target_col: str = "y",
        cutoff_col: str = "cutoff",
        *,
        skipna: bool = _DEFAULT,
        zero_division: Optional[float] = _DEFAULT,
    ) -> IntoDataFrameT:
        """Scaled Continues Ranked Probability Score

        Calculates a scaled variation of the CRPS, as proposed by Rangapuram (2021),
        to measure the accuracy of predicted quantiles `y_hat` compared to the observation `y`.
        This metric averages percentual weighted absolute deviations as
        defined by the quantile losses.

        Args:
            df (pandas or polars DataFrame): Input dataframe with id, times, actuals and predictions.
            models (dict from str to list of str): Mapping from model name to the model predictions for each quantile.
            quantiles (numpy array): Quantiles to compare against.
            id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
            target_col (str, optional): Column that contains the target. Defaults to 'y'.
            cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

        Returns:
            pandas or polars DataFrame: dataframe with one row per id and one column per model.

        References:
            [1] https://proceedings.mlr.press/v139/rangapuram21a.html
        """
        return self._call(
            df,
            models,
            id_col=id_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            skipna=skipna,
            zero_division=zero_division,
            quantiles=quantiles,
        )

    def _rows(self, y, pred, params):
        quantiles = np.asarray(params["quantiles"])
        losses = [_pinball_expr(y, p, q) for p, q in zip(pred, quantiles)]
        return {"ql": nw.mean_horizontal(*losses), "y": y.abs()}

    def _finalize(self, g, params):  # noqa: ARG002
        return safe_div(2 * g["ql"], g["y"], g.ctx.zero_division)


scaled_crps = ScaledCRPS()


class TweedieDeviance(Loss):
    name = "tweedie_deviance"

    def __call__(
        self,
        df: IntoDataFrameT,
        models: List[str],
        power: float = 1.5,
        id_col: str = "unique_id",
        target_col: str = "y",
        cutoff_col: str = "cutoff",
        *,
        skipna: bool = _DEFAULT,
    ) -> IntoDataFrameT:
        """
        Compute the Tweedie deviance loss for one or multiple models, grouped by an identifier.

        Each group's deviance is calculated using the mean_tweedie_deviance function, which
        measures the deviation between actual and predicted values under the Tweedie distribution.

        The `power` parameter defines the specific compound distribution:
          - 1: Poisson
          - (1, 2): Compound Poisson-Gamma
          - 2: Gamma
          - >2: Inverse Gaussian

        Args:
            df (pandas or polars DataFrame): Input dataframe with id, actuals and predictions.
            models (list of str): Columns that identify the models predictions.
            power (float, optional): Tweedie power parameter. Determines the compound distribution. Defaults to 1.5.
            id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
            target_col (str, optional): Column that contains the target. Defaults to 'y'.
            cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

        Returns:
            pandas or polars DataFrame: DataFrame with one row per id and one column per model, containing the mean Tweedie deviance.

        References:
            [1] https://en.wikipedia.org/wiki/Tweedie_distribution

        """
        return self._call(
            df,
            models,
            id_col=id_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            skipna=skipna,
            power=power,
        )

    def _validate(self, df, cols, ctx, params):
        power = params["power"]
        if power < 0:
            raise ValueError("Power must be non-negative.")
        if power >= 2 and (df[ctx.target_col] <= 0).any():
            raise ValueError(
                f"Power {power} requires all target values to be strictly positive."
            )
        if any((df[c] <= 0).any() for pred_cols in cols.values() for c in pred_cols):
            raise ValueError(
                "All predictions must be strictly positive for Tweedie deviance."
            )

    def _rows(self, y, pred, params):
        power = params["power"]
        if power == 0:
            deviance = (y - pred) ** 2
        elif power == 1:
            # y * log(y / mu) is taken as 0 at y == 0, its limit there
            deviance = 2 * (
                nw.when(y > 0).then(y * (y / pred).log()).otherwise(0.0) - y + pred
            )
        elif power == 2:
            ratio = y / pred
            deviance = 2 * (ratio - ratio.log() - 1)
        else:
            # every term of the unit deviance carries the factor of 2
            deviance = 2 * (
                y.clip(0) ** (2 - power) / ((1 - power) * (2 - power))
                + pred ** (2 - power) / (2 - power)
                - y * pred ** (1 - power) / (1 - power)
            )
        return {"value": deviance}


tweedie_deviance = TweedieDeviance()


class Linex(Loss):
    name = "linex"

    @_base_docstring
    def __call__(
        self,
        df: IntoDataFrameT,
        models: List[str],
        id_col: str = "unique_id",
        target_col: str = "y",
        cutoff_col: str = "cutoff",
        a: float = 1.0,
        *,
        skipna: bool = _DEFAULT,
    ) -> IntoDataFrameT:
        """Linex Loss (Linear Exponential)

        The Linex loss penalizes over- and under-forecasting
        asymmetrically depending on the parameter a.

        - If a > 0, under-forecasting ($y > \hat{y}$) is penalized more.
        - If a < 0, over-forecasting ($\hat{y} > y$) is penalized more.
        - a must not be 0.

        Args:
            a (float, optional): Asymmetry parameter. Must be non-zero. Defaults to 1.0.
        """
        return self._call(
            df,
            models,
            id_col=id_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            skipna=skipna,
            a=a,
        )

    def _validate(self, df, cols, ctx, params):  # noqa: ARG002
        if np.isclose(params["a"], 0.0):
            raise ValueError("Parameter a in Linex loss must be non-zero.")

    def _rows(self, y, pred, params):
        error = (y - pred) * params["a"]
        return {"value": error.exp() - error - 1}


linex = Linex()


def _consecutive_forecast_pairs(
    df: IntoDataFrameT,
    models: List[str],
    id_col: str,
    time_col: str,
    target_col: str,
    cutoff_col: str,
) -> tuple[nw.DataFrame, nw.DataFrame]:
    """Pair each forecast with its revision from the next cutoff, for the same date.

    For every model column `m`, the pairs hold `m` (the forecast issued at one cutoff)
    and `m_update` (the forecast issued at the next cutoff of the same serie), joined on
    `id_col` and `time_col`, with `cutoff_col` set to the cutoff of the revision. Dates
    covered by only one cutoff are dropped. Also returns every (id, cutoff) in `df`.
    """
    df = nw.from_native(df)
    if cutoff_col not in df.columns:
        raise ValueError(
            f"Forecast volatility compares forecasts across cutoffs, but `df` has no "
            f"'{cutoff_col}' column. Pass cross-validation output."
        )
    cutoffs = (
        df.select(id_col, cutoff_col)
        .unique()
        .with_columns(
            _fcd=nw.col(cutoff_col).rank(method="dense").over(id_col).cast(nw.Int64)
        )
    )
    df = df.join(cutoffs, on=[id_col, cutoff_col])
    _warn_uneven_cutoffs(df, cutoffs, id_col, time_col, cutoff_col)
    before = df.select(id_col, time_col, "_fcd", target_col, *models)
    update = df.select(
        id_col,
        time_col,
        cutoff_col,
        (nw.col("_fcd") - 1).alias("_fcd"),
        *[nw.col(m).alias(f"{m}_update") for m in models],
    )
    pairs = before.join(update, on=[id_col, time_col, "_fcd"])
    if pairs.shape[0] == 0:
        raise ValueError(
            "No target date is forecasted from two consecutive cutoffs, so forecast "
            "volatility is undefined. Run cross-validation with more than one window "
            "and a `step_size` smaller than the horizon."
        )
    return pairs, cutoffs.select(cutoff_col, id_col)


def _warn_uneven_cutoffs(
    df: nw.DataFrame, cutoffs: nw.DataFrame, id_col: str, time_col: str, cutoff_col: str
) -> None:
    """Warn about series with a revision spanning more steps than the usual one in `df`.

    A step is the number of forecast periods between consecutive cutoffs of a serie.
    The usual step is the most common one (the smallest on ties), so a window that
    lost a row is not mistaken for the spacing. A single gap in a run where every
    serie shares it cannot be detected.
    """
    following = cutoffs.select(
        id_col,
        (nw.col("_fcd") - 1).alias("_fcd"),
        nw.col(cutoff_col).alias("_next_cutoff"),
    )
    steps = (
        cutoffs.join(following, on=[id_col, "_fcd"])
        .join(df.select(id_col, time_col, cutoff_col), on=[id_col, cutoff_col])
        .filter(nw.col(time_col) <= nw.col("_next_cutoff"))
        .group_by(id_col, "_fcd")
        .agg(nw.col(time_col).count().alias("_step"))
    )
    if steps.shape[0] == 0:
        return
    usual = (
        steps["_step"].value_counts().sort("count", "_step", descending=[True, False])
    )["_step"][0]
    gaps = steps.filter(nw.col("_step") > usual).select(id_col).unique().sort(id_col)
    if gaps.shape[0] > 0:
        uneven = gaps[id_col].to_list()
        warnings.warn(
            f"Cutoffs are not evenly spaced for {len(uneven)} series (e.g. "
            f"{uneven[:3]}), so some revisions span more than one step. Each forecast "
            "is compared with the next available cutoff on the dates both forecast.",
            UserWarning,
            stacklevel=7,
        )


def _with_all_cutoffs(
    res: nw.DataFrame, cutoffs: nw.DataFrame, id_col: str, cutoff_col: str
) -> IntoDataFrameT:
    """Give every (id, cutoff) a row, leaving the first cutoff of each serie empty."""
    return (
        cutoffs.join(res, on=[cutoff_col, id_col], how="left")
        .sort(cutoff_col, id_col)
        .to_native()
    )


def _valid(expr: nw.Expr) -> nw.Expr:
    """True where `expr` is neither null nor NaN, since polars keeps NaN as a value."""
    return ~(expr.is_null() | expr.is_nan())


def _pinball_expr(target: nw.Expr, pred: nw.Expr, q: float) -> nw.Expr:
    error = target - pred
    return nw.max_horizontal((q * error).alias("a"), ((q - 1) * error).alias("b"))


class ExcessVolatility(Loss):
    name = "excess_volatility"
    input_kind = "quantiles"
    revision = True
    agg = "sum"

    def __call__(
        self,
        df: IntoDataFrameT,
        models: Dict[str, List[str]],
        quantiles: np.ndarray,
        id_col: str = "unique_id",
        time_col: str = "ds",
        target_col: str = "y",
        cutoff_col: str = "cutoff",
        *,
        skipna: bool = _DEFAULT,
    ) -> IntoDataFrameT:
        """Scaled Excess Volatility (sEV)

        Measures harmful forecast volatility across consecutive cutoffs. When forecast
        windows overlap, the same target date is forecasted from several cutoffs. Each
        revision is charged for how far it moves the forecast (revision cost) and credited
        for the accuracy it buys, so only revisions that move away from the truth, or
        overshoot it, are penalized.

        For a forecast $\\hat{y}_1$ and its revision $\\hat{y}_2$ from the next cutoff:
        $EV = QL(\\hat{y}_2, \\hat{y}_1) - (QL(y, \\hat{y}_1) - QL(y, \\hat{y}_2))$,
        averaged over `quantiles`. Values above 0 mean the revisions cost more than the
        accuracy they bought.

        Each row sums the EV of the revisions made at one cutoff and divides it by a
        per-serie scale, $\\sum |y|$ over the serie's pairs over its number of scored
        cutoffs, so a serie's rows average to its sEV, $\\sum EV / \\sum |y|$. The scale
        uses $|y|$ from all of the serie's scored cutoffs, later ones included, so a single
        row is not a standalone score. A serie whose $\\sum |y|$ is 0 is null. Averaging
        across series weights them equally, unlike the pooled sEV of [1]. A missing
        cutoff is skipped, comparing with the next one on the same dates, with a warning.

        Args:
            df (pandas or polars DataFrame): Cross-validation output with id, times, cutoffs, actuals and predictions.
            models (dict from str to list of str): Mapping from model name to the model predictions for each quantile.
            quantiles (numpy array): Quantiles to compare against.
            id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
            time_col (str, optional): Column that identifies each timestep. Defaults to 'ds'.
            target_col (str, optional): Column that contains the target. Defaults to 'y'.
            cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

        Returns:
            pandas or polars DataFrame: dataframe with one row per id and cutoff and one column per model.
                A row scores the revisions made at that cutoff, so the first cutoff of each serie is null.

        References:
            [1] https://openreview.net/forum?id=dXdycy7WCX
        """
        return self._call(
            df,
            models,
            id_col=id_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            time_col=time_col,
            skipna=skipna,
            quantiles=quantiles,
        )

    def _prepare(self, df, models, ctx, params):  # noqa: ARG002
        cols = list(dict.fromkeys(c for fcsts in models.values() for c in fcsts))
        pairs, _ = _consecutive_forecast_pairs(
            df, cols, ctx.id_col, ctx.time_col, ctx.target_col, ctx.cutoff_col
        )
        return pairs

    def _rows(self, y, pred, params):
        quantiles = np.asarray(params["quantiles"])
        before, update = pred
        ev = sum(
            _pinball_expr(u, b, q) - _pinball_expr(y, b, q) + _pinball_expr(y, u, q)
            for b, u, q in zip(before, update, quantiles)
        ) / len(quantiles)
        return {"ev": ev, "abs_y": y.abs()}

    def _finalize(self, g, params):  # noqa: ARG002
        # sum of |y| over the serie's pairs, split evenly across its scored cutoffs
        id_col = g.ctx.id_col
        n_scored = (g.n_valid > 0).cast(nw.Int64).sum().over(id_col)
        scale = g["abs_y"].sum().over(id_col) / n_scored
        # a serie with no |y| to scale by has no defined sEV
        return safe_div(g["ev"], scale, None)


excess_volatility = ExcessVolatility()


class ForecastPercentageChange(Loss):
    name = "forecast_percentage_change"
    revision = True
    uses_target = False
    ratio = True

    def __call__(
        self,
        df: IntoDataFrameT,
        models: List[str],
        id_col: str = "unique_id",
        time_col: str = "ds",
        target_col: str = "y",
        cutoff_col: str = "cutoff",
        *,
        skipna: bool = _DEFAULT,
        zero_division: Optional[float] = _DEFAULT,
    ) -> IntoDataFrameT:
        """Symmetric Forecast Percentage Change (sFPC)

        Measures the relative change of the forecasts across consecutive cutoffs. When
        forecast windows overlap, the same target date is forecasted from several
        cutoffs. For a forecast $\\hat{y}_1$ and its revision $\\hat{y}_2$ from the next
        cutoff, sFPC averages $200 |\\hat{y}_2 - \\hat{y}_1| / (|\\hat{y}_1| + |\\hat{y}_2|)$
        over the pairs revised at each cutoff. Unlike `excess_volatility`, every revision
        is penalized, even the ones that improve accuracy, so the two are best read
        together. A missing cutoff is skipped, comparing with the next one on the same
        dates, with a warning.

        Each row is the mean over that cutoff's valid pairs, so averaging a serie's rows
        matches the paper's per-serie sFPC only when every cutoff has the same number of
        valid pairs, not when NaNs or missing cutoffs drop some.

        To evaluate a probabilistic forecast pass the median column, since the outer
        quantiles are expected to shift inward as the uncertainty shrinks.

        Args:
            df (pandas or polars DataFrame): Cross-validation output with id, times, cutoffs, actuals and predictions.
            models (list of str): Columns that identify the models predictions.
            id_col (str, optional): Column that identifies each serie. Defaults to 'unique_id'.
            time_col (str, optional): Column that identifies each timestep. Defaults to 'ds'.
            target_col (str, optional): Column that contains the target. Defaults to 'y'.
            cutoff_col (str, optional): Column that identifies the cutoff point for each forecast cross-validation fold. Defaults to 'cutoff'.

        Returns:
            pandas or polars DataFrame: dataframe with one row per id and cutoff and one column per model.
                A row scores the revisions made at that cutoff, so the first cutoff of each serie is null.

        References:
            [1] https://openreview.net/forum?id=dXdycy7WCX
        """
        return self._call(
            df,
            models,
            id_col=id_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            time_col=time_col,
            skipna=skipna,
            zero_division=zero_division,
        )

    def _prepare(self, df, models, ctx, params):  # noqa: ARG002
        pairs, _ = _consecutive_forecast_pairs(
            df, models, ctx.id_col, ctx.time_col, ctx.target_col, ctx.cutoff_col
        )
        return pairs

    def _rows(self, y, pred, params):  # noqa: ARG002
        before, update = pred
        den = update.abs() + before.abs()
        change = 200 * (update - before).abs()
        return {"value": safe_div(change, den, params["zero_division"])}


forecast_percentage_change = ForecastPercentageChange()
