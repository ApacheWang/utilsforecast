"""Contract every public loss in `utilsforecast.losses.__all__` must meet."""

import inspect
import warnings

import narwhals.stable.v2 as nw
import numpy as np
import pandas as pd
import polars as pl
import pytest

import utilsforecast.losses as ufl

NAMES = [n for n in ufl.__all__ if n != "Loss"]

# positional parameters of each loss on `main`, before the migration to `Loss`:
# name -> {param: repr(default) or None}
MAIN_SIGNATURES = {
    "mae": {"df": None, "models": None, "id_col": "'unique_id'", "target_col": "'y'", "cutoff_col": "'cutoff'"},
    "mse": {"df": None, "models": None, "id_col": "'unique_id'", "target_col": "'y'", "cutoff_col": "'cutoff'"},
    "rmse": {"df": None, "models": None, "id_col": "'unique_id'", "target_col": "'y'", "cutoff_col": "'cutoff'"},
    "bias": {"df": None, "models": None, "id_col": "'unique_id'", "target_col": "'y'", "cutoff_col": "'cutoff'"},
    "cfe": {"df": None, "models": None, "id_col": "'unique_id'", "target_col": "'y'", "cutoff_col": "'cutoff'"},
    "pis": {"df": None, "models": None, "id_col": "'unique_id'", "target_col": "'y'", "cutoff_col": "'cutoff'"},
    "spis": {"df": None, "models": None, "train_df": None, "id_col": "'unique_id'", "target_col": "'y'", "cutoff_col": "'cutoff'", "time_col": "'ds'"},
    "mape": {"df": None, "models": None, "id_col": "'unique_id'", "target_col": "'y'", "cutoff_col": "'cutoff'"},
    "wape": {"df": None, "models": None, "id_col": "'unique_id'", "target_col": "'y'", "cutoff_col": "'cutoff'"},
    "smape": {"df": None, "models": None, "id_col": "'unique_id'", "target_col": "'y'", "cutoff_col": "'cutoff'"},
    "mase": {"df": None, "models": None, "seasonality": None, "train_df": None, "id_col": "'unique_id'", "target_col": "'y'", "cutoff_col": "'cutoff'", "time_col": "'ds'"},
    "rmae": {"df": None, "models": None, "baseline": None, "id_col": "'unique_id'", "target_col": "'y'", "cutoff_col": "'cutoff'"},
    "nd": {"df": None, "models": None, "id_col": "'unique_id'", "target_col": "'y'", "cutoff_col": "'cutoff'"},
    "msse": {"df": None, "models": None, "seasonality": None, "train_df": None, "id_col": "'unique_id'", "target_col": "'y'", "cutoff_col": "'cutoff'", "time_col": "'ds'"},
    "rmsse": {"df": None, "models": None, "seasonality": None, "train_df": None, "id_col": "'unique_id'", "target_col": "'y'", "cutoff_col": "'cutoff'", "time_col": "'ds'"},
    "quantile_loss": {"df": None, "models": None, "q": "0.5", "id_col": "'unique_id'", "target_col": "'y'", "cutoff_col": "'cutoff'"},
    "scaled_quantile_loss": {"df": None, "models": None, "seasonality": None, "train_df": None, "q": "0.5", "id_col": "'unique_id'", "target_col": "'y'", "cutoff_col": "'cutoff'", "time_col": "'ds'"},
    "mqloss": {"df": None, "models": None, "quantiles": None, "id_col": "'unique_id'", "target_col": "'y'", "cutoff_col": "'cutoff'"},
    "scaled_mqloss": {"df": None, "models": None, "quantiles": None, "seasonality": None, "train_df": None, "id_col": "'unique_id'", "target_col": "'y'", "cutoff_col": "'cutoff'", "time_col": "'ds'"},
    "coverage": {"df": None, "models": None, "level": None, "id_col": "'unique_id'", "target_col": "'y'", "cutoff_col": "'cutoff'"},
    "winkler_score": {"df": None, "models": None, "level": None, "id_col": "'unique_id'", "target_col": "'y'", "cutoff_col": "'cutoff'"},
    "calibration": {"df": None, "models": None, "id_col": "'unique_id'", "target_col": "'y'", "cutoff_col": "'cutoff'"},
    "scaled_crps": {"df": None, "models": None, "quantiles": None, "id_col": "'unique_id'", "target_col": "'y'", "cutoff_col": "'cutoff'"},
    "tweedie_deviance": {"df": None, "models": None, "power": "1.5", "id_col": "'unique_id'", "target_col": "'y'", "cutoff_col": "'cutoff'"},
    "linex": {"df": None, "models": None, "id_col": "'unique_id'", "target_col": "'y'", "cutoff_col": "'cutoff'", "a": "1.0"},
    "excess_volatility": {"df": None, "models": None, "quantiles": None, "id_col": "'unique_id'", "time_col": "'ds'", "target_col": "'y'", "cutoff_col": "'cutoff'"},
    "forecast_percentage_change": {"df": None, "models": None, "id_col": "'unique_id'", "time_col": "'ds'", "target_col": "'y'", "cutoff_col": "'cutoff'"},
}  # fmt: skip


def _missing_cutoff(engine):
    """3 series of lengths 20/25/30, 3 cutoffs, h=4, step=2, with NaN y, a NaN
    prediction (null on polars), y=0, a 0/0 row and a constant (zero-scale) serie."""
    rng = np.random.default_rng(0)
    train, cv = [], []
    for uid, n in zip(["a", "b", "c"], [20, 25, 30]):
        y = 10 + rng.random(n) if uid != "c" else np.full(n, 5.0)
        train.append(pd.DataFrame({"unique_id": uid, "ds": np.arange(n), "y": y}))
        for cutoff in (n - 8, n - 6, n - 4):
            ds = np.arange(cutoff + 1, cutoff + 5)
            cv.append(
                pd.DataFrame(
                    {
                        "unique_id": uid,
                        "ds": ds,
                        "cutoff": cutoff,
                        "y": 10 + rng.random(4),
                    }
                )
            )
    train = pd.concat(train, ignore_index=True)
    df = pd.concat(cv, ignore_index=True)
    df["m1"] = df["y"] + rng.normal(size=len(df))
    df["m2"] = df["y"] + rng.normal(size=len(df))
    df.loc[1, "y"] = np.nan
    df.loc[5, "m1"] = np.nan
    df.loc[14, "y"] = 0.0
    df.loc[[20, 21], ["y", "m1", "m2"]] = 0.0
    for m in ("m1", "m2"):
        for lvl, width in ((80, 1.0), (95, 2.0)):
            df[f"{m}-lo-{lvl}"] = df[m] - width
            df[f"{m}-hi-{lvl}"] = df[m] + width
    if engine == "polars":
        df = pl.from_pandas(df, nan_to_null=False).with_columns(
            pl.col("m1").fill_nan(None)
        )
        train = pl.from_pandas(train)
    return df, train


def _call(name, df, train, **kwargs):
    loss = getattr(ufl, name)
    params = inspect.signature(loss.__call__).parameters
    models = ["m1", "m2"]
    if loss.input_kind == "quantile":
        models = {m: f"{m}-lo-80" for m in models}
    elif loss.input_kind == "quantiles":
        models = {m: [f"{m}-lo-80", m, f"{m}-hi-80"] for m in models}
    extra = {
        "train_df": train,
        "seasonality": 2,
        "baseline": "m2",
        "q": 0.1,
        "quantiles": np.array([0.1, 0.5, 0.9]),
        "level": 80,
    }
    kwargs.update({k: v for k, v in extra.items() if k in params})
    if "baseline" in params:
        models = ["m1"]
    if name == "tweedie_deviance":
        # predictions must be strictly positive: drop the 0/0 rows
        df = nw.from_native(df).filter(nw.col("m2") != 0).to_native()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return nw.from_native(loss(df, models, **kwargs))


@pytest.mark.parametrize("name", NAMES)
def test_is_loss_instance(name):
    loss = getattr(ufl, name)
    assert isinstance(loss, ufl.Loss)
    assert loss.__name__ == name


@pytest.mark.parametrize("name", NAMES)
def test_positional_signature_matches_main(name):
    params = inspect.signature(getattr(ufl, name).__call__).parameters
    positional = {
        n: None if p.default is p.empty else repr(p.default)
        for n, p in params.items()
        if p.kind is p.POSITIONAL_OR_KEYWORD
    }
    assert positional == MAIN_SIGNATURES[name]


@pytest.mark.parametrize("name", NAMES)
def test_toggles_are_keyword_only(name):
    loss = getattr(ufl, name)
    params = inspect.signature(loss.__call__).parameters
    assert params["skipna"].kind is inspect.Parameter.KEYWORD_ONLY
    if loss.ratio:
        assert params["zero_division"].kind is inspect.Parameter.KEYWORD_ONLY
    else:
        assert "zero_division" not in params


@pytest.mark.parametrize("engine", ["pandas", "polars"])
@pytest.mark.parametrize("name", NAMES)
def test_output_sorted_by_cutoff_and_id(engine, name):
    df, train = _missing_cutoff(engine)
    res = _call(name, df, train)
    keys = res.select("cutoff", "unique_id")
    assert keys.rows() == keys.sort("cutoff", "unique_id").rows()
    if engine == "pandas":
        assert res.to_native().index.equals(pd.RangeIndex(len(res)))


@pytest.mark.parametrize("name", NAMES)
def test_pandas_equals_polars_on_missing_data(name):
    pd_res = _call(name, *_missing_cutoff("pandas")).to_native()
    pl_res = _call(name, *_missing_cutoff("polars")).to_pandas()
    pd.testing.assert_frame_equal(pd_res, pl_res, check_dtype=False)


@pytest.mark.parametrize("name", NAMES)
def test_skipna_false_takes_effect(name):
    df, train = _missing_cutoff("pandas")
    default = _call(name, df, train).to_native()
    strict = _call(name, df, train, skipna=False).to_native()
    models = [c for c in default.columns if c not in ("unique_id", "cutoff")]
    assert strict[models].isna().sum().sum() > default[models].isna().sum().sum()
