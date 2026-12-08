"""`Loss` base class and the engine that runs every loss.

A loss declares *what* it computes: per-row components (`_rows`) and how to
combine them once aggregated (`_finalize`). The engine (`_run`) owns everything
else: casting, missing values, grouping by `[cutoff, id]`, column naming and
sorting. Reading order:

1. The contract: `Loss`, the objects its hooks receive (`Ctx`, `Agg`,
   `safe_div`) and the scales (`Scale`, `SeasonalNaive`).
2. The engine: `_run` lists the steps, one small function each, in order.
3. Function losses: what `Loss.from_function` builds.
4. Helpers.
"""

from __future__ import annotations

import os
import reprlib
import sys
import warnings
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import partial
from typing import Any, Callable, Mapping, Optional, Sequence

import narwhals.stable.v2 as nw
from narwhals.stable.v2.typing import IntoDataFrame, IntoDataFrameT

_INPUT_KINDS = ("point", "quantile", "quantiles", "interval")


class _Default:
    """Marks a toggle that was not passed, so an explicit None can still win."""

    def __repr__(self) -> str:
        return "default"


_DEFAULT: Any = _Default()


def _check_input_kind(kind: str) -> None:
    if kind not in _INPUT_KINDS:
        raise ValueError(f"input_kind must be one of {_INPUT_KINDS}, got {kind!r}")


# ---------------------------------------------------------------------------
# 1. The contract
# ---------------------------------------------------------------------------


class Loss(ABC):
    """A loss, run by one engine that owns missing values, grouping and naming.

    A complete loss:

    ```python
    class MAE(Loss):
        name = "mae"

        def __call__(
            self, df, models, id_col="unique_id", target_col="y",
            cutoff_col="cutoff", *, skipna=_DEFAULT,
        ):
            return self._call(
                df, models, id_col=id_col, target_col=target_col,
                cutoff_col=cutoff_col, skipna=skipna,
            )

        def _rows(self, y, pred, params):
            return {"value": (y - pred).abs()}

    mae = MAE()
    ```

    Class attributes:
        name: output and metric name, also exposed as `__name__` and `repr`.
        input_kind: predictions the loss reads: `"point"` (one column per
            model), `"quantile"` (`models` maps output name to a column; gets
            `q`), `"quantiles"` (name to a list of columns; gets `quantiles`) or
            `"interval"` (`<model>-lo/hi-<level>` columns; gets `level`).
        revision: the engine pairs each forecast with its revision from the
            next cutoff (needs `cutoff_col` and `time_col`); `_rows` gets
            `(before, update)` predictions.
        needs_train: the loss reads `train_df` (`evaluate` requires it).
        uses_target: False when the target column is not an input.
        agg: `"mean"` or `"sum"`, applied to every component per group.
        scale: a `Scale` joined per group, read as `g.scale` in `_finalize`.
        ratio: the loss divides, so it accepts `zero_division`.
        mask_by_component: a missing prediction masks only the components it
            makes null, not the whole row (`mqloss`: one component per quantile).
            Requires components that propagate null from a missing prediction:
            arithmetic does, comparisons and horizontals that ignore nulls (on
            a mix of null and valid inputs) do not. `g.n_valid` then counts
            rows where any component is valid.

    Hooks (only `_rows` is required):
        `_validate(df, cols, ctx, params)`: raise on bad data before anything runs.
        `_prepare(df, models, ctx, params)`: reshape the frame before the rows
            are computed (after revision pairing).
        `_rows(y, pred, params)`: per-row components as a dict of expressions
            with no aliases, e.g. `{"num": ..., "den": ...}`. `pred` is built
            from `input_kind` (a `(before, update)` pair when `revision`); the
            resolved `zero_division` is in `params["zero_division"]`.
        `_finalize(g, params)`: combine aggregated components (`g["num"]`,
            `g.scale`); the default is `g["value"]`, divided by `g.scale`
            when `scale` is set. Read `zero_division` from
            `g.ctx.zero_division` and divide with `safe_div`.

    `skipna` (bool, default True) and `zero_division` (float or None, default
    None, ratio losses only) can be set in the constructor or per call; the call
    wins. Unset values hold the `_DEFAULT` sentinel (shown as `default`).

    Subclasses write `__call__` with the explicit public signature, `skipna` /
    `zero_division` keyword-only and defaulting to `_DEFAULT`, and a one-line
    body: `return self._call(df, models, id_col=id_col, ..., skipna=skipna)`,
    passing loss parameters (`seasonality`, `q`, ...) as keywords.

    Reuse another loss's logic by subclassing it only when the public `__call__`
    signature is identical; otherwise subclass `Loss` and borrow hooks
    (`_rows = MAE._rows`).
    """

    name: str
    input_kind: str = "point"  # point | quantile | quantiles | interval
    revision: bool = False
    needs_train: bool = False
    uses_target: bool = True
    agg: str = "mean"  # mean | sum
    scale: Optional[Scale] = None
    ratio: bool = False
    mask_by_component: bool = False

    # -- hooks ---------------------------------------------------------------

    def _validate(
        self,
        df: nw.DataFrame,
        cols: dict[str, list[str]],
        ctx: Ctx,
        params: Mapping[str, Any],
    ) -> None:
        """Raise on bad data. `cols` maps each output name to its prediction columns."""

    def _prepare(
        self,
        df: nw.DataFrame,
        models: Any,  # noqa: ARG002
        ctx: Ctx,  # noqa: ARG002
        params: Mapping[str, Any],  # noqa: ARG002
    ) -> nw.DataFrame:
        """Reshape the frame before the rows are computed."""
        return df

    @abstractmethod
    def _rows(
        self, y: nw.Expr, pred: Any, params: Mapping[str, Any]
    ) -> dict[str, nw.Expr]:
        """Per-row components, by name."""

    def _finalize(self, g: Agg, params: Mapping[str, Any]) -> nw.Expr:  # noqa: ARG002
        """The loss value of a group, from its aggregated components."""
        if self.scale is not None:
            return safe_div(g["value"], g.scale, g.ctx.zero_division)
        return g["value"]

    # -- construction and entry points -----------------------------------------

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        _check_input_kind(cls.input_kind)

    def __init__(
        self,
        *,
        skipna: Optional[bool] = _DEFAULT,
        zero_division: Optional[float] = _DEFAULT,
    ):
        _check_toggles(self, skipna, zero_division)
        self.skipna = skipna
        self.zero_division = zero_division
        self.__name__ = self.name

    def __repr__(self) -> str:
        return self.name

    def _call(
        self,
        df,
        models,
        *,
        id_col,
        target_col,
        cutoff_col,
        time_col="ds",
        train_df=None,
        skipna=_DEFAULT,
        zero_division=_DEFAULT,
        **params,
    ):
        """What every `__call__` forwards to: settle the toggles, run the engine.

        `params` are the loss parameters (`seasonality`, `q`, `level`, ...).
        """
        _check_toggles(self, skipna, zero_division)
        ctx = Ctx(
            id_col=id_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            time_col=time_col,
            train_df=train_df,
            skipna=_first_passed(skipna, self.skipna, default=True),
            zero_division=_first_passed(
                zero_division, self.zero_division, default=None
            ),
        )
        return _run(self, df, models, ctx, params)

    @classmethod
    def from_function(
        cls,
        fn: Callable,
        *,
        input_kind: str = "point",
        needs_train: bool = False,
        name: Optional[str] = None,
        pass_cols: Sequence[str] = (),
    ) -> Loss:
        """Wrap a whole-frame metric `fn(df, models, id_col, target_col, ...)`.

        `fn` gets `train_df` when `needs_train`, and `cutoff_col` / `time_col` when
        listed in `pass_cols`; any other keyword (e.g. from a `partial`) is
        forwarded to it. Its output is sorted by `(cutoff, id)`; grouping and
        missing values stay its own job, so `skipna` / `zero_division` do not apply.
        """
        return _FunctionLoss(fn, input_kind, needs_train, name, pass_cols)


@dataclass(frozen=True)
class Ctx:
    """Everything about one call that is not a loss parameter."""

    id_col: str
    target_col: str
    cutoff_col: str
    time_col: str
    train_df: Optional[IntoDataFrame]
    skipna: bool
    zero_division: Optional[float]


class Agg:
    """Aggregated components of one model inside `_finalize`."""

    def __init__(self, prefix: str, ctx: Ctx):
        self._prefix = prefix
        self.ctx = ctx

    def __getitem__(self, name: str) -> nw.Expr:
        return nw.col(f"{self._prefix}{name}")

    @property
    def scale(self) -> nw.Expr:
        return nw.col(_SCALE)

    @property
    def n_valid(self) -> nw.Expr:
        return self[_N_VALID]


def safe_div(num: nw.Expr, den: nw.Expr, zero_division: Optional[float]) -> nw.Expr:
    """`num / den`; a zero `den` gives null, or `zero_division` when set."""
    if zero_division is None:
        return num / nw.when(den != 0).then(den)
    return nw.when(den == 0).then(nw.lit(zero_division)).otherwise(num / den)


class Scale(ABC):
    """Per-group denominator of a scaled loss, read as `g.scale` in `_finalize`."""

    @abstractmethod
    def compute(
        self, df: nw.DataFrame, ctx: Ctx, params: Mapping[str, Any]
    ) -> nw.DataFrame:
        """Group columns of `df` plus a `"scale"` column."""


class SeasonalNaive(Scale):
    """`loss` of the seasonal naive forecast over each training window."""

    def __init__(self, loss: Loss):
        self.loss = loss

    def compute(
        self, df: nw.DataFrame, ctx: Ctx, params: Mapping[str, Any]
    ) -> nw.DataFrame:
        train = _train_windows(df, ctx)
        group_cols = _get_group_cols(df, ctx.id_col, ctx.cutoff_col)
        seasonal_naive = (
            nw.col(ctx.target_col).shift(params["seasonality"]).over(*group_cols)
        )
        train = train.with_columns(seasonal_naive.alias(_LAG))
        # the first `seasonality` rows of each window have no lag: always skip them
        scale = self.loss._call(
            train.select(*group_cols, ctx.target_col, _LAG).to_native(),
            [_LAG],
            id_col=ctx.id_col,
            target_col=ctx.target_col,
            cutoff_col=ctx.cutoff_col,
            time_col=ctx.time_col,
            skipna=True,
        )
        return nw.from_native(scale, eager_only=True).rename({_LAG: "scale"})


class InSampleMean(Scale):
    """Mean of the target over each training window."""

    def compute(
        self,
        df: nw.DataFrame,
        ctx: Ctx,
        params: Mapping[str, Any],  # noqa: ARG002
    ) -> nw.DataFrame:
        train = _train_windows(df, ctx)
        group_cols = _get_group_cols(df, ctx.id_col, ctx.cutoff_col)
        y = nw.col(ctx.target_col).cast(nw.Float64).fill_nan(None)
        train = train.select(*group_cols, y.alias("scale"))
        return train.group_by(*group_cols).agg(nw.col("scale").mean())


class Baseline(Scale):
    """`loss` of the `params["baseline"]` column over each group."""

    def __init__(self, loss: Loss):
        self.loss = loss

    def compute(
        self, df: nw.DataFrame, ctx: Ctx, params: Mapping[str, Any]
    ) -> nw.DataFrame:
        baseline = params["baseline"]
        group_cols = _get_group_cols(df, ctx.id_col, ctx.cutoff_col)
        scale = self.loss._call(
            df.select(*group_cols, ctx.target_col, baseline).to_native(),
            [baseline],
            id_col=ctx.id_col,
            target_col=ctx.target_col,
            cutoff_col=ctx.cutoff_col,
            skipna=True,
        )
        return nw.from_native(scale, eager_only=True).rename({baseline: "scale"})


# ---------------------------------------------------------------------------
# 2. The engine
# ---------------------------------------------------------------------------

# Internal columns share a prefix that cannot collide with user columns. Each
# output gets its own sub-prefix (see `_Output`), holding its components and the
# three bookkeeping columns below.
_INTERNAL = "__ufl_"
_SCALE = f"{_INTERNAL}scale"
_LAG = f"{_INTERNAL}lag"
_INPUT_MISSING = "_miss"  # row flag: an input of the row is missing
_N_VALID = "_n_valid"  # row flag, then per-group count of valid rows
_N_MISSING = "_n_missing"  # row flag, then per-group count of missing rows


@dataclass(frozen=True)
class _Output:
    """One output column and the prediction columns it is computed from."""

    name: str
    pred_cols: list[str]
    prefix: str

    def col(self, part: str) -> str:
        return f"{self.prefix}{part}"


def _run(
    loss: Loss,
    df: IntoDataFrameT,
    models: Any,
    ctx: Ctx,
    params: Mapping[str, Any],
) -> IntoDataFrameT:
    if isinstance(loss, _FunctionLoss):
        return loss._apply(df, models, ctx, params)

    frame = nw.from_native(df, eager_only=True)
    cols = _prediction_cols(loss, models, params)
    outputs = [
        _Output(name, pred_cols, prefix=f"{_INTERNAL}{i}_")
        for i, (name, pred_cols) in enumerate(cols.items())
    ]
    target = [ctx.target_col] if loss.uses_target else []

    frame = _cast_inputs(frame, target, outputs)
    loss._validate(frame, cols, ctx, params)
    revision_keys = None
    if loss.revision:
        frame, revision_keys = _pair_revisions(frame, outputs, target, ctx)
    frame = loss._prepare(frame, models, ctx, params)
    group_cols = _get_group_cols(frame, ctx.id_col, ctx.cutoff_col)

    rows, components = _compute_rows(
        loss, frame, outputs, target, group_cols, ctx, params
    )
    rows = _mask_missing_rows(rows, outputs, components, loss.mask_by_component)
    grouped = _aggregate(rows, loss.agg, outputs, components, group_cols)
    if loss.scale is not None:
        scale = loss.scale.compute(frame, ctx, params).rename({"scale": _SCALE})
        grouped = grouped.join(scale, on=group_cols, how="left")
    result = _finalize_outputs(loss, grouped, outputs, group_cols, ctx, params)

    if revision_keys is not None:
        # the first cutoff of each serie has no revision: bring it back as null
        result = revision_keys.join(result, on=group_cols, how="left")
    result = result.sort(*group_cols)
    return nw.maybe_reset_index(result).to_native()


def _prediction_cols(
    loss: Loss, models: Any, params: Mapping[str, Any]
) -> dict[str, list[str]]:
    kind = loss.input_kind
    if kind == "point":
        return {m: [m] for m in models}
    if kind == "quantile":
        return {k: [v] for k, v in models.items()}
    if kind == "quantiles":
        cols = {k: list(v) for k, v in models.items()}
        if "quantiles" in params:
            n = len(params["quantiles"])
            for model, pred_cols in cols.items():
                if len(pred_cols) != n:
                    raise ValueError(
                        f"Got {n} quantiles, but model {model!r} has "
                        f"{len(pred_cols)} columns: {pred_cols}."
                    )
        return cols
    if kind == "interval":
        lv = params["level"]
        return {m: [f"{m}-lo-{lv}", f"{m}-hi-{lv}"] for m in models}
    raise ValueError(f"Unknown input_kind: {kind}")


def _cast_inputs(
    frame: nw.DataFrame, target: list[str], outputs: list[_Output]
) -> nw.DataFrame:
    inputs = list(target)
    for out in outputs:
        inputs += [c for c in out.pred_cols if c not in inputs]
    schema = frame.schema
    exprs = []
    for c in inputs:
        expr = nw.col(c)
        if not schema[c].is_float():
            expr = expr.cast(nw.Float64)
        exprs.append(expr.fill_nan(None))
    return frame.with_columns(exprs)


def _pair_revisions(
    frame: nw.DataFrame, outputs: list[_Output], target: list[str], ctx: Ctx
) -> tuple[nw.DataFrame, nw.DataFrame]:
    """Pair each forecast with its revision from the next cutoff, for the same date.

    For every prediction column `m`, the pairs hold `m` (the forecast issued at one
    cutoff) and `m_update` (the forecast issued at the next cutoff of the same
    serie), joined on id and time, with the cutoff set to the cutoff of the
    revision. Dates covered by only one cutoff are dropped. Also returns every
    (cutoff, id) in `frame`, to bring back the cutoffs with no revision.
    """
    id_col, time_col, cutoff_col = ctx.id_col, ctx.time_col, ctx.cutoff_col
    if cutoff_col not in frame.columns:
        raise ValueError(
            f"Forecast volatility compares forecasts across cutoffs, but `df` has "
            f"no '{cutoff_col}' column. Pass cross-validation output."
        )
    pred_cols = list(dict.fromkeys(c for out in outputs for c in out.pred_cols))
    cutoffs = (
        frame.select(id_col, cutoff_col)
        .unique()
        .with_columns(
            _fcd=nw.col(cutoff_col).rank(method="dense").over(id_col).cast(nw.Int64)
        )
    )
    frame = frame.join(cutoffs, on=[id_col, cutoff_col])
    _warn_uneven_cutoffs(frame, cutoffs, ctx)
    before = frame.select(id_col, time_col, "_fcd", *target, *pred_cols)
    update = frame.select(
        id_col,
        time_col,
        cutoff_col,
        (nw.col("_fcd") - 1).alias("_fcd"),
        *[nw.col(c).alias(f"{c}_update") for c in pred_cols],
    )
    pairs = before.join(update, on=[id_col, time_col, "_fcd"])
    if pairs.shape[0] == 0:
        raise ValueError(
            "No target date is forecasted from two consecutive cutoffs, so forecast "
            "volatility is undefined. Run cross-validation with more than one window "
            "and a `step_size` smaller than the horizon."
        )
    return pairs, cutoffs.select(cutoff_col, id_col)


def _warn_uneven_cutoffs(frame: nw.DataFrame, cutoffs: nw.DataFrame, ctx: Ctx) -> None:
    """Warn about series with a revision spanning more steps than the usual one.

    A step is the number of forecast periods between consecutive cutoffs of a serie.
    The usual step is the most common one (the smallest on ties), so a window that
    lost a row is not mistaken for the spacing. A single gap in a run where every
    serie shares it cannot be detected.
    """
    id_col, time_col, cutoff_col = ctx.id_col, ctx.time_col, ctx.cutoff_col
    following = cutoffs.select(
        id_col,
        (nw.col("_fcd") - 1).alias("_fcd"),
        nw.col(cutoff_col).alias("_next_cutoff"),
    )
    steps = (
        cutoffs.join(following, on=[id_col, "_fcd"])
        .join(frame.select(id_col, time_col, cutoff_col), on=[id_col, cutoff_col])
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
            stacklevel=_external_stacklevel(),
        )


def _compute_rows(
    loss: Loss,
    frame: nw.DataFrame,
    outputs: list[_Output],
    target: list[str],
    group_cols: list[str],
    ctx: Ctx,
    params: Mapping[str, Any],
) -> tuple[nw.DataFrame, dict[str, list[str]]]:
    y = nw.col(ctx.target_col)
    row_params = {**params, "zero_division": ctx.zero_division}
    exprs = []
    components = {}
    for out in outputs:
        pred = _pred_exprs(loss.input_kind, out.pred_cols)
        inputs = target + ([] if loss.mask_by_component else out.pred_cols)
        if loss.revision:
            update_cols = [f"{c}_update" for c in out.pred_cols]
            pred = (pred, _pred_exprs(loss.input_kind, update_cols))
            inputs += update_cols
        rows = loss._rows(y, pred, row_params)
        components[out.name] = list(rows)
        for component, expr in rows.items():
            exprs.append(expr.alias(out.col(component)))
        input_missing = _any_true([nw.col(c).is_null() for c in inputs])
        exprs.append(input_missing.alias(out.col(_INPUT_MISSING)))
    return frame.select(*group_cols, *exprs), components


def _mask_missing_rows(
    rows: nw.DataFrame,
    outputs: list[_Output],
    components: dict[str, list[str]],
    by_component: bool,
) -> nw.DataFrame:
    schema = rows.schema
    exprs = []
    for out in outputs:
        cols = [out.col(component) for component in components[out.name]]
        values = []
        for c in cols:
            value = nw.col(c)
            if schema[c].is_float():
                value = value.fill_nan(None)
            values.append(value)
        input_missing = nw.col(out.col(_INPUT_MISSING))
        missing = [_any_true([input_missing, v.is_null()]) for v in values]
        if not by_component:
            missing = [_any_true(missing)] * len(values)
        for c, value, miss in zip(cols, values, missing):
            exprs.append(nw.when(~miss).then(value).alias(c))
        # a row is valid if any component is, and missing if any component is
        all_missing = nw.all_horizontal(*missing, ignore_nulls=False)
        exprs.append((~all_missing).cast(nw.Int64).alias(out.col(_N_VALID)))
        exprs.append(_any_true(missing).cast(nw.Int64).alias(out.col(_N_MISSING)))
    return rows.with_columns(exprs)


def _aggregate(
    rows: nw.DataFrame,
    agg: str,
    outputs: list[_Output],
    components: dict[str, list[str]],
    group_cols: list[str],
) -> nw.DataFrame:
    exprs = []
    for out in outputs:
        for component in components[out.name]:
            exprs.append(getattr(nw.col(out.col(component)), agg)())
        exprs.append(nw.col(out.col(_N_VALID)).sum())
        exprs.append(nw.col(out.col(_N_MISSING)).sum())
    return rows.group_by(*group_cols).agg(*exprs)


def _finalize_outputs(
    loss: Loss,
    grouped: nw.DataFrame,
    outputs: list[_Output],
    group_cols: list[str],
    ctx: Ctx,
    params: Mapping[str, Any],
) -> nw.DataFrame:
    exprs = []
    for out in outputs:
        g = Agg(out.prefix, ctx)
        has_value = g.n_valid > 0
        if not ctx.skipna:
            has_value = has_value & (nw.col(out.col(_N_MISSING)) == 0)
        value = loss._finalize(g, params)
        exprs.append(nw.when(has_value).then(value).alias(out.name))
    return grouped.select(*group_cols, *exprs)


# ---------------------------------------------------------------------------
# 3. Function losses
# ---------------------------------------------------------------------------


class _FunctionLoss(Loss):
    """What `Loss.from_function` returns: `fn` runs on the whole frame.

    The engine steps do not apply; `_run` hands the call to `_apply`.
    """

    def __init__(
        self,
        fn: Callable,
        input_kind: str,
        needs_train: bool,
        name: Optional[str],
        pass_cols: Sequence[str],
    ):
        unknown = set(pass_cols) - {"cutoff_col", "time_col"}
        if unknown:
            raise ValueError(
                f"pass_cols accepts 'cutoff_col' and 'time_col', got {sorted(unknown)}"
            )
        _check_input_kind(input_kind)
        if name is None:
            inner = fn
            while isinstance(inner, partial):
                inner = inner.func
            name = getattr(inner, "__name__", None)
            if name is None:
                raise ValueError(f"Cannot infer a name for {fn!r}: pass `name=`.")
        self.fn = fn
        self.name = name
        self.input_kind = input_kind
        self.needs_train = needs_train
        self.pass_cols = tuple(pass_cols)
        super().__init__()

    def __call__(
        self,
        df,
        models,
        id_col="unique_id",
        target_col="y",
        cutoff_col="cutoff",
        time_col="ds",
        train_df=None,
        **params,
    ):
        return self._call(
            df,
            models,
            id_col=id_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            time_col=time_col,
            train_df=train_df,
            **params,
        )

    def _call(  # type: ignore[override]
        self,
        df,
        models,
        *,
        id_col,
        target_col,
        cutoff_col,
        time_col="ds",
        train_df=None,
        **params,
    ):
        # skipna / zero_division are not engine toggles here: they stay in
        # `params` and go to `fn`
        ctx = Ctx(
            id_col=id_col,
            target_col=target_col,
            cutoff_col=cutoff_col,
            time_col=time_col,
            train_df=train_df,
            skipna=True,
            zero_division=None,
        )
        return _run(self, df, models, ctx, params)

    def _rows(self, y, pred, params):  # noqa: ARG002
        raise NotImplementedError("function losses run as a whole frame")

    def _apply(self, df: Any, models: Any, ctx: Ctx, params: Mapping[str, Any]):
        kwargs = {
            **params,
            "df": df,
            "models": models,
            "id_col": ctx.id_col,
            "target_col": ctx.target_col,
        }
        if self.needs_train:
            kwargs["train_df"] = ctx.train_df
        for col in self.pass_cols:  # "cutoff_col" and / or "time_col"
            kwargs[col] = getattr(ctx, col)
        result = nw.from_native(self.fn(**kwargs), eager_only=True)
        keys = [c for c in (ctx.cutoff_col, ctx.id_col) if c in result.columns]
        if keys:
            result = result.sort(*keys)
        return nw.maybe_reset_index(result).to_native()


# ---------------------------------------------------------------------------
# 4. Helpers
# ---------------------------------------------------------------------------


def _external_stacklevel() -> int:
    """`stacklevel` that points a warning at the first frame outside this package."""
    package = os.path.dirname(__file__) + os.sep
    frame = sys._getframe(1)  # the function calling `warnings.warn`
    level = 1
    while frame.f_back is not None and frame.f_code.co_filename.startswith(package):
        frame = frame.f_back
        level += 1
    return level


def _get_group_cols(df: Any, id_col: str, cutoff_col: str) -> list[str]:
    if cutoff_col in df.columns:
        return [cutoff_col, id_col]
    return [id_col]


def _check_toggles(loss: Loss, skipna: Any, zero_division: Any) -> None:
    if zero_division is not _DEFAULT and not loss.ratio:
        raise TypeError(f"{loss.name} does not accept zero_division")
    if skipna is not _DEFAULT and not isinstance(skipna, bool):
        raise TypeError(f"skipna must be a bool, got {skipna!r}")


def _first_passed(call_value: Any, constructor_value: Any, default: Any) -> Any:
    if call_value is not _DEFAULT:
        return call_value
    if constructor_value is not _DEFAULT:
        return constructor_value
    return default


def _pred_exprs(kind: str, cols: list[str]) -> Any:
    exprs = [nw.col(c) for c in cols]
    if kind == "quantiles":
        return exprs
    if kind == "interval":
        return tuple(exprs)  # (lo, hi)
    return exprs[0]


def _any_true(flags: list[nw.Expr]) -> nw.Expr:
    return nw.any_horizontal(*flags, ignore_nulls=False)


def _train_windows(df: nw.DataFrame, ctx: Ctx) -> nw.DataFrame:
    train = nw.from_native(ctx.train_df, eager_only=True)
    df_ids = set(df[ctx.id_col].unique().to_list())
    train_ids = set(train[ctx.id_col].unique().to_list())
    missing = df_ids - train_ids
    if missing:
        raise ValueError(
            f"The following series are missing from the train_df: {reprlib.repr(missing)}"
        )
    group_cols = _get_group_cols(df, ctx.id_col, ctx.cutoff_col)
    if ctx.cutoff_col in group_cols and ctx.cutoff_col not in train.columns:
        # a single train_df for every cutoff: each window ends at its cutoff
        cutoffs = df.select(*group_cols).unique()
        train = train.join(cutoffs, on=ctx.id_col).filter(
            nw.col(ctx.time_col) <= nw.col(ctx.cutoff_col)
        )
    return train.sort(*group_cols, ctx.time_col)
