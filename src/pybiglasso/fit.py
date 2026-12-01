import collections
import logging
import math
import numbers
import warnings

import numpy as np
import scipy.sparse as sps

from ._threads import resolve_threads
from .arrow import _ArrowMatrix, _as_array, _as_arrow_matrix, _response
from .config import settings
from .path import INTERCEPT, BiglassoPath, Scoring

logger = logging.getLogger(__name__)


def _integer(name, value, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    if value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")


def _finite_scalar(name, value):
    if not isinstance(value, numbers.Real) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite real number.")


BigLassoParams = collections.namedtuple(
    "BigLassoParams",
    "alpha lambdas nlambda eps lambda_min lambda_log_scale penalty_factor dfmax max_iter "
    "stop_on_saturation r_compatible",
)

_ValidatedInput = collections.namedtuple(
    "_ValidatedInput",
    "X y row_indices nrow ncol n_threads lambda_min penalty_factor lambdas nlambda "
    "dfmax feature_names named_features",
)


def biglasso(
    X,
    y,
    alpha=1.0,
    family="gaussian",
    nlambda=100,
    lambdas=None,
    eps=1e-7,
    lambda_min=None,
    lambda_log_scale=True,
    penalty_factor=None,
    row_indices=None,
    dfmax=None,
    max_iter=1000,
    feature_names=None,
    stop_on_saturation=True,
    r_compatible=False,
    n_threads="auto",
    _stop=None,
):
    """Fit a lasso or elastic-net binomial or Gaussian regression path.

    Parameters
    ----------
    X : array-like of shape (n_samples, n_features)
        Numeric NumPy array or memory map, preferably in Fortran order, or a
        PyArrow Table or RecordBatch. Columns are read without copying X.
    y : array-like of shape (n_samples,)
        Numeric response. Binomial fits require both 0 and 1 among the rows
        used; Gaussian fits require finite values there.
    alpha : float, default=1.0
        Elastic-net mixing parameter in (0, 1]. One is the lasso; smaller
        values mix L1 and L2 penalties.
    family : {"gaussian", "binomial"}, default="gaussian"
        Gaussian least-squares or binomial logistic regression.
    nlambda : int, default=100
        Number of penalty strengths in an automatically generated path. Must
        be at least two; use ``lambdas=[value]`` for one fit.
    lambdas : array-like, optional
        Explicit nonnegative penalty strengths in decreasing order. When
        supplied, these replace the automatic grid and ``nlambda``.
    eps : float, default=1e-7
        Positive convergence tolerance, corresponding to R biglasso's ``eps``.
    lambda_min : float, optional
        Smallest automatic penalty as a fraction of the largest. The default
        is 0.001 when fitted rows outnumber features and 0.05 otherwise.
    lambda_log_scale : bool, default=True
        Space an automatic grid geometrically when true, linearly when false.
    penalty_factor : array-like of shape (n_features,), optional
        Nonnegative multiplier for each feature's penalty. Zero leaves a
        feature unpenalized; at least one multiplier must be positive.
    row_indices : array-like, optional
        Nonempty integer indices of rows to fit, without copying those rows.
        Predictions and path metadata still refer to the original X.
    dfmax : int, optional
        Stop after a fit exceeds this many nonzero feature coefficients. The
        default, ``n_features + 1``, does not truncate on model size.
    max_iter : int, default=1000
        Maximum coordinate-descent iterations at each penalty strength.
    feature_names : sequence of str, optional
        One name per feature for path metadata and named-column prediction.
        Arrow and dataframe column names are inferred when this is omitted.
    stop_on_saturation : bool, default=True
        For binomial fits, stop when training deviance falls below 1% of null
        deviance, as R biglasso does. False attempts every penalty strength.
    r_compatible : bool, default=False
        Reproduce R biglasso's results for both families. This includes its
        centering sums, logistic elastic-net update and probability cutoff,
        Gaussian residual sum, strict constant-response convergence comparison,
        and loss bookkeeping after an iteration limit. See README.md's
        "Differences from R biglasso" for the full list.
    n_threads : {"auto", None, int}, default="auto"
        Threads used by parallel native reductions. Auto mode uses one thread
        for Arrow, memory-mapped, or small designs and otherwise uses available
        physical cores, capped by ``RAYON_NUM_THREADS``. Explicit positive
        integers override that policy. Results do not depend on thread count.

    Returns
    -------
    BiglassoPath
        Fitted path with ``lambdas``, sparse ``coef``, ``intercept`` and
        ``centered_intercept``, ``deviance``, ``iterations``, ``n_rejected``,
        centering (``center``, ``center_offset``, ``anchored``) and scaling,
        penalty factors, feature names, ``alpha``, ``family``, and
        ``r_compatible``.

    Notes
    -----
    On standardized columns, the binomial objective is ``(1/n) * NLL + lambda
    * sum_j pf_j * (alpha * |b_j| + (1 - alpha)/2 * b_j^2)``. The Gaussian
    objective replaces ``(1/n) * NLL`` with ``RSS/(2n)`` and uses the same
    penalty. The intercept is unpenalized. R biglasso's logistic elastic-net
    update solves a slightly different problem, reproduced by
    ``r_compatible=True``.

    Automatic grids reject designs without varying penalized features. An
    exactly zero largest penalty produces a finite all-zero grid. Default-mode
    deviance is evaluated at the final fitted model.
    """
    # _stop (private, for BiglassoClassifierCV's early stopping): called as
    # _stop(il, lambdas, cols, beta, scoring) after each lambda is fit, with
    # the whole grid, that fit's nonzero coefficients on X's scale, and a
    # Scoring of those columns, to predict as the path will; a true result
    # ends the path there, as dfmax does, but without a warning

    data = _validate_args(
        X,
        y,
        alpha,
        family,
        nlambda,
        lambdas,
        eps,
        lambda_min,
        penalty_factor,
        row_indices,
        dfmax,
        max_iter,
        feature_names,
        n_threads,
    )

    params = BigLassoParams(
        alpha=alpha,
        lambdas=data.lambdas,
        nlambda=data.nlambda,
        eps=eps,
        lambda_min=data.lambda_min,
        lambda_log_scale=lambda_log_scale,
        penalty_factor=data.penalty_factor,
        dfmax=data.dfmax,
        max_iter=max_iter,
        stop_on_saturation=stop_on_saturation,
        r_compatible=r_compatible,
    )
    logger.info(
        "Starting fit. Design matrix size: [%d, %d]  Num λ values: %d",
        data.nrow,
        data.ncol,
        data.nlambda,
    )
    on_lambda = None
    if _stop is not None:
        # by column of X, as a prediction indexes them, filled in as columns
        # become active; a column's standardization is fixed for the fit, so
        # entries written for one lambda stay right for the others
        full_center, full_offset = np.zeros(data.ncol), np.zeros(data.ncol)
        full_anchored = np.zeros(data.ncol, dtype=bool)

        def on_lambda(
            il, lambdas, cols, vals, intercept, center, scale, offset, anchored
        ):
            beta, raw = _unstandardize(vals, intercept, center, scale, offset, anchored)
            full_center[cols] = center
            full_offset[cols] = offset
            full_anchored[cols] = anchored
            scoring = Scoring(
                np.array([raw]),
                np.array([intercept]),
                full_center,
                full_offset,
                full_anchored,
                bool(r_compatible),
            )
            return bool(_stop(il, lambdas, cols, beta, scoring))

    results = _fit_path(
        data.X,
        data.y,
        data.row_indices,
        params,
        data.n_threads,
        on_lambda,
        family,
    )
    return _assemble_path(results, data, alpha, family, r_compatible)


def _validate_args(
    X,
    y,
    alpha,
    family,
    nlambda,
    lambdas,
    eps,
    lambda_min,
    penalty_factor,
    row_indices,
    dfmax,
    max_iter,
    feature_names,
    n_threads,
):
    X = _as_arrow_matrix(X)
    y = _response(y)
    if feature_names is None and hasattr(X, "columns"):
        feature_names = [str(c) for c in X.columns]
    X = _as_array(X)
    mapped = isinstance(X, _ArrowMatrix)
    y = np.asarray(y)

    if (not mapped and X.ndim != 2) or not all(X.shape):
        raise ValueError("X must be a non-empty two-dimensional design matrix.")
    if not mapped and (
        X.dtype.kind not in "biuf" or X.dtype == np.float16 or not X.dtype.isnative
    ):
        raise ValueError(
            "X must have a native real numeric dtype (float32/64 or integer)."
        )
    if not mapped and X.dtype.kind == "f" and X.dtype.itemsize not in (4, 8):
        raise ValueError("Floating-point X must have dtype float32 or float64.")
    if y.ndim != 1 or y.dtype.kind not in "biuf":
        raise ValueError("y must be a one-dimensional numeric response.")
    _finite_scalar("Alpha", alpha)
    _finite_scalar("eps", eps)
    if eps <= 0:
        raise ValueError("eps must be positive.")
    _integer("max_iter", max_iter)
    if lambdas is None and (
        isinstance(nlambda, (bool, np.bool_))
        or not isinstance(nlambda, numbers.Integral)
        or nlambda < 2
    ):
        raise ValueError(
            "nlambda must be at least 2 (an integer); to fit one value, "
            "pass lambdas=[value]."
        )
    if dfmax is not None:
        _integer("dfmax", dfmax, minimum=0)
    if family not in ("binomial", "gaussian"):
        raise NotImplementedError("Supported families are 'binomial' and 'gaussian'.")
    # not np.isfortran, which is False for one column: both C and F order
    if not mapped and not X.flags.f_contiguous:
        warnings.warn(
            "The design matrix is not in Fortran (column-major) order; "
            "this algorithm performs best on Fortran-ordered arrays.",
            stacklevel=3,
        )

    if alpha == 0:
        raise NotImplementedError(
            "Sorry, this implementation does not support zero alpha."
        )
    if not 0 < alpha <= 1:
        raise ValueError(f"Alpha must be in (0, 1]; you gave [{alpha}]")
    if X.shape[0] != len(y):
        raise ValueError(
            f"Number of rows in X [{X.shape[0]}] is different from length of y "
            f"[{len(y)}]."
        )

    if row_indices is not None:
        row_indices = np.asarray(row_indices)
        if (
            row_indices.ndim != 1
            or row_indices.size == 0
            or row_indices.dtype.kind not in "iuf"
            or not np.isfinite(row_indices).all()
            or np.any(row_indices != np.floor(row_indices))
        ):
            raise ValueError(
                "row_indices must be a non-empty one-dimensional sequence of "
                "integer indices."
            )
        if np.any((row_indices < 0) | (row_indices >= X.shape[0])):
            raise ValueError("row_indices has indices outside valid range.")
        row_indices = row_indices.astype(np.intp)

    y_used = y if row_indices is None else y[row_indices]
    if family == "gaussian" and not np.isfinite(y_used).all():
        raise ValueError("Gaussian y must be finite in the rows used for fitting.")
    if family == "binomial" and set(np.unique(y_used)) != {0, 1}:
        raise ValueError(
            "Family `binomial` requires a response with both 0s and 1s; "
            f"got values {set(np.unique(y_used))}."
        )

    nrow = X.shape[0] if row_indices is None else len(row_indices)
    ncol = X.shape[1]
    n_threads = resolve_threads(n_threads, X, nrow)

    if feature_names is not None:
        feature_names = tuple(str(f) for f in feature_names)
        if len(feature_names) != ncol:
            raise ValueError("feature_names must have one entry per column of X.")
        if INTERCEPT in feature_names:
            raise ValueError(f"{INTERCEPT!r} is reserved for the intercept.")

    # Differs from R biglasso: R compares nrow(X) with ncol(X); this
    # compares the rows actually fit, which differ when row_indices is given
    if lambda_min is None:
        lambda_min = 0.001 if nrow > ncol else 0.05
    _finite_scalar("lambda_min", lambda_min)
    if not 0 < lambda_min <= 1:
        raise ValueError("lambda_min must be in (0, 1].")
    lambda_min = max(lambda_min, 1e-6)  # as R does

    if penalty_factor is None:
        penalty_factor = np.ones(ncol)
    else:
        if np.iscomplexobj(penalty_factor):
            raise ValueError("penalty_factor must contain real values.")
        penalty_factor = np.array(penalty_factor, dtype=np.float64)
        if penalty_factor.shape != (ncol,):
            raise ValueError("penalty_factor must have one entry per column of X.")
        if (
            not np.isfinite(penalty_factor).all()
            or np.any(penalty_factor < 0)
            or not np.any(penalty_factor > 0)
        ):
            raise ValueError(
                "penalty_factor must be finite and non-negative, with at least "
                "one positive entry."
            )

    if lambdas is not None:
        if np.iscomplexobj(lambdas):
            raise ValueError("lambdas must contain real values.")
        lambdas = np.array(lambdas, dtype=np.float64)
        if (
            lambdas.ndim != 1
            or lambdas.size == 0
            or not np.isfinite(lambdas).all()
            or np.any(lambdas < 0)
        ):
            raise ValueError(
                "lambdas must be a non-empty one-dimensional sequence of finite "
                "values >= 0."
            )
        if np.any(np.diff(lambdas) > 0):
            raise ValueError("lambdas must be in decreasing order.")
        nlambda = len(lambdas)

    if dfmax is None:
        dfmax = ncol + 1
    named_features = feature_names is not None
    if feature_names is None:
        feature_names = tuple(f"x{index}" for index in range(ncol))

    return _ValidatedInput(
        X=X,
        y=y.astype(np.float64),
        row_indices=row_indices,
        nrow=nrow,
        ncol=ncol,
        n_threads=n_threads,
        lambda_min=lambda_min,
        penalty_factor=penalty_factor,
        lambdas=lambdas,
        nlambda=nlambda,
        dfmax=dfmax,
        feature_names=feature_names,
        named_features=named_features,
    )


def _inconclusive(bound, low, high, mean_ok, variance_ok):
    """Which of an uncertified anchored column's checks failed, in words.

    Bounds and interval endpoints print as their stored binary64 values, in
    the shortest form that reads back to the same value (repr), never
    rounded inward.
    """
    reasons = []
    if not mean_ok:
        reasons.append(
            "its standardized mean couldn't be bounded"
            if math.isnan(bound)
            else f"its standardized mean is bounded only by {bound!r} (the stored bound)"
        )
    if not variance_ok:
        reasons.append(
            "its variance couldn't be enclosed"
            if math.isnan(low)
            else "its scale isn't certified against its variance interval "
            f"[{low!r}, {high!r}] (the stored endpoints)"
        )
    return ", and ".join(reasons) or "a test forced the check to fail"


def _assemble_path(results, data, alpha, family, r_compatible):
    if imprecise := results.pop("imprecise_center", []):
        names = ", ".join(data.feature_names[index] for index in imprecise[:5])
        more = f" and {len(imprecise) - 5} more" if len(imprecise) > 5 else ""
        warnings.warn(
            f"Column(s) {names}{more} of X are too far from zero, relative to their "
            "spread, for float64 to center them precisely, which can make the fit, "
            "its intercept especially, inaccurate. Subtract a reference value, such "
            "as each column's minimum, before fitting.",
            stacklevel=3,
        )

    reasons = {
        "sums": "their sums are too large for them to be checked",
        "spread": "their spread is too close to the minimum usable scale to "
        "standardize with certified centering",
    }
    if inconclusive := results.pop("inconclusive", []):
        if len(inconclusive) == 1:
            j, bound, low, high, mean_ok, variance_ok = inconclusive[0]
            warnings.warn(
                f"Column {data.feature_names[j]} of X is centered about an anchor "
                f"without a certificate: {_inconclusive(bound, low, high, mean_ok, variance_ok)}. "
                "The fit uses that centering, which may not meet the 1e-8 accuracy "
                "targets.",
                stacklevel=3,
            )
        else:
            details = "; ".join(
                f"{data.feature_names[j]} ({_inconclusive(bound, low, high, mean_ok, variance_ok)})"
                for j, bound, low, high, mean_ok, variance_ok in inconclusive[:5]
            )
            more = (
                f"; and {len(inconclusive) - 5} more" if len(inconclusive) > 5 else ""
            )
            warnings.warn(
                f"{len(inconclusive)} columns of X are centered about an anchor "
                f"without a certificate: {details}{more}. "
                "The fit uses that centering, which may not meet the 1e-8 accuracy "
                "targets.",
                stacklevel=3,
            )
    for reason, columns in results.pop("uncertified", {}).items():
        if columns:
            names = ", ".join(data.feature_names[index] for index in columns[:5])
            more = f" and {len(columns) - 5} more" if len(columns) > 5 else ""
            warnings.warn(
                f"Column(s) {names}{more} of X are standardized without the "
                f"certified centering, because {reasons[reason]}.",
                stacklevel=3,
            )

    # Keep the fitted prefix (saturation and dfmax can stop it early), then
    # return coefficients to X's original scale.
    fitted = np.flatnonzero(results["iters"] >= 0)
    col_map, center, scale = results["col_map"], results["center"], results["scale"]
    offset, anchored = results["offset"], results["anchored"]
    centered_intercept = results["intercept"][fitted].copy()
    rows, vals, intercept = [], [], np.empty(len(fitted))
    for output_index, lambda_index in enumerate(fitted):
        cols = col_map[results["coef_rows"][lambda_index]]
        beta, intercept[output_index] = _unstandardize(
            results["coef_vals"][lambda_index],
            centered_intercept[output_index],
            center[cols],
            scale[cols],
            offset[cols],
            anchored[cols],
        )
        rows.append(cols)
        vals.append(beta)
    if unrepresentable := int(np.isnan(intercept).sum()):
        scored = (
            "with r_compatible=True, which predicts with the raw intercept, the "
            "path can't be scored at those lambdas"
            if r_compatible
            else "predict() and score() use the model's centered form and are "
            "unaffected"
        )
        warnings.warn(
            f"The intercept on X's raw scale is not representable as a float64 "
            f"at {unrepresentable} lambda(s), and is NaN there; {scored}.",
            stacklevel=3,
        )
    indptr = np.concatenate([[0], np.cumsum([len(row) for row in rows])])
    coef = sps.csc_array(
        (
            np.concatenate(vals) if vals else np.zeros(0),
            np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64),
            indptr,
        ),
        shape=(data.ncol, len(fitted)),
    )

    return BiglassoPath(
        lambdas=results["lambda_"][fitted],
        intercept=intercept,
        centered_intercept=centered_intercept,
        coef=coef,
        # the solver tracks -log-likelihood, as R does; report true deviance
        deviance=(2.0 if family == "binomial" else 1.0) * results["deviance"][fitted],
        iterations=results["iters"][fitted],
        n_rejected=results["n_reject"][fitted],
        center=center,
        center_offset=offset,
        anchored=anchored,
        scale=scale,
        penalty_factor=data.penalty_factor,
        feature_names=data.feature_names,
        alpha=alpha,
        family=family,
        named_features=data.named_features,
        r_compatible=bool(r_compatible),
    )


def _unstandardize(vals, intercept, center, scale, offset, anchored):
    """Coefficients and intercept on X's scale, from those fit on standardized
    columns with this `center` and `scale` (and `offset`, where `anchored`).

    The intercept is `intercept - S`, S the exactly rounded sum of the
    rounded products center * beta (and offset * beta where anchored), so its
    forward error is at most u |result| + u |S| + sum (u |p| + eta) over the
    exact products p. NaN when it isn't representable: a product or the sum
    overflows, or the final subtraction does.
    """
    from . import _rust

    # A slope or product that underflows keeps its round-to-nearest subnormal
    # value, whatever NumPy's error settings, as with default settings.
    with np.errstate(under="ignore"):
        beta = vals / scale
    # one exactly rounded sum, shared with the browser build; not @ (BLAS
    # picks its summation order by CPU and thread count) and not math.fsum
    # (documented to double-round on some builds). An overflowing product is
    # handled there, as NaN with the fit's warning.
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        products = np.concatenate([center * beta, offset[anchored] * beta[anchored]])
    raw = _rust.exported_intercept(float(intercept), products)
    return beta, math.nan if raw is None else raw


def _fit_path(X, y, row_indices, params, n_threads, on_lambda, family):
    """Run the native solver for a complete regularization path."""
    from . import _rust

    if not isinstance(X, _ArrowMatrix) and not X.flags.aligned:
        # the kernels read X through typed pointers; numpy can build arrays
        # whose elements aren't aligned for their type (offset buffers)
        raise ValueError("X must be aligned to its dtype for the Rust solver.")
    path = _rust.fit_path(
        (X.shape[0], X._columns) if isinstance(X, _ArrowMatrix) else X,
        y,
        None if row_indices is None else row_indices.astype(np.int64),
        float(params.alpha),
        params.lambdas,
        params.nlambda,
        float(params.eps),
        float(params.lambda_min),
        bool(params.lambda_log_scale),
        params.penalty_factor,
        params.dfmax,
        params.max_iter,
        bool(params.stop_on_saturation),
        bool(params.r_compatible),
        n_threads or 0,
        settings.boundscheck,
        on_lambda=on_lambda,
        family=family,
    )
    path.pop("row_path")  # gathered or masked rows; reported for tests
    path.pop("route")  # each column's standardization route; reported for tests
    path.pop("cheap_ordinary")  # Ordinary by the cheap first test; for tests
    events = path.pop("events")
    path["imprecise_center"] = [j for kind, j in events if kind == "imprecise_center"]
    path["uncertified"] = {
        reason: [j for kind, j in events if kind == f"uncertified_{reason}"]
        for reason in ("sums", "spread")
    }
    for kind, il in events:
        if kind == "imprecise_center" or kind.startswith("uncertified_"):
            continue  # column warnings, given with the fit's feature names
        where = f"λ[{il + 1}/{params.nlambda}]"
        message = {
            "prefit_saturated": "Model saturated by the unpenalized columns alone; no path fit.",
            "dfmax": f"Exceeded dfmax={params.dfmax} nonzero coefficients; path truncated at {where}.",
            "saturated": f"Model saturated; path truncated at {where}.",
            "max_iter": f"Failed to converge within max_iter={params.max_iter} iterations at {where}.",
        }[kind]
        warnings.warn(message, stacklevel=3)
    return path
