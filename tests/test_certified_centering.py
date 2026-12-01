"""Default mode's certified centering: routes, fixtures, the acceptance
promise, and the null-residual first lambda.

Expected values come from exact rational arithmetic on the binary64 values,
or from main's standardization replayed here in plain Python floats (the
same IEEE operations in the same order, independent of pybiglasso), never
from pybiglasso's own output.
"""

import math
import warnings
from fractions import Fraction

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import pybiglasso as bl
from pybiglasso import _rust

U = Fraction(1, 2**53)
TAU = Fraction(1e-8)
SCALE_MIN = 1e-6
ORDINARY, RESCALED, ANCHORED, REANCHORED, WARNED, LEGACY, DROPPED, UNCHECKED = range(8)
CERTIFIED = {ORDINARY, RESCALED, ANCHORED, REANCHORED}
SUMS = "their sums are too large for them to be checked"
SPREAD = "their spread is too close to the minimum usable scale"
IMPRECISE = "too far from zero, relative to their spread"


@pytest.fixture
def routes(monkeypatch):
    """Each fit's column routes, as the native solver reports them."""
    seen = []
    native = _rust.fit_path

    def spy(*args, **kwargs):
        result = native(*args, **kwargs)
        seen.append(result["route"].copy())
        return result

    monkeypatch.setattr(_rust, "fit_path", spy)
    return seen


@pytest.fixture
def route_reports(monkeypatch):
    """Report routes, cheap certificates, and how fitted rows were read."""
    seen = []
    native = _rust.fit_path

    def spy(*args, **kwargs):
        result = native(*args, **kwargs)
        seen.append(
            (
                result["route"].copy(),
                result["cheap_ordinary"].copy(),
                result["row_path"],
            )
        )
        return result

    monkeypatch.setattr(_rust, "fit_path", spy)
    return seen


def main_standardize(column, compatible=False):
    """Main's (a3ad641) center, scale and residual mean for one column, in its
    operation order: a serial sum, then the centered sums, then, in default
    mode, #111's one correction and a fresh pass."""
    n = len(column)
    total = 0.0
    for v in column:
        total += v
    center = total / n

    def sums(c):
        squares = deviations = 0.0
        for v in column:
            d = v - c
            squares += d * d
            deviations += d
        return math.sqrt(squares / n), deviations / n

    scale, residual = sums(center)
    material = not (
        not math.isfinite(center)
        or not math.isfinite(scale)
        or scale <= SCALE_MIN
        or abs(residual / scale) <= 1e-6
    )
    if not compatible and material:
        corrected = center + residual
        if math.isfinite(corrected) and corrected != center:
            center = corrected
            scale, residual = sums(center)
    return center, scale, residual


def main_imprecise(center, scale, residual):
    return scale > SCALE_MIN and abs(residual / scale) > 1e-6


def with_noise(column, seed=0):
    """`column` beside an ordinary varying column, so the fit has a feature."""
    rng = np.random.default_rng(seed)
    column = np.asarray(column, dtype=np.float64)
    return np.asfortranarray(
        np.column_stack([column, rng.standard_normal(len(column))])
    )


def fit(X, y, family, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        path = bl.biglasso(X, y, family=family, **kwargs)
    return path, [str(w.message) for w in caught]


def standardized(path, X, j, rows=None):
    """Column j as the kernels standardize it, in binary64."""
    x = np.asarray(X, dtype=np.float64)[:, j]
    if rows is not None:
        x = x[rows]
    h = x - path.center[j]
    if path.anchored[j]:
        h = h - path.center_offset[j]
    return h / path.scale[j]


# Boundary and edge-case fixtures --------------------------------------------

A = float.fromhex("0x1.6a09e667f3bccp+511")
FIXTURE_A = [A, -A] + [2.0**484, -(2.0**484)] * 32
FIXTURE_B = [2.0**33] * 6 + [2.0**33 + 2.0**-19] * 4
FIXTURE_C = [2.0**29] * 3 + [2.0**29 + 18 * math.ulp(2.0**29)] * 7
SIX_ROWS = [2.0**31 + math.ulp(2.0**31) * k for k in (-1, 4, 2, -1, 4, 2)]


@pytest.mark.parametrize("family", ["gaussian", "binomial"])
def test_fixture_a_takes_legacy_with_mains_standardization(family, routes):
    center, scale, residual = main_standardize(FIXTURE_A)
    assert not main_imprecise(center, scale, residual)
    X = with_noise(FIXTURE_A)
    y = np.arange(len(X)) % 2.0
    path, messages = fit(X, y, family, nlambda=3)
    assert routes[-1][0] == LEGACY
    assert (path.center[0], path.scale[0]) == (center, scale)
    assert not path.anchored[0] and path.center_offset[0] == 0
    assert sum(SUMS in m for m in messages) == 1
    assert not any(IMPRECISE in m for m in messages)


@pytest.mark.parametrize("family", ["gaussian", "binomial"])
def test_fixture_b_is_still_fit_by_legacy(family, routes):
    center, scale, residual = main_standardize(FIXTURE_B)
    assert scale > SCALE_MIN and main_imprecise(center, scale, residual)
    # the exact standard deviation is below the cutoff, so an accurate
    # repair would have dropped the only penalized column
    xs = list(map(Fraction, FIXTURE_B))
    mean = sum(xs) / len(xs)
    assert sum((x - mean) ** 2 for x in xs) / len(xs) < Fraction(SCALE_MIN) ** 2
    X = np.asfortranarray(np.asarray(FIXTURE_B)[:, None])
    y = np.arange(len(X)) % 2.0
    path, messages = fit(X, y, family, nlambda=3)
    assert routes[-1][0] == LEGACY
    assert (path.center[0], path.scale[0]) == (center, scale)
    assert sum(SPREAD in m for m in messages) == 1
    assert sum(IMPRECISE in m for m in messages) == 1


@pytest.mark.parametrize("column", [FIXTURE_C, SIX_ROWS], ids=["fixture c", "six rows"])
@pytest.mark.parametrize("family", ["gaussian", "binomial"])
def test_eligibility_follows_mains_final_scale(column, family, routes):
    # #111's recomputation moves the scale across the cutoff: main drops
    # the column, and so must default mode, recording main's final values
    # serial loops: Python's sum() of floats is compensated, unlike main's
    total = 0.0
    for v in column:
        total += v
    c0 = total / len(column)
    squares = 0.0
    for v in column:
        squares += (v - c0) * (v - c0)
    first_scale = math.sqrt(squares / len(column))
    center, scale, _ = main_standardize(column)
    assert first_scale > SCALE_MIN >= scale
    X = with_noise(column)
    y = np.arange(len(X)) % 2.0
    path, _ = fit(X, y, family, nlambda=3)
    assert routes[-1][0] == DROPPED
    assert (path.center[0], path.scale[0]) == (center, scale)
    assert path.coef[[0], :].nnz == 0
    # compatibility mode never corrects, so it keeps the column, as main does
    compatible, _ = fit(X, y, family, nlambda=3, r_compatible=True)
    assert routes[-1][0] == UNCHECKED
    assert (
        compatible.scale[0] == main_standardize(column, compatible=True)[1] > SCALE_MIN
    )


@pytest.mark.parametrize("family", ["gaussian", "binomial"])
def test_an_uncertified_anchor_warns_for_itself(family, routes):
    # [a, -a] alone: the center and offset are exactly 0 and the
    # standardized values cancel exactly, but a^2 is near the top of
    # binary64, so the variance interval is unavailable. The column stays
    # anchored, warned for that, not as an imprecise center.
    X = np.asfortranarray(np.array([[A], [-A]]))
    path, messages = fit(X, np.array([0.0, 1.0]), family, lambdas=[2.0])
    assert routes[-1][0] == WARNED
    assert (path.center[0], path.center_offset[0]) == (0.0, 0.0) and path.anchored[0]
    anchor = [
        m for m in messages if "centered about an anchor without a certificate" in m
    ]
    assert len(anchor) == 1 and "its variance couldn't be enclosed" in anchor[0], (
        messages
    )
    assert "standardized mean" not in anchor[0]
    assert not any(IMPRECISE in m or SUMS in m or SPREAD in m for m in messages), (
        messages
    )


def test_uncertified_anchor_warnings_print_stored_values():
    # A bound just above the target and an interval narrower than six
    # significant digits: the words must not round either inward.
    from pybiglasso.fit import _inconclusive

    assert _inconclusive(1.0004e-8, 1.0000001, 1.0000003, False, False) == (
        "its standardized mean is bounded only by 1.0004e-08 (the stored bound), "
        "and its scale isn't certified against its variance interval "
        "[1.0000001, 1.0000003] (the stored endpoints)"
    )
    nan = math.nan
    assert _inconclusive(nan, nan, nan, False, False) == (
        "its standardized mean couldn't be bounded, and its variance couldn't be enclosed"
    )


def test_uncertified_anchor_warnings_are_grouped_and_capped(routes):
    X = np.asfortranarray(np.tile(np.array([[A], [-A]]), (1, 7)))
    names = [f"f{i}" for i in range(7)]
    _, messages = fit(
        X, np.array([0.0, 1.0]), "gaussian", lambdas=[2.0], feature_names=names
    )
    assert list(routes[-1]) == [WARNED] * 7
    anchor = [
        m for m in messages if "centered about an anchor without a certificate" in m
    ]
    assert len(anchor) == 1, messages
    assert anchor[0].startswith("7 columns of X are centered about an anchor")
    for name in names[:5]:
        assert name in anchor[0]
    for name in names[5:]:
        assert name not in anchor[0]
    assert "and 2 more" in anchor[0]


def test_fixture_d_the_null_score_makes_the_automatic_grid_unrepresentable():
    X = np.asfortranarray(np.array([[2.0**53], [2.0**53], [2.0**53 + 2]]))
    y = np.array([1.0, 0.0, 0.0])
    tiny = 2.0**-1074
    center, scale, _ = main_standardize(X[:, 0])
    assert center == 2.0**53  # #111 rounds back: main scored zero against y
    # the null gradient, exactly, on main's standardized values
    z = [Fraction((v - center) / scale) for v in X[:, 0]]
    p0 = Fraction(1, 3)
    gradient = abs(sum(zi * (Fraction(v) - p0) for zi, v in zip(z, y, strict=True))) / 3
    assert gradient / Fraction(tiny) > Fraction(np.finfo(float).max)
    with pytest.raises(ValueError, match="The automatic lambda grid must be finite"):
        bl.biglasso(
            X,
            y,
            family="binomial",
            alpha=1.0,
            penalty_factor=[tiny],
            lambda_log_scale=False,
        )


# The certified routes' contract ---------------------------------------------


def named_columns():
    rng = np.random.default_rng(20261121)
    n = 400
    k = rng.integers(0, 4, n)
    return {
        "N(0, 1)": rng.standard_normal(n),
        "1e8 + N(0, 1)": 1e8 + rng.standard_normal(n),
        "1e5 + N(0, 1)": 1e5 + rng.standard_normal(n),
        "2^54 + 4k": 2.0**54 + 4.0 * k,
        "alternating 2^50": 2.0**50 + 2.0 * (np.arange(n) % 2),
        "sparse outliers": rng.standard_normal(n)
        + np.where(rng.random(n) < 0.01, 1e12 * rng.choice([-1, 1], n), 0),
        "near SCALE_MIN at 1e3": 1e3 + 1.1e-6 * rng.choice([-1.0, 1.0], n),
        "integers near 2^53": (2.0**53 + rng.integers(-6, 7, n)).astype(np.float64),
    }


def assert_contract(path, X, route, rows=None):
    """Each certified column's standardized mean is within TAU of 0, and its
    scale's square within 1 +- 2 TAU of the variance, exactly."""
    for j in range(X.shape[1]):
        if route[j] not in CERTIFIED:
            continue
        x = np.asarray(X, dtype=np.float64)[:, j]
        x = x if rows is None else x[rows]
        z = standardized(path, X, j, rows)
        assert abs(sum(map(Fraction, z), Fraction(0))) / len(z) <= TAU, j
        xs = list(map(Fraction, x))
        mean = sum(xs, Fraction(0)) / len(xs)
        variance = sum(((v - mean) ** 2 for v in xs), Fraction(0)) / len(xs)
        assert abs(Fraction(path.scale[j]) ** 2 / variance - 1) <= 2 * TAU, j


@pytest.mark.parametrize("rows", ["all", "gather", "mask"])
def test_certified_routes_meet_the_target_exactly(rows, routes):
    columns = named_columns()
    X = np.asfortranarray(np.column_stack(list(columns.values())))
    n = len(X)
    picked = {
        "all": None,
        # repeats force gathering; most of the rows, each once, a mask
        "gather": np.r_[np.arange(0, n, 3), np.arange(0, 40)],
        "mask": np.arange(1, n - 7),
    }[rows]
    y = np.random.default_rng(1).standard_normal(n)
    path, messages = fit(X, y, "gaussian", nlambda=3, row_indices=picked)
    route = routes[-1]
    assert set(route) <= CERTIFIED | {DROPPED}, route
    assert not any(IMPRECISE in m or SUMS in m or SPREAD in m for m in messages)
    assert_contract(path, X, route, picked)
    # The subsets each preserve equal counts of the two alternating values.
    names = list(columns)
    assert route[names.index("alternating 2^50")] == ORDINARY
    assert route[names.index("2^54 + 4k")] in {ANCHORED, REANCHORED}


def test_certified_routes_through_storage(routes):
    pa = pytest.importorskip("pyarrow")
    columns = named_columns()
    X = np.asfortranarray(np.column_stack(list(columns.values())))
    y = np.random.default_rng(2).standard_normal(len(X))
    chunked = pa.table(
        {
            name: pa.chunked_array([X[:7, j], X[7:200, j], X[200:200, j], X[200:, j]])
            for j, name in enumerate(columns)
        }
    )
    reference, _ = fit(X, y, "gaussian", nlambda=3)
    for data in (chunked, np.ascontiguousarray(X)):
        path, _ = fit(data, y, "gaussian", nlambda=3)
        np.testing.assert_array_equal(routes[-1], routes[0])
        for name in (
            "center",
            "center_offset",
            "scale",
            "lambdas",
            "centered_intercept",
        ):
            np.testing.assert_array_equal(getattr(path, name), getattr(reference, name))
        assert (path.coef != reference.coef).nnz == 0
    assert_contract(reference, X, routes[0])


def test_routes_are_independent_of_threads(routes):
    columns = named_columns()
    X = np.asfortranarray(np.column_stack(list(columns.values())))
    y = (np.random.default_rng(3).standard_normal(len(X)) > 0).astype(float)
    fits = [fit(X, y, "binomial", nlambda=4, n_threads=t)[0] for t in (1, 2, 4, 6)]
    for path, route in zip(fits[1:], routes[1:], strict=True):
        np.testing.assert_array_equal(route, routes[0])
        for name in (
            "center",
            "center_offset",
            "scale",
            "lambdas",
            "intercept",
            "deviance",
        ):
            np.testing.assert_array_equal(getattr(path, name), getattr(fits[0], name))
        assert (path.coef != fits[0].coef).nnz == 0


# Acceptance: the same columns used, the same rejections, as main ------------


def main_decision(X):
    """Baseline structural decision for a Gaussian fit: an error message, or
    the set of columns used."""
    columns = [list(map(float, X[:, j])) for j in range(X.shape[1])]
    if any(not math.isfinite(v) for c in columns for v in c):
        return "X must contain only finite values"
    standardized = [main_standardize(c) for c in columns]
    if any(not (math.isfinite(c) and math.isfinite(s)) for c, s, _ in standardized):
        return "X has values too large to standardize safely"
    used = {j for j, (_, s, _) in enumerate(standardized) if s > SCALE_MIN}
    if not used:
        return "X has no varying features after standardization"
    return frozenset(used)


# Score-dependent automatic grid representability can differ from baseline
# (for example, when default mode scores against the null residual).
SCORE_DEPENDENT = "The automatic lambda grid must be finite"

bases = st.sampled_from(
    [
        0.0,
        1.0,
        1e-6,
        3e-7,
        1e3,
        2.0**29,
        2.0**31,
        2.0**33,
        2.0**50,
        2.0**53,
        1e300,
        2.0**511,
    ]
)


@st.composite
def columns(draw):
    base = draw(bases)
    n = draw(st.integers(2, 12))
    ulp = math.ulp(base) if base else 1e-7
    steps = draw(st.lists(st.integers(-40, 40), min_size=n, max_size=n))
    sign = draw(st.sampled_from([1.0, -1.0, None]))
    if sign is None:  # opposite-sign pairs about zero
        return [(base + k * ulp) * (-1) ** i for i, k in enumerate(steps)]
    return [sign * (base + k * ulp) for k in steps]


@settings(max_examples=20, deadline=None)
@given(st.lists(columns(), min_size=1, max_size=3), st.booleans())
def test_acceptance_matches_main(cols, lambdas_given):
    n = min(map(len, cols))
    X = np.asfortranarray(np.column_stack([c[:n] for c in cols]))
    y = np.arange(n, dtype=float)
    expected = main_decision(X)
    kwargs = {"lambdas": [0.1]} if lambdas_given else {"nlambda": 3}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            path = bl.biglasso(X, y, family="gaussian", **kwargs)
    except ValueError as error:
        # exempt only a score-dependent automatic grid on an input that
        # baseline structural decisions would have accepted
        if not lambdas_given and isinstance(expected, frozenset):
            if str(error).startswith(SCORE_DEPENDENT):
                return
        assert isinstance(expected, str), (expected, str(error))
        assert str(error).startswith(expected)
        return
    assert not isinstance(expected, str), expected
    assert {j for j in range(X.shape[1]) if path.scale[j] > SCALE_MIN} == expected


# The null-residual first lambda (binomial, default mode) ---------------------


def null_gradient_data():
    """Far columns that default mode keeps Ordinary, whose standardized mean
    the first center's rounding leaves measurably nonzero (well under TAU),
    so scoring against y and against the null residual differ. Column 2
    repeats column 0: a tie."""
    rng = np.random.default_rng(31)
    n = 2000
    base = rng.standard_normal((n, 2))
    X = np.asfortranarray(
        np.column_stack([3e5 + base[:, 0], 1e5 + base[:, 1], 3e5 + base[:, 0]])
    )
    y = (base[:, 0] + rng.standard_normal(n) > 0.3).astype(float)
    return X, y


def gamma(k):
    return k * U / (1 - k * U)


def first_lambda_target(columns, alpha, factors, residual):
    """max_j |sum z_j r| / n / (alpha pf_j) exactly, on the kernels' z, and
    an allowance for the centered score kernel's rounding: the rounded
    residual, each product, the serial sum and the division (gamma_{n+3}),
    and the rounded null probability."""
    n = len(residual)
    target, allowance = Fraction(0), Fraction(0)
    for z, pf in zip(columns, factors, strict=True):
        score = abs(sum(zi * ri for zi, ri in zip(z, residual, strict=True))) / n
        size = sum(map(abs, z))
        weighted = sum(abs(zi) * abs(ri) for zi, ri in zip(z, residual, strict=True))
        slack = (gamma(n + 3) * (weighted + 2 * U * size) + 2 * U * size) / n
        scale = Fraction(alpha) * Fraction(pf)
        target = max(target, score / scale)
        allowance = max(allowance, slack / scale)
    return target, allowance


def ordinary_score_columns(path, X, *, compatible=False):
    """Replay the ordinary standardization and check it against the fit."""
    columns = []
    for j, x in enumerate(X.T):
        values = x.tolist()
        center, scale, _ = main_standardize(values, compatible=compatible)
        assert (path.center[j], path.scale[j]) == (center, scale)
        assert abs(center) > 100 * scale  # the score uses centered products
        columns.append([Fraction((v - center) / scale) for v in values])
    return columns


# Fails on main: main scores the first lambda against y, which adds ybar
# times each standardized mean; the precondition below checks, exactly,
# that this exceeds the allowance tenfold.
@pytest.mark.parametrize("alpha", [1.0, 0.5])
def test_binomial_lambda_max_is_the_null_gradient(alpha):
    X, y = null_gradient_data()
    factors = [2.0, 1.0, 2.0]
    path, messages = fit(
        X,
        y,
        "binomial",
        alpha=alpha,
        penalty_factor=factors,
        lambda_log_scale=False,
        nlambda=3,
    )
    assert not path.anchored.any() and not messages
    # the columns keep a measurable standardized mean, within the target
    columns = ordinary_score_columns(path, X)
    for z in columns:
        mean = abs(sum(z)) / len(y)
        assert 0 < mean <= TAU
    p0 = Fraction(int(y.sum()), len(y))
    null = [Fraction(v) - p0 for v in y]
    target, allowance = first_lambda_target(columns, alpha, factors, null)
    against_y, _ = first_lambda_target(columns, alpha, factors, list(map(Fraction, y)))
    unweighted, _ = first_lambda_target(columns, alpha, [1.0] * 3, null)
    tolerance = allowance + 4 * U * target
    assert abs(against_y - target) > 10 * tolerance
    assert unweighted - target > 10 * tolerance
    assert abs(Fraction(path.lambdas[0]) - target) <= tolerance


@pytest.mark.parametrize("alpha", [1.0, 0.5])
def test_anchored_binomial_lambda_max_is_the_null_gradient(alpha, routes):
    rng = np.random.default_rng(20261130)
    n = 120
    k = rng.integers(0, 4, size=(n, 2))
    while (k.mean(axis=0) * 4 % 4 == 0).any():
        k = rng.integers(0, 4, size=(n, 2))
    X = np.asfortranarray(2.0**54 + 4.0 * k)
    y = (k[:, 0] + rng.standard_normal(n) > 1.5).astype(float)
    factors = [2.0, 1.0]
    path, messages = fit(
        X,
        y,
        "binomial",
        alpha=alpha,
        penalty_factor=factors,
        lambda_log_scale=False,
        nlambda=3,
    )
    assert path.anchored.all() and not messages
    assert set(routes[-1]) <= {ANCHORED, REANCHORED}
    columns = [list(map(Fraction, standardized(path, X, j))) for j in range(X.shape[1])]
    p0 = Fraction(int(y.sum()), len(y))
    null = [Fraction(v) - p0 for v in y]
    target, allowance = first_lambda_target(columns, alpha, factors, null)
    tolerance = allowance + 4 * U * target
    assert abs(Fraction(path.lambdas[0]) - target) <= tolerance


def test_compatibility_mode_scores_the_first_lambda_against_y():
    X, y = null_gradient_data()
    factors = [1.0, 2.0, 1.0]
    path, _ = fit(
        X,
        y,
        "binomial",
        penalty_factor=factors,
        lambda_log_scale=False,
        nlambda=3,
        r_compatible=True,
    )
    columns = ordinary_score_columns(path, X, compatible=True)
    target, allowance = first_lambda_target(
        columns, 1.0, factors, list(map(Fraction, y))
    )
    assert abs(Fraction(path.lambdas[0]) - target) <= allowance + 4 * U * target


# The comparison grid: every used column cheap Ordinary ------------------------


def grid_cases():
    from support import rcompare

    return rcompare.fast_grid() + rcompare.gaussian_grid()


def test_comparison_grid_columns_are_all_cheap_ordinary(tmp_path, route_reports):
    # Every used column in the comparison grid passes the cheap Ordinary test,
    # so none is reread.
    from support import rcompare

    cases = grid_cases()
    for index, case in enumerate(cases):
        data = rcompare.make_case_data(case, tmp_path / str(index))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bl.biglasso(
                data["X"],
                data["y"],
                family=case.family,
                alpha=case.alpha,
                lambdas=[1e6],
                penalty_factor=data["penalty_factor"],
                row_indices=data["row_indices"],
            )
        route, cheap, _ = route_reports[-1]
        used = route != DROPPED
        assert set(route[used]) == {ORDINARY}, (case, route)
        # a cheap Ordinary column is never reread
        assert cheap[used].all() and not cheap[~used].any(), case
    assert len(route_reports) == len(cases)


# Stationarity on anchored columns, translation and the absorption soak -------

from support.certificates import (  # noqa: E402
    KKT_TOL,
    assert_same_optimum,
    gaussian_subgradient_residual,
    subgradient_residual,
)


@pytest.mark.parametrize("storage", ["full", "arrow_mask", "gather"])
@pytest.mark.parametrize("alpha", [1.0, 0.5])
@pytest.mark.parametrize("family", ["gaussian", "binomial"])
def test_corrected_representable_mean_is_cheap_ordinary(
    family, alpha, storage, route_reports
):
    i = np.arange(64)
    values = (2.0**50 + 2 * (i % 2)).tolist()
    exact = list(map(Fraction, values))
    mean = sum(exact) / len(exact)
    variance = sum((x - mean) ** 2 for x in exact) / len(exact)
    assert (mean, variance) == (2**50 + 1, 1)
    assert main_standardize(values, compatible=True)[0] != mean
    assert main_standardize(values) == (mean, 1, 0)
    z = [x - mean for x in exact]
    response = (
        1.25 + np.asarray(z, dtype=float) / 2 + (i % 4 - 1) / 8
        if family == "gaussian"
        else np.isin(i % 8, [0, 1, 3]).astype(float)
    )
    values_array = np.array(values)
    data = values_array[:, None]
    y = response
    picked = None
    if storage == "arrow_mask":
        pa = pytest.importorskip("pyarrow")
        data = pa.table(
            {"x": pa.chunked_array([values_array[:7], values_array[7:], [0.0] * 8])}
        )
        y = np.r_[response, np.zeros(8)]
        picked = i
    elif storage == "gather":
        data = np.r_[values_array, np.zeros(128)][:, None]
        y = np.r_[response, np.zeros(128)]
        picked = i
    factors = [2.0]
    path, messages = fit(
        data,
        y,
        family,
        alpha=alpha,
        penalty_factor=factors,
        row_indices=picked,
        lambda_log_scale=False,
        nlambda=6,
        eps=1e-14,
    )
    route, cheap, row_path = route_reports[-1]
    assert (
        row_path == {"full": "all", "arrow_mask": "mask", "gather": "gather"}[storage]
    )
    assert list(route) == [ORDINARY] and list(cheap) == [True]
    assert not messages
    assert (path.center[0], path.scale[0]) == (mean, 1)
    assert not path.anchored[0] and path.center_offset[0] == 0
    null_mean = sum(map(Fraction, response)) / len(response)
    null = [Fraction(v) - null_mean for v in response]
    target, _ = first_lambda_target([z], alpha, factors, null)
    # All products, sums and divisions in the first score are exact dyadics.
    assert Fraction(path.lambdas[0]) == target > 0
    assert path.coef.nnz
    Z = np.column_stack([np.ones(len(i)), np.asarray(z, dtype=float)])
    subgradient = (
        gaussian_subgradient_residual if family == "gaussian" else subgradient_residual
    )
    for k, lam in enumerate(path.lambdas):
        theta = [path.centered_intercept[k], path.coef[0, k]]
        residual = subgradient(Z, response, theta, lam, alpha, factors)
        assert np.max(np.abs(residual)) < KKT_TOL, (k, residual)


def anchored_design():
    """Two anchored columns with nonzero offsets (2^54 + 4k has mean
    2^54 + 6 and 2^53 + 2m mean 2^53 + 2 mean(m), neither in binary64), and
    two ordinary dyadic ones."""
    n = 64
    i = np.arange(n)
    k, m = i % 4, (i * 5) % 3
    X = np.asfortranarray(
        np.column_stack(
            [
                2.0**54 + 4.0 * k,
                2.0**53 + 2.0 * m,
                (i % 5 - 2) / 4,
                ((i * 3) % 7 - 3) / 8,
            ]
        )
    )
    return X, k, m, i


def exact_standardized(path, X):
    """Z = [1, (x - mean) / scale], from exact means; theta at that center,
    from the fitted model (exact arithmetic, then rounded once)."""
    columns = [list(map(Fraction, map(float, X[:, j]))) for j in range(X.shape[1])]
    means = [sum(c, Fraction(0)) / len(c) for c in columns]
    Z = np.column_stack(
        [np.ones(len(X))]
        + [
            [float((v - mu) / Fraction(path.scale[j])) for v in c]
            for j, (c, mu) in enumerate(zip(columns, means, strict=True))
        ]
    )

    def theta(k):
        coef = path.coef[:, [k]].toarray().ravel()
        at_mean = Fraction(float(path.centered_intercept[k])) + sum(
            Fraction(float(b))
            * (
                mu
                - Fraction(float(path.center[j]))
                - Fraction(float(path.center_offset[j]))
            )
            for j, (b, mu) in enumerate(zip(coef, means, strict=True))
        )
        slopes = [
            float(Fraction(float(b)) * Fraction(float(path.scale[j])))
            for j, b in enumerate(coef)
        ]
        return np.array([float(at_mean), *slopes])

    return Z, theta


# Fails on main, observed for the Gaussian family: main's one-float centers
# of the anchored columns miss their means, so the intercept and the slopes
# miss their stationarity conditions.
@pytest.mark.parametrize("alpha", [1.0, 0.5])
@pytest.mark.parametrize("family", ["gaussian", "binomial"])
def test_anchored_fits_are_stationary_against_exact_mean_standardization(
    family, alpha, routes
):
    X, k, m, i = anchored_design()
    mean = sum(map(Fraction, X[:, 0])) / len(X)
    assert mean == 2**54 + 6 and Fraction(float(mean)) != mean
    y = (
        k / 2 - m / 4 + (i % 3) / 4
        if family == "gaussian"
        else ((k + (i % 3) >= 3) ^ (i % 7 == 0)).astype(float)
    )
    factors = [0.0, 1.0, 1.0, 2.0]
    path, messages = fit(
        X, y, family, alpha=alpha, penalty_factor=factors, nlambda=6, eps=1e-14
    )
    route = routes[-1]
    assert list(route[:2]) == [ANCHORED, ANCHORED] and not messages, (route, messages)
    assert (path.center_offset[:2] != 0).all()
    assert_contract(path, X, route)
    Z, theta = exact_standardized(path, X)
    later = len(path) - 2
    assert path.coef[:, [later]].nnz >= 2
    for lam_index in (1, later, len(path) - 1):
        residual = (
            gaussian_subgradient_residual
            if family == "gaussian"
            else subgradient_residual
        )(Z, y, theta(lam_index), path.lambdas[lam_index], path.alpha, factors)
        assert np.max(np.abs(residual)) < KKT_TOL, (lam_index, residual)


# Fails on main, observed: main's centers of X and of X - T differ by its
# rounding, so the two paths differ.
@pytest.mark.parametrize("family", ["gaussian", "binomial"])
def test_integer_translation_leaves_the_standardized_problem_unchanged(family, routes):
    # X's first column is 2^54 + 4k, k = i mod 4; X - T with T = 2^54 - 1000
    # is 1000 + 4k, exactly. The mean 2^54 + 6 isn't binary64, but 1006 is:
    # the anchored differences ((x - a) - d) and the ordinary x' - 1006 are
    # the same exact values, with the same scale sqrt(20), and both columns
    # take the centered kernels, so the standardized problems are identical.
    X, k, m, i = anchored_design()
    X = np.asfortranarray(X[:, [0, 2, 3]])
    shifted = X.copy(order="F")
    shifted[:, 0] -= 2.0**54 - 1000
    assert (shifted[:, 0] == 1000 + 4 * k).all()
    y = (
        (k / 2 + (i % 3) / 4)
        if family == "gaussian"
        else ((k >= 2) ^ (i % 7 == 0)).astype(float)
    )
    far, _ = fit(X, y, family, nlambda=5, eps=1e-14)
    near, _ = fit(shifted, y, family, nlambda=5, eps=1e-14)
    assert routes[0][0] == ANCHORED and routes[1][0] == ORDINARY
    assert far.scale[0] == near.scale[0] == math.sqrt(20)
    h_far = (X[:, 0] - far.center[0]) - far.center_offset[0]
    h_near = shifted[:, 0] - near.center[0]
    np.testing.assert_array_equal(h_far, h_near)
    np.testing.assert_array_equal(far.lambdas, near.lambdas)
    if family == "gaussian":
        # the same arithmetic on the same values, step for step
        for name in ("centered_intercept", "iterations", "n_rejected", "deviance"):
            np.testing.assert_array_equal(getattr(far, name), getattr(near, name))
        assert (far.coef != near.coef).nnz == 0
        np.testing.assert_array_equal(
            far.decision_function(X), near.decision_function(shifted)
        )
    else:
        # The binomial updates round differently on the two columns (shift
        # times z on the anchored one, (shift / s) times x' - c' on the
        # other), so the two fits are two approximate solutions of one
        # problem. Both pass its KKT conditions within the cap their eps
        # allows, which bounds their distance; each row's prediction then
        # differs by at most its standardized norm times that distance,
        # plus each fit's forward evaluation bound.
        from test_centered_prediction import exact_centered, forward_bound

        Z, theta_far = exact_standardized(far, X)
        Z_near, theta_near = exact_standardized(near, shifted)
        np.testing.assert_array_equal(Z, Z_near)
        rows = np.linalg.norm(Z, axis=1)
        for k in range(1, len(far)):
            a, b = theta_far(k), theta_near(k)
            _, bound = assert_same_optimum(Z, y, a, b, far.lambdas[k], far.alpha, 1.0)
            # each theta is the exact one rounded once per component; 2u covers
            # that rounding relative to either value
            slack = Fraction(bound) + 2 * U * Fraction(
                np.linalg.norm(a) + np.linalg.norm(b)
            )
            exact = zip(
                exact_centered(far, X, k), exact_centered(near, shifted, k), strict=True
            )
            bounds = zip(
                forward_bound(far, X, k), forward_bound(near, shifted, k), strict=True
            )
            scores = zip(
                far.decision_function(X)[:, k],
                near.decision_function(shifted)[:, k],
                strict=True,
            )
            for row, (ef, en), (bf, bn), (pf, pn) in zip(
                rows, exact, bounds, scores, strict=True
            ):
                gap = (1 + U) * Fraction(row) * slack
                assert abs(ef - en) <= gap, (k, row)
                assert abs(Fraction(pf) - Fraction(pn)) <= gap + bf + bn


@pytest.mark.soak
def test_absorption_at_the_product_target_reaches_rescaled(routes):
    # 2^27, -2^27, then N pairs +-1.99 (2N + 2 rows): every prefix sums
    # exactly to 0, so the first center is 0; the running square sum reaches
    # 2^55 at once, where binary64 values are 8 apart, so each fl(1.99^2)
    # (under 4) is absorbed and main's square sum is exactly 2^55. With
    # N = 10^8 main's squared scale is about 2.2e-8 below the variance,
    # outside the 2e-8 target, so the column must be Rescaled, its
    # compensated scale within the target.
    pairs = 100_000_000
    n = 2 * pairs + 2
    x = np.empty(n)
    x[0], x[1] = 2.0**27, -(2.0**27)
    x[2::2], x[3::2] = 1.99, -1.99
    b = Fraction(1.99)
    variance = (2 * Fraction(2**27) ** 2 + 2 * pairs * b * b) / n
    main_scale = math.sqrt(2.0**55 / n)
    assert abs(Fraction(main_scale) ** 2 / variance - 1) > 2 * TAU
    X = np.asfortranarray(
        np.column_stack([x, np.where(np.arange(n) % 4 < 2, 1.0, -1.0)])
    )
    del x
    path, _ = fit(X, np.zeros(n), "gaussian", lambdas=[1.0])
    assert routes[-1][0] == RESCALED
    assert path.center[0] == 0 and not path.anchored[0]
    assert abs(Fraction(path.scale[0]) ** 2 / variance - 1) <= 2 * TAU
