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
SUMS = "their sums are too large for it to be checked"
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


# Fixtures from the proof review ---------------------------------------------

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
    # each far column is certified anchored (named here, not observed)
    names = list(columns)
    for name in ("2^54 + 4k", "alternating 2^50"):
        assert route[names.index(name)] in {ANCHORED, REANCHORED}, name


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


def main_decision(X, lambdas_given):
    """Main's structural decision for a Gaussian fit: an error message, or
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


# The one exemption, by ruling: whether a score-dependent automatic grid is
# representable can differ from main (the null-residual score is one cause).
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
    expected = main_decision(X, lambdas_given)
    kwargs = {"lambdas": [0.1]} if lambdas_given else {"nlambda": 3}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            path = bl.biglasso(X, y, family="gaussian", **kwargs)
    except ValueError as error:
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


def first_lambda_target(path, X, y, alpha, factors, residual):
    """max_j |sum z_j r| / n / (alpha pf_j) exactly, on the kernels' z, and
    an allowance for the centered score kernel's rounding: the rounded
    residual, each product, the serial sum and the division (gamma_{n+3}),
    and the rounded null probability."""
    n = len(y)
    target, allowance = Fraction(0), Fraction(0)
    for j, pf in enumerate(factors):
        z = list(map(Fraction, standardized(path, X, j)))
        score = abs(sum(zi * ri for zi, ri in zip(z, residual, strict=True))) / n
        size = sum(map(abs, z))
        weighted = sum(abs(zi) * abs(ri) for zi, ri in zip(z, residual, strict=True))
        slack = (gamma(n + 3) * (weighted + 2 * U * size) + 2 * U * size) / n
        scale = Fraction(alpha) * Fraction(pf)
        target = max(target, score / scale)
        allowance = max(allowance, slack / scale)
    return target, allowance


# Fails on main: main scores the first lambda against y, which adds ybar
# times each standardized mean; the precondition below checks, exactly,
# that this exceeds the allowance tenfold.
@pytest.mark.parametrize("alpha", [1.0, 0.5])
def test_binomial_lambda_max_is_the_null_gradient(alpha):
    X, y = null_gradient_data()
    factors = [1.0, 2.0, 1.0]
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
    for j in range(3):
        mean = abs(sum(map(Fraction, standardized(path, X, j)))) / len(y)
        assert 0 < mean <= TAU
    p0 = Fraction(int(y.sum()), len(y))
    null = [Fraction(v) - p0 for v in y]
    target, allowance = first_lambda_target(path, X, y, alpha, factors, null)
    against_y, _ = first_lambda_target(
        path, X, y, alpha, factors, list(map(Fraction, y))
    )
    tolerance = allowance + 4 * U * target
    assert abs(against_y - target) > 10 * tolerance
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
    target, allowance = first_lambda_target(
        path, X, y, 1.0, factors, list(map(Fraction, y))
    )
    assert abs(Fraction(path.lambdas[0]) - target) <= allowance + 4 * U * target


# The comparison grid: every used column cheap Ordinary ------------------------


def grid_cases():
    from support import rcompare

    return rcompare.fast_grid() + rcompare.gaussian_grid()


def test_comparison_grid_columns_are_all_cheap_ordinary(tmp_path, monkeypatch):
    # The proof review replayed this grid's inputs independently: every
    # used column passes the cheap Ordinary test, so none is reread.
    from support import rcompare

    seen = []
    native = _rust.fit_path

    def spy(*args, **kwargs):
        result = native(*args, **kwargs)
        seen.append((result["route"].copy(), result["cheap_ordinary"].copy()))
        return result

    monkeypatch.setattr(_rust, "fit_path", spy)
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
        route, cheap = seen[-1]
        used = route != DROPPED
        assert set(route[used]) == {ORDINARY}, (case, route)
        # a cheap Ordinary column is never reread
        assert cheap[used].all() and not cheap[~used].any(), case
    assert len(seen) == len(cases)
