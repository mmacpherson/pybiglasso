"""Exact targets for the native centering bounds, including rejected candidates."""

import math
from fractions import Fraction as F


def cases():
    # Cancellation, nonrepresentable means, and subtraction at disparate
    # exponents exercise the bounds without relying on route selection.
    for exponent in (-1074, -1022, -600, -30, -20, 0, 30, 250, 500):
        unit = math.ldexp(1.0, exponent)
        values = [unit * k for k in (-3, 1, 2, -1, 4, 0, -2)]
        yield values, 0.0, max(unit, 1e-6)
        yield values, unit, max(unit, 1e-6)
    for exponent in (-20, 0, 30, 53, 100, 500):
        base = math.ldexp(1.0, exponent)
        unit = math.ulp(base)
        values = [base + unit * k for k in (0, 1, 3, 0, 2, 1, 4)]
        yield values, base, max(unit, 1e-6)
        yield values, math.nextafter(base, -math.inf), max(unit, 1e-6)
    yield [2.0**27, -(2.0**27), 1.99, -1.99, 1.99], 0.0, 1.0
    yield [1.0, -(2.0**-1074), -1.0, 2.0**-1022], 0.0, 1.0
    yield [0.0, 0.0], 0.0, 1.0


def audit(native):
    checked = {key: 0 for key in ("cheap_mean", "mean", "anchored_mean")}
    for values, point, scale in cases():
        result = native.bounds(values, point, scale)
        exact = list(map(F, values))
        mean = sum(exact, F(0)) / len(values)
        variance = sum((x - mean) ** 2 for x in exact) / len(values)
        rounded = [x - point for x in values]
        for key in ("cheap_variance", "variance"):
            if result[key] is not None:
                low, high = map(F, result[key])
                assert low <= variance <= high, (key, values, point, result[key])
        # These benign finite cases must actually exercise both enclosures;
        # always declining a bound would not satisfy this test.
        assert result["cheap_variance"] is not None
        assert result["variance"] is not None
        target = abs(sum((F(e / scale) for e in rounded), F(0))) / len(values)
        for key in ("cheap_mean", "mean"):
            assert result[key] is not None
            assert target <= F(result[key]), (key, values, point, result[key])
            checked[key] += 1
        offset, anchored_scale = result["offset"], result["anchored_scale"]
        if math.isfinite(anchored_scale) and anchored_scale > 0:
            anchored = [(e - offset) / anchored_scale for e in rounded]
            target = abs(sum(map(F, anchored), F(0))) / len(values)
            assert result["anchored_mean"] is not None
            assert target <= F(result["anchored_mean"]), (values, point, result)
            checked["anchored_mean"] += 1
    assert all(count > 0 for count in checked.values()), checked
