//! The selection ladder's native tests: helper endpoints, the cheap first
//! test's dispatch and misses, and the variance fixture at both targets.
//! Expected values are derived here by hand or exactly (Fraction, through
//! the embedded interpreter), never from the solver's own output.

use super::*;
use ndarray::{Array2, ShapeBuilder};

/// Records the stages and notes a selection passes through; no per-row events.
#[derive(Default)]
struct Stages {
    sections: Vec<&'static str>,
    notes: Vec<(&'static str, f64)>,
}
impl Trace for Stages {
    fn note(&mut self, name: &'static str, value: f64) {
        self.notes.push((name, value));
    }
    fn section(&mut self, name: &'static str) {
        self.sections.push(name);
    }
}
impl Stages {
    fn note(&self, name: &str) -> Option<f64> {
        self.notes.iter().rev().find(|(n, _)| *n == name).map(|&(_, v)| v)
    }
    fn reread(&self) -> bool {
        self.sections.contains(&"reread")
    }
}

/// Column `values`, standardized as a supported default fit would.
fn standardize(values: &[f64], controls: &Controls) -> (Route, Centering, bool, Stages) {
    let n = values.len();
    let a = Array2::from_shape_vec((n, 1).f(), values.to_vec()).unwrap();
    let x = ContigX::<_, true> { x: a.view() };
    let pf = [1.0];
    let params = Params {
        family: Family::Gaussian,
        alpha: 1.0,
        lambdas: None,
        nlambda: 1,
        eps: 1e-7,
        lambda_min: 0.01,
        lambda_log_scale: true,
        penalty_factor: &pf,
        dfmax: 1,
        max_iter: 1,
        stop_on_saturation: false,
        r_compatible: false,
        ybar: 0.0,
        null_deviance: 1.0,
        on_lambda: None,
    };
    let y = vec![0.0; n];
    let fit = Fit { x: &x, y: &y, params: &params, mask: None, rows: None, n_fit: n };
    let mut stages = Stages::default();
    let s = fit.standardize_column(&x.col(0), Some(controls), &mut stages);
    (s.route, s.centering, s.cheap, stages)
}

/// Main's center and scale of a column with no #111 correction: a serial
/// sum, its mean, and the RMS about it.
fn main_plain(values: &[f64]) -> (f64, f64) {
    let n = values.len() as f64;
    let mut total = 0.0;
    values.iter().for_each(|&v| total += v);
    let center = total / n;
    let mut squares = 0.0;
    values.iter().for_each(|&v| squares += (v - center) * (v - center));
    (center, (squares / n).sqrt())
}

fn normal_column(n: usize, seed: u64) -> Vec<f64> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            // a sum of uniforms: roughly normal, and plain to reproduce
            (0..4)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    (state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
                })
                .sum::<f64>()
        })
        .collect()
}

#[test]
fn squaring_an_interval_that_touches_zero() {
    // Lemma C, step 3: an interval touching zero squares to [0, up(far^2)];
    // 3^2 and 5^2 are exact, so their upward steps are next_up of each;
    // [0, 0] squares to 0, widened to the smallest subnormal.
    let tiny = f64::from_bits(1);
    let cases = [
        ((0.0, 3.0), (0.0, 9f64.next_up())),
        ((-5.0, 0.0), (0.0, 25f64.next_up())),
        ((0.0, 0.0), (0.0, tiny)),
        ((-0.0, 3.0), (0.0, 9f64.next_up())),
        ((-5.0, -0.0), (0.0, 25f64.next_up())),
        ((-0.0, 0.0), (0.0, tiny)),
        ((-0.0, -0.0), (0.0, tiny)),
        // not touching: the nearer endpoint squares down, the farther up
        ((2.0, 3.0), (4f64.next_down(), 9f64.next_up())),
        ((-3.0, -2.0), (4f64.next_down(), 9f64.next_up())),
        // a square that underflows to 0 widens down to -tiny, still a lower bound
        ((2f64.powi(-600), 1.0), ((0f64).next_down(), 1f64.next_up())),
    ];
    for ((lo, hi), (sq_lo, sq_hi)) in cases {
        let got = super::square_interval(lo, hi, &mut NoTrace).unwrap();
        assert_eq!((got.0.to_bits(), got.1.to_bits()), (sq_lo.to_bits(), sq_hi.to_bits()), "[{lo}, {hi}]");
    }
}

#[test]
#[cfg(target_pointer_width = "64")]
fn row_count_domain_endpoints() {
    assert!(super::in_domain(1 << 50) && !super::in_domain((1 << 50) + 1));
}

#[test]
fn cheap_first_dispatch_endpoints() {
    // endpoint-only: no column of these sizes is allocated
    let cheap = Controls { cheap: true, ..Controls::default() };
    for (n, first) in [(0, false), (1, false), (2, true), (180_143_968, true), (180_143_969, false), (1 << 50, false)] {
        assert_eq!(cheap.cheap_first(n), first, "{n}");
    }
    let audited = Controls { cheap: false, ..Controls::default() };
    assert!(!audited.cheap_first(2) && !audited.cheap_first(1000));
}

#[test]
fn a_cheap_miss_retries_the_audited_ordinary_test_and_keeps_mains_scale() {
    let values = normal_column(500, 7);
    let (center, scale) = main_plain(&values);
    let cheap = Controls { cheap: true, ..Controls::default() };
    let (route, k, by_cheap, stages) = standardize(&values, &cheap);
    assert_eq!((route, by_cheap, stages.reread()), (Route::Ordinary, true, false));
    assert_eq!((k.center.to_bits(), k.scale.to_bits()), (center.to_bits(), scale.to_bits()));
    let mut missed = cheap;
    missed.fail.cheap = true;
    let (route, k, by_cheap, stages) = standardize(&values, &missed);
    assert_eq!((route, by_cheap, stages.reread()), (Route::Ordinary, false, true));
    assert_eq!(stages.note("cheap miss, audited Ordinary"), Some(1.0));
    assert_eq!((k.center.to_bits(), k.scale.to_bits(), k.anchored), (center.to_bits(), scale.to_bits(), false));
    // the audited ladder alone reaches the same route and bits
    let audited = Controls { cheap: false, ..Controls::default() };
    let (route, k, by_cheap, stages) = standardize(&values, &audited);
    assert_eq!((route, by_cheap, stages.reread()), (Route::Ordinary, false, false));
    assert_eq!((k.center.to_bits(), k.scale.to_bits()), (center.to_bits(), scale.to_bits()));
}

#[test]
fn corrected_ordinary_keeps_baseline_bits_without_a_reread() {
    // 2^50 and 2^50 + 2: prefix-sum rounding leaves the first center at
    // 2^50 + 0.25 and P111 holds. The correction is exactly 2^50 + 1;
    // its fresh differences are alternating -1 and +1, with scale 1.
    let values: Vec<f64> = (0..64).map(|i| 2f64.powi(50) + 2.0 * (i % 2) as f64).collect();
    let (route, k, by_cheap, stages) = standardize(&values, &Controls { cheap: true, ..Controls::default() });
    assert_eq!((route, by_cheap, stages.reread()), (Route::Ordinary, true, false));
    assert!(stages.sections.contains(&"main correction pass"));
    assert!(stages.sections.contains(&"corrected ordinary"));
    assert!(!k.anchored);
    assert_eq!((k.center, k.offset, k.scale), (2f64.powi(50) + 1.0, 0.0, 1.0));

    // A declined cheap certificate falls through to the first-point ladder.
    // The independently known anchor, offset and scale must be unchanged.
    let controls = Controls { fail: Fail { cheap: true, ..Fail::default() }, ..Controls::default() };
    let (route, k, by_cheap, stages) = standardize(&values, &controls);
    assert_eq!((route, by_cheap, stages.reread()), (Route::Anchored, false, true));
    assert_eq!(stages.note("cheap miss, audited Ordinary"), None);
    assert!(!stages.sections.contains(&"ordinary") && !stages.sections.contains(&"rescaled"));
    assert_eq!((k.center, k.offset, k.scale), (2f64.powi(50) + 1.0, 0.0, 1.0));
}

/// The variance fixture: 2^27, -2^27, then a million pairs +-1.99. Every
/// prefix of pairs sums to exactly 0, so the first center is 0 and e = x.
fn variance_fixture() -> Vec<f64> {
    let mut values = vec![2f64.powi(27), -(2f64.powi(27))];
    values.extend((0..2_000_000).map(|i| if i % 2 == 0 { 1.99 } else { -1.99 }));
    values
}

#[cfg(feature = "python")]
fn squared_scale_error(scale: f64) -> f64 {
    use pyo3::{prelude::*, types::PyModule};
    // |s^2 / var - 1| exactly, as a float for the assertion's message;
    // `within` below compares exactly
    Python::initialize();
    Python::attach(|py| {
        let code = c"from fractions import Fraction as F\n\
def error(s):\n    b = F(1.99)\n    var = (2 * F(2**27) ** 2 + 2_000_000 * b * b) / 2_000_002\n    return float(abs(F(s) ** 2 / var - 1))\n\
def within(s, tau):\n    b = F(1.99)\n    var = (2 * F(2**27) ** 2 + 2_000_000 * b * b) / 2_000_002\n    return abs(F(s) ** 2 / var - 1) <= 2 * F(tau)\n";
        let module = PyModule::from_code(py, code, c"variance_fixture", c"variance_fixture").unwrap();
        module.getattr("error").unwrap().call1((scale,)).unwrap().extract().unwrap()
    })
}

#[cfg(feature = "python")]
fn within_target(scale: f64, tau: f64) -> bool {
    use pyo3::{prelude::*, types::PyModule};
    Python::initialize();
    Python::attach(|py| {
        let code = c"from fractions import Fraction as F\n\
def within(s, tau):\n    b = F(1.99)\n    var = (2 * F(2**27) ** 2 + 2_000_000 * b * b) / 2_000_002\n    return abs(F(s) ** 2 / var - 1) <= 2 * F(tau)\n";
        let module = PyModule::from_code(py, code, c"variance_target", c"variance_target").unwrap();
        module.getattr("within").unwrap().call1((scale, tau)).unwrap().extract().unwrap()
    })
}

#[cfg(feature = "python")]
#[test]
fn the_variance_fixture_at_the_product_and_test_targets() {
    let values = variance_fixture();
    let (_, today) = main_plain(&values);
    // main's scale absorbs every 1.99^2 into a square sum near 2^55: outside
    // the test target, inside the product one
    assert!(!within_target(today, 1e-10) && within_target(today, 1e-8), "{}", squared_scale_error(today));
    for cheap in [true, false] {
        let controls = Controls { cheap, ..Controls::default() };
        let (route, k, by_cheap, stages) = standardize(&values, &controls);
        assert_eq!((route, by_cheap, stages.reread()), (Route::Ordinary, cheap, false));
        assert_eq!(k.scale.to_bits(), today.to_bits());
        let test = Controls { tau: 1e-10, cheap, ..Controls::default() };
        let (route, k, by_cheap, stages) = standardize(&values, &test);
        assert_eq!((route, by_cheap, stages.reread()), (Route::Rescaled, false, cheap));
        if cheap {
            // the cheap test missed, and the audited Ordinary test declines too
            assert_eq!(stages.note("cheap miss, audited Ordinary"), Some(0.0));
        }
        assert!(within_target(k.scale, 1e-10), "{}", squared_scale_error(k.scale));
        assert_eq!((k.center, k.offset, k.anchored), (0.0, 0.0, false));
    }
}

/// Generated columns over magnitudes, spreads, sizes and shapes, including
/// near the cutoff and far from zero.
fn generated_columns() -> Vec<Vec<f64>> {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let bases = [0.0, 1.0, 1e-6, 1e3, 1e5, 1e8, 2f64.powi(29), 2f64.powi(31), 2f64.powi(50), 2f64.powi(53), 1e300];
    let spreads = [1e-7, 1e-6, 1.1e-6, 1.0, 1e3];
    let mut out = vec![];
    for _ in 0..10_000 {
        let base = bases[(next() % bases.len() as u64) as usize];
        let spread = spreads[(next() % spreads.len() as u64) as usize];
        let n = 2 + (next() % 300) as usize;
        let ulps = next() % 2 == 0;
        out.push(
            (0..n)
                .map(|_| {
                    let k = (next() % 81) as f64 - 40.0;
                    if ulps && base != 0.0 {
                        base + k * base * f64::EPSILON
                    } else {
                        base + spread * ((next() >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * k.signum()
                    }
                })
                .collect(),
        );
    }
    out
}

#[test]
fn audited_ordinary_implies_the_same_two_stage_bits() {
    // Wherever the audited ladder certifies Ordinary, the two-stage one
    // returns Ordinary with the same baseline center and scale bits, by the
    // cheap test or by its retry.
    let (audited, cheap) =
        (Controls { cheap: false, ..Controls::default() }, Controls { cheap: true, ..Controls::default() });
    let mut ordinary = 0;
    for values in generated_columns() {
        let (route, k, _, _) = standardize(&values, &audited);
        if route != Route::Ordinary {
            continue;
        }
        ordinary += 1;
        let (two_route, two, _, _) = standardize(&values, &cheap);
        assert_eq!(two_route, Route::Ordinary, "{values:?}");
        assert_eq!((two.center.to_bits(), two.scale.to_bits()), (k.center.to_bits(), k.scale.to_bits()));
    }
    assert!(ordinary > 1000, "too few Ordinary columns generated: {ordinary}");
}

/// A column computed row by row, so long columns need no storage.
struct Generated<F>(usize, F);
impl<F: Fn(usize) -> f64 + Sync> Col for Generated<F> {
    fn n(&self) -> usize {
        self.0
    }
    fn at(&self, i: usize) -> f64 {
        (self.1)(i)
    }
}
impl<F: Fn(usize) -> f64 + Sync> Design for Generated<F> {
    type C<'b>
        = &'b Self
    where
        Self: 'b;
    fn col(&self, _: usize) -> &Self {
        self
    }
    fn ncol(&self) -> usize {
        1
    }
    fn nrow(&self) -> usize {
        self.0
    }
}
impl<C: Col> Col for &C {
    fn n(&self) -> usize {
        (**self).n()
    }
    fn at(&self, i: usize) -> f64 {
        (**self).at(i)
    }
}

/// A generated column's rows.
type RowValues = Box<dyn Fn(usize) -> f64 + Sync>;

/// 0x1.<mantissa>p<exponent>, for a normal binary64 value.
fn hex(mantissa: u64, exponent: i32) -> f64 {
    f64::from_bits((((1023 + exponent) as u64) << 52) | mantissa)
}

fn standardize_generated<F: Fn(usize) -> f64 + Sync>(
    x: &Generated<F>,
    controls: &Controls,
) -> (ColumnStandardization, Stages) {
    let pf = [1.0];
    let params = Params {
        family: Family::Gaussian,
        alpha: 1.0,
        lambdas: None,
        nlambda: 1,
        eps: 1e-7,
        lambda_min: 0.01,
        lambda_log_scale: true,
        penalty_factor: &pf,
        dfmax: 1,
        max_iter: 1,
        stop_on_saturation: false,
        r_compatible: false,
        ybar: 0.0,
        null_deviance: 1.0,
        on_lambda: None,
    };
    let fit = Fit { x, y: &[], params: &params, mask: None, rows: None, n_fit: x.0 };
    let mut stages = Stages::default();
    let s = fit.standardize_column(&x.col(0), Some(controls), &mut stages);
    (s, stages)
}

#[test]
fn a_cheap_miss_keeps_the_audited_ordinary_route_and_bits() {
    // Two inputs where going straight from a cheap miss to Rescaled would
    // change a fit: 10^8 alternating +-1.1 would take the compensated scale
    // 0x1.199999999999ap+0 in place of the baseline scale; 2 * 10^8 rows
    // (+a, -a, then alternating +-b) would take Legacy, its compensated scale
    // being below the cutoff. The audited Ordinary test accepts the baseline
    // scale: after a cheap miss in the first, and directly in the second,
    // which is above the cheap range.
    let a = hex(0x47ae1440ac1e6, -7);
    let b = hex(0x4000000000000, -33);
    let cases: [(Generated<RowValues>, f64); 2] = [
        (Generated(100_000_000, Box::new(|i| if i % 2 == 0 { 1.1 } else { -1.1 })), hex(0x19999994bdd48, 0)),
        (
            Generated(
                200_000_000,
                Box::new(move |i| match i {
                    0 => a,
                    1 => -a,
                    _ if i % 2 == 0 => b,
                    _ => -b,
                }),
            ),
            hex(0x0c6f7a18b8d0c, -20),
        ),
    ];
    for (x, scale) in &cases {
        let (s, stages) = standardize_generated(x, &Controls::default());
        assert_eq!((s.route, s.cheap, s.uncertified), (Route::Ordinary, false, None));
        assert_eq!((s.centering.scale.to_bits(), s.main.scale.to_bits()), (scale.to_bits(), scale.to_bits()));
        if x.0 <= *CHEAP_ROWS.end() {
            // the cheap test misses, and the audited retry accepts
            assert!(stages.reread());
            assert_eq!(stages.note("cheap miss, audited Ordinary"), Some(1.0));
        } else {
            // above the cheap range pass 2 is compensated: no cheap test
            assert_eq!(stages.note("cheap first"), Some(0.0));
            assert!(!stages.reread());
        }
    }
}

#[test]
fn an_uncertified_anchor_reports_its_own_checks_not_an_imprecise_center() {
    // [a, -a], a = 0x1.6a09e667f3bccp+511: the center and the offset are
    // exactly 0 and the standardized values cancel exactly, so the mean is
    // certified; but a^2 is near the top of binary64, so the variance
    // interval overflows and is unavailable. The column stays anchored,
    // warned for that, and not as an imprecise center.
    let a = hex(0x6a09e667f3bcc, 511);
    let values = [a, -a];
    let x = Array2::from_shape_vec((2, 1).f(), values.to_vec()).unwrap();
    let design = ContigX::<_, true> { x: x.view() };
    let pf = [1.0];
    let params = Params {
        family: Family::Gaussian,
        alpha: 1.0,
        lambdas: Some(&[2.0]),
        nlambda: 1,
        eps: 1e-7,
        lambda_min: 0.01,
        lambda_log_scale: true,
        penalty_factor: &pf,
        dfmax: 1,
        max_iter: 100,
        stop_on_saturation: false,
        r_compatible: false,
        ybar: 0.5,
        null_deviance: 0.5,
        on_lambda: None,
    };
    let y = [0.0, 1.0];
    let fit = Fit { x: &design, y: &y, params: &params, mask: None, rows: None, n_fit: 2 };
    let s = fit.center_scale().unwrap();
    assert_eq!(s.route, [Route::AnchoredWarned]);
    assert_eq!((s.center[0], s.offset[0]), (0.0, 0.0));
    assert!(s.imprecise.is_empty() && s.uncertified.is_empty());
    let path = Path::new(s, vec![0], 1, 0.5);
    let [Event::UncertifiedAnchor(0, w)] = path.events[..] else { panic!("one uncertified-anchor event") };
    assert!(w.mean_certified && w.mean_bound <= TAU && !w.forced);
    assert!(!w.variance_certified && w.variance.0.is_nan() && w.variance.1.is_nan());
}

#[test]
fn uncertified_anchor_warnings_print_stored_values() {
    // A bound just above the target and an interval narrower than six
    // significant digits: the words must not round either inward.
    let w = Inconclusive {
        mean_bound: 1.0004e-8,
        variance: (1.0000001, 1.0000003),
        mean_certified: false,
        variance_certified: false,
        forced: false,
    };
    assert_eq!(
        w.describe(),
        "its standardized mean is bounded only by 1.0004e-8 (the stored bound), and its scale isn't \
         certified against its variance interval [1.0000001e0, 1.0000003e0] (the stored endpoints)"
    );
    let unavailable = Inconclusive { mean_bound: f64::NAN, variance: (f64::NAN, f64::NAN), ..w };
    assert_eq!(
        unavailable.describe(),
        "its standardized mean couldn't be bounded, and its variance couldn't be enclosed"
    );
}

#[cfg(feature = "python")]
mod rational_bounds {
    use super::*;
    use pyo3::{prelude::*, types::PyDict};

    #[pyfunction]
    fn bounds(py: Python<'_>, values: Vec<f64>, point: f64, scale: f64) -> PyResult<Bound<'_, PyDict>> {
        let mut sums = Accumulators::default();
        let (mut d, mut q, mut a) = (0.0, 0.0, 0.0);
        for x in &values {
            let e = x - point;
            sums.add(e, &mut NoTrace);
            d += e;
            q += e * e;
            a += e.abs();
        }
        let moments = sums.moments(values.len(), &mut NoTrace);
        assert!(moments.finite());
        let naive = Naive { n: values.len(), d, q, a };
        let (cheap_mean, cheap_variance) = naive.bounds(scale, &mut NoTrace);
        let (offset, anchored_scale) = moments.anchored_scale(&mut NoTrace);
        let result = PyDict::new(py);
        result.set_item("cheap_mean", cheap_mean)?;
        result.set_item("cheap_variance", cheap_variance)?;
        result.set_item("mean", moments.mean_bound(scale, &mut NoTrace))?;
        result.set_item("variance", moments.variance(&mut NoTrace))?;
        result.set_item("offset", offset)?;
        result.set_item("anchored_scale", anchored_scale)?;
        result.set_item("anchored_mean", moments.anchored_mean_bound(offset, anchored_scale, &mut NoTrace))?;
        Ok(result)
    }

    #[test]
    fn exact_mean_and_variance_are_enclosed() {
        // Check the bounds against their mathematical targets, independently
        // of the formulas used to construct the bounds or select a route.
        Python::initialize();
        Python::attach(|py| {
            let native = pyo3::types::PyModule::new(py, "centering_native").unwrap();
            native.add_function(wrap_pyfunction!(bounds, &native).unwrap()).unwrap();
            let code = std::ffi::CString::new(include_str!("../../tests/support/centering_bounds.py")).unwrap();
            let audit = pyo3::types::PyModule::from_code(py, &code, c"centering_bounds", c"centering_bounds").unwrap();
            audit.getattr("audit").unwrap().call1((native,)).unwrap();
        });
    }
}
