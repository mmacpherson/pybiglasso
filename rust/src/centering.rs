//! Default mode's certified centering: which standardization each used
//! column takes (its route), and the outward-rounded bounds that certify it.
//! docs/centering.md states the arithmetic model and proves each bound; the
//! lemma names here are its sections. Compatibility mode never runs this.
//!
//! Every pass is serial, in fitted-row order across storage runs, with the
//! added accumulators kept apart from today's sums: the same values in the
//! same order at any thread count or SIMD width, with no fused multiply-add.
//!
//! Every floating-point operation here goes through `Op`, which reports it,
//! with its operands, its rounded result and any outward step, to a `Trace`.
//! A fit passes `NoTrace`, whose methods are empty and inline away; native
//! tests pass a recorder, so an exact audit replays these same compiled
//! operations, one event per operation in the order executed.

use super::*;

/// Unit roundoff, 2^-53.
const U: f64 = f64::EPSILON / 2.;
/// The smallest subnormal, 2^-1074.
const ETA: f64 = f64::from_bits(1);
/// Lemma C, step 5: C_HI >= (1 + u)^3 and C_LO <= (1 - u)^3, exact doubles,
/// so no library power is evaluated.
const C_HI: f64 = 1. + 2. * f64::EPSILON;
const C_LO: f64 = 1. - 2. * f64::EPSILON;
/// The certification target, a binary64 value: a used column's standardized
/// mean within TAU of 0, and its scale's square within a factor 1 +- 2 TAU of
/// the variance.
pub(crate) const TAU: f64 = 1e-8;
/// The model's domain ("Floating-point model"): a fit with more rows than
/// this is fit as main fits it, unchecked.
pub(crate) const N_MAX: u64 = 1 << 50;

/// Whether a fit's row count is in the model's domain, decided on the
/// integer before any conversion.
pub(crate) fn in_domain(n_fit: usize) -> bool {
    n_fit as u64 <= N_MAX
}

/// A binary64 operation, rounded to nearest.
#[derive(Clone, Copy)]
pub(crate) enum Op {
    Add,
    Sub,
    Mul,
    Div,
}
impl Op {
    #[inline(always)]
    fn apply(self, a: f64, b: f64) -> f64 {
        match self {
            Op::Add => a + b,
            Op::Sub => a - b,
            Op::Mul => a * b,
            Op::Div => a / b,
        }
    }
    pub(crate) fn name(self) -> &'static str {
        match self {
            Op::Add => "add",
            Op::Sub => "sub",
            Op::Mul => "mul",
            Op::Div => "div",
        }
    }
}

/// An outward step after rounding.
#[derive(Clone, Copy)]
pub(crate) enum Dir {
    Up,
    Down,
}

/// Where the helpers report their operations; see the module comment.
pub(crate) trait Trace {
    /// `op` applied to `inputs` rounded to `raw`; with `dir`, then widened
    /// one step to `result`, None when either is nonfinite. Without `dir`,
    /// `result` is `raw`.
    #[inline(always)]
    fn op(
        &mut self,
        _name: &'static str,
        _op: &'static str,
        _inputs: &[f64],
        _raw: f64,
        _dir: Option<Dir>,
        _result: Option<f64>,
    ) {
    }
    /// One TwoSum update of a Sum2: [pi, z, x - z, p - z, a - (x - z), q,
    /// sigma] from the previous (pi, sigma) and the term p
    #[inline(always)]
    fn two_sum(&mut self, _name: &'static str, _a: f64, _p: f64, _sigma: f64, _fields: [f64; 7]) {}
    /// A decision, a count or an exact operation's result
    #[inline(always)]
    fn note(&mut self, _name: &'static str, _value: f64) {}
    /// Marks the events that follow (until `side(false)`) as side
    /// calculations: production's expressions evaluated beside it, which may
    /// not have executed in production
    #[inline(always)]
    fn side(&mut self, _on: bool) {}
    /// Starts a named stage (a pass, a lemma, a rung)
    #[inline(always)]
    fn section(&mut self, _name: &'static str) {}
    /// Whether anything is recorded: per-row events are built only then
    #[inline(always)]
    fn traced(&self) -> bool {
        false
    }
}
pub(crate) struct NoTrace;
impl Trace for NoTrace {}

/// A rounded operation.
#[inline(always)]
pub(super) fn rn<T: Trace>(t: &mut T, name: &'static str, op: Op, a: f64, b: f64) -> f64 {
    let raw = op.apply(a, b);
    t.op(name, op.name(), &[a, b], raw, None, Some(raw));
    raw
}

/// A rounded operation widened one step outward. None unless the rounded
/// result and its widened endpoint are both finite: next_down(+inf) is
/// finite, so a nonfinite operation is caught before it is widened.
#[inline(always)]
fn wide<T: Trace>(t: &mut T, name: &'static str, op: Op, a: f64, b: f64, dir: Dir) -> Option<f64> {
    let raw = op.apply(a, b);
    let result = raw.is_finite().then(|| match dir {
        Dir::Up => raw.next_up(),
        Dir::Down => raw.next_down(),
    });
    let result = result.filter(|w| w.is_finite());
    t.op(name, op.name(), &[a, b], raw, Some(dir), result);
    result
}

#[inline(always)]
pub(super) fn sqrt<T: Trace>(t: &mut T, name: &'static str, a: f64) -> f64 {
    let raw = a.sqrt();
    t.op(name, "sqrt", &[a], raw, None, Some(raw));
    raw
}

/// An exact |x|, noted.
#[inline(always)]
fn abs<T: Trace>(t: &mut T, name: &'static str, a: f64) -> f64 {
    let v = a.abs();
    t.op(name, "abs", &[a], v, None, Some(v));
    v
}

/// How a column is standardized. The bindings export it as its number.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum Route {
    /// Today's center and scale, certified
    Ordinary = 0,
    /// Today's center, with the scale recomputed from the compensated sum of squares
    Rescaled = 1,
    /// A pass about an anchor a, standardized as ((x - a) - d) / s, certified
    Anchored = 2,
    /// Anchored about a second anchor, certified
    Reanchored = 3,
    /// Anchored about the second anchor without a certificate; warned
    AnchoredWarned = 4,
    /// Baseline standardization (including single-pass recentering), because
    /// the certificate can't be formed; warned
    Legacy = 5,
    /// Not used: baseline scale is at most SCALE_MIN
    Dropped = 6,
    /// Baseline standardization, unwarned: compatibility mode, a fit outside
    /// the floating-point model, or a column the fit rejects
    Unchecked = 7,
}

/// What the final anchored candidate showed when it couldn't be certified:
/// its column keeps that standardization, warned.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Inconclusive {
    /// Lemma D's bound on the standardized mean; NaN where unavailable
    pub(crate) mean_bound: f64,
    /// Lemma C's variance interval; NaNs where unavailable
    pub(crate) variance: (f64, f64),
    /// The mean bound is within the target
    pub(crate) mean_certified: bool,
    /// The scale is certified against the interval
    pub(crate) variance_certified: bool,
    /// A native test forced the failure
    pub(crate) forced: bool,
}

impl Inconclusive {
    /// Which checks failed, in words, for the warning. Bounds and interval
    /// endpoints print as their stored binary64 values, in the shortest form
    /// that reads back to the same value, never rounded inward.
    // Used by the browser binding, which native tests don't build.
    #[cfg_attr(not(feature = "wasm"), allow(dead_code))]
    pub(crate) fn describe(&self) -> String {
        let mut reasons = vec![];
        if !self.mean_certified {
            reasons.push(if self.mean_bound.is_nan() {
                "its standardized mean couldn't be bounded".to_string()
            } else {
                format!("its standardized mean is bounded only by {:e} (the stored bound)", self.mean_bound)
            });
        }
        if !self.variance_certified {
            reasons.push(if self.variance.0.is_nan() {
                "its variance couldn't be enclosed".to_string()
            } else {
                format!(
                    "its scale isn't certified against its variance interval [{:e}, {:e}] (the stored endpoints)",
                    self.variance.0, self.variance.1
                )
            });
        }
        if reasons.is_empty() {
            reasons.push("a test forced the check to fail".to_string());
        }
        reasons.join(", and ")
    }
}

/// Why a used column takes the Legacy route.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Uncertified {
    /// An added accumulator, or an anchored pass, isn't finite
    Sums = 1,
    /// A repaired candidate scale is unusable (see `unusable`)
    Spread = 2,
}

/// One column's standardization: x becomes ((x - center) - offset) / scale
/// where anchored, otherwise (x - center) / scale.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Centering {
    pub(crate) center: f64,
    pub(crate) offset: f64,
    pub(crate) scale: f64,
    pub(crate) anchored: bool,
}

impl Centering {
    pub(crate) fn plain(center: f64, scale: f64) -> Self {
        Centering { center, offset: 0., scale, anchored: false }
    }

    /// A value's difference from the column's center: the numerator of z,
    /// in the kernels' order of operations.
    #[inline(always)]
    pub(crate) fn h(&self, x: f64) -> f64 {
        if self.anchored { (x - self.center) - self.offset } else { x - self.center }
    }
}

/// Whether a repaired candidate scale (Rescaled, Anchored or re-anchored) is
/// unusable: nonfinite, nonpositive or at most SCALE_MIN. Such a column takes
/// Legacy so the repair never changes which columns are used (no variance
/// comparison is added, since a certified scale just above the cutoff can
/// stand for an exact standard deviation on either side of it).
fn unusable(scale: f64) -> bool {
    !scale.is_finite() || scale <= SCALE_MIN
}

/// ORO Algorithm 4.1 (Sum2), started from 0: TwoSum(0, p) is exact with a
/// zero low part, so the results are the algorithm's on the values. Its
/// high part is the naive prefix sum.
#[derive(Clone, Copy, Default)]
struct Sum2 {
    pi: f64,
    sigma: f64,
}
impl Sum2 {
    #[inline(always)]
    fn add<T: Trace>(&mut self, name: &'static str, p: f64, t: &mut T) {
        let (a, old_sigma) = (self.pi, self.sigma);
        let x = a + p;
        let z = x - a;
        let x_minus_z = x - z;
        let p_minus_z = p - z;
        let a_minus = a - x_minus_z;
        let q = a_minus + p_minus_z;
        self.pi = x;
        self.sigma += q;
        if t.traced() {
            t.two_sum(name, a, p, old_sigma, [x, z, x_minus_z, p_minus_z, a_minus, q, self.sigma]);
        }
    }
    fn result<T: Trace>(self, name: &'static str, t: &mut T) -> f64 {
        rn(t, name, Op::Add, self.pi, self.sigma)
    }
}

/// The added accumulators of one pass about a point p, over e = fl(x - p).
#[derive(Clone, Copy, Default)]
pub(super) struct Accumulators {
    e: Sum2,
    f: Sum2,
    abs: f64,
    squares: f64,
}
impl Accumulators {
    /// Adds e = fl(x - p), computed by the caller.
    #[inline(always)]
    pub(super) fn add<T: Trace>(&mut self, e: f64, t: &mut T) {
        // each event right after its operation, in source order
        let f = e * e;
        if t.traced() {
            t.op("f", "mul", &[e, e], f, None, Some(f));
        }
        self.e.add("sum2 e", e, t);
        self.f.add("sum2 f", f, t);
        let (abs_before, squares_before) = (self.abs, self.squares);
        let magnitude = e.abs();
        if t.traced() {
            t.op("abs e", "abs", &[e], magnitude, None, Some(magnitude));
        }
        self.abs += magnitude;
        if t.traced() {
            t.op("sum |e|", "add", &[abs_before, magnitude], self.abs, None, Some(self.abs));
        }
        self.squares += f;
        if t.traced() {
            t.op("sum f", "add", &[squares_before, f], self.squares, None, Some(self.squares));
        }
    }

    pub(super) fn moments<T: Trace>(self, n: usize, t: &mut T) -> Moments {
        t.section("accumulators");
        let res = self.e.result("res", t);
        let res2 = self.f.result("res2", t);
        t.note("sum |e|", self.abs);
        t.note("sum f", self.squares);
        Moments { n, res, res2, abs: self.abs, squares: self.squares }
    }
}

/// A pass's results about a point: res = Sum2(e), res2 = Sum2(f) with
/// f = fl(e * e), and the naive sums of |e| and f.
#[derive(Clone, Copy, Debug)]
pub(super) struct Moments {
    n: usize,
    res: f64,
    res2: f64,
    abs: f64,
    squares: f64,
}

/// gamma_{n-1} and its square, outward. The operations are those of the
/// screening bounds' gamma_terms(n - 1), which the native tests compare bit
/// for bit: ku = up(k * u), checked below 1/4; g = up(ku / dn(1 - ku)); then
/// g2 = up(g * g).
fn gamma<T: Trace>(n: usize, t: &mut T) -> Option<(f64, f64)> {
    t.section("gamma");
    // n <= N_MAX keeps (n - 1) u far below 1/4.
    let k = n.saturating_sub(1) as f64;
    t.note("k", k);
    let ku = wide(t, "ku", Op::Mul, k, U, Dir::Up)?;
    if ku >= 0.25 {
        return None;
    }
    let denominator = wide(t, "1 - ku", Op::Sub, 1., ku, Dir::Down)?;
    let g = wide(t, "gamma", Op::Div, ku, denominator, Dir::Up)?;
    let g2 = wide(t, "gamma2", Op::Mul, g, g, Dir::Up)?;
    Some((g, g2))
}

/// Lemma C, step 3: the square of a finite interval [m_lo, m_hi], split at
/// zero. Both endpoints are finite here, so min and max see no NaN.
fn square_interval<T: Trace>(m_lo: f64, m_hi: f64, t: &mut T) -> Option<(f64, f64)> {
    let straddles = m_lo <= 0. && 0. <= m_hi;
    t.note("M straddles 0", f64::from(u8::from(straddles)));
    let (abs_lo, abs_hi) = (abs(t, "|M_lo|", m_lo), abs(t, "|M_hi|", m_hi));
    let sq_lo = if straddles {
        0.
    } else {
        let near = abs_lo.min(abs_hi);
        t.op("near endpoint", "min", &[abs_lo, abs_hi], near, None, Some(near));
        wide(t, "sq_lo", Op::Mul, near, near, Dir::Down)?
    };
    t.note("sq_lo", sq_lo);
    let far = abs_lo.max(abs_hi);
    t.op("far endpoint", "max", &[abs_lo, abs_hi], far, None, Some(far));
    let sq_hi = wide(t, "sq_hi", Op::Mul, far, far, Dir::Up)?;
    Some((sq_lo, sq_hi))
}

/// Lemma C, steps 5-7: the variance interval from the squared mean
/// interval and an interval [f_lo, f_hi] holding the sum of rounded squares.
fn variance_tail<T: Trace>(
    n: f64,
    (sq_lo, sq_hi): (f64, f64),
    (f_lo, f_hi): (f64, f64),
    t: &mut T,
) -> Option<(f64, f64)> {
    // step 5: sum (x - p)^2, the lower numerator clamped before division
    let nu = wide(t, "nu", Op::Mul, n, ETA, Dir::Up)?;
    let q = wide(t, "q", Op::Sub, f_lo, nu, Dir::Down)?;
    t.note("q <= 0", f64::from(u8::from(q <= 0.)));
    let p_lo = if q <= 0. { 0. } else { wide(t, "P_lo", Op::Div, q, C_HI, Dir::Down)? };
    t.note("P_lo", p_lo);
    let f_hi_nu = wide(t, "P_hi: F_hi + nu", Op::Add, f_hi, nu, Dir::Up)?;
    let p_hi = wide(t, "P_hi", Op::Div, f_hi_nu, C_LO, Dir::Up)?;
    // step 6
    let p_lo_n = wide(t, "V_lo: P_lo / n", Op::Div, p_lo, n, Dir::Down)?;
    let v_lo = wide(t, "V_lo", Op::Sub, p_lo_n, sq_hi, Dir::Down)?;
    let p_hi_n = wide(t, "V_hi: P_hi / n", Op::Div, p_hi, n, Dir::Up)?;
    let v_hi = wide(t, "V_hi", Op::Sub, p_hi_n, sq_lo, Dir::Up)?;
    // step 7: ordered
    let ordered = v_lo <= v_hi;
    t.note("V ordered", f64::from(u8::from(ordered)));
    ordered.then_some((v_lo, v_hi))
}

/// The cheap Ordinary certificate's inputs: the baseline serial sums about the
/// first center c, D of e = fl(x - c) and Q of fl(e * e), verbatim, and the
/// added serial sum A of |e|. Their bounds come from ORO (2.4) in place of
/// Sum2's Prop. 4.5.
#[derive(Clone, Copy, Debug)]
pub(super) struct Naive {
    pub(super) n: usize,
    pub(super) d: f64,
    pub(super) q: f64,
    pub(super) a: f64,
}

impl Naive {
    /// Certify the baseline's final corrected point with statistics gathered
    /// about that point. The initial point's P111 flag says nothing about
    /// this representation; both certificates must independently succeed.
    pub(super) fn corrected_ordinary<T: Trace>(
        &self,
        centering: Centering,
        controls: &Controls,
        t: &mut T,
    ) -> Option<Selected> {
        t.section("corrected ordinary");
        if controls.fail.cheap || !self.finite() {
            return None;
        }
        let (bound, interval) = self.bounds(centering.scale, t);
        if !bound.is_some_and(|b| b <= controls.tau) || !certified(centering.scale, interval, controls.tau, t) {
            return None;
        }
        Some(Selected { route: Route::Ordinary, centering, uncertified: None, cheap: true, inconclusive: None })
    }

    pub(super) fn finite(&self) -> bool {
        self.d.is_finite() && self.q.is_finite() && self.a.is_finite()
    }

    /// The cheap mean bound B and variance interval, staged as H, S_bar, r,
    /// A1, u S_bar, nu, B; w, SX, M; then F_lo = L(Q / U(1 + G)),
    /// F_hi = U(Q / H), and Lemma C's steps 3 and 5-7 unchanged. Either is
    /// None where unavailable: a miss, never a reason for Legacy.
    pub(super) fn bounds<T: Trace>(&self, s: f64, t: &mut T) -> (Option<f64>, Option<(f64, f64)>) {
        let Some((g, _)) = gamma(self.n, t) else { return (None, None) };
        t.section("cheap bounds");
        let n = self.n as f64;
        // the shared stages
        let shared = |t: &mut T| -> Option<(f64, f64, f64, f64)> {
            let h = wide(t, "H", Op::Sub, 1., g, Dir::Down)?;
            let s_bar = wide(t, "S_bar", Op::Div, self.a, h, Dir::Up)?;
            let r = wide(t, "r", Op::Mul, g, s_bar, Dir::Up)?;
            let us = wide(t, "us", Op::Mul, U, s_bar, Dir::Up)?;
            Some((h, s_bar, r, us))
        };
        let Some((h, _s_bar, r, us)) = shared(t) else { return (None, None) };
        // B: A1 bounds |E| directly, with no 1 - u denominator
        let mean = |t: &mut T| -> Option<f64> {
            if !s.is_finite() || s <= 0. {
                return None;
            }
            let abs_d = abs(t, "|D|", self.d);
            let a1 = wide(t, "A1", Op::Add, abs_d, r, Dir::Up)?;
            let nu = wide(t, "nu", Op::Mul, n, ETA, Dir::Up)?;
            let a1_us = wide(t, "B: A1 + us", Op::Add, a1, us, Dir::Up)?;
            let quotient = wide(t, "B: / s", Op::Div, a1_us, s, Dir::Up)?;
            let plus = wide(t, "B: + nu", Op::Add, quotient, nu, Dir::Up)?;
            wide(t, "B", Op::Div, plus, n, Dir::Up)
        };
        let bound = mean(t);
        t.section("cheap variance");
        let variance = |t: &mut T| -> Option<(f64, f64)> {
            let one_minus_u = wide(t, "w: 1 - u", Op::Sub, 1., U, Dir::Down)?;
            let w = wide(t, "w", Op::Div, us, one_minus_u, Dir::Up)?;
            let lo = wide(t, "SX_lo: D - r", Op::Sub, self.d, r, Dir::Down)?;
            let sx_lo = wide(t, "SX_lo", Op::Sub, lo, w, Dir::Down)?;
            let hi = wide(t, "SX_hi: D + r", Op::Add, self.d, r, Dir::Up)?;
            let sx_hi = wide(t, "SX_hi", Op::Add, hi, w, Dir::Up)?;
            let m_lo = wide(t, "M_lo", Op::Div, sx_lo, n, Dir::Down)?;
            let m_hi = wide(t, "M_hi", Op::Div, sx_hi, n, Dir::Up)?;
            let squared = square_interval(m_lo, m_hi, t)?;
            let one_plus_g = wide(t, "F_lo: 1 + G", Op::Add, 1., g, Dir::Up)?;
            let f_lo = wide(t, "F_lo", Op::Div, self.q, one_plus_g, Dir::Down)?;
            let f_hi = wide(t, "F_hi", Op::Div, self.q, h, Dir::Up)?;
            variance_tail(n, squared, (f_lo, f_hi), t)
        };
        (bound, variance(t))
    }
}

impl Moments {
    /// Lemma 0': a finite result proves that no operation in its pass overflowed.
    pub(super) fn finite(&self) -> bool {
        self.res.is_finite() && self.res2.is_finite() && self.abs.is_finite() && self.squares.is_finite()
    }

    fn nf(&self) -> f64 {
        self.n as f64
    }

    /// Lemma A: an upper bound on an exact sum of nonnegative terms from its
    /// naive serial sum: up(naive / dn(1 - g)).
    fn lemma_a<T: Trace>(&self, name: &'static str, naive: f64, g: f64, t: &mut T) -> Option<f64> {
        let denominator = wide(t, "A: 1 - gamma", Op::Sub, 1., g, Dir::Down)?;
        wide(t, name, Op::Div, naive, denominator, Dir::Up)
    }

    /// Lemma B, step 1 (A1): |sum e| <= (|res| + gamma^2 S) / (1 - u), with
    /// S <= S_bar (Lemma A on |e|). Returns (A1, S_bar).
    fn sum_bound<T: Trace>(&self, g: f64, g2: f64, t: &mut T) -> Option<(f64, f64)> {
        let s_bar = self.lemma_a("S_bar", self.abs, g, t)?;
        let g2s = wide(t, "gamma2 S_bar", Op::Mul, g2, s_bar, Dir::Up)?;
        let abs_res = abs(t, "|res|", self.res);
        let numerator = wide(t, "|res| + gamma2 S_bar", Op::Add, abs_res, g2s, Dir::Up)?;
        let denominator = wide(t, "1 - u", Op::Sub, 1., U, Dir::Down)?;
        let a1 = wide(t, "A1", Op::Div, numerator, denominator, Dir::Up)?;
        Some((a1, s_bar))
    }

    /// Lemma B: a bound on |mean fl(e / sigma)| for a scale sigma, staged
    /// with no n * sigma product. None where it can't be formed.
    pub(super) fn mean_bound<T: Trace>(&self, sigma: f64, t: &mut T) -> Option<f64> {
        if !sigma.is_finite() || sigma <= 0. {
            return None;
        }
        let (g, g2) = gamma(self.n, t)?;
        t.section("lemma B");
        t.note("sigma", sigma);
        let n = self.nf();
        let (a1, s_bar) = self.sum_bound(g, g2, t)?;
        let us = wide(t, "u S_bar", Op::Mul, U, s_bar, Dir::Up)?;
        let a2 = wide(t, "A2", Op::Add, a1, us, Dir::Up)?;
        let quotient = wide(t, "A2 / sigma", Op::Div, a2, sigma, Dir::Up)?;
        let n_eta = wide(t, "n eta", Op::Mul, n, ETA, Dir::Up)?;
        let a3 = wide(t, "A3", Op::Add, quotient, n_eta, Dir::Up)?;
        wide(t, "B", Op::Div, a3, n, Dir::Up)
    }

    /// Lemma C: an interval [lo, hi] holding the exact population variance of
    /// the pass's values; None where it is unavailable (which says nothing
    /// about the variance's size).
    pub(super) fn variance<T: Trace>(&self, t: &mut T) -> Option<(f64, f64)> {
        let (g, g2) = gamma(self.n, t)?;
        t.section("lemma C");
        let n = self.nf();
        // step 1
        let (a1, s_bar) = self.sum_bound(g, g2, t)?;
        let f_bar = self.lemma_a("F_bar", self.squares, g, t)?;
        // step 2: a signed interval for sum (x - p), then for the mean's offset
        let ua1 = wide(t, "u A1", Op::Mul, U, a1, Dir::Up)?;
        let g2s = wide(t, "r: gamma2 S_bar", Op::Mul, g2, s_bar, Dir::Up)?;
        let r = wide(t, "r", Op::Add, ua1, g2s, Dir::Up)?;
        let us = wide(t, "w: u S_bar", Op::Mul, U, s_bar, Dir::Up)?;
        let one_minus_u = wide(t, "w: 1 - u", Op::Sub, 1., U, Dir::Down)?;
        let w = wide(t, "w", Op::Div, us, one_minus_u, Dir::Up)?;
        let lo = wide(t, "SX_lo: res - r", Op::Sub, self.res, r, Dir::Down)?;
        let sx_lo = wide(t, "SX_lo", Op::Sub, lo, w, Dir::Down)?;
        let hi = wide(t, "SX_hi: res + r", Op::Add, self.res, r, Dir::Up)?;
        let sx_hi = wide(t, "SX_hi", Op::Add, hi, w, Dir::Up)?;
        let m_lo = wide(t, "M_lo", Op::Div, sx_lo, n, Dir::Down)?;
        let m_hi = wide(t, "M_hi", Op::Div, sx_hi, n, Dir::Up)?;
        let (sq_lo, sq_hi) = square_interval(m_lo, m_hi, t)?;
        // step 4: the sum of rounded squares
        let u_g2 = wide(t, "rho: u + gamma2", Op::Add, U, g2, Dir::Up)?;
        let rho = wide(t, "rho", Op::Mul, u_g2, f_bar, Dir::Up)?;
        let f_lo = wide(t, "F_lo", Op::Sub, self.res2, rho, Dir::Down)?;
        let f_hi = wide(t, "F_hi", Op::Add, self.res2, rho, Dir::Up)?;
        variance_tail(n, (sq_lo, sq_hi), (f_lo, f_hi), t)
    }

    /// Lemma D: a bound on |mean fl(fl(g - d) / s)| for this pass about an
    /// anchor, d = fl(res / n), staged as G2, N, T, R, H, J, B. None where it
    /// can't be formed.
    pub(super) fn anchored_mean_bound<T: Trace>(&self, d: f64, s: f64, t: &mut T) -> Option<f64> {
        if !s.is_finite() || s <= 0. || !d.is_finite() {
            return None;
        }
        let (g, g2) = gamma(self.n, t)?;
        t.section("lemma D");
        let n = self.nf();
        let s_bar = self.lemma_a("S_bar_g", self.abs, g, t)?;
        let nn = wide(t, "N", Op::Mul, n, ETA, Dir::Up)?;
        // T = S_bar_g + n |d| bounds sum |g - d|
        let abs_d = abs(t, "|d|", d);
        let n_d = wide(t, "T: n |d|", Op::Mul, n, abs_d, Dir::Up)?;
        let tt = wide(t, "T", Op::Add, s_bar, n_d, Dir::Up)?;
        let u_g2 = wide(t, "R: u + G2", Op::Add, U, g2, Dir::Up)?;
        let r1 = wide(t, "R: (u + G2) S_bar_g", Op::Mul, u_g2, s_bar, Dir::Up)?;
        let abs_res = abs(t, "|res_g|", self.res);
        let r2 = wide(t, "R: u |res_g|", Op::Mul, U, abs_res, Dir::Up)?;
        let r3 = wide(t, "R: sum", Op::Add, r1, r2, Dir::Up)?;
        let r = wide(t, "R", Op::Add, r3, nn, Dir::Up)?;
        let ut = wide(t, "H: u T", Op::Mul, U, tt, Dir::Up)?;
        let h = wide(t, "H", Op::Add, r, ut, Dir::Up)?;
        let one_u = wide(t, "J: 1 + u", Op::Add, 1., U, Dir::Up)?;
        let u_one_u = wide(t, "J: u (1 + u)", Op::Mul, U, one_u, Dir::Up)?;
        let ut2 = wide(t, "J: u (1 + u) T", Op::Mul, u_one_u, tt, Dir::Up)?;
        let j = wide(t, "J", Op::Add, h, ut2, Dir::Up)?;
        let js = wide(t, "B: J / s", Op::Div, j, s, Dir::Up)?;
        let jsn = wide(t, "B: + N", Op::Add, js, nn, Dir::Up)?;
        wide(t, "B", Op::Div, jsn, n, Dir::Up)
    }

    /// Lemma E: the anchored pass's offset d and candidate scale
    /// s = fl(sqrt(fl(fl(res2 / n) - fl(d * d)))). A negative or nonfinite
    /// radicand gives a NaN scale, which is unusable.
    pub(super) fn anchored_scale<T: Trace>(&self, t: &mut T) -> (f64, f64) {
        t.section("lemma E");
        let n = self.nf();
        let d = rn(t, "d", Op::Div, self.res, n);
        let dd = rn(t, "d2", Op::Mul, d, d);
        let mean2 = rn(t, "res2 / n", Op::Div, self.res2, n);
        let radicand = rn(t, "radicand", Op::Sub, mean2, dd);
        (d, sqrt(t, "s", radicand))
    }
}

/// The variance certificate (Lemma C, acceptance): sigma^2 within a factor
/// 1 +- 2 tau of every variance in the interval, with inward right-hand sides.
fn certified<T: Trace>(sigma: f64, interval: Option<(f64, f64)>, tau: f64, t: &mut T) -> bool {
    t.section("certificate");
    let check = |t: &mut T| -> Option<bool> {
        let (v_lo, v_hi) = interval?;
        // the interval's endpoints are finite (Lemma C, step 7)
        if !sigma.is_finite() || sigma <= 0. || v_lo <= 0. {
            return None;
        }
        let s2_lo = wide(t, "s2_lo", Op::Mul, sigma, sigma, Dir::Down)?;
        let s2_hi = wide(t, "s2_hi", Op::Mul, sigma, sigma, Dir::Up)?;
        let two_tau = rn(t, "2 tau", Op::Mul, 2., tau);
        let plus = wide(t, "1 + 2 tau", Op::Add, 1., two_tau, Dir::Down)?;
        let upper = wide(t, "rhs_upper", Op::Mul, v_lo, plus, Dir::Down)?;
        let minus = wide(t, "1 - 2 tau", Op::Sub, 1., two_tau, Dir::Up)?;
        let lower = wide(t, "rhs_lower", Op::Mul, v_hi, minus, Dir::Up)?;
        Some(s2_hi <= upper && s2_lo >= lower)
    };
    let ok = check(t).unwrap_or(false);
    t.note("certified", f64::from(u8::from(ok)));
    ok
}

/// The row counts for which Ordinary is first tested from the baseline naive
/// sums: from 2 rows to 180,143,968, inclusive, the chosen dispatch cutoff and
/// an attainable range. The cheap variance test provably fails for every
/// n >= 180,143,977 (the counts in between aren't classified); above the
/// cutoff pass 2 gathers the compensated sums at once.
pub(crate) const CHEAP_ROWS: std::ops::RangeInclusive<usize> = 2..=180_143_968;

/// Which checks a native test forces to fail, and its target: the ladder's
/// test hooks. A fit always uses `Controls::default()`.
#[derive(Clone, Copy)]
pub(crate) struct Controls {
    pub(crate) tau: f64,
    pub(crate) fail: Fail,
    /// Test Ordinary from the naive sums first, as every fit does; native
    /// tests turn it off to run the compensated ladder alone
    pub(crate) cheap: bool,
}
impl Default for Controls {
    fn default() -> Self {
        Controls { tau: TAU, fail: Fail::default(), cheap: true }
    }
}
impl Controls {
    /// Whether pass 2 gathers only the naive sums for a cheap first test.
    pub(super) fn cheap_first(&self, n: usize) -> bool {
        self.cheap && CHEAP_ROWS.contains(&n)
    }
}
#[derive(Clone, Copy, Default)]
pub(crate) struct Fail {
    /// The cheap Ordinary test
    pub(crate) cheap: bool,
    pub(crate) ordinary: bool,
    pub(crate) rescaled: bool,
    pub(crate) anchored: bool,
    pub(crate) reanchored: bool,
    /// As if an added accumulator were nonfinite
    pub(crate) sums: bool,
}

/// What a supported fit's pass 2 found about the first center c.
pub(super) struct FirstPass {
    pub(super) center: f64,
    /// Today's scale about c, fl(sqrt(fl(sum e^2 / n)))
    pub(super) scale: f64,
    /// Today's naive sum of e, divided by n
    pub(super) residual_mean: f64,
    pub(super) stage: Stage,
}

/// What pass 2 gathered beside today's sums.
pub(super) enum Stage {
    /// Only the naive sum of |e|, for the cheap first test
    Cheap(Naive),
    /// The compensated sums, for the audited ladder at once
    Compensated(Moments),
}

/// A route and its standardization.
pub(super) struct Selected {
    pub(super) route: Route,
    pub(super) centering: Centering,
    pub(super) uncertified: Option<Uncertified>,
    /// Certified Ordinary by the cheap first test
    pub(super) cheap: bool,
    /// The final anchored candidate's checks, when it is warned
    pub(super) inconclusive: Option<Inconclusive>,
}

impl<D: Design> Fit<'_, D> {
    /// The added accumulators of one pass about `point`, in fitted-row order.
    fn moments_about<C: Col, T: Trace>(&self, c: &C, point: f64, t: &mut T) -> Moments {
        let mut acc = Accumulators::default();
        self.for_each_fitted(c, |v| {
            let e = v - point;
            if t.traced() {
                t.op("e", "sub", &[v, point], e, None, Some(e));
            }
            acc.add(e, t)
        });
        acc.moments(self.n_fit, t)
    }

    /// The compensated sums about the first center, reread after a cheap
    /// miss in the same fitted-row order: Sum2(e) and Sum2(f), with the saved
    /// naive totals of |e| and f, which are the same operations.
    fn reread<C: Col, T: Trace>(&self, c: &C, first: &FirstPass, naive: &Naive, t: &mut T) -> Moments {
        let point = first.center;
        let (mut e_sum, mut f_sum) = (Sum2::default(), Sum2::default());
        self.for_each_fitted(c, |v| {
            let e = v - point;
            let f = e * e;
            if t.traced() {
                t.op("e", "sub", &[v, point], e, None, Some(e));
                t.op("f", "mul", &[e, e], f, None, Some(f));
            }
            e_sum.add("sum2 e", e, t);
            f_sum.add("sum2 f", f, t);
        });
        t.section("accumulators");
        let res = e_sum.result("res", t);
        let res2 = f_sum.result("res2", t);
        Moments { n: self.n_fit, res, res2, abs: naive.a, squares: naive.q }
    }

    /// The selection ladder for a used column of a supported fit
    /// ("Selection" in docs/centering.md); `main` is the baseline
    /// standardization of it, whose scale is above SCALE_MIN.
    pub(super) fn select<C: Col, T: Trace>(
        &self,
        c: &C,
        first: &FirstPass,
        main: Centering,
        corrected: Option<Naive>,
        controls: &Controls,
        t: &mut T,
    ) -> Selected {
        let selected = corrected
            .and_then(|stats| stats.corrected_ordinary(main, controls, t))
            .unwrap_or_else(|| self.ladder(c, first, main, controls, t));
        t.section("route");
        t.note("route", f64::from(selected.route as u8));
        t.note("reason", f64::from(selected.uncertified.map_or(0, |u| u as u8)));
        for (name, v) in [
            ("center", selected.centering.center),
            ("offset", selected.centering.offset),
            ("scale", selected.centering.scale),
        ] {
            t.note(name, v);
        }
        selected
    }

    fn ladder<C: Col, T: Trace>(
        &self,
        c: &C,
        first: &FirstPass,
        main: Centering,
        controls: &Controls,
        t: &mut T,
    ) -> Selected {
        let (tau, fail) = (controls.tau, controls.fail);
        let within = |bound: Option<f64>, t: &mut T| {
            let ok = bound.is_some_and(|b| b <= tau);
            t.note("bound <= tau", f64::from(u8::from(ok)));
            ok
        };
        let legacy = |why| Selected {
            route: Route::Legacy,
            centering: main,
            uncertified: Some(why),
            cheap: false,
            inconclusive: None,
        };
        let p111 = material_center_error(first.center, first.scale, first.residual_mean);
        let reread;
        let (m, cheap_missed) = match &first.stage {
            Stage::Compensated(m) => (m, false),
            Stage::Cheap(naive) => {
                // the cheap first test: Ordinary from today's sums
                t.section("cheap ordinary");
                for (name, v) in [("D", naive.d), ("Q", naive.q), ("A", naive.a)] {
                    t.note(name, v);
                }
                t.note("P111", f64::from(u8::from(p111)));
                if !p111 && !fail.cheap && naive.finite() {
                    let (bound, interval) = naive.bounds(first.scale, t);
                    t.section("cheap ordinary");
                    if within(bound, t) && certified(first.scale, interval, tau, t) {
                        return Selected {
                            route: Route::Ordinary,
                            centering: main,
                            uncertified: None,
                            cheap: true,
                            inconclusive: None,
                        };
                    }
                }
                t.section("reread");
                reread = self.reread(c, first, naive, t);
                (&reread, true)
            }
        };
        t.section("ladder");
        t.note("added accumulators finite", f64::from(u8::from(m.finite())));
        if !m.finite() || fail.sums {
            return legacy(Uncertified::Sums);
        }
        let interval = m.variance(t);
        t.section("ladder");
        t.note("P111", f64::from(u8::from(p111)));
        if !p111 {
            // main applied no correction, so its center and scale are c and s
            t.section("ordinary");
            let s = first.scale;
            let bound = m.mean_bound(s, t);
            let ordinary = !fail.ordinary && within(bound, t) && certified(s, interval, tau, t);
            if cheap_missed {
                // the cheap test declined: record whether the audited test agrees
                t.note("cheap miss, audited Ordinary", f64::from(u8::from(ordinary)));
            }
            if ordinary {
                return Selected {
                    route: Route::Ordinary,
                    centering: main,
                    uncertified: None,
                    cheap: false,
                    inconclusive: None,
                };
            }
            t.section("rescaled");
            let mean2 = rn(t, "res2 / n", Op::Div, m.res2, m.nf());
            let rescaled = sqrt(t, "s'", mean2);
            if unusable(rescaled) {
                return legacy(Uncertified::Spread);
            }
            let bound = m.mean_bound(rescaled, t);
            if !fail.rescaled && within(bound, t) && certified(rescaled, interval, tau, t) {
                let centering = Centering::plain(first.center, rescaled);
                return Selected {
                    route: Route::Rescaled,
                    centering,
                    uncertified: None,
                    cheap: false,
                    inconclusive: None,
                };
            }
        }
        // res is a valid Sum2 result here (Lemma 0'), so the anchor is too
        t.section("anchor");
        let mean = rn(t, "res / n", Op::Div, m.res, m.nf());
        let mut anchor = rn(t, "a1", Op::Add, first.center, mean);
        for (route, failed) in [(Route::Anchored, fail.anchored), (Route::Reanchored, fail.reanchored)] {
            t.section(if route == Route::Anchored { "anchored pass" } else { "re-anchored pass" });
            t.note("anchor", anchor);
            let pass = self.moments_about(c, anchor, t);
            // never form a scale, a bound or a second anchor from an invalid pass
            if !pass.finite() {
                return legacy(Uncertified::Sums);
            }
            let (d, s) = pass.anchored_scale(t);
            if unusable(s) {
                return legacy(Uncertified::Spread);
            }
            let centering = Centering { center: anchor, offset: d, scale: s, anchored: true };
            // both checks are evaluated, so a warned candidate can report them
            let bound = pass.anchored_mean_bound(d, s, t);
            let mean_certified = within(bound, t);
            let interval = pass.variance(t);
            let variance_certified = certified(s, interval, tau, t);
            if !failed && mean_certified && variance_certified {
                return Selected { route, centering, uncertified: None, cheap: false, inconclusive: None };
            }
            if route == Route::Reanchored {
                // the weakened contract: a usable, finite, uncertified
                // representation, warned with what was and wasn't shown
                let inconclusive = Inconclusive {
                    mean_bound: bound.unwrap_or(f64::NAN),
                    variance: interval.unwrap_or((f64::NAN, f64::NAN)),
                    mean_certified,
                    variance_certified,
                    forced: failed,
                };
                return Selected {
                    route: Route::AnchoredWarned,
                    centering,
                    uncertified: None,
                    cheap: false,
                    inconclusive: Some(inconclusive),
                };
            }
            t.section("anchor");
            anchor = rn(t, "a2", Op::Add, anchor, d);
        }
        unreachable!("the ladder ends at the second anchor")
    }
}

#[cfg(test)]
#[path = "centering_trace.rs"]
pub(crate) mod trace;

#[cfg(test)]
#[path = "centering_tests.rs"]
mod tests;
