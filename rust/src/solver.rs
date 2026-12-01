//! What both families' solvers share: the path's parameters and result,
//! standardization, the scores the strong rule and KKT checks use, and `run`,
//! which hands the fit to its family (binomial.rs or gaussian.rs). Column
//! access is in columns.rs, and the fixed-order sums in kernels.rs.

use ndarray::{ArrayView1, ArrayView2};
// Portable exp/log/log1p keep the Rust path's bits independent of the
// platform math library, whose last-bit rounding varies by OS.
use libm::{exp, log, log1p};
use pulp::{Simd, WithSimd};
use rayon::prelude::*;

#[path = "binomial.rs"]
mod binomial;
#[path = "centering.rs"]
pub(crate) mod centering;
#[path = "columns.rs"]
mod columns;
#[path = "gaussian.rs"]
mod gaussian;
#[path = "gaussian_bound.rs"]
mod gaussian_bound;
#[path = "kernels.rs"]
mod kernels;

use binomial::*;
pub(crate) use centering::{Centering, Controls, Inconclusive, Route, Uncertified};
use centering::{FirstPass, NoTrace, Op, Trace, rn, sqrt};
pub(crate) use columns::*;
use kernels::*;

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Family {
    Binomial,
    Gaussian,
}

impl Family {
    // Used by the Python/JS bindings, which are exercised outside native tests.
    #[cfg_attr(test, allow(dead_code))]
    pub(crate) fn parse(name: &str) -> Result<Self, &'static str> {
        match name {
            "binomial" => Ok(Self::Binomial),
            "gaussian" => Ok(Self::Gaussian),
            _ => Err("family must be 'binomial' or 'gaussian'."),
        }
    }

    pub(crate) fn null_model(self, y: &[f64], rows: Option<&[usize]>) -> Result<(f64, f64), &'static str> {
        if self == Self::Binomial {
            return null_model(y, rows);
        }
        let n = rows.map_or(y.len(), <[usize]>::len);
        if n == 0 {
            return Err("y must contain at least one selected response.");
        }
        let at = |i: usize| y[rows.map_or(i, |r| r[i])];
        let mut total = 0.0;
        for i in 0..n {
            let value = at(i);
            if !value.is_finite() {
                return Err("Gaussian y must be finite in the rows used for fitting.");
            }
            total += value;
        }
        let mean = total / n as f64;
        let mut rss = 0.0;
        for i in 0..n {
            rss += (at(i) - mean).powi(2);
        }
        if !mean.is_finite() || !rss.is_finite() {
            return Err("Gaussian y has values too large to fit safely.");
        }
        Ok((mean, rss))
    }
}

const SCALE_MIN: f64 = 1e-6;
/// Largest error tolerated in a standardized column's mean, which should be
/// exactly 0. Above it, the computed center is inaccurate (for values near 2^54
/// that vary by a few units, say, through the sum's rounding or because no
/// binary64 value is close enough), which can make the fit, its intercept
/// especially, inaccurate; the caller warns. A practical warning threshold,
/// not an accuracy certificate. Also the material-error eligibility threshold
/// for the default mode's one residual-mean correction.
pub(crate) const CENTER_ERROR_MAX: f64 = 1e-6;

/// Whether a column's measured standardized mean is material: #111's
/// predicate, exactly as main evaluates it on its first centered pass
/// (written as main's negation, so a NaN residual mean decides alike).
fn material_center_error(mean: f64, scale: f64, residual_mean: f64) -> bool {
    !(!mean.is_finite()
        || !scale.is_finite()
        || scale <= SCALE_MIN
        || (residual_mean / scale).abs() <= CENTER_ERROR_MAX)
}

fn corrected_center(mean: f64, scale: f64, residual_mean: f64, compatible: bool) -> Option<f64> {
    if compatible || !material_center_error(mean, scale, residual_mean) {
        return None;
    }
    let corrected = mean + residual_mean;
    (corrected.is_finite() && corrected != mean).then_some(corrected)
}
/// row_indices naming at least this share of X's rows, each once, are fit as
/// a 0/1 weight on every row, so the kernels read whole columns with vector
/// loads; fewer rows, or repeated ones, are gathered. Part of the results:
/// the two group sums differently, so changing it changes their last bits.
/// Half is about where they break even (AMD Ryzen 5 7640U, one thread: there
/// the mask is 9% faster on wide data and 3% slower on tall, and either way
/// the gap widens quickly with the share).
// The Python driver chooses mask versus gather; pytest covers that boundary.
#[cfg_attr(test, allow(dead_code))]
pub(crate) const MASK_SHARE: f64 = 0.5;
/// The mask sweeps the rows it leaves out with weight 0, where each enters
/// only as a product with a 0 (w, s, and so the residual's terms), and those
/// are exactly 0 while x, z = (x - center) / scale and the residual stay
/// finite. Left-out values within this many scales of the center keep z^2
/// finite, and the residual's drift (each step's standardized change times z)
/// unless a step exceeds 1e150; otherwise the fit gathers instead.
const LEFT_OUT_Z_MAX: f64 = 3e150;

// The solver

pub(crate) struct Params<'a> {
    pub(crate) family: Family,
    pub(crate) alpha: f64,
    pub(crate) lambdas: Option<&'a [f64]>,
    pub(crate) nlambda: usize,
    pub(crate) eps: f64,
    pub(crate) lambda_min: f64,
    pub(crate) lambda_log_scale: bool,
    pub(crate) penalty_factor: &'a [f64],
    pub(crate) dfmax: usize,
    pub(crate) max_iter: i64,
    pub(crate) stop_on_saturation: bool,
    pub(crate) r_compatible: bool,
    pub(crate) ybar: f64,
    pub(crate) null_deviance: f64,
    /// Called after each lambda is fit; true ends the path there
    pub(crate) on_lambda: Option<&'a OnLambda<'a>>,
}

pub(crate) type OnLambda<'a> = dyn Fn(&Path, usize) -> Result<bool, String> + Sync + 'a;

/// What the Python side needs to warn about.
pub(crate) enum Event {
    /// A column of X (by its index) that couldn't be centered precisely
    ImpreciseCenter(usize),
    /// A column standardized as main does, without certified centering
    Uncertified(usize, Uncertified),
    /// A column anchored without a certificate, and what its checks showed
    UncertifiedAnchor(usize, Inconclusive),
    PrefitSaturated,
    Dfmax(usize),
    Saturated(usize),
    MaxIter(usize),
}

pub(crate) struct Path {
    pub(crate) center: Vec<f64>,
    /// What each column's standardized values subtract after the center:
    /// x is standardized as ((x - center) - offset) / scale where anchored,
    /// and as (x - center) / scale elsewhere (offset 0).
    pub(crate) offset: Vec<f64>,
    pub(crate) anchored: Vec<bool>,
    pub(crate) scale: Vec<f64>,
    /// Each column's route; the bindings report it for tests
    #[cfg_attr(test, allow(dead_code))]
    pub(crate) route: Vec<Route>,
    /// Whether each column was certified Ordinary by the cheap first test;
    /// reported for tests
    #[cfg_attr(test, allow(dead_code))]
    pub(crate) cheap: Vec<bool>,
    pub(crate) col_map: Vec<usize>,
    pub(crate) lambda: Vec<f64>,
    pub(crate) intercept: Vec<f64>,
    pub(crate) coef_rows: Vec<Option<Vec<usize>>>,
    pub(crate) coef_vals: Vec<Option<Vec<f64>>>,
    pub(crate) iters: Vec<i64>,
    pub(crate) deviance: Vec<f64>,
    pub(crate) n_reject: Vec<i64>,
    pub(crate) events: Vec<Event>,
}

/// What center_scale finds.
pub(crate) struct Standardization {
    pub(crate) center: Vec<f64>,
    pub(crate) offset: Vec<f64>,
    pub(crate) anchored: Vec<bool>,
    pub(crate) scale: Vec<f64>,
    pub(crate) route: Vec<Route>,
    pub(crate) cheap: Vec<bool>,
    /// With a mask, whether the rows it leaves out are safe to sweep (see
    /// LEFT_OUT_Z_MAX); always true otherwise
    pub(crate) mask_safe: bool,
    /// The fit's floating-point decision: whether certified centering ran.
    /// Compatibility mode and unsupported fits run main's arithmetic.
    pub(crate) supported: bool,
    /// The columns that couldn't be centered precisely
    pub(crate) imprecise: Vec<usize>,
    /// The used columns standardized without certified centering, and why
    pub(crate) uncertified: Vec<(usize, Uncertified)>,
    /// The columns anchored without a certificate, and what their checks showed
    pub(crate) inconclusive: Vec<(usize, Inconclusive)>,
}

/// One column's part of a Standardization.
struct ColumnStandardization {
    /// Main's own final center and scale, which decide eligibility and
    /// rejection
    main: Centering,
    /// The standardization the kernels use, and its route
    centering: Centering,
    route: Route,
    uncertified: Option<Uncertified>,
    cheap: bool,
    inconclusive: Option<Inconclusive>,
    /// The rows being fit hold NaN or infinity
    nonfinite: bool,
    /// The rows a mask leaves out are safe to sweep
    left_out_safe: bool,
    /// Main's mean of its centered values, which should be exactly 0
    center_error: f64,
}

/// What centered_sums adds to today's sums.
const TODAY: u8 = 0;
const ABS: u8 = 1;
const COMPENSATED: u8 = 2;

/// A column's sums about a center, over the rows being fit.
#[derive(Clone, Copy)]
struct CenteredSums {
    squares: f64,
    deviations: f64,
}

impl Path {
    /// Column jj's standardization.
    #[inline(always)]
    pub(crate) fn centering(&self, jj: usize) -> Centering {
        Centering {
            center: self.center[jj],
            offset: self.offset[jj],
            scale: self.scale[jj],
            anchored: self.anchored[jj],
        }
    }

    /// A path for standardization `s`, with nl lambdas to fill and the
    /// columns it warns about as its first events.
    pub(crate) fn new(s: Standardization, col_map: Vec<usize>, nl: usize, intercept: f64) -> Self {
        let mut events: Vec<Event> = s.imprecise.into_iter().map(Event::ImpreciseCenter).collect();
        events.extend(s.uncertified.into_iter().map(|(j, why)| Event::Uncertified(j, why)));
        events.extend(s.inconclusive.into_iter().map(|(j, what)| Event::UncertifiedAnchor(j, what)));
        Path {
            center: s.center,
            offset: s.offset,
            anchored: s.anchored,
            scale: s.scale,
            route: s.route,
            cheap: s.cheap,
            col_map,
            lambda: vec![0.0; nl],
            intercept: vec![intercept; nl],
            coef_rows: vec![None; nl],
            coef_vals: vec![None; nl],
            iters: vec![0; nl],
            deviance: vec![0.0; nl],
            n_reject: vec![0; nl],
            events,
        }
    }
}

pub(crate) struct Fit<'a, D> {
    pub(crate) x: &'a D,
    pub(crate) y: &'a [f64],
    pub(crate) params: &'a Params<'a>,
    /// With row_indices fit as a 0/1 weight on every row of X: 1 for rows
    /// being fit. The kernels then read whole columns, and y is 0 elsewhere.
    pub(crate) mask: Option<&'a [f64]>,
    /// With a mask, the rows being fit in row_indices' order, which center
    /// and scale sum in, as gathering does: for a column far from zero, the
    /// center's rounding moves every centered value
    pub(crate) rows: Option<&'a [usize]>,
    /// The number of rows being fit
    pub(crate) n_fit: usize,
}

impl<D: Design> Fit<'_, D> {
    /// Each column's standardization, from the rows being fit; and, with a
    /// mask, whether the rows it leaves out are safe to sweep (see
    /// LEFT_OUT_Z_MAX). X may hold anything in rows that aren't fit.
    /// Differs from R biglasso: R derives scales from raw sums, which can lose
    /// precision for columns far from zero; this uses centered moments. R drops
    /// columns holding NaN or infinity, whereas this rejects nonfinite fit rows.
    /// Also returns the columns whose standardized mean, measured in the
    /// final moment pass, is off by more than CENTER_ERROR_MAX.
    pub(crate) fn center_scale(&self) -> Result<Standardization, String> {
        self.center_scale_with(&Controls::default())
    }

    /// center_scale, with the selection ladder's test controls.
    pub(crate) fn center_scale_with(&self, controls: &Controls) -> Result<Standardization, String> {
        // Differs from R biglasso, which centers about the raw-sum mean and
        // scales by the RMS about it: in default mode, with supported
        // arithmetic, each used column takes a certified route
        // (docs/centering.md); its standardized mean is within TAU of 0 and
        // its scale's square within 1 +- 2 TAU of the variance, or it warns.
        // r_compatible keeps R's arithmetic. The floating-point decision is
        // made once for the whole fit, on every worker.
        let supported =
            !self.params.r_compatible && centering::in_domain(self.n_fit) && gaussian_bound::pool_arithmetic_ok();
        // native tests can force the uncertified baseline path in a supported environment
        #[cfg(test)]
        let supported = supported && std::env::var_os("PYBIGLASSO_TEST_UNSUPPORTED").is_none();
        let controls = supported.then_some(controls);
        let columns: Vec<ColumnStandardization> = (0..self.x.ncol())
            .into_par_iter()
            .map(|j| self.standardize_column(&self.x.col(j), controls, &mut NoTrace))
            .collect();
        // Rejections see the baseline values only, in baseline order.
        if columns.iter().any(|c| c.nonfinite) {
            return Err("X must contain only finite values (no NaN or infinity) in the rows used for fitting.".into());
        }
        if columns.iter().any(|c| !c.main.center.is_finite() || !c.main.scale.is_finite()) {
            return Err("X has values too large to standardize safely.".into());
        }
        let imprecise = (columns.iter().enumerate())
            .filter(|(_, c)| match c.route {
                // baseline warning, wherever the uncertified standardization stands
                Route::Unchecked | Route::Legacy => {
                    c.main.scale > SCALE_MIN && (c.center_error / c.main.scale).abs() > CENTER_ERROR_MAX
                }
                _ => false,
            })
            .map(|(j, _)| j)
            .collect();
        Ok(Standardization {
            center: columns.iter().map(|c| c.centering.center).collect(),
            offset: columns.iter().map(|c| c.centering.offset).collect(),
            anchored: columns.iter().map(|c| c.centering.anchored).collect(),
            scale: columns.iter().map(|c| c.centering.scale).collect(),
            route: columns.iter().map(|c| c.route).collect(),
            cheap: columns.iter().map(|c| c.cheap).collect(),
            mask_safe: columns.iter().all(|c| c.left_out_safe),
            supported,
            imprecise,
            uncertified: (columns.iter().enumerate()).filter_map(|(j, c)| c.uncertified.map(|u| (j, u))).collect(),
            inconclusive: (columns.iter().enumerate()).filter_map(|(j, c)| c.inconclusive.map(|u| (j, u))).collect(),
        })
    }

    /// One column's standardization. Main's sequence runs verbatim and
    /// decides eligibility and rejection; a supported fit (`controls`) then
    /// selects a route for a used column.
    fn standardize_column<C: Col, T: Trace>(
        &self,
        c: &C,
        controls: Option<&Controls>,
        t: &mut T,
    ) -> ColumnStandardization {
        let nf = self.n_fit as f64;
        let (mut total, mut nonfinite) = (0.0, false);
        t.section("pass 1");
        self.for_each_fitted(c, |v| {
            let before = total;
            nonfinite |= !v.is_finite();
            total += v;
            if t.traced() {
                t.op("today: total", "add", &[before, v], total, None, Some(total));
            }
        });
        t.note("total", total);
        let first_center = rn(t, "center", Op::Div, total, nf);
        // Pass 2: today's sums about the first center, and with a supported
        // fit the added accumulators, from the same values in the same order
        let controls = controls.filter(|_| !nonfinite);
        t.section("pass 2");
        // a cheap first test needs only the naive sum of |e| beside today's sums
        let cheap = controls.is_some_and(|k| k.cheap_first(self.n_fit));
        t.note("cheap first", f64::from(u8::from(cheap)));
        let (first_sums, added, abs_sum) = match controls {
            Some(_) if cheap => self.centered_sums::<_, _, ABS>(c, first_center, t),
            Some(_) => self.centered_sums::<_, _, COMPENSATED>(c, first_center, t),
            None => self.centered_sums::<_, _, TODAY>(c, first_center, t),
        };
        t.section("main");
        let first_variance = rn(t, "squares / n", Op::Div, first_sums.squares, nf);
        let first_scale = sqrt(t, "first scale", first_variance);
        let first_residual_mean = rn(t, "first residual mean", Op::Div, first_sums.deviations, nf);
        // Main's sequence, verbatim
        let (mut center, mut sums, mut scale) = (first_center, first_sums, first_scale);
        // deviations: what the centered values leave over, which binary64
        // rounding of the center (or of its sum) leaves nonzero
        let correction = if nonfinite {
            None
        } else {
            corrected_center(center, scale, first_residual_mean, self.params.r_compatible)
        };
        if t.traced() {
            trace_correction(t, nonfinite, (center, scale, first_residual_mean), self.params.r_compatible, correction);
        }
        let mut corrected_stats = None;
        if let Some(corrected) = correction {
            // Differs from R biglasso: R retains the raw-sum mean.
            // Default mode partially repairs a material residual mean;
            // ordinary columns and compatibility keep their old bits.
            // Re-read in fitted-row order: updating the old moments
            // algebraically can cancel, and may not describe the actual
            // rounded differences about this new, one-float center.
            center = corrected;
            t.section("main correction pass");
            if cheap {
                // The certificate must describe this corrected point, not
                // the first center. Collect its extra statistic during the
                // existing pass, keeping the baseline sums in their order.
                let (corrected_sums, _, absolute) = self.centered_sums::<_, _, ABS>(c, center, t);
                sums = corrected_sums;
                corrected_stats =
                    Some(centering::Naive { n: self.n_fit, d: sums.deviations, q: sums.squares, a: absolute });
            } else {
                sums = self.centered_sums::<_, _, TODAY>(c, center, t).0;
            }
            t.section("main");
            let variance = rn(t, "squares / n", Op::Div, sums.squares, nf);
            scale = sqrt(t, "corrected scale", variance);
        }
        let center_error = rn(t, "residual mean", Op::Div, sums.deviations, nf);
        let main = Centering::plain(center, scale);
        t.note("main center", center);
        t.note("main scale", scale);
        let usable = center.is_finite() && scale.is_finite();
        let selected = match controls {
            _ if usable && scale <= SCALE_MIN => centering::Selected {
                route: Route::Dropped,
                centering: main,
                uncertified: None,
                cheap: false,
                inconclusive: None,
            },
            Some(controls) if usable => {
                // a snapshot of pass 2's sums about the first center, taken
                // before #111 can replace main's moments
                let stage = if cheap {
                    let (d, q) = (first_sums.deviations, first_sums.squares);
                    centering::Stage::Cheap(centering::Naive { n: self.n_fit, d, q, a: abs_sum })
                } else {
                    centering::Stage::Compensated(added.moments(self.n_fit, t))
                };
                let first =
                    FirstPass { center: first_center, scale: first_scale, residual_mean: first_residual_mean, stage };
                // Eligibility and rejections still use the baseline state.
                // On a certificate miss, the original ladder retains all
                // its first-center statistics and its anchoring sequence.
                self.select(c, &first, main, corrected_stats, controls, t)
            }
            _ => centering::Selected {
                route: Route::Unchecked,
                centering: main,
                uncertified: None,
                cheap: false,
                inconclusive: None,
            },
        };
        let k = selected.centering;
        t.section("left out");
        let (mut out_lo, mut out_hi, mut out_finite) = (f64::INFINITY, f64::NEG_INFINITY, true);
        let mut hint = 0;
        for i in (0..c.n()).filter(|&i| !self.fits(i)) {
            let v = c.at_seq(i, &mut hint);
            out_finite &= v.is_finite();
            (out_lo, out_hi) = (out_lo.min(v), out_hi.max(v));
            if t.traced() {
                t.note("left-out x", v);
            }
        }
        // columns too constant to use are never swept; h is monotone in x,
        // so the extremes bound every left-out row's difference
        let out_deviation = if out_lo > out_hi { 0.0 } else { k.h(out_lo).abs().max(k.h(out_hi).abs()) };
        let left_out_safe = k.scale <= SCALE_MIN || (out_finite && out_deviation <= LEFT_OUT_Z_MAX * k.scale);
        if t.traced() {
            trace_left_out(t, &k, (out_lo, out_hi, out_finite), out_deviation, left_out_safe);
        }
        ColumnStandardization {
            main,
            centering: k,
            route: selected.route,
            uncertified: selected.uncertified,
            cheap: selected.cheap,
            inconclusive: selected.inconclusive,
            nonfinite,
            left_out_safe,
            center_error,
        }
    }

    /// The sums of squares and of deviations about `center`, in the order
    /// for_each_fitted visits the rows; with ADDED, the added sums too, as
    /// separate variables from the same differences: the naive sum of |e|
    /// (ABS), or the compensated accumulators (COMPENSATED).
    fn centered_sums<C: Col, T: Trace, const ADDED: u8>(
        &self,
        c: &C,
        center: f64,
        t: &mut T,
    ) -> (CenteredSums, centering::Accumulators, f64) {
        let mut sums = CenteredSums { squares: 0.0, deviations: 0.0 };
        let mut added = centering::Accumulators::default();
        let mut abs_sum = 0.0;
        self.for_each_fitted(c, |v| {
            let before = sums;
            let d = v - center;
            // d.powi(2) lowers to a single fmul (fl(e * e) in the certificate model).
            sums.squares += d.powi(2);
            sums.deviations += d;
            if t.traced() {
                let (square, squares, deviations) = (d.powi(2), sums.squares, sums.deviations);
                t.op("e", "sub", &[v, center], d, None, Some(d));
                t.op("today: e^2", "mul", &[d, d], square, None, Some(square));
                t.op("today: squares", "add", &[before.squares, square], squares, None, Some(squares));
                t.op("today: deviations", "add", &[before.deviations, d], deviations, None, Some(deviations));
            }
            if ADDED == ABS {
                let (previous, magnitude) = (abs_sum, d.abs());
                abs_sum += magnitude;
                if t.traced() {
                    t.op("abs e", "abs", &[d], magnitude, None, Some(magnitude));
                    t.op("sum |e|", "add", &[previous, magnitude], abs_sum, None, Some(abs_sum));
                }
            }
            if ADDED == COMPENSATED {
                added.add(d, t);
            }
        });
        t.note("naive squares", sums.squares);
        t.note("naive deviations", sums.deviations);
        (sums, added, abs_sum)
    }

    /// Visits a column's values in the rows being fit: in row_indices' order
    /// with a mask, as gathering does, otherwise in row order.
    #[inline(always)]
    fn for_each_fitted<C: Col>(&self, c: &C, mut visit: impl FnMut(f64)) {
        match self.rows {
            Some(rows) => {
                let mut hint = 0;
                rows.iter().for_each(|&i| visit(c.at_seq(i, &mut hint)));
            }
            None => for_each_value(c, visit),
        }
    }

    fn score_sum(&self, values: &[f64]) -> f64 {
        if self.params.family == Family::Gaussian && !self.params.r_compatible {
            return gaussian::blocked_sum(values);
        }
        seqsum(values)
    }

    fn compute_z(&self, path: &Path, s: &[f64]) -> Vec<f64> {
        let s_sum = self.score_sum(s);
        let nf = self.n_fit as f64;
        path.col_map
            .par_iter()
            .with_min_len(16)
            .map(|&jj| standardized_score(&self.x.col(jj), s, s_sum, &path.centering(jj), nf))
            .collect()
    }

    #[inline(always)]
    fn fits(&self, i: usize) -> bool {
        self.mask.is_none_or(|m| m[i] != 0.0)
    }

    /// Whether params.on_lambda ends the path after lambda il; if so, the
    /// rest of the path is marked unfit.
    fn stopped(&self, path: &mut Path, il: usize) -> Result<bool, String> {
        let Some(on_lambda) = self.params.on_lambda else { return Ok(false) };
        if !on_lambda(path, il)? {
            return Ok(false);
        }
        path.iters[il + 1..].fill(-1);
        Ok(true)
    }

    pub(crate) fn run(&self, standardization: Standardization) -> Result<Path, String> {
        if self.params.family == Family::Gaussian {
            return self.run_gaussian(standardization);
        }
        self.run_binomial(standardization)
    }
}

/// Traces #111's decision: the production outcome (`correction`, from
/// corrected_center) as notes, and corrected_center's ratio and addition as
/// side events, evaluated beside it whether or not production reached them.
fn trace_correction<T: Trace>(
    t: &mut T,
    nonfinite: bool,
    (mean, scale, residual_mean): (f64, f64, f64),
    compatible: bool,
    correction: Option<f64>,
) {
    t.section("#111");
    let flag = |b: bool| f64::from(u8::from(b));
    t.note("nonfinite", flag(nonfinite));
    t.note("compatible", flag(compatible));
    t.note("P111", flag(material_center_error(mean, scale, residual_mean)));
    t.note("center changed", flag(correction.is_some()));
    t.note("corrected center", correction.unwrap_or(mean));
    t.side(true);
    let ratio = rn(t, "residual mean / scale", Op::Div, residual_mean, scale);
    let size = ratio.abs();
    t.op("|residual mean / scale|", "abs", &[ratio], size, None, Some(size));
    rn(t, "corrected center", Op::Add, mean, residual_mean);
    t.side(false);
}

/// Traces the left-out rows' safety check with the same expressions:
/// `out` is (lowest, highest, all finite) over the rows a mask leaves out.
fn trace_left_out<T: Trace>(t: &mut T, k: &Centering, out: (f64, f64, bool), deviation: f64, safe: bool) {
    let (lo, hi, finite) = out;
    let flag = |b: bool| f64::from(u8::from(b));
    t.note("out_lo", lo);
    t.note("out_hi", hi);
    t.note("out_finite", flag(finite));
    t.note("any left out", flag(lo <= hi));
    t.note("out_deviation", deviation);
    t.note("left-out safe", flag(safe));
    // production's own expressions, re-evaluated beside it
    t.side(true);
    if lo <= hi {
        for (name, x) in [("h(out_lo)", lo), ("h(out_hi)", hi)] {
            let e = rn(t, name, Op::Sub, x, k.center);
            if k.anchored {
                rn(t, name, Op::Sub, e, k.offset);
            }
        }
    }
    rn(t, "LEFT_OUT_Z_MAX scale", Op::Mul, LEFT_OUT_Z_MAX, k.scale);
    t.side(false);
}

/// numpy.linspace(start, stop, num), element for element.
fn linspace(start: f64, stop: f64, num: usize) -> Vec<f64> {
    if num == 1 {
        return vec![start];
    }
    let div = (num - 1) as f64;
    let delta = stop - start;
    let step = delta / div;
    let mut y: Vec<f64> =
        (0..num).map(|i| if step == 0.0 { i as f64 / div * delta } else { i as f64 * step } + start).collect();
    y[num - 1] = stop;
    y
}
