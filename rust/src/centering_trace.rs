//! Native-test trace of the certified-centering helpers, for an exact audit
//! outside this crate: every operation the compiled helpers execute, in
//! order, as JSON lines. Native tests only; the library has none of it.
//!
//! `centering_trace_child` reads cases from PYBIGLASSO_TEST_CENTERING_INPUT
//! and writes their traces to PYBIGLASSO_TEST_CENTERING_OUTPUT; see
//! `Case::parse` for the input format and `Recorder` for the events.

use super::super::gaussian::update_blocked;
use super::*;
use ndarray::{Array2, ShapeBuilder};
use std::fmt::Write as _;

/// Records events as JSON lines. Floats are their binary64 bits as
/// unsigned integers; a widened result that is unavailable is null.
#[derive(Default)]
pub(crate) struct Recorder {
    stage: &'static str,
    side: bool,
    pub(crate) lines: Vec<String>,
}

fn bits(v: f64) -> u64 {
    v.to_bits()
}

impl Recorder {
    fn push(&mut self, name: &str, op: &str, rest: &str) {
        let side = if self.side { r#","side":true"# } else { "" };
        self.lines.push(format!(r#"{{"stage":"{}","name":"{}","op":"{}"{}{}}}"#, self.stage, name, op, rest, side));
    }
}

impl Trace for Recorder {
    fn op(
        &mut self,
        name: &'static str,
        op: &'static str,
        inputs: &[f64],
        raw: f64,
        dir: Option<Dir>,
        result: Option<f64>,
    ) {
        let inputs: Vec<String> = inputs.iter().map(|&v| bits(v).to_string()).collect();
        let direction = match dir {
            None => "null",
            Some(Dir::Up) => r#""up""#,
            Some(Dir::Down) => r#""down""#,
        };
        let result = result.map_or("null".to_string(), |v| bits(v).to_string());
        let rest = format!(
            r#","inputs":[{}],"raw":{},"direction":{},"result":{}"#,
            inputs.join(","),
            bits(raw),
            direction,
            result
        );
        self.push(name, op, &rest);
    }
    fn two_sum(&mut self, name: &'static str, a: f64, p: f64, sigma: f64, fields: [f64; 7]) {
        let fields: Vec<String> = fields.iter().map(|&v| bits(v).to_string()).collect();
        let rest =
            format!(r#","a":{},"p":{},"sigma":{},"fields":[{}]"#, bits(a), bits(p), bits(sigma), fields.join(","));
        self.push(name, "twosum", &rest);
    }
    fn note(&mut self, name: &'static str, value: f64) {
        self.push(name, "note", &format!(r#","value":{}"#, bits(value)));
    }
    fn section(&mut self, name: &'static str) {
        self.stage = name;
    }
    fn side(&mut self, on: bool) {
        self.side = on;
    }
    fn traced(&self) -> bool {
        true
    }
}

/// One input column and how it is read.
pub(crate) struct Case {
    /// The column's stored values, as their element type
    values: Values,
    /// row_indices, in their order (repeats allowed)
    rows: Option<Vec<usize>>,
    /// Fit those rows as a 0/1 mask over every row instead of gathering
    mask: bool,
    /// Store the column in chunks of this many rows (an Arrow column)
    chunks: Option<usize>,
    compatible: bool,
    controls: Controls,
}

enum Values {
    F64(Vec<f64>),
    F32(Vec<f32>),
    I64(Vec<i64>),
    U64(Vec<u64>),
    I8(Vec<i8>),
}

impl Values {
    fn len(&self) -> usize {
        match self {
            Values::F64(v) => v.len(),
            Values::F32(v) => v.len(),
            Values::I64(v) => v.len(),
            Values::U64(v) => v.len(),
            Values::I8(v) => v.len(),
        }
    }
}

impl Case {
    /// One line of space-separated key=value fields:
    /// - `dtype=f64|f32|i64|u64|i8` (default f64)
    /// - `values=v,v,...`: binary64 bits for f64, binary32 bits for f32,
    ///   decimal integers otherwise
    /// - `rows=i,i,...`, with `select=gather` (default) or `select=mask`
    /// - `chunks=k`: an Arrow-style column of k-row chunks
    /// - `compat=1`: compatibility mode (the ladder doesn't run)
    /// - `tau=bits`: the target, as binary64 bits
    /// - `fail=cheap,ordinary,rescaled,anchored,reanchored,sums`: forced
    ///   failures (`cheap` is the cheap first Ordinary test)
    /// - `ordinary=cheap|audited`: the Ordinary certificate (default: the
    ///   build's)
    pub(crate) fn parse(line: &str) -> Result<Self, String> {
        let (mut dtype, mut raw, mut rows, mut mask, mut chunks) = ("f64", "", None, false, None);
        let (mut compatible, mut controls) = (false, Controls::default());
        for field in line.split_whitespace() {
            let (key, value) = field.split_once('=').ok_or(format!("bad field {field}"))?;
            let list = |v: &str| -> Result<Vec<u64>, String> {
                v.split(',').filter(|s| !s.is_empty()).map(|s| s.parse::<u64>().map_err(|e| e.to_string())).collect()
            };
            match key {
                "dtype" => dtype = value,
                "values" => raw = value,
                "rows" => rows = Some(list(value)?.into_iter().map(|i| i as usize).collect()),
                "select" => mask = value == "mask",
                "chunks" => chunks = Some(value.parse::<usize>().map_err(|e| e.to_string())?),
                "compat" => compatible = value == "1",
                "ordinary" => controls.cheap = value == "cheap",
                "tau" => {
                    controls.tau = f64::from_bits(value.parse().map_err(|e: std::num::ParseIntError| e.to_string())?)
                }
                "fail" => {
                    for name in value.split(',') {
                        match name {
                            "cheap" => controls.fail.cheap = true,
                            "ordinary" => controls.fail.ordinary = true,
                            "rescaled" => controls.fail.rescaled = true,
                            "anchored" => controls.fail.anchored = true,
                            "reanchored" => controls.fail.reanchored = true,
                            "sums" => controls.fail.sums = true,
                            _ => return Err(format!("unknown check {name}")),
                        }
                    }
                }
                _ => return Err(format!("unknown key {key}")),
            }
        }
        let ints = |v: &str| -> Result<Vec<i64>, String> {
            v.split(',').filter(|s| !s.is_empty()).map(|s| s.parse::<i64>().map_err(|e| e.to_string())).collect()
        };
        let unsigned = |v: &str| -> Result<Vec<u64>, String> {
            v.split(',').filter(|s| !s.is_empty()).map(|s| s.parse::<u64>().map_err(|e| e.to_string())).collect()
        };
        let values = match dtype {
            "f64" => Values::F64(unsigned(raw)?.into_iter().map(f64::from_bits).collect()),
            "f32" => Values::F32(unsigned(raw)?.into_iter().map(|b| f32::from_bits(b as u32)).collect()),
            "i64" => Values::I64(ints(raw)?),
            "u64" => Values::U64(unsigned(raw)?),
            "i8" => Values::I8(ints(raw)?.into_iter().map(|v| v as i8).collect()),
            _ => return Err(format!("unknown dtype {dtype}")),
        };
        if values.len() == 0 {
            return Err("no values".into());
        }
        if rows.as_ref().is_some_and(|r: &Vec<usize>| r.is_empty() || r.iter().any(|&i| i >= values.len())) {
            return Err("rows must be nonempty and in range".into());
        }
        Ok(Case { values, rows, mask, chunks, compatible, controls })
    }

    /// The case's trace: the standardization of the column, then each
    /// fitted row's standardized value as the Gaussian residual-update
    /// kernel computes it.
    pub(crate) fn trace(&self) -> Vec<String> {
        let n = self.values.len();
        let chunk = self.chunks.unwrap_or(n).max(1);
        macro_rules! mapped {
            ($v:expr, $variant:ident) => {{
                let chunks = $v.chunks(chunk).map(MappedCol::$variant).collect();
                MappedX { columns: vec![ChunkedColumn::new(chunks, n).unwrap()] }
            }};
        }
        match &self.values {
            Values::F64(v) if self.chunks.is_none() => {
                let a = Array2::from_shape_vec((n, 1).f(), v.clone()).unwrap();
                self.trace_design(&ContigX::<_, true> { x: a.view() })
            }
            Values::F64(v) => self.trace_design(&mapped!(v, F64)),
            Values::F32(v) => self.trace_design(&mapped!(v, F32)),
            Values::I64(v) => self.trace_design(&mapped!(v, I64)),
            Values::U64(v) => self.trace_design(&mapped!(v, U64)),
            Values::I8(v) => self.trace_design(&mapped!(v, I8)),
        }
    }

    fn trace_design<D: Design>(&self, x: &D) -> Vec<String> {
        let n = x.nrow();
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
            r_compatible: self.compatible,
            ybar: 0.0,
            null_deviance: 1.0,
            on_lambda: None,
        };
        let controls = (!self.compatible).then_some(&self.controls);
        let mut rec = Recorder::default();
        match (&self.rows, self.mask) {
            (None, _) => {
                let y = vec![0.0; n];
                let fit = Fit { x, y: &y, params: &params, mask: None, rows: None, n_fit: n };
                trace_fit(&fit, controls, &mut rec);
            }
            (Some(rows), false) => {
                let gathered = GatherX { x: GatherRef(x), idx: rows };
                let y = vec![0.0; rows.len()];
                let fit = Fit { x: &gathered, y: &y, params: &params, mask: None, rows: None, n_fit: rows.len() };
                trace_fit(&fit, controls, &mut rec);
            }
            (Some(rows), true) => {
                let mut mask = vec![0.0; n];
                rows.iter().for_each(|&i| mask[i] = 1.0);
                let y = vec![0.0; n];
                let fit = Fit { x, y: &y, params: &params, mask: Some(&mask), rows: Some(rows), n_fit: rows.len() };
                trace_fit(&fit, controls, &mut rec);
            }
        }
        rec.lines
    }
}

/// A borrowed design, so GatherX can wrap one.
struct GatherRef<'a, D>(&'a D);
impl<D: Design> Design for GatherRef<'_, D> {
    type C<'b>
        = D::C<'b>
    where
        Self: 'b;
    fn col(&self, j: usize) -> Self::C<'_> {
        self.0.col(j)
    }
    fn ncol(&self) -> usize {
        self.0.ncol()
    }
    fn nrow(&self) -> usize {
        self.0.nrow()
    }
}

fn trace_fit<D: Design>(fit: &Fit<'_, D>, controls: Option<&Controls>, rec: &mut Recorder) {
    let column = fit.x.col(0);
    let s = fit.standardize_column(&column, controls, rec);
    rec.section("result");
    rec.note("route", f64::from(s.route as u8));
    rec.note("reason", f64::from(s.uncertified.map_or(0, |u| u as u8)));
    for (name, v) in [
        ("main center", s.main.center),
        ("main scale", s.main.scale),
        ("main residual mean", s.center_error),
        ("center", s.centering.center),
        ("offset", s.centering.offset),
        ("scale", s.centering.scale),
        ("anchored", f64::from(u8::from(s.centering.anchored))),
        ("cheap_ordinary", f64::from(u8::from(s.cheap))),
        ("nonfinite", f64::from(u8::from(s.nonfinite))),
        ("left-out safe", f64::from(u8::from(s.left_out_safe))),
    ] {
        rec.note(name, v);
    }
    if s.nonfinite || !s.centering.scale.is_finite() || s.centering.scale <= 0. {
        return;
    }
    // The Gaussian kernel's standardized values: every path of the kernel
    // (SIMD body, tail, masked rows) updates r - shift * z, so shifting a
    // residual of -0 by -1 leaves r = -0 - (-1 * z) = z exactly in the
    // fitted rows, signed zeros included: -0 - (+0) = -0 for z = -0 and
    // -0 - (-0) = +0 for z = +0. (From +0, both zeros would read as +0.)
    rec.section("kernel z");
    let mut residual = Rows::new(fit.x.nrow(), -0.0);
    update_blocked(&column, &mut residual, fit.mask, -1.0, &s.centering);
    // Each row's operations as the kernel's expression states them, then
    // the kernel's own result, which must be the last division's: the
    // kernel runs in SIMD registers, where no event can be emitted, so its
    // operations are evaluated here in scalar form beside it.
    let k = s.centering;
    let mut hint = 0;
    for i in (0..fit.x.nrow()).filter(|&i| fit.fits(i)) {
        let x = column.at_seq(i, &mut hint);
        rec.side(true);
        let mut h = rn(rec, "kernel: x - center", Op::Sub, x, k.center);
        if k.anchored {
            h = rn(rec, "kernel: - offset", Op::Sub, h, k.offset);
        }
        rn(rec, "kernel: / scale", Op::Div, h, k.scale);
        rec.side(false);
        rec.push("kernel z", "kernel", &format!(r#","x":{},"z":{}"#, bits(x), bits(residual[i])));
    }
}

#[test]
fn centering_trace_child() {
    let (Some(input), Some(output)) =
        (std::env::var_os("PYBIGLASSO_TEST_CENTERING_INPUT"), std::env::var_os("PYBIGLASSO_TEST_CENTERING_OUTPUT"))
    else {
        return;
    };
    let mut out = String::new();
    for (k, line) in std::fs::read_to_string(input).unwrap().lines().enumerate() {
        if line.trim().is_empty() || line.starts_with('#') {
            continue;
        }
        writeln!(out, r#"{{"case":{k}}}"#).unwrap();
        match Case::parse(line) {
            Ok(case) => case.trace().iter().for_each(|l| writeln!(out, "{l}").unwrap()),
            Err(e) => writeln!(out, r#"{{"case":{k},"error":"{e}"}}"#).unwrap(),
        }
    }
    std::fs::write(output, out).unwrap();
}

#[test]
fn kernel_readback_keeps_the_sign_of_a_zero() {
    // The audit's two witnesses: in the first, row 1, -2^-1074 about center
    // +0 with scale sqrt(32), divides to -0; the second holds +-0, +-2^-1074
    // and +-1. Each also repeated, so the column has a SIMD body as well as
    // a tail.
    let witnesses = [
        "0,9223372036854775809,4620693217682128896,13844065254536904704",
        "0,9223372036854775808,1,9223372036854775809,4607182418800017408,13830554455654793216",
    ];
    for values in witnesses.iter().flat_map(|one| [one.to_string(), [*one; 4].join(",")]) {
        for extra in ["", " compat=1"] {
            let case = Case::parse(&format!("values={values} dtype=f64 tau=4487126258331716666{extra}")).unwrap();
            let lines = case.trace();
            let divisions: Vec<&String> = lines.iter().filter(|l| l.contains(r#""name":"kernel: / scale""#)).collect();
            let kernels: Vec<&String> = lines.iter().filter(|l| l.contains(r#""op":"kernel""#)).collect();
            assert_eq!(divisions.len(), kernels.len());
            assert!(!kernels.is_empty());
            let field = |line: &str, key: &str| -> u64 {
                let rest = &line[line.find(key).unwrap() + key.len()..];
                rest[..rest.find([',', '}']).unwrap()].parse().unwrap()
            };
            let mut negative_zero = 0;
            for (division, kernel) in divisions.iter().zip(&kernels) {
                let z = field(kernel, r#""z":"#);
                assert_eq!(field(division, r#""raw":"#), z, "{kernel}");
                negative_zero += usize::from(z == (-0f64).to_bits());
            }
            assert!(negative_zero > 0, "the case must divide to -0");
        }
    }
}
