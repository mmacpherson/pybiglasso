//! The kernels against plain scalar sums, bit for bit: at every SIMD width
//! this CPU runs, through every kind of column, bounds-checked or not, across
//! chunk and tail sizes, serial and threaded.

use super::*;
use ndarray::{Array2, ShapeBuilder};

#[test]
fn intercept_solves_weighted_normal_equation_with_shared_weight_sum() {
    let n = 20;
    let mut st = State {
        eta: Rows::new(n, 2.0),
        irls_work: Rows::new(n, 0.0),
        w: Rows::new(n, 0.0),
        s: Rows::new(n, 0.0),
        r: Rows::new(n, 0.0),
        beta: vec![],
        active: vec![],
        strong: vec![],
        z: vec![],
        intercept: 0.5,
        sum_w_residuals: 0.0,
    };
    for i in 0..n {
        st.w[i] = [0.125, 0.25, 0.375, 0.5][i % 4];
        st.r[i] = [-1.0, 0.0, 1.0, 2.0][i % 4];
    }
    // Each block has sum(w) = sum(w*r) = 1.25, hence shift = 1.
    // All terms are dyadic: these expectations need no rounding allowance.
    let sum_w = seqsum(&st.w);
    assert_eq!(sum_w, 6.25);
    assert_eq!(Fit::<ContigX<f64, true>>::update_intercept(&mut st, sum_w), 1.5);
    assert_eq!(st.intercept, 1.5);
    assert_eq!(st.sum_w_residuals, 0.0);
    assert_eq!(seqsum(&st.w), sum_w);
    for i in 0..n {
        assert_eq!(st.r[i], [-2.0, -1.0, 0.0, 1.0][i % 4]);
        assert_eq!(st.eta[i], 3.0);
    }
}

#[test]
fn irls_matches_row_formulas_and_sequential_loss() {
    for compatible in [false, true] {
        for wrong_label in [false, true] {
            check_irls_row_formulas(compatible, wrong_label);
        }
    }
}

fn check_irls_row_formulas(compatible: bool, wrong_label: bool) {
    // Independent specifications: R's boundary and glmnet's pmin=1e-9.
    // Neighbors pin the strict comparison, including the new default cutoff.
    let cutoff = if compatible { 10.0 } else { libm::log(1.0 / 1e-9 - 1.0) };
    let floor = if compatible { 0.0001 } else { 1e-9 * (1.0 - 1e-9) };
    let probes = [
        -1000.0,
        -cutoff.next_up(),
        -cutoff,
        -cutoff.next_down(),
        -11.0,
        -10.0,
        -0.7,
        0.0,
        0.7,
        10.0,
        11.0,
        cutoff.next_down(),
        cutoff,
        cutoff.next_up(),
        1000.0,
    ];
    for n in [7, CHUNK + 1, PAR_IRLS_ROWS - 1, PAR_IRLS_ROWS, PAR_IRLS_ROWS + 7, 40_003] {
        let eta: Vec<f64> = (0..n).map(|i| probes[i % probes.len()]).collect();
        let y: Vec<f64> = eta.iter().map(|&e| if (e > 0.0) != wrong_label { 1.0 } else { 0.0 }).collect();
        let mask: Vec<f64> = (0..n).map(|i| if i % 3 == 0 { 0.0 } else { 1.0 }).collect();
        let array = Array2::<f64>::zeros((n, 1).f());
        let x = ContigX::<f64, true> { x: array.view() };
        let pf = [1.0];
        let params = Params {
            family: Family::Binomial,
            alpha: 1.0,
            lambdas: None,
            nlambda: 2,
            eps: 1e-7,
            lambda_min: 0.05,
            lambda_log_scale: true,
            penalty_factor: &pf,
            dfmax: 2,
            max_iter: 100,
            stop_on_saturation: true,
            r_compatible: compatible,
            ybar: 0.5,
            null_deviance: 1.0,
            on_lambda: None,
        };
        for masked in [false, true] {
            let fit = Fit { x: &x, y: &y, params: &params, mask: masked.then_some(&mask), rows: None, n_fit: n };
            for threads in [1, 2, 6] {
                let mut st = State {
                    eta: Rows::new(n, 0.0),
                    irls_work: Rows::new(n, f64::NAN),
                    w: Rows::new(n, f64::NAN),
                    s: Rows::new(n, f64::NAN),
                    r: Rows::new(n, f64::NAN),
                    beta: vec![],
                    active: vec![],
                    strong: vec![],
                    z: vec![],
                    intercept: 0.0,
                    sum_w_residuals: 0.0,
                };
                st.eta.copy_from_slice(&eta);
                if masked {
                    for i in (0..n).filter(|&i| mask[i] == 0.0) {
                        st.eta[i] = f64::NAN;
                    }
                }
                let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
                let loss = pool.install(|| fit.update_irls(&mut st));
                let mut expected_loss = 0.0;
                for i in 0..n {
                    let (w, s, r) = if masked && mask[i] == 0.0 {
                        (0.0, 0.0, 0.0)
                    } else {
                        // The clipped Bernoulli row equations, independently
                        // of the driver and its serial/parallel dispatch.
                        let p = if eta[i] > cutoff {
                            1.0
                        } else if eta[i] < -cutoff {
                            0.0
                        } else {
                            let e = libm::exp(eta[i]);
                            e / (1.0 + e)
                        };
                        let w = if eta[i].abs() > cutoff { floor } else { p * (1.0 - p) };
                        let s = y[i] - p;
                        let term = if y[i] == 1.0 { libm::log(p) } else { libm::log(1.0 - p) };
                        expected_loss += term;
                        (w, s, s / w)
                    };
                    assert!(w.is_finite() && r.is_finite());
                    assert!(w > 0.0 || masked && mask[i] == 0.0);
                    for (actual, expected) in [(st.w[i], w), (st.s[i], s), (st.r[i], r)] {
                        assert_eq!(
                            actual.to_bits(),
                            expected.to_bits(),
                            "n={n}, row={i}, threads={threads}, masked={masked}"
                        );
                    }
                }
                assert_eq!(loss.to_bits(), (-expected_loss).to_bits());
            }
        }
    }
}

#[test]
fn null_model_counts_only_selected_rows() {
    let y = [0.0, 1.0, f64::NAN, 0.0];
    let rows = [1, 3, 1, 0];
    let (mean, loss) = null_model(&y, Some(&rows)).unwrap();
    assert_eq!(mean, 0.5);
    // Four balanced Bernoulli observations: negative log likelihood = 4 ln(2).
    assert_eq!(loss, 4.0 * std::f64::consts::LN_2);
}

#[test]
fn null_model_rejects_invalid_selected_responses() {
    assert!(null_model(&[], None).is_err());
    assert!(null_model(&[0.0, 0.0], None).is_err());
    assert!(null_model(&[1.0, f64::NAN], None).is_err());
}

/// Values of mixed sign and magnitude, so that summing in a different order
/// changes the last bits; deterministic, so a failure reproduces.
fn values(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
            u * 10f64.powi((s % 9) as i32 - 4)
        })
        .collect()
}

/// The order the kernels promise, written plainly: within each CHUNK of
/// rows, row i of a whole block of LANES goes to accumulator i % LANES, the
/// accumulators are combined, and the rest of the rows follow in order; the
/// chunks' sums are added in order.
fn ordered_sum(terms: &[f64]) -> f64 {
    let mut chunks = terms.chunks(CHUNK).map(|chunk| {
        let body = chunk.len() / LANES * LANES;
        let mut lanes = [0.0; LANES];
        for (i, t) in chunk[..body].iter().enumerate() {
            lanes[i % LANES] += t;
        }
        let mut tail = 0.0;
        for t in &chunk[body..] {
            tail += t;
        }
        combine(&lanes) + tail
    });
    let first = chunks.next().expect("rows");
    chunks.fold(first, |a, b| a + b)
}

/// A pass's sums, r and eta, from the formulas one row at a time.
fn reference(
    shift: Option<(&[f64], f64, f64)>,
    next: Option<&[f64]>,
    r: &[f64],
    eta: &[f64],
    w: &[f64],
) -> ([f64; 4], Vec<f64>, Vec<f64>) {
    let (mut r, mut eta) = (r.to_vec(), eta.to_vec());
    let n = r.len();
    let mut terms = [vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; n]];
    for i in 0..n {
        if let Some((xp, delta, c)) = shift {
            let d = delta * (xp[i] - c);
            r[i] -= d;
            eta[i] += d;
            terms[0][i] = w[i] * r[i];
        }
        if let Some(xn) = next {
            let wx = w[i] * xn[i];
            terms[1][i] = wx * r[i];
            terms[2][i] = wx * xn[i];
            terms[3][i] = wx;
        }
    }
    let sum =
        |q: usize| if (q == 0 && shift.is_some()) || (q > 0 && next.is_some()) { ordered_sum(&terms[q]) } else { 0.0 };
    ([sum(0), sum(1), sum(2), sum(3)], r, eta)
}

fn bits(s: Sums<f64>) -> [u64; 4] {
    [s.wr, s.xwr, s.wxx, s.wx].map(f64::to_bits)
}

fn bits_of(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// A run's name, sums, r and eta.
type Run = (String, Sums<f64>, Vec<f64>, Vec<f64>);

/// A pass at every width this CPU runs, then as the solver runs it (the
/// widest width) on one thread and on four.
fn every_way<C: Col, const SHIFT: bool, const MOMENTS: bool, const ANCHORED: bool>(
    pass: &Pass<C, SHIFT, MOMENTS, ANCHORED>,
    r: &[f64],
    eta: &[f64],
    w: &[f64],
) -> Vec<Run> {
    let mut out = vec![];
    macro_rules! at {
        ($name:expr, $simd:expr) => {{
            let (mut r, mut eta) = (r.to_vec(), eta.to_vec());
            let sums = Simd::vectorize($simd, Chunks { pass, i0: 0, r: &mut r, eta: &mut eta, w });
            out.push(($name.to_string(), sums, r, eta));
        }};
    }
    at!("scalar", pulp::Scalar);
    at!("scalar128b", pulp::Scalar128b);
    at!("scalar256b", pulp::Scalar256b);
    at!("scalar512b", pulp::Scalar512b);
    #[cfg(target_arch = "x86_64")]
    {
        if let Some(simd) = pulp::x86::V3::try_new() {
            at!("avx2", simd);
        }
        if let Some(simd) = pulp::x86::V4::try_new() {
            at!("avx512", simd);
        }
    }
    for threads in [1, 4] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().expect("pool");
        let (mut r, mut eta) = (r.to_vec(), eta.to_vec());
        let sums = pool.install(|| pass.sweep(r.len(), &mut r, &mut eta, w));
        out.push((format!("sweep, {threads} threads"), sums, r, eta));
    }
    out
}

fn check<C: Col, const SHIFT: bool, const MOMENTS: bool>(
    what: &str,
    pass: &Pass<C, SHIFT, MOMENTS>,
    want: ([f64; 4], Vec<f64>, Vec<f64>),
    r: &[f64],
    eta: &[f64],
    w: &[f64],
) {
    let (sums, r_want, eta_want) = want;
    for (how, got, r_got, eta_got) in every_way(pass, r, eta, w) {
        assert_eq!(bits(got), sums.map(f64::to_bits), "{what}, {how}: sums");
        assert_eq!(bits_of(&r_got), bits_of(&r_want), "{what}, {how}: r");
        assert_eq!(bits_of(&eta_got), bits_of(&eta_want), "{what}, {how}: eta");
    }
}

/// Row counts: all tail, one block, a block and a tail, one chunk, chunks
/// with a tail, and tall enough to share chunks across threads.
const SIZES: [usize; 7] = [5, 8, 13, CHUNK, 3 * CHUNK + 11, PAR_ROWS, PAR_ROWS + 3 * CHUNK + 5];

/// Every pass, on one column's fit rows `x` and `y`, read through `col_x`
/// and `col_y`.
fn check_passes<C: Col>(what: &str, col_x: &C, col_y: &C, x: &[f64], y: &[f64]) {
    let n = x.len();
    let (r, eta) = (values(n, 3), values(n, 4));
    let w: Vec<f64> = values(n, 5).iter().map(|v| v.abs()).collect();
    let (delta, c) = (0.37, 1.25);
    check(
        &format!("{what}, n={n}, shift"),
        &Pass::shift(col_x, delta, c),
        reference(Some((x, delta, c)), None, &r, &eta, &w),
        &r,
        &eta,
        &w,
    );
    check(
        &format!("{what}, n={n}, moments"),
        &Pass::moments(col_y),
        reference(None, Some(y), &r, &eta, &w),
        &r,
        &eta,
        &w,
    );
    check(
        &format!("{what}, n={n}, shift then moments"),
        &Pass::shift_then_moments(col_x, delta, c, col_y),
        reference(Some((x, delta, c)), Some(y), &r, &eta, &w),
        &r,
        &eta,
        &w,
    );
}

/// Each test below runs bounds-checked reads of X and unchecked ones.
macro_rules! checked_and_not {
    ($body:ident) => {
        $body::<true>("checked");
        $body::<false>("unchecked");
    };
}

#[test]
fn passes_contiguous() {
    fn run<const CHECKED: bool>(how: &str) {
        for n in SIZES {
            let (x, y) = (values(n, 1), values(n, 2));
            check_passes(&format!("contiguous, {how}"), &Contig::<_, CHECKED>(&x[..]), &Contig(&y[..]), &x, &y);
            let x32: Vec<f32> = x.iter().map(|&v| v as f32).collect();
            let y32: Vec<f32> = y.iter().map(|&v| v as f32).collect();
            let (xf, yf): (Vec<f64>, Vec<f64>) =
                (x32.iter().map(|&v| v as f64).collect(), y32.iter().map(|&v| v as f64).collect());
            check_passes(
                &format!("contiguous f32, {how}"),
                &Contig::<_, CHECKED>(&x32[..]),
                &Contig(&y32[..]),
                &xf,
                &yf,
            );
        }
    }
    checked_and_not!(run);
}

#[test]
fn packed_bits_preserve_pass_order_at_every_offset_and_tail() {
    for n in SIZES {
        for offset in 0..8 {
            let x: Vec<f64> = (0..n).map(|i| ((i * 17 + 3) % 7 < 3) as u8 as f64).collect();
            let mut bytes = vec![0u8; (n + offset).div_ceil(8)];
            for i in 0..n {
                bytes[(offset + i) / 8] |= (x[i] as u8) << ((offset + i) % 8);
            }
            let col = MappedCol::Bits { bytes: &bytes, offset, len: n };
            check_passes("packed bits", &col, &col, &x, &x);
        }
    }
}

#[test]
fn packed_lookup_matches_every_byte_including_positive_zero() {
    for byte in 0..=u8::MAX {
        let bytes = [byte];
        let col = MappedCol::Bits { bytes: &bytes, offset: 0, len: LANES };
        let want: [u64; LANES] = std::array::from_fn(|i| f64::from((byte >> i) & 1).to_bits());
        assert_eq!(col.block(0).map(f64::to_bits), want);
        let mut row = 0;
        for_each_value(&col, |value| {
            assert_eq!(value.to_bits(), want[row]);
            row += 1;
        });
        assert_eq!(row, LANES);
        let mut hint = 0;
        for (i, expected) in want.into_iter().enumerate() {
            assert_eq!(col.at(i).to_bits(), expected);
            assert_eq!(col.at_seq(i, &mut hint).to_bits(), expected);
        }
    }
}

#[test]
fn packed_lookup_retains_signed_zero_in_coordinate_updates() {
    let x = [0.0; LANES];
    let (r, eta, w) = ([-0.0; LANES], [-0.0; LANES], [1.0; LANES]);
    let col = MappedCol::Bits { bytes: &[0], offset: 0, len: LANES };
    check(
        "packed zero multiply must not be skipped",
        &Pass::shift(&col, -1.0, 0.0),
        reference(Some((&x, -1.0, 0.0)), None, &r, &eta, &w),
        &r,
        &eta,
        &w,
    );
}

#[test]
fn independently_chunked_columns_preserve_kernel_blocks() {
    for n in SIZES {
        let x: Vec<f64> = (0..n).map(|i| ((i * 17 + 3) % 7 < 3) as u8 as f64).collect();
        for size in [1, 7, 8, 9, 2047, 2048, 2049] {
            let mut primitive = vec![MappedCol::F64(&[])];
            primitive.extend(x.chunks(size).map(MappedCol::F64));
            primitive.push(MappedCol::F64(&[]));
            let storage = ChunkedColumn::new(primitive, n).unwrap();
            let col = MappedX { columns: vec![storage] };
            check_passes("chunked primitive", &col.col(0), &col.col(0), &x, &x);

            let bytes: Vec<Vec<u8>> = x
                .chunks(size)
                .enumerate()
                .map(|(k, chunk)| {
                    let offset = k % 8;
                    let mut bitmap = vec![0u8; (offset + chunk.len()).div_ceil(8)];
                    for (i, &v) in chunk.iter().enumerate() {
                        bitmap[(offset + i) / 8] |= (v as u8) << ((offset + i) % 8);
                    }
                    bitmap
                })
                .collect();
            let mut packed = vec![MappedCol::Bits { bytes: &[], offset: 0, len: 0 }];
            packed.extend(bytes.iter().zip(x.chunks(size)).enumerate().map(|(k, (bytes, chunk))| MappedCol::Bits {
                bytes,
                offset: k % 8,
                len: chunk.len(),
            }));
            let storage = ChunkedColumn::new(packed, n).unwrap();
            let col = MappedX { columns: vec![storage] };
            check_passes("chunked packed", &col.col(0), &col.col(0), &x, &x);
        }
    }
}

#[test]
fn chunked_reads_in_any_order_match_the_values() {
    // block_seq and at_seq step a hint through one ascending pass; reads in
    // any other order fall back to searching and must give the same values.
    let n = 61;
    let x: Vec<f64> = (0..n).map(|i| i as f64).collect();
    let mut chunks = vec![MappedCol::F64(&[])];
    chunks.extend(x.chunks(9).map(MappedCol::F64));
    let design = MappedX { columns: vec![ChunkedColumn::new(chunks, n).unwrap()] };
    let col = design.col(0);
    let mut hint = 0;
    for i in (0..n).rev().chain([0, 40, 3, 59]) {
        assert_eq!(col.at_seq(i, &mut hint), x[i]);
    }
    let mut hint = 0;
    for i0 in (0..=n - LANES).rev().chain([0, 30, 2]) {
        assert_eq!(col.block_seq(i0, &mut hint), std::array::from_fn(|k| x[i0 + k]));
    }
}

#[test]
fn chunk_runs_preserve_the_requested_block_grid_through_spans() {
    let n = 3 * CHUNK + 13;
    let x = values(n, 12);
    for size in [1, 7, 8, 9, CHUNK - 1, CHUNK + 3] {
        let mut chunks = vec![MappedCol::F64(&[])];
        for part in x.chunks(size) {
            chunks.extend([MappedCol::F64(part), MappedCol::F64(&[])]);
        }
        let design = MappedX { columns: vec![ChunkedColumn::new(chunks, n).unwrap()] };
        let col = design.col(0);
        for offset in [0, 1, 7, CHUNK - 3] {
            let span = Span { col: &col, i0: offset, n: n - offset };
            let mut start = 0;
            while start < span.n() {
                let (run, end) = span.run(start, span.n());
                assert!(start < end && end <= span.n());
                assert_eq!(run.n(), end - start);
                if end != span.n() {
                    assert_eq!((end - start) % LANES, 0);
                }
                for i in 0..run.n() {
                    assert_eq!(run.at(i).to_bits(), x[offset + start + i].to_bits());
                }
                for i in (0..run.n() / LANES * LANES).step_by(LANES) {
                    assert_eq!(
                        run.block(i).map(f64::to_bits),
                        std::array::from_fn(|k| x[offset + start + i + k].to_bits()),
                    );
                }
                start = end;
            }
            let mut sum = 0.0;
            for_each_value(&span, |v| sum += v);
            let want = x[offset..].iter().fold(0.0, |sum, &v| sum + v);
            assert_eq!(sum.to_bits(), want.to_bits());
        }
    }
}

#[test]
fn packed_run_slices_keep_only_their_logical_bits() {
    let n = 53usize;
    let x: Vec<f64> = (0..n).map(|i| ((i * 17 + 3) % 7 < 3) as u8 as f64).collect();
    for offset in 0..8 {
        let mut bytes = vec![0u8; (offset + n).div_ceil(8)];
        for (i, &v) in x.iter().enumerate() {
            bytes[(offset + i) / 8] |= (v as u8) << ((offset + i) % 8);
        }
        let col = MappedCol::Bits { bytes: &bytes, offset, len: n };
        for start in 0..=n {
            for len in 0..=n - start {
                let run = col.slice(start, len);
                assert_eq!(run.n(), len);
                for i in 0..len {
                    assert_eq!(run.at(i), x[start + i]);
                }
                for i in (0..len / LANES * LANES).step_by(LANES) {
                    assert_eq!(run.block(i), std::array::from_fn(|k| x[start + i + k]));
                }
            }
        }
    }
}

#[test]
fn mixed_independent_runs_preserve_fused_passes_and_dot() {
    for n in SIZES {
        let x = values(n, 13);
        let y: Vec<f64> = (0..n).map(|i| ((i * 17 + 3) % 7 < 3) as u8 as f64).collect();
        for (xs, ys) in [(7, 11), (CHUNK - 3, CHUNK + 1), (CHUNK + 3, CHUNK - 1)] {
            let floats = x.chunks(xs).map(MappedCol::F64).collect();
            let bytes: Vec<Vec<u8>> = y
                .chunks(ys)
                .enumerate()
                .map(|(k, part)| {
                    let offset = k % 8;
                    let mut bytes = vec![0; (offset + part.len()).div_ceil(8)];
                    for (i, &v) in part.iter().enumerate() {
                        bytes[(offset + i) / 8] |= (v as u8) << ((offset + i) % 8);
                    }
                    bytes
                })
                .collect();
            let bits = bytes
                .iter()
                .zip(y.chunks(ys))
                .enumerate()
                .map(|(k, (bytes, part))| MappedCol::Bits { bytes, offset: k % 8, len: part.len() })
                .collect();
            let design =
                MappedX { columns: vec![ChunkedColumn::new(floats, n).unwrap(), ChunkedColumn::new(bits, n).unwrap()] };
            check_passes("independent float/bool runs", &design.col(0), &design.col(1), &x, &y);
            let s = values(n, 14);
            for (j, values) in [&x, &y].into_iter().enumerate() {
                let body = n / LANES * LANES;
                let mut lanes = [0.0; LANES];
                for i in 0..body {
                    lanes[i % LANES] += values[i] * s[i];
                }
                let mut tail = 0.0;
                for i in body..n {
                    tail += values[i] * s[i];
                }
                assert_eq!(dot_col(&design.col(j), &s).to_bits(), (combine(&lanes) + tail).to_bits());
            }
        }
    }
}

#[test]
fn mapped_runs_preserve_every_primitive_conversion() {
    for n in [13, PAR_ROWS + 11] {
        macro_rules! primitive {
            ($kind:ident, $type:ty) => {{
                let x: Vec<$type> = (0..n).map(|i| ((i * 17 % 11) as i64 - 5) as $type).collect();
                let y: Vec<$type> = (0..n).map(|i| ((i * 13 % 7) as i64 - 3) as $type).collect();
                // Includes wrapped unsigned values above 2^53, converted as
                // on the ndarray path; expected arithmetic is the row formula.
                let xf: Vec<f64> = x.iter().map(|&v| v as f64).collect();
                let yf: Vec<f64> = y.iter().map(|&v| v as f64).collect();
                let design = MappedX {
                    columns: vec![
                        ChunkedColumn::new(x.chunks(CHUNK - 3).map(MappedCol::$kind).collect(), n).unwrap(),
                        ChunkedColumn::new(y.chunks(CHUNK + 1).map(MappedCol::$kind).collect(), n).unwrap(),
                    ],
                };
                check_passes(stringify!($kind), &design.col(0), &design.col(1), &xf, &yf);
            }};
        }
        primitive!(F64, f64);
        primitive!(F32, f32);
        primitive!(I8, i8);
        primitive!(U8, u8);
        primitive!(I16, i16);
        primitive!(U16, u16);
        primitive!(I32, i32);
        primitive!(U32, u32);
        primitive!(I64, i64);
        primitive!(U64, u64);
    }
}

#[test]
#[should_panic]
fn packed_block_rejects_an_index_that_would_wrap() {
    MappedCol::Bits { bytes: &[0xff, 0xff], offset: 7, len: 8 }.block(usize::MAX - 6);
}

#[test]
fn passes_strided() {
    fn run<const CHECKED: bool>(how: &str) {
        for n in SIZES {
            // C order: each column's elements three apart
            let x = Array2::from_shape_vec((n, 3), values(3 * n, 6)).expect("shape");
            let (cx, cy) = (Strided::<_, CHECKED>(x.column(0)), Strided(x.column(2)));
            check_passes(&format!("strided, {how}"), &cx, &cy, &x.column(0).to_vec(), &x.column(2).to_vec());
        }
    }
    checked_and_not!(run);
}

#[test]
fn passes_contiguous_int8_with_exact_signed_conversion() {
    fn run<const CHECKED: bool>(how: &str) {
        for n in SIZES {
            // Every int8 value, including -128 and 127; conversion to f64 is
            // exact. The reference sums the independently expanded scalars
            // in the specified LANES/CHUNK order, with no fitted oracle.
            let x: Vec<i8> = (0..n).map(|i| (i % 256) as i16 - 128).map(|v| v as i8).collect();
            let y: Vec<i8> = (0..n).map(|i| ((i * 71 + 53) % 256) as i16 - 128).map(|v| v as i8).collect();
            let xf: Vec<f64> = x.iter().map(|&v| v as f64).collect();
            let yf: Vec<f64> = y.iter().map(|&v| v as f64).collect();
            check_passes(
                &format!("contiguous int8, {how}"),
                &Contig::<_, CHECKED>(&x),
                &Contig::<_, CHECKED>(&y),
                &xf,
                &yf,
            );
        }
    }
    checked_and_not!(run);
}

#[test]
fn passes_gathered() {
    fn run<const CHECKED: bool>(how: &str) {
        for n in SIZES {
            // a row subset in shuffled order, with repeats, from a taller X
            let nrow = n + 41;
            let idx: Vec<usize> = values(n, 7).iter().map(|v| (v.abs() * 1e9) as usize % nrow).collect();
            let x = Array2::from_shape_vec((nrow, 2).f(), values(2 * nrow, 8)).expect("shape");
            let (x0, x1) = (x.column(0).to_slice().expect("Fortran"), x.column(1).to_slice().expect("Fortran"));
            let (cx, cy) = (
                Gather { col: Contig::<_, CHECKED>(x0), idx: &idx },
                Gather { col: Contig::<_, CHECKED>(x1), idx: &idx },
            );
            let (gx, gy): (Vec<f64>, Vec<f64>) =
                (idx.iter().map(|&i| x0[i]).collect(), idx.iter().map(|&i| x1[i]).collect());
            check_passes(&format!("gathered, {how}"), &cx, &cy, &gx, &gy);
        }
    }
    checked_and_not!(run);
}

#[test]
fn dot_matches_lanes() {
    // unchunked: the whole column's blocks into LANES accumulators
    for n in SIZES {
        let (x, s) = (values(n, 9), values(n, 10));
        let body = n / LANES * LANES;
        let mut lanes = [0.0; LANES];
        for i in 0..body {
            lanes[i % LANES] += x[i] * s[i];
        }
        let mut tail = 0.0;
        for i in body..n {
            tail += x[i] * s[i];
        }
        let want = combine(&lanes) + tail;
        assert_eq!(dot_col(&Contig::<_, true>(&x[..]), &s).to_bits(), want.to_bits(), "n={n}");
        assert_eq!(dot_col(&Contig::<_, false>(&x[..]), &s).to_bits(), want.to_bits(), "n={n}, unchecked");
    }
}

#[test]
fn ordered_sum_is_order_sensitive() {
    // the check above can fail: these values sum differently in plain order
    let t = values(3 * CHUNK + 11, 11);
    assert_ne!(ordered_sum(&t).to_bits(), seqsum(&t).to_bits());
}

#[test]
#[should_panic(expected = "out of bounds")]
fn checked_contiguous_read_checks() {
    let x = values(5, 12);
    Contig::<_, true>(&x[..]).at(5);
}

#[test]
#[should_panic(expected = "out of bounds")]
fn checked_strided_read_checks() {
    let x = Array2::from_shape_vec((5, 3), values(15, 13)).expect("shape");
    Strided::<_, true>(x.column(1)).at(5);
}

/// A contiguous column that counts will_need calls.
struct Spy<'a> {
    x: &'a [f64],
    calls: std::sync::atomic::AtomicUsize,
}
impl Col for Spy<'_> {
    fn n(&self) -> usize {
        self.x.len()
    }
    fn at(&self, i: usize) -> f64 {
        self.x[i]
    }
    fn will_need(&self) {
        self.calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

#[test]
fn sweep_reads_ahead_exactly_the_columns_of_a_row_split_pass() {
    use std::sync::atomic::Ordering::Relaxed;
    let n = PAR_ROWS;
    let x: Vec<f64> = (0..n).map(|i| ((i * 7) % 13) as f64 - 6.0).collect();
    let y: Vec<f64> = (0..n).map(|i| ((i * 5) % 11) as f64 - 5.0).collect();
    let w: Vec<f64> = (0..n).map(|i| 0.25 + (i % 3) as f64 * 0.125).collect();
    let spy = |x| Spy { x, calls: Default::default() };
    for (threads, rows, split) in [(2, n, true), (1, n, false), (2, n - 1, false)] {
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().expect("pool");
        let (a, b) = (spy(&x[..rows]), spy(&y[..rows]));
        let (mut r, mut eta) = (vec![0.5; rows], vec![0.0; rows]);
        let want = usize::from(split);
        pool.install(|| Pass::shift(&a, 0.25, 0.5).sweep(rows, &mut r, &mut eta, &w[..rows]));
        assert_eq!(a.calls.load(Relaxed), want, "shift reads one column, {threads} threads, {rows} rows");
        pool.install(|| Pass::moments(&b).sweep(rows, &mut r, &mut eta, &w[..rows]));
        assert_eq!(b.calls.load(Relaxed), want, "moments reads one column, {threads} threads, {rows} rows");
        pool.install(|| Pass::shift_then_moments(&a, 0.25, 0.5, &b).sweep(rows, &mut r, &mut eta, &w[..rows]));
        assert_eq!(
            (a.calls.load(Relaxed), b.calls.load(Relaxed)),
            (2 * want, 2 * want),
            "shift then moments reads both, {threads} threads, {rows} rows"
        );
    }
}

#[test]
fn anchored_kernels_compute_their_expression_at_every_width_and_thread_count() {
    // An anchored column standardizes as z = ((x - a) - d) / s, and each
    // kernel is held to that expression, evaluated here row by row in row
    // order: the binomial shift moves r and eta by shift * z (not by
    // (shift / s) * ((x - a) - d)), and the moments, Gaussian score and
    // initial scores use z.
    //
    // The proof review's witness: x cycles 2^53, 2^53, 2^53 + 2, anchored at
    // 2^53 with d = RN(2/3) and s = sqrt(RN(RN(4/3) - RN(d^2))). For a low
    // row and shift 0.7 the change is -0x1.fadaa8f7eed50p-2, where the
    // divided shift would give -0x1.fadaa8f7eed51p-2.
    let n = PAR_ROWS + 3 * LANES + 5;
    let base = 2f64.powi(53);
    let x: Vec<f64> = (0..n).map(|i| if i % 3 == 2 { base + 2.0 } else { base }).collect();
    let d = 2.0 / 3.0;
    let s = (4.0f64 / 3.0 - d * d).sqrt();
    let k = Centering { center: base, offset: d, scale: s, anchored: true };
    let shift = 0.7;
    let witness = -f64::from_bits((1021u64 << 52) | 0xfadaa8f7eed50);
    let low = shift * (((base - base) - d) / s);
    assert_eq!(low.to_bits(), witness.to_bits());
    assert_ne!(((shift / s) * ((base - base) - d)).to_bits(), witness.to_bits());
    let col = Contig::<_, true>(&x);
    let (r, eta, w) = (values(n, 22), values(n, 23), values(n, 24).iter().map(|v| v.abs() + 0.1).collect::<Vec<_>>());
    let (mut r1, mut eta1) = (r.clone(), eta.clone());
    let mut terms = vec![0.0; n];
    for i in 0..n {
        let change = shift * (((x[i] - base) - d) / s);
        r1[i] -= change;
        eta1[i] += change;
        terms[i] = w[i] * r1[i];
    }
    let pass = Pass::shift_anchored(&col, shift, &k);
    for (name, sums, r2, eta2) in every_way(&pass, &r, &eta, &w) {
        assert_eq!(sums.wr.to_bits(), ordered_sum(&terms).to_bits(), "{name}");
        assert_eq!((bits_of(&r2), bits_of(&eta2)), (bits_of(&r1), bits_of(&eta1)), "{name}");
    }
    // serial moments and score, in row order
    let (mut xwr, mut wxx, mut score) = (0.0, 0.0, 0.0);
    for i in 0..n {
        let z = ((x[i] - base) - d) / s;
        xwr += z * w[i] * r[i];
        wxx += w[i] * z * z;
        score += z * r[i];
    }
    let nf = n as f64;
    let (m1, m2) = centered_moments(&col, &r, &w, &k, nf);
    assert_eq!((m1.to_bits(), m2.to_bits()), (xwr.to_bits(), (wxx / nf).to_bits()));
    assert_eq!(standardized_score(&col, &r, seqsum(&r), &k, nf).to_bits(), (score / nf).to_bits());
}
