import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { initSync, Dataset } from "../pkg/solver.js";

globalThis.pybiglassoProgress = () => {};
initSync({ module: readFileSync(new URL("../pkg/solver_bg.wasm", import.meta.url)) });

function sample() {
  const d = new Dataset(8, 2);
  d.write_column(0, 0, Float64Array.of(-1, 1, -1, 1, -1, 1, -1, 1));
  d.write_column(1, 0, Float64Array.of(-1, -1, 1, 1, -1, -1, 1, 1));
  d.write_response(0, Float64Array.of(0, 1, 0, 1, 1, 0, 0, 1));
  return d;
}

test("lambda above the maximum gives the balanced null model", () => {
  const d = sample();
  try {
    const p = d.fit({ family: "binomial", alpha: 1, lambdas: [1] });
    assert.deepEqual(p.indices, [[]]);
    assert.deepEqual(p.coefficients, [[]]);
    assert.deepEqual(p.intercept, [0]);
    // Eight balanced Bernoulli contributions, true deviance = 16 ln 2.
    assert.equal(p.deviance[0], 16 * Math.LN2);
    assert.equal(p.lambdas.length, 1);
  } finally { d.free(); }
});

test("invalid dimensions, incomplete data, invalid options and nonbinary y are clean errors", () => {
  assert.throws(() => new Dataset(0, 1));
  assert.throws(() => new Dataset(100000, 10000));
  const empty = new Dataset(8, 2);
  try { assert.throws(() => empty.fit({})); } finally { empty.free(); }
  const d = sample();
  try {
    assert.throws(() => d.write_column(2, 0, Float64Array.of(1)));
    assert.throws(() => d.write_column(0, 7, Float64Array.of(1, 2)));
    assert.throws(() => d.write_column(0, 0, Float64Array.of(NaN)));
    assert.throws(() => d.write_response(0, Float64Array.of(NaN)));
    d.write_response(0, Float64Array.of(2));
    assert.throws(() => d.fit({ family: "binomial" }));
    d.write_response(0, Float64Array.of(0));
    for (const options of [{ family: "invalid" }, { alpha: 0 }, { alpha: NaN }, { nlambda: 1 }, { nlambda: 201 }, { eps: -1 }, { lambdas: [1, 2] }, { penalty_factor: [1] }, { max_iter: 0 }]) {
      assert.throws(() => d.fit(options));
    }
  } finally { d.free(); }
});

test("Gaussian uses the analytic squared-loss elastic-net optimum and RSS", () => {
  const d = new Dataset(4, 2);
  try {
    d.write_column(0, 0, Float64Array.of(-1, -1, 1, 1));
    d.write_column(1, 0, Float64Array.of(-1, 1, -1, 1));
    d.write_response(0, Float64Array.of(1, 1, 5, 5));
    const p = d.fit({ family: "gaussian", alpha: .5, lambdas: [.5], eps: 1e-14 });
    assert.equal(p.family, "gaussian");
    assert.deepEqual(d.fit({ alpha: .5, lambdas: [.5], eps: 1e-14 }), p);
    assert.deepEqual(p.indices, [[0]]);
    assert(Math.abs(p.coefficients[0][0] - 1.4) <= 16 * Number.EPSILON);
    assert.equal(p.intercept[0], 3);
    assert(Math.abs(p.deviance[0] - 4 * .6 ** 2) <= 32 * Number.EPSILON);
    assert.deepEqual(d.fit({ family: "gaussian", alpha: .5, lambdas: [.5], eps: 1e-14 }), p);
  } finally { d.free(); }
});

test("one dataset can fit lasso and enet repeatedly without changing its input", () => {
  const d = sample();
  try {
    const lasso = d.fit({ alpha: 1, nlambda: 10 });
    d.fit({ alpha: .5, nlambda: 10 });
    assert.deepEqual(d.fit({ alpha: 1, nlambda: 10 }), lasso);
  } finally { d.free(); }
});

test("Gaussian rejects an overflowing automatic grid but accepts finite supplied penalties", () => {
  const d = new Dataset(4, 2);
  try {
    d.write_column(0, 0, Float64Array.of(-1, -1, 1, 1));
    d.write_column(1, 0, Float64Array.of(-1, 1, -1, 1));
    d.write_response(0, Float64Array.of(0, 0, 2, 2));
    for (const r_compatible of [false, true]) {
      const options = { family: "gaussian", alpha: Number.MIN_VALUE, eps: 1e-14, r_compatible };
      assert.throws(() => d.fit({ ...options, nlambda: 3 }));
      const p = d.fit({ ...options, lambdas: [1, .5] });
      assert.deepEqual(p.lambdas, [1, .5]);
      assert.deepEqual(p.intercept, [1, 1]);
      assert.deepEqual(p.indices, [[0], [0]]);
      assert(Math.abs(p.coefficients[0][0] - .5) <= 8 * Number.EPSILON);
      assert(Math.abs(p.coefficients[1][0] - 2 / 3) <= 8 * Number.EPSILON);
    }
  } finally { d.free(); }
});

test("default elastic net satisfies independent one-feature logistic KKT", () => {
  const d = new Dataset(8, 1);
  try {
    d.write_column(0, 0, Float64Array.of(-1, -1, -1, -1, 1, 1, 1, 1));
    d.write_response(0, Float64Array.of(0, 0, 0, 1, 0, 1, 1, 1));
    const lam = 1 / 16, alpha = .5;
    const fit = d.fit({ family: "binomial", alpha, lambdas: [lam], eps: 1e-14 });
    const a = fit.intercept[0], b = fit.coefficients[0][0];
    assert(b > 0);
    const p = (eta) => 1 / (1 + Math.exp(-eta));
    // x is centered with population variance 1. The two x groups have
    // positive shares 1/4 and 3/4; these are their exact mean gradients.
    const interceptGradient = (p(a + b) + p(a - b)) / 2 - .5;
    const betaGradient = (p(a + b) - p(a - b)) / 2 - .25 + lam * (alpha + (1 - alpha) * b);
    // The same stated KKT ceiling as the independent native checks. Tight
    // eps makes this a useful fixture; no universal eps-to-KKT claim is made.
    assert(Math.max(Math.abs(interceptGradient), Math.abs(betaGradient)) < 1e-6);
  } finally { d.free(); }
});

test("default binomial fits analytic log odds beyond R's cutoff", () => {
  // Neutral rows keep the loss above the browser's saturation cutoff while
  // the two informative groups still require log odds above ten.
  const group = 32768, neutral = 4096, n = 2 * group + neutral, lambda = 2 ** -20;
  const d = new Dataset(n, 1);
  try {
    const x = Float64Array.from({ length: n }, (_, i) => i < group ? -1 : i < 2 * group ? 1 : 0);
    const y = Float64Array.from(x, (v, i) => v === 0 ? i % 2 : Number(v > 0));
    y[0] = 1; y[group] = 0;
    d.write_column(0, 0, x);
    d.write_response(0, y);
    const fit = d.fit({ family: "binomial", alpha: 1, lambdas: [lambda], eps: 1e-14, max_iter: 10000 });
    assert.deepEqual(fit.warnings, []);
    assert.deepEqual(fit.indices, [[0]]);
    const a = fit.intercept[0], b = fit.coefficients[0][0];
    const scale = Math.sqrt(2 * group / n);
    const tail = 1 / group + lambda / scale;
    const optimum = Math.log1p(-tail) - Math.log(tail);
    assert(b > 10 && optimum > 10);
    const p = (eta) => 1 / (1 + Math.exp(-eta));
    const interceptGradient = group / n * (p(a + b) + p(a - b) - 1) + neutral / n * (p(a) - .5);
    const betaGradient = scale * ((p(a + b) - p(a - b)) / 2 - .5 + 1 / group) + lambda;
    // The same fixed KKT ceiling as the native certificates; the analytic
    // optimum comes from expit(-beta_raw) = q + lambda/scale.
    assert(Math.max(Math.abs(interceptGradient), Math.abs(betaGradient)) < 1e-6);
  } finally { d.free(); }
});

function design(nrow, ncol, family) {
  let state = 5;
  const random = () => { state ^= state << 13; state ^= state >>> 17; state ^= state << 5; return (state >>> 0) / 2 ** 32; };
  const x = Array.from({ length: ncol }, () => Float64Array.from({ length: nrow }, () => 4 * random() - 2));
  const y = Float64Array.from({ length: nrow }, (_, i) => {
    const signal = 1.5 * x[0][i] - x[1][i] + random() - .5;
    return family === "gaussian" ? 3 + signal : Number(signal > 0);
  });
  return { x, y };
}

function dataset({ x, y }, rows) {
  const d = new Dataset(rows.length, x.length);
  x.forEach((column, j) => d.write_column(j, 0, Float64Array.from(rows, (i) => column[i])));
  d.write_response(0, Float64Array.from(rows, (i) => y[i]));
  return d;
}

// A fold read through a mask (most rows), through its row indices (a few), and
// through its row indices because a left-out value is too large to mask safely
const selections = {
  mask: (i) => i % 4 !== 1,
  indices: (i) => i % 4 === 0,
  "indices, unsafe mask": (i) => i % 4 !== 1 && i !== 1,
};

for (const family of ["binomial", "gaussian"]) {
  for (const [how, inTrain] of Object.entries(selections)) {
    test(`a ${family} fold through ${how} fits its training rows alone and scores the held-out rows`, () => {
      const data = design(60, 6, family), all = [...Array(60).keys()];
      if (how === "indices, unsafe mask") data.x[2][1] = 1e200;
      const train = all.filter(inTrain), test = all.filter((i) => !inTrain(i) && data.x[2][i] !== 1e200);
      const whole = dataset(data, all), part = dataset(data, train);
      try {
        const lambdas = dataset(data, all.filter((i) => i !== 1)).fit({ family, alpha: .8, nlambda: 20 }).lambdas;
        const fold = whole.fit({ family, alpha: .8, lambdas, train_rows: train, test_rows: test });
        if (family === "gaussian") {
          assert.deepEqual(whole.fit({ alpha: .8, lambdas, train_rows: train, test_rows: test }), fold);
        }
        const alone = part.fit({ family, alpha: .8, lambdas });
        assert.deepEqual(fold.indices, alone.indices);
        assert.deepEqual(fold.iterations, alone.iterations);
        fold.coefficients.forEach((b, k) => b.forEach((v, i) => assert(Math.abs(v - alone.coefficients[k][i]) <= 1e-12 * (1 + Math.abs(v)))));
        // the held-out loss, from the returned coefficients: default mode
        // scores the centered form, r_compatible the raw pair, as R does
        const holdout = (path, eta) => path.holdout.forEach((loss, k) => {
          const losses = test.map((i) => {
            const e = eta(path, k, i);
            return family === "gaussian" ? (data.y[i] - e) ** 2 : 2 * (Math.log1p(Math.exp(e)) - data.y[i] * e);
          });
          const expected = losses.reduce((a, b) => a + b, 0) / test.length;
          assert(Math.abs(loss - expected) <= 1e-12 * expected, `${loss} vs ${expected}`);
        });
        assert.equal(fold.holdout.length, fold.lambdas.length);
        holdout(fold, (p, k, i) => p.indices[k].map((j, n) => [j, p.coefficients[k][n]]).sort((a, b) => a[0] - b[0]).reduce(
          (s, [j, b]) => s + b * ((data.x[j][i] - p.center[j]) - (p.anchored[j] ? p.center_offset[j] : 0)), p.centered_intercept[k]));
        const raw = whole.fit({ family, alpha: .8, lambdas, train_rows: train, test_rows: test, r_compatible: true });
        holdout(raw, (p, k, i) => p.intercept[k] + p.indices[k].reduce((s, j, n) => s + data.x[j][i] * p.coefficients[k][n], 0));
        assert.equal(alone.holdout, undefined);
      } finally { whole.free(); part.free(); }
    });
  }
}

test("a fold's automatic grid ends where its training rows alone would", () => {
  // 12 rows by 6 features is tall (lambda_min 0.001); its 6 training rows are
  // not (0.05)
  const data = design(12, 6, "gaussian"), all = [...Array(12).keys()], train = all.slice(0, 6);
  const whole = dataset(data, all), part = dataset(data, train);
  try {
    const fold = whole.fit({ family: "gaussian", nlambda: 5, train_rows: train }).lambdas;
    const alone = part.fit({ family: "gaussian", nlambda: 5 }).lambdas;
    assert(Math.abs(fold.at(-1) / fold[0] - .05) < 1e-12);
    fold.forEach((l, k) => assert(Math.abs(l - alone[k]) <= 1e-12 * l));
  } finally { whole.free(); part.free(); }
});

test("fold rows out of range, repeated, or empty are clean errors", () => {
  const d = sample();
  try {
    for (const rows of [[8], [0, 0, 1], []]) {
      assert.throws(() => d.fit({ lambdas: [.1], train_rows: rows }), /Fold rows/);
      assert.throws(() => d.fit({ lambdas: [.1], test_rows: rows }), /Fold rows/);
    }
  } finally { d.free(); }
});

test("a finite held-out prediction with an overflowing squared residual scores as an infinite loss, in both modes", () => {
  const d = new Dataset(5, 1);
  try {
    d.write_column(0, 0, Float64Array.of(-1, 1, -1, 1, 0));
    d.write_response(0, Float64Array.of(0, 0, 0, 0, 1e200));
    for (const r_compatible of [false, true]) {
      const p = d.fit({ family: "gaussian", lambdas: [1], train_rows: [0, 1, 2, 3], test_rows: [4], r_compatible });
      // the prediction is exactly zero; only (1e200 - 0)^2 overflows
      assert.deepEqual(p.holdout, [Infinity], `r_compatible=${r_compatible}`);
    }
  } finally { d.free(); }
});

test("certified centering: anchored columns, and Legacy warnings with their reasons", () => {
  // Six rows of 2^33, four of 2^33 + 2^-19: the baseline scale is above the
  // cutoff, but repaired scales are not, so the column keeps the baseline
  // standardization with both warnings. A column near 2^54 in steps of 4 has
  // no float64 mean and is anchored, without a warning.
  const spread = [2 ** 33, 2 ** 33, 2 ** 33, 2 ** 33, 2 ** 33, 2 ** 33, ...Array(4).fill(2 ** 33 + 2 ** -19)];
  // Replay the baseline serial sum, mean, and centered RMS in binary64.
  const baselineCenter = spread.reduce((a, b) => a + b, 0) / spread.length;
  const baselineScale = Math.sqrt(
    spread.reduce((a, x) => a + (x - baselineCenter) ** 2, 0) / spread.length,
  );
  // steps averaging 6: the mean 2^54 + 6 lies between float64 values
  const far = [0, 4, 8, 12, 0, 4, 8, 12, 0, 12].map((k) => 2 ** 54 + k);
  const y = Float64Array.from(spread, (_, i) => i % 2);
  for (const family of ["gaussian", "binomial"]) {
    const d = new Dataset(spread.length, 2);
    try {
      d.write_column(0, 0, Float64Array.from(spread));
      d.write_column(1, 0, Float64Array.from(far));
      d.write_response(0, y);
      const fit = d.fit({ family, alpha: 1, nlambda: 3 });
      assert.equal(fit.scale[0], baselineScale);
      assert.deepEqual(fit.anchored, [false, true]);
      assert(fit.warnings.some((w) => w.startsWith("Feature 1 is standardized without the certified centering, because its spread is too close")), fit.warnings);
      assert(fit.warnings.some((w) => w.startsWith("Feature 1 is too far from zero")), fit.warnings);
      assert(!fit.warnings.some((w) => w.startsWith("Feature 2")), fit.warnings);
    } finally { d.free(); }
  }
});

test("an uncertified anchor warns for itself, not as an imprecise center", () => {
  // [a, -a], a = 0x1.6a09e667f3bccp+511: centered exactly at 0, but the
  // variance interval overflows, so the column stays anchored and warned.
  const a = 0x16a09e667f3bcc * 2 ** (511 - 52);
  for (const family of ["gaussian", "binomial"]) {
    const d = new Dataset(2, 1);
    try {
      d.write_column(0, 0, Float64Array.from([a, -a]));
      d.write_response(0, Float64Array.from([0, 1]));
      const fit = d.fit({ family, alpha: 1, lambdas: [2] });
      assert.deepEqual([fit.center[0], fit.center_offset[0], fit.anchored[0]], [0, 0, true]);
      assert.deepEqual(fit.warnings.filter((w) => w.startsWith("Feature 1")), [
        "Feature 1 is centered about an anchor without a certificate: its variance couldn't be enclosed. The fit uses that centering, which may not meet the 1e-8 accuracy targets.",
      ]);
    } finally { d.free(); }
  }
});

test("uncertified anchor warnings group across multiple columns", () => {
  // [a, -a] repeated across N columns; all are anchored without certificates.
  const a = 0x16a09e667f3bcc * 2 ** (511 - 52);
  const reason = "its variance couldn't be enclosed";
  for (const family of ["gaussian", "binomial"]) {
    // 7 columns → one grouped warning naming Features 1–5, "; and 2 more"
    {
      const d = new Dataset(2, 7);
      try {
        d.write_column(0, 0, Float64Array.from([a, -a]));
        d.write_column(1, 0, Float64Array.from([a, -a]));
        d.write_column(2, 0, Float64Array.from([a, -a]));
        d.write_column(3, 0, Float64Array.from([a, -a]));
        d.write_column(4, 0, Float64Array.from([a, -a]));
        d.write_column(5, 0, Float64Array.from([a, -a]));
        d.write_column(6, 0, Float64Array.from([a, -a]));
        d.write_response(0, Float64Array.from([0, 1]));
        const fit = d.fit({ family, alpha: 1, lambdas: [2] });
        const anchorWarnings = fit.warnings.filter((w) =>
          w.includes("centered about an anchor without a certificate")
        );
        assert.equal(anchorWarnings.length, 1, `${family}: exactly one grouped warning`);
        assert.equal(anchorWarnings[0],
          `7 features are centered about an anchor without a certificate: Feature 1 (${reason}); Feature 2 (${reason}); Feature 3 (${reason}); Feature 4 (${reason}); Feature 5 (${reason}); and 2 more. The fit uses that centering, which may not meet the 1e-8 accuracy targets.`
        );
      } finally { d.free(); }
    }
    // 2 columns → one grouped warning, no "more" suffix
    {
      const d = new Dataset(2, 2);
      try {
        d.write_column(0, 0, Float64Array.from([a, -a]));
        d.write_column(1, 0, Float64Array.from([a, -a]));
        d.write_response(0, Float64Array.from([0, 1]));
        const fit = d.fit({ family, alpha: 1, lambdas: [2] });
        const anchorWarnings = fit.warnings.filter((w) =>
          w.includes("centered about an anchor without a certificate")
        );
        assert.equal(anchorWarnings.length, 1, `${family}: exactly one grouped warning`);
        assert.equal(anchorWarnings[0],
          `2 features are centered about an anchor without a certificate: Feature 1 (${reason}); Feature 2 (${reason}). The fit uses that centering, which may not meet the 1e-8 accuracy targets.`
        );
      } finally { d.free(); }
    }
  }
});
