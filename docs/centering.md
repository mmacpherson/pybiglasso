# Certified centering: arithmetic derivation

In default mode each used column of X is standardized so that its
standardized values have mean within τ = 1e-8 of zero, and its scale's
square lies within a factor 1 ± 2τ of the column's population variance.
Both are certified by outward-rounded bounds computed alongside the
column's moments. The exceptions:
- a column whose final anchored candidate can't be certified (warned);
- a column whose certificate can't be formed at all (Legacy, warned);
- a fit outside the floating-point model (unchecked).

For these, the targets aren't promised. This page states the arithmetic model, the bounds the
code evaluates (`rust/src/centering.rs`, which names each lemma below), and
the order in which a column's standardizations are tried.

Compatibility mode (`r_compatible=True`) never runs any of this. It keeps
the first center and scale below: the column-sum mean, and the root mean
square of the centered differences about it. R biglasso derives its scale
from raw moments instead.

## Why

A column far from zero relative to its spread can't always be centered by
one binary64 number. Near 2^54 adjacent values are 4 apart, so a mean of
2^54 + 6 has no representation. A rounded sum's error can also leave the
computed center well away from the mean. The standardized column then has
a nonzero mean. That breaks the Gaussian intercept's optimality condition,
moves the binomial first lambda, and inflates the scale, since the RMS about
the wrong center exceeds the standard deviation. An *anchored* column is
standardized as ((x − a) − d) / s instead. The anchor a is a binary64 value
near the mean, and d is the mean of the rounded differences x − a, which a
second float can hold where one can't.

## Floating-point model

The bounds assume:
- binary64 with round to nearest, ties to even;
- gradual underflow;
- no fused multiply-add, no reassociation;
- correctly rounded sqrt.

They use u = 2^-53 and η = 2^-1074, the smallest subnormal. The facts below
are from Ogita, Rump and Oishi, "Accurate sum and dot product" (2005):

- **(F1)** fl(a ± b) = (a ± b)(1 + ε) with |ε| ≤ u; exact on underflow.
- **(F2)** |a∘b − fl(a∘b)| ≤ u|a∘b| + η for ∘ ∈ {·, /}.
- **(F3)** fl(√v) = √v(1 + ε), |ε| ≤ u.
- **(F4)** A serial sum of n terms, in any order: |fl(Σa_i) − Σa_i| ≤ γ_{n−1}Σ|a_i|, γ_k = ku/(1 − ku). This is their equation (2.4).
- **(F5)** Their Algorithm 4.1, Sum2 (a running TwoSum with the low parts summed separately), when no operation overflows: |res − s| ≤ u|s| + γ²_{n−1}S, s = Σp_i, S = Σ|p_i|. This is their Proposition 4.5.

**One decision per fit.** Before standardizing, a fit checks
`arithmetic_ok()` on the fitting thread and on every worker of its pool.
This is the probe the screening certificates use (see
[gaussian-screening.md](gaussian-screening.md)). If any thread fails, or
the fit has more than 2^50 rows, the whole fit is *unchecked*: it runs the
standardization below without any certificate, exactly as before
certification existed, and scores the binomial first lambda against y.

**Outward steps.** U(x) and L(x) are the binary64 operation, rounded to
nearest, then one step up or down with `next_up` / `next_down`. Each is
valid only when the rounded result and the stepped value are both finite.
`next_down(+∞)` is finite, so every operation is checked before and after
it is widened. An unavailable bound means "not certified" and never stands
for a small value.

γ_{n−1} is formed as k = n − 1 (exact), ku = U(k·u) (required < 1/4),
γ = U(ku / L(1 − ku)), and γ² = U(γ·γ).

## The bounds

Let e_i = fl(x_i − c) be a column's rounded differences about a point c,
over the rows being fit (repeats included), and f_i = fl(e_i · e_i). A pass
gathers:
- res = Sum2(e) and res₂ = Sum2(f);
- the serial sums of |e| and f;
- the same operations on the same values, in fitted-row order.

**Lemma 0′.** If a pass's final sums are finite, no operation in it
overflowed. Every intermediate reaches the result through additions and
subtractions only, and under round to nearest an overflow is ±∞, which
propagates. A nonfinite pass is never used to form a bound, a scale or an
anchor.

**Lemma A.** For nonnegative terms with serial sum Â, the exact sum is at
most U(Â / L(1 − γ)), by F4.

**Lemma B (mean, unanchored).** For a scale σ > 0, and S̄ from Lemma A on
|e|:

    |Σ fl(e_i / σ)| / n ≤ B(σ), where
    A1 = U(U(|res| + U(γ²·S̄)) / L(1 − u)),
    A2 = U(A1 + U(u·S̄)), A3 = U(U(A2 / σ) + U(n·η)), B = U(A3 / n).

A1 bounds |Σe| by F5. The division of each e by σ adds at most
u|e|/σ + η, by F2.

**Lemma C (variance about a point).** The exact population variance of the
fitted values lies in [V_lo, V_hi]:

1. A1 as in Lemma B.
2. The mean's offset: r = U(U(u·A1) + U(γ²·S̄)) bounds |res − Σe|, and
   w = U(U(u·S̄) / L(1 − u)) bounds Σ|(x − c) − e| (F1). SX_lo = L(L(res − r) − w)
   and SX_hi = U(U(res + r) + w), then M_lo = L(SX_lo / n), M_hi = U(SX_hi / n).
3. The square of [M_lo, M_hi]: if the interval touches zero the lower end
   is 0, otherwise L(near²). The upper end is U(far²).
4. ρ = U(U(u + γ²)·F̄), with F̄ from Lemma A on f. Then F_lo = L(res₂ − ρ)
   and F_hi = U(res₂ + ρ) enclose Σf (F5, f ≥ 0).
5. Σ(x − c)² lies in [P_lo, P_hi]:
   - ν = U(n·η) and q = L(F_lo − ν);
   - P_lo = 0 if q ≤ 0, otherwise L(q / (1 + 2^-51));
   - P_hi = U(U(F_hi + ν) / (1 − 2^-51)).
   The constants 1 ± 2^-51 bound (1 ± u)³; they come from F1 and F2 on the
   square.
6. V_lo = L(L(P_lo / n) − sq_hi) and V_hi = U(U(P_hi / n) − sq_lo).
7. Every endpoint must be finite, with V_lo ≤ V_hi.

**Acceptance.** A scale σ is certified if V_lo > 0 and both of:

    U(σ·σ) ≤ L(V_lo · L(1 + 2τ))
    L(σ·σ) ≥ U(V_hi · U(1 − 2τ))

Then σ² is within 1 ± 2τ of every variance in the interval, including the
exact one.

**Lemma D (mean, anchored).** A pass about an anchor a gives res_g and S̄_g.
With d = fl(res_g / n) and a scale s > 0, |Σ fl(fl(g_i − d) / s)| / n ≤ B,
where:

    G2 = U(γ·γ), N = U(n·η), T = U(S̄_g + U(n·|d|)),
    R = U(U(U(U(u + G2)·S̄_g) + U(u·|res_g|)) + N),
    H = U(R + U(u·T)), J = U(H + U(U(u·U(1 + u))·T)),
    B = U(U(U(J / s) + N) / n).

T bounds Σ|g − d|. R covers the sum's and the division's errors in d, H the
second subtraction's, and J the division by s.

**Lemma E (anchored scale).** s = fl(√fl(fl(res₂ / n) − fl(d·d))). It is
certified against Lemma C's interval for the same pass. A negative or
nonfinite radicand makes s unusable. That is not evidence of a small
variance.

**Finite standardized values.** On an accepted route the rows being fit
standardize to finite values. Finite squares of e (or of g and d) bound
the differences below 2^512, and the scale exceeds 10^-6. Rows a mask
leaves out are checked separately, as before. A mask whose left-out rows
can't be swept safely makes the fit gather its rows instead.

## Selection

A column's standardization is chosen in this order:

1. **Baseline standardization.** Pass 1 computes a serial sum and
   its mean c. Pass 2 computes the serial sums of e and e² about c. If the
   measured standardized mean exceeds 10^-6 (call this P111), one corrected
   center replaces c and a third pass recomputes the sums. P111 can hold
   even when the corrected center rounds back to c, and then no third pass
   runs. The final center and scale decide
   whether a column is used (scale > 10^-6) and whether the fit is rejected
   (nonfinite values). The rest of the ladder never changes either decision.
   An unused column records these values. If a correction pass runs and
   2 ≤ n ≤ 180,143,968, it also gathers a separate sum of absolute
   differences about the corrected point. The cheap test below first tries
   that point and its final baseline scale. A success is **Ordinary** with
   exactly those bits; a miss proceeds with the original first-point
   statistics. No compensated retry is made about the corrected point.
   There is no additional pass over X for this attempt. Above the cheap
   row-count range, or when the correction rounds back and no pass runs,
   selection starts directly at the first-point ladder below.
2. **Ordinary**, by a cheap first test. This needs the first pass's measured
   mean to be within 10^-6 (no correction) and 2 ≤ n ≤ 180,143,968. The
   test uses today's serial sums D of e and Q of f, and one added serial
   sum A of |e|, with F4's bound in place of F5's:
   - H = L(1 − γ), S̄ = U(A / H), r = U(γ·S̄), A1 = U(|D| + r), us = U(u·S̄)
     and ν = U(n·η);
   - B = U(U(U(U(A1 + us) / s) + ν) / n);
   - Lemma C's step 2 with D in place of res and r as above;
   - F_lo = L(Q / U(1 + γ)) and F_hi = U(Q / H);
   - steps 3 and 5–7 and the acceptance test are unchanged.

   It passes when B ≤ τ and s is certified. The center and scale are the
   baseline ones, bit for bit. Above the chosen cutoff of 180,143,968 rows, pass 2 gathers
   the compensated sums directly. The cheap variance test provably fails
   for every n ≥ 180,143,977, and the eight counts in between aren't
   classified.
3. Otherwise, the column is **reread** about the same c, in the same row
   order, for Sum2(e) and Sum2(f). If P111 is false (a requested
   correction that rounds back to c still counts as P111, and skips both
   Ordinary tests and Rescaled):
   - **Ordinary** again, by Lemmas B and C at the same scale;
   - else **Rescaled**: today's center, scale s′ = fl(√fl(res₂ / n)),
     certified by Lemmas B and C at s′.
4. **Anchored.** A pass about a₁ = fl(c + fl(res / n)), certified by Lemmas
   D and E. If that fails, once more about a₂ = fl(a₁ + d).
5. **Warned.** If the second anchor's scale is usable but uncertified, the
   column stays anchored about it. The fit warns that the column is
   centered about an anchor without a certificate, and says which check
   failed: the mean bound, or the variance interval, with the bound or the
   interval where one was formed.
6. **Legacy.** If an added sum or an anchored pass is nonfinite, or a
   repaired scale is unusable (nonfinite, or at most 10^-6), the column
   keeps the baseline standardization from step 1. The fit warns that it is
   standardized without certified centering, and gives which reason applies.

**The two first-point Ordinary tests.** The cheap test and the compensated retry are
separately sufficient certificates. A miss on the first always runs the
second before any other route is tried. So every column the compensated
ladder alone would certify Ordinary is still Ordinary, with the same
bits, which the native tests check over generated columns. Going straight
from a cheap miss to Rescaled would not keep that: alternating ±1.1 over
10^8 rows would change its recorded scale. The converse isn't proved: a
column the cheap test certifies might, in principle, fail one of the
compensated test's finite-intermediate or endpoint checks. Its
certificate doesn't depend on that, and the two targets hold either way.

Kernels treat an anchored column as anchored everywhere:
- Gaussian scores and residual updates, and binomial moments and shifts,
  use ((x − a) − d) / s;
- the screening cache keeps no cross-epoch certificate for it, though an
  exact score from the same residual epoch is reused.

Every other column keeps the unanchored kernels (ordinary binomial coordinate
shifts multiply by `fl(shift / s) * e`, which matches the certificate's
`fl(e / s)` to within ~2u relative and is re-centered by the IRLS intercept
update).

### Fitted-row passes per column

| Route | Passes |
|---|---|
| Dropped (baseline cutoff), or Ordinary by the cheap test | 2 |
| Dropped after the baseline correction pass | 3 |
| Ordinary certified about the corrected point | 3 |
| Ordinary after a reread, or Rescaled | 3 |
| Anchored, without / with the baseline correction pass | 4 / 5 |
| Re-anchored or warned | one more |
| Legacy | the passes spent, at most 6 |
| More than 180,143,968 rows | as above, with no reread: the compensated sums come with pass 2 |
| Compatibility mode, or an unchecked fit | 2, or 3 with the baseline correction |

No standardized copy of X is made. A column's state is a few numbers.

## Determinism

Each pass is serial in fitted-row order across storage runs. That covers
in-memory, memory-mapped and chunked Arrow columns, masks and gathered rows.
The added sums are separate variables beside today's, from the same
differences. The results are the same at any thread count and SIMD width.
The anchored residual update adds one elementwise subtraction to the SIMD
body and the scalar tail.
