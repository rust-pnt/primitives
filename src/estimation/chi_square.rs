//! The chi-square distribution, computed rather than read from a table.
//!
//! The crate uses the regularised incomplete gamma, since
//! `F(x; k) = P(k/2, x/2)`. The series applies below the transition point
//! `x = a+1`, and the continued fraction above it (*Numerical Recipes* §6.2).
//!
//! The crate calculates the two tails directly: at the `1e-7` false-alarm
//! rates that callers use, `1 - cdf` has no precision. Each inverse is a
//! bisection. Undefined arguments give `None`.

/// The natural logarithm, from the source this build has.
#[inline]
fn ln(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.ln()
    }
    #[cfg(all(not(feature = "std"), feature = "libm"))]
    {
        libm::log(x)
    }
}

/// The exponential, from the source this build has. See [`ln`].
#[inline]
fn exp(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.exp()
    }
    #[cfg(all(not(feature = "std"), feature = "libm"))]
    {
        libm::exp(x)
    }
}

/// The relative convergence tolerance for the series and the continued
/// fraction. Not `f64::EPSILON`: a sum of same-signed terms has an error of
/// some ulp before a term becomes this small.
const EPSILON: f64 = 1e-15;

/// The smallest divisor the continued fraction can use. The Lentz algorithm
/// divides by a partial denominator that can go through zero.
const TINY: f64 = 1e-300;

/// The iteration limit. The series uses almost `√(72a)` terms near `x ≈ a`.
const ITERATION_LIMIT: usize = 100_000;

/// The Lanczos coefficients for `g = 7`, `n = 9`, accurate to almost fifteen
/// digits for `x > 0`. This crate uses only `x = k/2 ≥ 0.5`, so there is no
/// reflection formula.
#[allow(clippy::excessive_precision)]
const LANCZOS: [f64; 9] = [
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7,
];

/// `ln Γ(x)` for `x > 0`. The logarithm and not the value: `Γ(150)` is
/// `10^260`, and each use in this crate is a ratio near one.
fn ln_gamma(x: f64) -> f64 {
    let z = x - 1.0;
    let mut series = LANCZOS[0];
    for (i, coefficient) in LANCZOS.iter().enumerate().skip(1) {
        series += coefficient / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * ln(core::f64::consts::TAU) + (z + 0.5) * ln(t) - t + ln(series)
}

/// `x^a e^(−x) / Γ(a)`, the multiplier in front of the two expansions, in
/// logarithms.
fn prefactor(a: f64, x: f64) -> f64 {
    exp(a * ln(x) - x - ln_gamma(a))
}

/// `P(a, x)` by its series, which converges quickly for `x < a + 1`.
fn lower_series(a: f64, x: f64) -> f64 {
    let mut denominator = a;
    let mut term = 1.0 / a;
    let mut sum = term;
    for _ in 0..ITERATION_LIMIT {
        denominator += 1.0;
        term *= x / denominator;
        sum += term;
        if term.abs() < sum.abs() * EPSILON {
            break;
        }
    }
    sum * prefactor(a, x)
}

/// `Q(a, x)` by its continued fraction, which converges quickly for
/// `x ≥ a + 1`. This function uses the modified Lentz method.
fn upper_fraction(a: f64, x: f64) -> f64 {
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / TINY;
    let mut d = 1.0 / b;
    let mut fraction = d;
    for i in 1..ITERATION_LIMIT {
        let i = i as f64;
        let an = -i * (i - a);
        b += 2.0;
        d = an * d + b;
        if d.abs() < TINY {
            d = TINY;
        }
        c = b + an / c;
        if c.abs() < TINY {
            c = TINY;
        }
        d = 1.0 / d;
        let step = d * c;
        fraction *= step;
        if (step - 1.0).abs() < EPSILON {
            break;
        }
    }
    fraction * prefactor(a, x)
}

/// `F(x; k)`, the probability that a chi-square variate with
/// `degrees_of_freedom` falls at or below `x`. `None` where there is no
/// distribution.
pub fn cdf(degrees_of_freedom: f64, x: f64) -> Option<f64> {
    if !degrees_of_freedom.is_finite() || degrees_of_freedom <= 0.0 || x.is_nan() {
        return None;
    }
    if x <= 0.0 {
        return Some(0.0);
    }
    let (a, y) = (degrees_of_freedom / 2.0, x / 2.0);
    // The smaller of `P` and `Q`, calculated directly.
    Some(if y < a + 1.0 {
        lower_series(a, y)
    } else {
        1.0 - upper_fraction(a, y)
    })
}

/// `P(χ²_k > x)`, calculated directly for precision in the far tail. Degrees
/// of freedom at or below zero, or a NaN, give `None`.
pub fn upper_tail(degrees_of_freedom: f64, x: f64) -> Option<f64> {
    if !degrees_of_freedom.is_finite() || degrees_of_freedom <= 0.0 || x.is_nan() {
        return None;
    }
    if x <= 0.0 {
        return Some(1.0);
    }
    let (a, y) = (degrees_of_freedom / 2.0, x / 2.0);
    Some(if y < a + 1.0 {
        1.0 - lower_series(a, y)
    } else {
        upper_fraction(a, y)
    })
}

/// The `x` with `F(x; k) = probability`. `None` for a probability of zero or
/// one: those two quantiles are zero and infinity.
pub fn quantile(degrees_of_freedom: f64, probability: f64) -> Option<f64> {
    if !degrees_of_freedom.is_finite() || degrees_of_freedom <= 0.0 {
        return None;
    }
    if !(probability > 0.0 && probability < 1.0) {
        return None;
    }
    bisect(degrees_of_freedom, |x| {
        cdf(degrees_of_freedom, x).map(|p| p < probability)
    })
}

/// The `x` where `P(χ²_k > x) = tail`. This is not [`quantile`], because at
/// `1e-7` an `f64` shows no difference between `1 - tail` and one. `None` for
/// a `tail` that is not in `(0, 1)`.
pub fn upper_quantile(degrees_of_freedom: f64, tail: f64) -> Option<f64> {
    if !degrees_of_freedom.is_finite() || degrees_of_freedom <= 0.0 {
        return None;
    }
    if !(tail > 0.0 && tail < 1.0) {
        return None;
    }
    bisect(degrees_of_freedom, |x| {
        upper_tail(degrees_of_freedom, x).map(|q| q > tail)
    })
}

/// Bisect for the `x` where `below` becomes false. `below` is true to the left
/// of the root and false to the right, for a function that goes up or one that
/// goes down. The bracket starts at the mean and doubles.
fn bisect(degrees_of_freedom: f64, below: impl Fn(f64) -> Option<bool>) -> Option<f64> {
    let mut low = 0.0;
    let mut high = degrees_of_freedom.max(1.0);
    for _ in 0..200 {
        if !below(high)? {
            break;
        }
        low = high;
        high *= 2.0;
        if !high.is_finite() {
            return None;
        }
    }
    if below(high)? {
        return None;
    }

    // More steps than an f64's 52 bits resolve. The width and midpoint tests
    // end the loop sooner.
    for _ in 0..200 {
        let middle = f64::midpoint(low, high);
        if middle <= low || middle >= high {
            break;
        }
        if below(middle)? {
            low = middle;
        } else {
            high = middle;
        }
        if high - low <= high.abs() * 1e-12 {
            break;
        }
    }
    Some(f64::midpoint(low, high))
}

/// The equal-tailed interval containing `confidence` of the distribution, with
/// the same false-alarm rate at each end. `None` if `confidence` is not in
/// `(0, 1)`.
pub fn interval(degrees_of_freedom: f64, confidence: f64) -> Option<(f64, f64)> {
    if !(confidence > 0.0 && confidence < 1.0) {
        return None;
    }
    let tail = (1.0 - confidence) / 2.0;
    Some((
        quantile(degrees_of_freedom, tail)?,
        // Via the tail directly, preserving precision for a small interval.
        upper_quantile(degrees_of_freedom, tail)?,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        /// The quantile inverts the cdf, for any degrees of freedom and not
        /// only the even ones the closed form reaches.
        #[test]
        fn the_cdf_and_quantile_invert_each_other(
            degrees_of_freedom in 0.5f64..600.0,
            probability in 1e-4f64..(1.0 - 1e-4),
        ) {
            let x = quantile(degrees_of_freedom, probability).expect("a quantile");
            let back = cdf(degrees_of_freedom, x).expect("a cdf");
            prop_assert!(
                (back - probability).abs() < 1e-6,
                "quantile then cdf gave {} for {}",
                back, probability
            );
        }

        /// The upper tail and its own quantile invert each other, through the
        /// tail and not `1 - cdf`.
        #[test]
        fn the_upper_tail_and_its_quantile_invert_each_other(
            degrees_of_freedom in 0.5f64..600.0,
            tail in 1e-4f64..(1.0 - 1e-4),
        ) {
            let x = upper_quantile(degrees_of_freedom, tail).expect("a quantile");
            let back = upper_tail(degrees_of_freedom, x).expect("an upper tail");
            prop_assert!(
                (back - tail).abs() < 1e-6,
                "upper_quantile then upper_tail gave {} for {}",
                back, tail
            );
        }

        /// The distribution function never decreases as `x` grows. The two
        /// points are a real gap apart, and the tolerance holds where both
        /// have saturated to one in the far tail.
        #[test]
        fn the_cdf_increases_with_x(
            degrees_of_freedom in 0.5f64..600.0,
            lower in 0.0f64..2_000.0,
            gap in 1e-3f64..2_000.0,
        ) {
            let higher = lower + gap;
            let a = cdf(degrees_of_freedom, lower).expect("a cdf");
            let b = cdf(degrees_of_freedom, higher).expect("a cdf");
            prop_assert!(a <= b + 1e-9, "cdf fell from {} to {}", a, b);
        }
    }

    /// `F(x; 2m)` in closed form, from `Q(m, y) = e^(−y) Σ_{j<m} y^j / j!` for
    /// integer `m`. The sum overflows for an `x` above 1400.
    fn even_cdf(degrees_of_freedom: usize, x: f64) -> f64 {
        assert!(
            degrees_of_freedom.is_multiple_of(2),
            "closed form is even-only"
        );
        let y = x / 2.0;
        let mut term = 1.0;
        let mut sum = 1.0;
        for j in 1..degrees_of_freedom / 2 {
            term *= y / j as f64;
            sum += term;
        }
        1.0 - exp(-y) * sum
    }

    fn even_quantile(degrees_of_freedom: usize, probability: f64) -> f64 {
        let (mut low, mut high) = (0.0_f64, degrees_of_freedom as f64);
        while even_cdf(degrees_of_freedom, high) < probability {
            high *= 2.0;
        }
        for _ in 0..200 {
            let middle = f64::midpoint(low, high);
            if even_cdf(degrees_of_freedom, middle) < probability {
                low = middle;
            } else {
                high = middle;
            }
        }
        f64::midpoint(low, high)
    }

    #[test]
    fn the_log_gamma_reproduces_the_factorials() {
        let mut factorial = 1.0_f64;
        for n in 1..=20_u32 {
            let expected = ln(factorial);
            let got = ln_gamma(f64::from(n));
            assert!(
                (got - expected).abs() < 1e-10 * expected.abs().max(1.0),
                "ln Γ({n}) was {got}, and ln({n}−1)! is {expected}"
            );
            factorial *= f64::from(n);
        }
        let half = ln_gamma(0.5);
        let root_pi = ln(core::f64::consts::PI.sqrt());
        assert!((half - root_pi).abs() < 1e-12, "ln Γ(½) was {half}");
    }

    #[test]
    fn the_cdf_matches_the_closed_form_for_even_degrees_of_freedom() {
        for degrees_of_freedom in [2_usize, 4, 10, 40, 150, 300] {
            let k = degrees_of_freedom as f64;
            // Samples each side of the mean, exercising both branches.
            for fraction in [0.05, 0.25, 0.5, 0.9, 1.0, 1.1, 1.5, 3.0] {
                let x = k * fraction;
                let got = cdf(k, x).expect("a positive number of degrees of freedom");
                let expected = even_cdf(degrees_of_freedom, x);
                assert!(
                    (got - expected).abs() < 1e-12,
                    "F({x}; {degrees_of_freedom}) was {got}, closed form gives {expected}"
                );
            }
        }
    }

    /// `P(χ²₂ > x) = e^(−x/2)`, across the two branches.
    #[test]
    fn the_upper_tail_at_two_degrees_of_freedom_is_the_exponential_it_integrates_to() {
        for x in [0.0f64, 0.5, 1.0, 2.0, 3.0, 7.5, 20.0, 50.0] {
            let expected = (-x / 2.0).exp();
            let got = upper_tail(2.0, x).expect("two degrees of freedom is a distribution");
            assert!(
                (got - expected).abs() <= 1e-13 * expected,
                "P(chi2_2 > {x}) was {got}, and integrates to {expected}"
            );
        }
    }

    /// Four degrees of freedom. This closed form has a polynomial term that
    /// the two-degree case does not show.
    #[test]
    fn the_upper_tail_at_four_degrees_of_freedom_matches_its_closed_form() {
        for x in [0.1f64, 1.0, 5.0, 12.0, 40.0] {
            let expected = (1.0 + x / 2.0) * (-x / 2.0).exp();
            let got = upper_tail(4.0, x).expect("four degrees of freedom is a distribution");
            assert!(
                (got - expected).abs() <= 1e-13 * expected,
                "P(chi2_4 > {x}) was {got}, and integrates to {expected}"
            );
        }
    }

    #[test]
    fn the_far_upper_tail_is_not_a_subtraction() {
        for x in [60.0f64, 80.0, 120.0, 200.0] {
            let expected = (-x / 2.0).exp();
            let got = upper_tail(2.0, x).expect("a distribution");
            assert!(
                (got - expected).abs() <= 1e-12 * expected,
                "P(chi2_2 > {x}) was {got:e}, and is {expected:e}"
            );
            // 1 − cdf loses the precision upper_tail retains.
            let subtracted = 1.0 - cdf(2.0, x).expect("a distribution");
            assert!(
                (subtracted - expected).abs() > 1e-6 * expected,
                "at {x} the subtraction is still accurate, so this test proves nothing"
            );
        }
    }

    #[test]
    fn the_quantile_inverts_the_closed_form() {
        for degrees_of_freedom in [2_usize, 10, 150, 600] {
            for probability in [0.005, 0.025, 0.05, 0.5, 0.95, 0.975, 0.995] {
                let got = quantile(degrees_of_freedom as f64, probability).expect("a quantile");
                let expected = even_quantile(degrees_of_freedom, probability);
                assert!(
                    (got - expected).abs() < 1e-9 * expected,
                    "χ²_{probability}({degrees_of_freedom}) was {got}, and inverting the \
                     closed form gives {expected}"
                );
            }
        }
    }

    /// `χ²_p(1) = (Φ⁻¹((1+p)/2))²`, which gives an odd number of degrees of
    /// freedom. The normal quantiles are the textbook 1.959964 and 1.644854.
    #[test]
    fn one_degree_of_freedom_is_a_squared_normal() {
        for (probability, normal) in [
            (0.95_f64, 1.959_963_984_540_054_f64),
            (0.90, 1.644_853_626_951_472),
        ] {
            let expected = normal * normal;
            let got = quantile(1.0, probability).expect("a quantile");
            assert!(
                (got - expected).abs() < 1e-9 * expected,
                "χ²_{probability}(1) was {got}, and Φ⁻¹ gives {expected}"
            );
        }
    }

    /// The same identity from the other end: normal quantiles 1.959964,
    /// 2.575829 and 5.326724.
    #[test]
    fn one_degree_of_freedom_squares_the_normal_upper_quantile() {
        for (tail, expected) in [
            (0.05, 3.841_458_820_694_123_6),
            (0.01, 6.634_896_601_021_211),
            (1e-7, 28.373_987_360_648_854),
        ] {
            let got = upper_quantile(1.0, tail).expect("a rate strictly inside (0, 1)");
            assert!(
                (got - expected).abs() <= 1e-9 * expected,
                "the {tail} upper quantile of chi2_1 was {got}, and the normal makes it {expected}"
            );
        }
    }

    #[test]
    fn three_degrees_of_freedom_matches_the_published_table() {
        for (tail, expected) in [(0.05, 7.8147), (0.01, 11.3449), (0.001, 16.2662)] {
            let got = upper_quantile(3.0, tail).expect("a rate strictly inside (0, 1)");
            assert!(
                (got - expected).abs() <= 1e-4 * expected,
                "the {tail} upper quantile of chi2_3 was {got}, and the table says {expected}"
            );
        }
    }

    #[test]
    fn an_upper_quantile_is_the_point_its_own_tail_returns() {
        for dof in [1.0, 2.0, 3.0, 6.0, 30.0] {
            for tail in [0.5, 0.05, 1e-4, 1e-9] {
                let x = upper_quantile(dof, tail).expect("a rate strictly inside (0, 1)");
                let back = upper_tail(dof, x).expect("a quantile is a point on the axis");
                assert!(
                    (back - tail).abs() <= 1e-9 * tail,
                    "chi2_{dof} at tail {tail} gave {x}, whose tail is {back}"
                );
            }
        }
    }

    /// `(χ²/k)^(1/3)` is almost normal with mean `1 − 2/(9k)` and variance
    /// `2/(9k)` (Wilson & Hilferty, 1931).
    #[test]
    fn large_quantiles_agree_with_wilson_hilferty() {
        for degrees_of_freedom in [101.0_f64, 150.0, 301.0, 1503.0] {
            for (probability, z) in [
                (0.025_f64, -1.959_963_984_540_054_f64),
                (0.975, 1.959_963_984_540_054),
            ] {
                let ninth = 2.0 / (9.0 * degrees_of_freedom);
                let approximate = degrees_of_freedom * (1.0 - ninth + z * ninth.sqrt()).powi(3);
                let got = quantile(degrees_of_freedom, probability).expect("a quantile");
                assert!(
                    (got - approximate).abs() < 0.01 * approximate,
                    "χ²_{probability}({degrees_of_freedom}) was {got}, and Wilson–Hilferty \
                     gives {approximate}"
                );
            }
        }
    }

    #[test]
    fn the_two_inverses_meet_in_the_middle() {
        for dof in [1.0_f64, 3.0, 30.0, 300.0] {
            for tail in [0.4_f64, 0.05, 0.001] {
                let upper = upper_quantile(dof, tail).expect("a quantile");
                let lower = quantile(dof, 1.0 - tail).expect("a quantile");
                assert!(
                    (upper - lower).abs() < 1e-8 * upper,
                    "chi2_{dof}: the {tail} upper quantile is {upper} and the \
                     {} lower quantile is {lower}",
                    1.0 - tail
                );
            }
        }
    }

    #[test]
    fn more_degrees_of_freedom_narrow_the_interval() {
        let mut previous = f64::INFINITY;
        for samples in [1.0_f64, 5.0, 20.0, 100.0] {
            let degrees_of_freedom = 3.0 * samples;
            let (low, high) = interval(degrees_of_freedom, 0.95).expect("an interval");
            assert!(
                low < degrees_of_freedom && degrees_of_freedom < high,
                "the mean {degrees_of_freedom} should be inside [{low}, {high}]"
            );
            // Width per sample.
            let width = (high - low) / samples;
            assert!(
                width < previous,
                "{samples} samples gave a width of {width}"
            );
            previous = width;
        }
    }

    #[test]
    fn undefined_arguments_have_no_quantile() {
        assert_eq!(quantile(0.0, 0.5), None, "zero degrees of freedom");
        assert_eq!(quantile(-3.0, 0.5), None, "negative degrees of freedom");
        assert_eq!(quantile(f64::NAN, 0.5), None);
        assert_eq!(quantile(3.0, 0.0), None, "the zero quantile is the origin");
        assert_eq!(quantile(3.0, 1.0), None, "the one quantile is infinite");

        assert_eq!(upper_quantile(3.0, 0.0), None, "no rate, no threshold");
        assert_eq!(upper_quantile(3.0, 1.0), None);
        assert_eq!(upper_quantile(3.0, -0.1), None);
        assert_eq!(upper_quantile(3.0, f64::NAN), None);
        assert_eq!(upper_quantile(0.0, 0.05), None);

        assert_eq!(interval(3.0, 1.0), None, "certainty is not an interval");
        assert_eq!(interval(3.0, 0.0), None);
        assert_eq!(cdf(3.0, f64::NAN), None);
        assert_eq!(cdf(0.0, 1.0), None);
        assert_eq!(upper_tail(3.0, f64::NAN), None);
        assert_eq!(upper_tail(0.0, 1.0), None);
    }
}
