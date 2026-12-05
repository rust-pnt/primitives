//! The inverse of the standard normal distribution function. Used by
//! [`crate::estimation::autocorrelation`] for the quantile at `1 - α/2L`.
//!
//! Acklam's rational approximation, stated relative error below `1.15e-9`.

#[cfg(not(feature = "std"))]
use num_traits::Float;

/// The value `z` for which a standard normal lies below `z` with probability
/// `p`. Total: `p` at or below zero is negative infinity, at or above one is
/// positive infinity, and a NaN in is a NaN out.
// Transcribed from the published table digit for digit (clippy tidies the
// sixteenth digit and the `e+01`).
#[allow(clippy::excessive_precision)]
pub fn quantile(p: f64) -> f64 {
    // Acklam's coefficients. Three regions: two tails using `√(−2 ln p)` and a
    // centre using `p − ½`. His split at 0.02425 makes the rational forms meet
    // within the stated error.
    const A: [f64; 6] = [
        -3.969683028665376e+01,
        2.209460984245205e+02,
        -2.759285104469687e+02,
        1.383577518672690e+02,
        -3.066479806614716e+01,
        2.506628277459239e+00,
    ];
    const B: [f64; 5] = [
        -5.447609879822406e+01,
        1.615858368580409e+02,
        -1.556989798598866e+02,
        6.680131188771972e+01,
        -1.328068155288572e+01,
    ];
    const C: [f64; 6] = [
        -7.784894002430293e-03,
        -3.223964580411365e-01,
        -2.400758277161838e+00,
        -2.549732539343734e+00,
        4.374664141464968e+00,
        2.938163982698783e+00,
    ];
    const D: [f64; 4] = [
        7.784695709041462e-03,
        3.224671290700398e-01,
        2.445134137142996e+00,
        3.754408661907416e+00,
    ];
    const BREAK: f64 = 0.02425;

    if p.is_nan() {
        return f64::NAN;
    }
    if p <= 0.0 {
        return f64::NEG_INFINITY;
    }
    if p >= 1.0 {
        return f64::INFINITY;
    }

    let tail = |q: f64| {
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    if p < BREAK {
        tail((-2.0 * p.ln()).sqrt())
    } else if p > 1.0 - BREAK {
        -tail((-2.0 * (1.0 - p).ln()).sqrt())
    } else {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        /// The distribution is symmetric, and the approximation is symmetric
        /// too. The two tails use different code paths, and only the upper one
        /// gives a bound.
        #[test]
        fn the_two_tails_are_mirror_images(p in 1e-7f64..0.5) {
            let low = quantile(p);
            let high = quantile(1.0 - p);
            prop_assert!(
                (low + high).abs() < 1e-8 * high.abs().max(1.0),
                "quantile({}) is {} and quantile({}) is {}",
                p, low, 1.0 - p, high
            );
        }

        /// The function climbs across its whole domain. The two probabilities
        /// are a real gap apart, since Acklam's approximation is not monotone
        /// at the scale of its own `1e-9` error.
        #[test]
        fn the_quantile_is_increasing(lower in 1e-6f64..0.5, gap in 1e-6f64..0.5) {
            let higher = (lower + gap).min(1.0 - 1e-9);
            prop_assert!(
                quantile(lower) < quantile(higher),
                "quantile({}) is {}, quantile({}) is {}",
                lower, quantile(lower), higher, quantile(higher)
            );
        }
    }

    /// The median is zero.
    #[test]
    fn it_is_zero_at_the_median() {
        assert!(quantile(0.5).abs() < 1e-12);
    }

    /// The published quantiles.
    #[test]
    fn the_quantiles_are_the_published_ones() {
        // Two-sided 90%, 95%, 99%, 99.9%.
        for (p, expected) in [
            (0.95, 1.644_853_626_951_47),
            (0.975, 1.959_963_984_540_05),
            (0.99, 2.326_347_874_040_84),
            (0.995, 2.575_829_303_548_90),
            (0.9975, 2.807_033_768_343_80),
            (0.999, 3.090_232_306_167_81),
            (0.9995, 3.290_526_731_491_90),
        ] {
            let got = quantile(p);
            // Acklam claims a relative error below 1.15e-9.
            assert!(
                (got - expected).abs() < 1.15e-9 * expected,
                "quantile({p}) is {got}, and the tables say {expected}"
            );
        }
    }

    /// Nothing out of `(0, 1)` comes back as a number that this code can use:
    /// a bound of `NaN/√N` is one that no `|r_k|` exceeds.
    #[test]
    fn a_probability_outside_the_unit_interval_is_not_a_number() {
        assert!(quantile(f64::NAN).is_nan());
        assert_eq!(quantile(0.0), f64::NEG_INFINITY);
        assert_eq!(quantile(1.0), f64::INFINITY);
        assert_eq!(quantile(-1.0), f64::NEG_INFINITY);
        assert_eq!(quantile(2.0), f64::INFINITY);
    }
}
