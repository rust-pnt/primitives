//! The floor below a measurement's own uncertainty.

#[cfg(not(feature = "std"))]
use num_traits::Float;

/// The smallest variance that a measurement noise term can have. Zero makes the
/// innovation covariance singular.
pub const ZERO_SIGMA_FLOOR: f64 = 1e-9;

/// `sigma²`, floored at [`ZERO_SIGMA_FLOOR`]. `f64::max` returns the other
/// operand for a `NaN`, so a `NaN` sigma becomes the floor and an infinite one
/// stays infinite.
pub fn floored(sigma: f64) -> f64 {
    (sigma * sigma).max(ZERO_SIGMA_FLOOR)
}

/// A `variance` field as a one-sigma value, or `None` where it says nothing.
///
/// Zero, negative, and infinite variances return `None` rather than a floor:
/// each one means something a floor would hide. The result is the producer's
/// own number. [`floored`] instead bounds a value away from zero, in the units
/// of the state it divides.
pub fn sigma_from_variance(variance: f64) -> Option<f64> {
    if variance.is_finite() && variance > 0.0 {
        Some(variance.sqrt())
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_variance_of_zero_is_declined_rather_than_believed() {
        assert_eq!(sigma_from_variance(0.0), None);
    }

    /// Through `floored` this takes `sqrt` to `NaN`, and gives the same
    /// near-zero floor as a statement of perfection.
    #[test]
    fn a_negative_variance_is_declined_rather_than_becoming_the_floor() {
        assert_eq!(sigma_from_variance(-1.0), None);
        assert_eq!(sigma_from_variance(f64::NAN), None);
    }

    /// An infinite variance is a source that says "ignore me".
    #[test]
    fn an_infinite_variance_is_declined() {
        assert_eq!(sigma_from_variance(f64::INFINITY), None);
    }

    #[test]
    fn a_real_variance_becomes_its_sigma() {
        let sigma = sigma_from_variance(4.0).expect("two metres");
        assert!((sigma - 2.0).abs() < 1e-12, "{sigma}");
    }

    /// A small claim stays intact. A receiver that reports a heading to a
    /// hundredth of a degree gives 1.7e-4 rad, and the old floor of 1e-3 made
    /// that six times worse, silently.
    #[test]
    fn a_small_claim_is_not_inflated() {
        let sigma = sigma_from_variance(1e-12).expect("a very small claim");
        assert!((sigma - 1e-6).abs() < 1e-18, "{sigma}");

        // `floored`: a variance too small to divide by.
        assert_eq!(floored(0.0), ZERO_SIGMA_FLOOR);
    }
}
