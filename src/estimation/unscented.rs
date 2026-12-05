//! The unscented transform: how far it spreads the sigma points and what they
//! weigh. The covariance-form and square-root filters differ in how they store
//! `P` and take its square root; the transform here is shared.

use alloc::format;

use crate::{Error, Result};

/// How this crate spreads and recombines the sigma points. This is the scaled
/// unscented transform of Julier and Uhlmann.
/// `lambda = alpha^2 (n + kappa) - n` sets the spread, and `beta` corrects the
/// covariance for the distribution's higher moments.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Spread {
    alpha: f64,
    beta: f64,
    kappa: f64,
}

impl Default for Spread {
    /// `alpha = 1`, `beta = 2`, `kappa = 0`, not the textbook `alpha = 1e-3`.
    ///
    /// The covariance weights are
    ///
    /// ```text
    ///   w_c[0] = lambda/(n + lambda) + (1 - alpha^2 + beta)
    ///   w_c[i] = 1 / (2 (n + lambda))
    /// ```
    ///
    /// At `alpha = 1e-3`, `w_c[0]` is about `-10^6`, and the recombined
    /// covariance is not always positive semi-definite. At `alpha = 1,
    /// kappa = 0` the scaling is the identity and each covariance weight is
    /// non-negative. The filter is then a Kalman filter on a linear model. The
    /// textbook set stays configurable.
    fn default() -> Self {
        Self {
            alpha: 1.0,
            beta: 2.0,
            kappa: 0.0,
        }
    }
}

impl Spread {
    /// [`Error::Domain`] for a spread that cannot produce points: `alpha`
    /// positive and finite, `beta` not negative. A `kappa` that keeps
    /// `n + lambda` positive depends on `n`, and [`Spread::weights`] checks
    /// it.
    pub fn new(alpha: f64, beta: f64, kappa: f64) -> Result<Self> {
        for (name, value) in [("alpha", alpha), ("beta", beta), ("kappa", kappa)] {
            if !value.is_finite() {
                return Err(Error::Domain(format!("`{name}` is {value}")));
            }
        }
        if alpha <= 0.0 {
            return Err(Error::Domain(format!(
                "`alpha` must be positive, got {alpha}: at zero every sigma \
                 point is the mean and the transform sees no spread at all"
            )));
        }
        if beta < 0.0 {
            return Err(Error::Domain(format!(
                "`beta` must not be negative, got {beta}: it subtracts from the \
                 weight on the central point, which is how a recombined \
                 covariance goes indefinite without anything reporting it"
            )));
        }
        Ok(Self { alpha, beta, kappa })
    }

    /// The spread of the sigma points about the mean.
    pub fn alpha(self) -> f64 {
        self.alpha
    }

    /// The prior-knowledge parameter, 2 for a Gaussian.
    pub fn beta(self) -> f64 {
        self.beta
    }

    /// The secondary scaling parameter.
    pub fn kappa(self) -> f64 {
        self.kappa
    }

    /// `lambda`, the scaling for a filter of `n` states.
    fn lambda(self, n: usize) -> f64 {
        let n = n as f64;
        self.alpha * self.alpha * (n + self.kappa) - n
    }

    /// The weights, mean and covariance, for a filter of `n` states. Index 0 is
    /// the central point, and the other `2n` are equal.
    pub fn weights(self, n: usize) -> Result<Weights> {
        let scale = n as f64 + self.lambda(n);
        if scale < f64::EPSILON {
            return Err(Error::Domain(format!(
                "alpha={} kappa={} give n+lambda={scale} at {n} states, which is not \
                 positive, so the sigma points have no real square-root spread",
                self.alpha, self.kappa
            )));
        }

        let outer = 1.0 / (2.0 * scale);
        Ok(Weights {
            mean_centre: self.lambda(n) / scale,
            covariance_centre: self.lambda(n) / scale + (1.0 - self.alpha * self.alpha + self.beta),
            outer,
            scale,
        })
    }
}

/// The recombination weights for one filter width.
#[derive(Debug, Clone, Copy)]
pub struct Weights {
    mean_centre: f64,
    covariance_centre: f64,
    outer: f64,
    /// `n + lambda`, the multiplier that scales the square root.
    scale: f64,
}

impl Weights {
    /// The weight on point `i` in a mean.
    pub fn mean(&self, i: usize) -> f64 {
        if i == 0 { self.mean_centre } else { self.outer }
    }

    /// The weight on point `i` in a covariance.
    pub fn covariance(&self, i: usize) -> f64 {
        if i == 0 {
            self.covariance_centre
        } else {
            self.outer
        }
    }

    /// `n + lambda`: how far out this crate puts the points, as a multiple of
    /// the covariance. A covariance-form filter scales `P` by this before it
    /// calculates a square root. A square-root filter scales the root by the
    /// square root of this.
    pub fn scale(&self) -> f64 {
        self.scale
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The default spread makes the recombination positive semi-definite.
    #[test]
    fn the_default_spread_has_no_negative_covariance_weight() {
        for n in 1..40 {
            let weights = Spread::default().weights(n).expect("well-formed");
            for i in 0..=2 * n {
                assert!(
                    weights.covariance(i) >= 0.0,
                    "n={n} i={i}: {}",
                    weights.covariance(i)
                );
            }
        }
    }

    /// The claim in [`Spread::default`] about the textbook spread.
    #[test]
    fn the_textbook_spread_weights_the_centre_negatively() {
        let weights = Spread::new(1e-3, 2.0, 0.0)
            .expect("well-formed")
            .weights(15)
            .expect("well-formed");
        assert!(
            weights.covariance(0) < -1e5,
            "expected a large negative centre weight, got {}",
            weights.covariance(0)
        );
    }

    /// The mean weights sum to one. If they do not, a stationary system moves
    /// on each propagation.
    #[test]
    fn the_mean_weights_sum_to_one() {
        for spread in [
            Spread::default(),
            Spread::new(1e-3, 2.0, 0.0).unwrap(),
            Spread::new(0.5, 0.0, 3.0).unwrap(),
        ] {
            for n in 1..20 {
                let weights = spread.weights(n).expect("well-formed");
                let total: f64 = (0..=2 * n).map(|i| weights.mean(i)).sum();
                assert!((total - 1.0).abs() < 1e-9, "{spread:?} n={n}: {total}");
            }
        }
    }
}
