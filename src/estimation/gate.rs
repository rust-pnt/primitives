//! The check on the residuals.

use alloc::format;

use crate::estimation::{Matrix, Vector, chi_square};
use crate::{Error, Result};

/// The result of the gate and the number behind it. See [`crate::estimation::Residuals`].
pub struct Gated {
    /// Whether the measurement passed the gate.
    pub accepted: bool,
    /// `d² = rᵀ S⁻¹ r`. `None` only when the code cannot calculate it and there
    /// is no gate. A singular `S` is an error when there is a gate.
    pub distance: Option<f64>,
}

/// `d² = rᵀ S⁻¹ r` with `S = H P Hᵀ + R`. `None` for `gate_sigma` accepts
/// everything, and returns the distance.
///
/// `gate_sigma` is a one-dimensional sigma count. For a measurement of more
/// than one dimension the bound is the chi-square quantile at that many degrees
/// of freedom and the same tail probability.
///
/// A singular `S` returns [`Error::Singular`]. With no gate there is nothing to
/// calculate.
pub fn passes(
    gate_sigma: Option<f64>,
    z: &Vector,
    estimate: &Vector,
    jacobian: &Matrix,
    covariance: &Matrix,
    r: &Matrix,
) -> Result<Gated> {
    let s = jacobian * covariance * jacobian.transpose() + r;
    let Some(inverse) = s.try_inverse() else {
        if gate_sigma.is_none() {
            return Ok(Gated {
                accepted: true,
                distance: None,
            });
        }
        return Err(Error::Singular(format!(
            "the innovation covariance of a {}-measurement update is singular and \
             cannot be inverted, so the residual cannot be normalised",
            z.len()
        )));
    };

    // The residual `z − h(x)`, equal to the measurement only at a zero estimate.
    let residual = z - jacobian * estimate;
    let distance = (residual.transpose() * inverse * residual)[(0, 0)];

    // A non-finite distance fails the gate: a NaN compares false against each
    // bound.
    let accepted = match gate_sigma {
        Some(gate) => distance.is_finite() && distance <= threshold(gate, z.len())?,
        None => true,
    };

    Ok(Gated {
        accepted,
        distance: Some(distance),
    })
}

/// The bound on `d²` for a `gate`-sigma test of a `dim`-dimensional measurement.
///
/// `d²` follows a chi-square distribution with `dim` degrees of freedom, so a
/// one-dimensional `gate`-sigma bound (`d² ≤ gate²`) extends to higher `dim`
/// by equal tail probability. For `dim` of one the bound is `gate²`.
fn threshold(gate: f64, dim: usize) -> Result<f64> {
    if dim <= 1 {
        return Ok(gate * gate);
    }
    let probability = chi_square::cdf(1.0, gate * gate)
        .ok_or_else(|| Error::Domain(format!("gate {gate} has no chi-square probability")))?;
    chi_square::quantile(dim as f64, probability).ok_or_else(|| {
        Error::Domain(format!(
            "no chi-square bound for probability {probability} at {dim} degrees of freedom"
        ))
    })
}
