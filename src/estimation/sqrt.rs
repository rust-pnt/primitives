//! A square-root covariance filter. It propagates a factor `S` of the
//! covariance (`P = S Sᵀ`) instead of `P`.
//!
//! The covariance that comes back is `S Sᵀ`, symmetric and positive
//! semi-definite by construction. The condition number of `S` is the square
//! root of the condition number of `P`, so this form stays definite where the
//! covariance form would not.
//!
//! The time update forms `S⁻` from the triangular factor of `[Φ S, S_q]` by a
//! QR, where `S_q S_qᵀ = Q`. The measurement update applies one whitened
//! scalar at a time with Potter's rank-one step, which never forms `P`.
//!
//! The arithmetic matches [`crate::estimation::kalman`] in state and
//! covariance. This form differs only in how it stores the covariance. The
//! same [`DynamicsModel`] and [`MeasurementModel`] drive both.

use alloc::format;
use alloc::string::String;

#[cfg(not(feature = "std"))]
use num_traits::Float;

use super::{DynamicsModel, Matrix, MeasurementModel, Vector};
use crate::{Error, Result};

/// A filter state as an estimate and a square-root factor of its covariance.
#[derive(Clone, Debug)]
pub struct SqrtKalman {
    /// The estimate.
    pub x: Vector,
    /// A factor `S` with `P = S Sᵀ`. Not kept triangular: Potter's update
    /// leaves a general factor, and the time update re-triangularises it.
    s: Matrix,
}

impl SqrtKalman {
    /// A filter from an estimate and its covariance.
    ///
    /// The covariance is factored by Cholesky, so it must be symmetric and
    /// positive definite. A covariance that is only semi-definite has a factor
    /// this constructor cannot find; seed such a filter from a definite one.
    pub fn new(x: Vector, p: &Matrix) -> Result<Self> {
        let n = x.len();
        if p.nrows() != n || p.ncols() != n {
            return Err(Error::Dimension(format!(
                "the covariance must be {n}x{n} for an estimate of {n}, got {}x{}",
                p.nrows(),
                p.ncols()
            )));
        }
        let s = p.clone().cholesky().ok_or_else(|| {
            Error::Singular(String::from(
                "the covariance has no Cholesky factor, so it is not positive definite",
            ))
        })?;
        Ok(Self { x, s: s.l() })
    }

    /// The estimate.
    pub fn state(&self) -> &Vector {
        &self.x
    }

    /// The covariance `S Sᵀ`.
    pub fn covariance(&self) -> Matrix {
        &self.s * self.s.transpose()
    }

    /// The square-root factor `S`, with `P = S Sᵀ`.
    pub fn factor(&self) -> &Matrix {
        &self.s
    }

    /// The number of states.
    pub fn num_states(&self) -> usize {
        self.x.len()
    }
}

/// A factor `S_q` with `S_q S_qᵀ = Q`, for a `Q` that is positive semi-definite
/// and may be singular. The eigendecomposition takes the non-negative part, so
/// a process noise that drives only some states still factors.
fn semidefinite_factor(q: &Matrix) -> Matrix {
    let eigen = q.clone().symmetric_eigen();
    let roots = eigen.eigenvalues.map(|v| v.max(0.0).sqrt());
    eigen.eigenvectors * Matrix::from_diagonal(&roots)
}

/// Move the estimate and the factor forward one epoch.
///
/// The estimate goes through the model's `g`, as in
/// [`crate::estimation::kalman::propagate`];
/// the factor goes through the QR time update.
pub fn propagate(filter: &mut SqrtKalman, dynamics: &DynamicsModel) -> Result<()> {
    let n = filter.num_states();
    if n == 0 {
        return Err(Error::Dimension(String::from(
            "an empty filter has nothing to propagate: Phi would be 0x0",
        )));
    }
    let phi = dynamics.phi();
    if phi.nrows() != n || phi.ncols() != n {
        return Err(Error::Dimension(format!(
            "Phi must be {n}x{n} for a filter of {n} states, got {}x{}",
            phi.nrows(),
            phi.ncols()
        )));
    }

    let x = dynamics.propagate(&filter.x);
    if x.len() != n {
        return Err(Error::Dimension(format!(
            "the dynamics model's g returned {} states for a filter of {n}; \
             nothing was propagated",
            x.len()
        )));
    }

    // `[Φ S, S_q]` is n by 2n, and its rows span the same space as the columns
    // of a factor of `Φ P Φᵀ + Q`. The upper-triangular R of its transpose is
    // that factor transposed: with `Mᵀ = Q R`, `M Mᵀ = Rᵀ R`.
    let phi_s = phi * &filter.s;
    let sq = semidefinite_factor(dynamics.qd());
    let mut stacked = Matrix::zeros(n, 2 * n);
    stacked.view_mut((0, 0), (n, n)).copy_from(&phi_s);
    stacked.view_mut((0, n), (n, n)).copy_from(&sq);
    let r = stacked.transpose().qr().unpack_r();

    filter.x = x;
    filter.s = r.transpose();
    Ok(())
}

/// Pull the estimate towards one measurement, one whitened scalar at a time.
///
/// The measurement is whitened by the Cholesky factor of `R`, so each row is
/// independent with unit variance, and Potter's rank-one step applies each in
/// turn.
pub fn update(filter: &mut SqrtKalman, measurement: &MeasurementModel) -> Result<()> {
    let n = filter.num_states();
    if n == 0 {
        return Err(Error::Dimension(String::from(
            "an empty filter has nothing to update: H would be 0 columns wide",
        )));
    }
    let m = measurement.num_measurements();
    if m == 0 {
        return Err(Error::Dimension(String::from(
            "a measurement of 0 rows: an update that changes nothing must not \
             report that it did",
        )));
    }
    if measurement.num_states() != n {
        return Err(Error::Dimension(format!(
            "H must be {m}x{n} for a filter of {n} states, got {m}x{}",
            measurement.num_states()
        )));
    }

    let predicted = measurement.predict(&filter.x);
    if predicted.len() != m {
        return Err(Error::Dimension(format!(
            "the measurement model's h returned {} rows for a {m}-row \
             measurement; nothing was applied",
            predicted.len()
        )));
    }
    let residual = measurement.z() - predicted;

    // Whiten: with `R = L Lᵀ`, the measurement `L⁻¹ z = L⁻¹ H x + L⁻¹ v` has
    // unit-variance independent noise, so its rows apply as scalars.
    let lr = measurement.r().clone().cholesky().ok_or_else(|| {
        Error::Singular(String::from(
            "the measurement covariance R has no Cholesky factor, so it is not \
             positive definite; nothing was applied",
        ))
    })?;
    let lr = lr.l();
    let h_white = lr
        .solve_lower_triangular(measurement.jacobian())
        .ok_or_else(|| {
            Error::Singular(String::from(
                "R's factor is singular, so the measurement cannot be whitened",
            ))
        })?;
    let e_white = lr
        .solve_lower_triangular(&residual)
        .ok_or_else(|| Error::Singular(String::from("R's factor is singular")))?;

    let x0 = filter.x.clone();
    for i in 0..m {
        let h_i = h_white.row(i).transpose();
        let phi = filter.s.transpose() * &h_i;
        let a = 1.0 / (phi.dot(&phi) + 1.0);
        let gamma = a / (1.0 + a.sqrt());
        let s_phi = &filter.s * &phi;
        let gain = &s_phi * a;

        // The linearisation holds at `x0`, so the innovation of this scalar is
        // its whitened residual less the effect the earlier scalars had on it.
        let moved = (h_white.row(i) * (&filter.x - &x0))[(0, 0)];
        let innovation = e_white[i] - moved;

        filter.x += &gain * innovation;
        filter.s -= gamma * &s_phi * phi.transpose();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{SqrtKalman, propagate, update};
    use crate::estimation::{DynamicsModel, Joint, Matrix, MeasurementModel, Vector, kalman};
    use proptest::prelude::*;

    fn positive_definite(order: usize, entries: &[f64]) -> Matrix {
        let a = Matrix::from_row_slice(order, order, entries);
        &a * a.transpose() + Matrix::identity(order, order)
    }

    fn cycle(source: &[f64], len: usize) -> alloc::vec::Vec<f64> {
        (0..len).map(|i| source[i % source.len()]).collect()
    }

    fn close(a: &Matrix, b: &Matrix) -> f64 {
        (a - b).amax()
    }

    proptest! {
        /// The square-root update reaches the same estimate and covariance as
        /// the Joseph-form update, whatever the measurement.
        #[test]
        fn a_square_root_update_matches_the_covariance_form(
            states in 1usize..5,
            measurements in 1usize..5,
            p_entries in prop::collection::vec(-3.0f64..3.0, 1..25),
            r_entries in prop::collection::vec(-3.0f64..3.0, 1..25),
            h_entries in prop::collection::vec(-3.0f64..3.0, 1..25),
            z_entries in prop::collection::vec(-5.0f64..5.0, 1..5),
            x_entries in prop::collection::vec(-5.0f64..5.0, 1..5),
        ) {
            let p = positive_definite(states, &cycle(&p_entries, states * states));
            let x = Vector::from_row_slice(&cycle(&x_entries, states));
            let z = Vector::from_row_slice(&cycle(&z_entries, measurements));
            let h = Matrix::from_row_slice(measurements, states, &cycle(&h_entries, measurements * states));
            let r = positive_definite(measurements, &cycle(&r_entries, measurements * measurements));
            let model = MeasurementModel::linear(z, h, r).expect("consistent shapes");

            let mut joseph = Joint { x: x.clone(), p: p.clone() };
            kalman::update(&mut joseph, &model).expect("a positive-definite S is invertible");

            let mut root = SqrtKalman::new(x, &p).expect("P is positive definite");
            update(&mut root, &model).expect("R is positive definite");

            prop_assert!(close(&root.covariance(), &joseph.p) < 1e-7,
                "covariance differs by {}", close(&root.covariance(), &joseph.p));
            let dx = (root.state() - &joseph.x).amax();
            prop_assert!(dx < 1e-7, "estimate differs by {}", dx);
        }

        /// The square-root predict reaches the same covariance as the
        /// covariance-form predict, including for a singular process noise.
        #[test]
        fn a_square_root_predict_matches_the_covariance_form(
            states in 1usize..5,
            p_entries in prop::collection::vec(-3.0f64..3.0, 1..25),
            phi_entries in prop::collection::vec(-1.5f64..1.5, 1..25),
            q_entries in prop::collection::vec(-2.0f64..2.0, 1..25),
            x_entries in prop::collection::vec(-5.0f64..5.0, 1..5),
            full_rank_q in any::<bool>(),
        ) {
            let p = positive_definite(states, &cycle(&p_entries, states * states));
            let x = Vector::from_row_slice(&cycle(&x_entries, states));
            let phi = Matrix::from_row_slice(states, states, &cycle(&phi_entries, states * states));
            // A singular Q when the flag asks for one: an outer product is rank
            // one, which the eigendecomposition factor must still handle.
            let a = Matrix::from_row_slice(states, states, &cycle(&q_entries, states * states));
            let qd = if full_rank_q { &a * a.transpose() + Matrix::identity(states, states) } else { &a * a.transpose() };
            let dynamics = DynamicsModel::linear(phi.clone(), qd.clone()).expect("square Q");

            let mut joseph = Joint { x: x.clone(), p: p.clone() };
            kalman::propagate(&mut joseph, &dynamics).expect("non-empty");

            let mut root = SqrtKalman::new(x, &p).expect("P is positive definite");
            propagate(&mut root, &dynamics).expect("non-empty");

            prop_assert!(close(&root.covariance(), &joseph.p) < 1e-7,
                "covariance differs by {}", close(&root.covariance(), &joseph.p));
        }
    }
}
