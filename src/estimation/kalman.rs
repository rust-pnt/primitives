//! The arithmetic of the covariance filter: `propagate` and `update`, which are
//! the only part where an EKF differs from a UKF or an H-infinity filter. All
//! of the layout is in [`Joint`].
//!
//! Both are free functions that take `&mut Joint`, and not methods on the
//! guarded wrapper. They operate with the lock released, and a signature that
//! cannot see a lock cannot hold one across the foreign closures that it
//! calls.

use alloc::format;
use alloc::string::String;

use super::joint::Joint;
use super::{DynamicsModel, Matrix, MeasurementModel};
use crate::{Error, Result};

/// The name that this crate gives the common container.
use Joint as Kalman;

/// Move the estimate and the covariance forward one epoch.
///
/// This calls the model's `g`; the caller must hold no lock that the
/// closure can get to.
pub fn propagate(filter: &mut Kalman, dynamics: &DynamicsModel) -> Result<()> {
    {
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
        // `DynamicsModel` constructors already size `Qd` to `Phi`.

        // Propagate through `g`. `Phi` is its Jacobian, used for the covariance.
        let x = dynamics.propagate(&filter.x);
        if x.len() != n {
            return Err(Error::Dimension(format!(
                "the dynamics model's g returned {} states for a filter of {n}; \
                 nothing was propagated",
                x.len()
            )));
        }

        // P ← Φ P Φᵀ + Q. Float arithmetic breaks symmetry; symmetrise() restores it.
        let p = phi * &filter.p * phi.transpose() + dynamics.qd();

        filter.x = x;
        filter.p = p;
    }
    filter.symmetrise();
    Ok(())
}

/// Pull the estimate towards one measurement.
///
/// This calls the `h` of the model, with the same constraint on the caller as
/// [`propagate`].
pub fn update(filter: &mut Kalman, measurement: &MeasurementModel) -> Result<()> {
    {
        let n = filter.num_states();
        if n == 0 {
            return Err(Error::Dimension(String::from(
                "an empty filter has nothing to update: H would be 0 columns wide",
            )));
        }
        let m = measurement.num_measurements();
        if m == 0 {
            // `try_inverse` on a 0x0 matrix gives `Some`, so a zero-row update
            // would return `Ok` without changing the state. Refuse it.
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

        // Residual `z − h(x)`.
        let predicted = measurement.predict(&filter.x);
        if predicted.len() != m {
            return Err(Error::Dimension(format!(
                "the measurement model's h returned {} rows for a {m}-row \
                 measurement; nothing was applied",
                predicted.len()
            )));
        }
        let residual = measurement.z() - predicted;

        let h = measurement.jacobian();
        let r = measurement.r();
        let ph = &filter.p * h.transpose();
        let s = h * &ph + r;
        let s_inv = s.clone().try_inverse().ok_or_else(|| {
            Error::Singular(format!(
                "the innovation covariance S is singular at {m}x{m}, so there is \
                 no gain to form; nothing was applied"
            ))
        })?;

        let k = &ph * &s_inv;
        let x = &filter.x + &k * &residual;

        // Joseph form, for positive-definiteness across a long run.
        let i = Matrix::identity(n, n);
        let ikh = &i - &k * h;
        let p = &ikh * &filter.p * ikh.transpose() + &k * r * k.transpose();

        filter.x = x;
        filter.p = p;
    }
    filter.symmetrise();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::update;
    use crate::estimation::{Joint, Matrix, MeasurementModel, Vector};
    use proptest::prelude::*;

    /// `A Aᵀ + I`, a symmetric positive-definite matrix from arbitrary entries.
    fn positive_definite(order: usize, entries: &[f64]) -> Matrix {
        let a = Matrix::from_row_slice(order, order, entries);
        &a * a.transpose() + Matrix::identity(order, order)
    }

    fn cycle(source: &[f64], len: usize) -> alloc::vec::Vec<f64> {
        (0..len).map(|i| source[i % source.len()]).collect()
    }

    proptest! {
        /// The Joseph-form update keeps the covariance symmetric and positive
        /// semi-definite, whatever the measurement.
        #[test]
        fn an_update_keeps_the_covariance_symmetric_and_positive(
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
            let mut filter = Joint { x, p };

            let z = Vector::from_row_slice(&cycle(&z_entries, measurements));
            let h = Matrix::from_row_slice(
                measurements,
                states,
                &cycle(&h_entries, measurements * states),
            );
            let r = positive_definite(measurements, &cycle(&r_entries, measurements * measurements));
            let model = MeasurementModel::linear(z, h, r).expect("consistent shapes");

            update(&mut filter, &model).expect("a positive-definite S is invertible");

            let p = filter.p;
            let asymmetry = (&p - p.transpose()).amax();
            prop_assert!(asymmetry < 1e-9, "covariance is not symmetric by {}", asymmetry);

            let smallest = p
                .symmetric_eigenvalues()
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            prop_assert!(smallest > -1e-6, "covariance has a negative eigenvalue {}", smallest);
        }
    }
}
