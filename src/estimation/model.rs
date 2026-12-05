//! The dynamics and measurement models a filter step takes.

use alloc::format;
use alloc::sync::Arc;

use crate::{Error, Result};

use super::{Matrix, Vector};

/// How a block of states moves between two times: the state-transition function
/// `g`, its Jacobian `Phi`, and the discrete-time process noise covariance `Qd`.
///
/// `Phi` is the "Jacobian of #g": `g` moves the state and `Phi` moves the
/// covariance. [`DynamicsModel::linear`] is the one case where the two agree.
pub struct DynamicsModel {
    phi: Matrix,
    qd: Matrix,
    /// `Arc` and not `Box`: a model that goes to C is a transfer, thus the
    /// callee can call the closure after this model ends.
    g: Arc<dyn Fn(&Vector) -> Vector + Send + Sync>,
}

impl DynamicsModel {
    /// [`Error::Dimension`] unless `phi` is square and `qd` agrees with it.
    ///
    /// `g` gets the states of the block, and must return the same number. It
    /// must not panic; an incorrect length is caught by the dimension check.
    pub fn new(
        phi: Matrix,
        qd: Matrix,
        g: impl Fn(&Vector) -> Vector + Send + Sync + 'static,
    ) -> Result<Self> {
        let n = phi.nrows();
        if phi.ncols() != n {
            return Err(Error::Dimension(format!(
                "Phi must be square, got {}x{}",
                phi.nrows(),
                phi.ncols()
            )));
        }
        if qd.nrows() != n || qd.ncols() != n {
            return Err(Error::Dimension(format!(
                "Qd must match Phi at {n}x{n}, got {}x{}",
                qd.nrows(),
                qd.ncols()
            )));
        }
        Ok(Self {
            phi,
            qd,
            g: Arc::new(g),
        })
    }

    /// `g(x) = Phi x`. This is the only case where `Phi` can propagate the
    /// state.
    pub fn linear(phi: Matrix, qd: Matrix) -> Result<Self> {
        let transition = phi.clone();
        Self::new(phi, qd, move |x| {
            if x.len() == transition.ncols() {
                &transition * x
            } else {
                // A size mismatch returns empty instead of panicking.
                Vector::zeros(0)
            }
        })
    }

    /// The transition, shared, for a caller with a longer life than this model.
    pub fn transition(&self) -> Arc<dyn Fn(&Vector) -> Vector + Send + Sync> {
        Arc::clone(&self.g)
    }

    /// The Jacobian of [`DynamicsModel::propagate`] about the linearisation
    /// point. It moves the covariance.
    pub fn phi(&self) -> &Matrix {
        &self.phi
    }

    /// The discrete-time process noise covariance for the interval.
    pub fn qd(&self) -> &Matrix {
        &self.qd
    }

    /// The number of states.
    pub fn num_states(&self) -> usize {
        self.phi.nrows()
    }

    /// The propagated state. This moves the mean, and `Phi x` does not.
    pub fn propagate(&self, x: &Vector) -> Vector {
        (self.g)(x)
    }
}

/// What a measurement says about the state: the observation `z`, the prediction
/// function `h`, its Jacobian `H`, and the measurement noise covariance `R`.
///
/// `H` is "the Jacobian of #h": the residual is `z - h(x)`, and `H` propagates
/// the covariance and makes the gain. [`MeasurementModel::linear`] is the case
/// where the two agree.
///
/// A model starts with the columns of its own composition, later widened to the
/// full state vector of the filter. So [`MeasurementModel::num_states`] is the
/// composition width before that step and the full filter width after.
pub struct MeasurementModel {
    pub(super) z: Vector,
    pub(super) jacobian: Matrix,
    pub(super) r: Matrix,
    /// Shared, as [`DynamicsModel::g`] is.
    pub(super) h: Arc<dyn Fn(&Vector) -> Vector + Send + Sync>,
}

impl MeasurementModel {
    /// The same model, where the caller has already proved the shapes.
    ///
    /// [`Self::new`] checks that the Jacobian, the residual and `R` agree. A
    /// caller whose types carry the width (one lowering a typed model onto this
    /// one) has proved that at compile time, and the check would be a second
    /// pass over dimensions that cannot disagree.
    ///
    /// Where the shapes are not proved, use [`Self::new`]: an unchecked wrong
    /// shape yields a wrong answer with no error.
    pub fn new_unchecked(
        z: Vector,
        jacobian: Matrix,
        r: Matrix,
        h: Arc<dyn Fn(&Vector) -> Vector + Send + Sync>,
    ) -> Self {
        Self { z, jacobian, r, h }
    }

    /// [`Error::Dimension`] unless `jacobian` has one row for each measurement,
    /// and `r` is square at the measurement count. The column count is left to
    /// the typed caller that runs the model.
    ///
    /// As with `g`, `h` must not panic.
    pub fn new(
        z: Vector,
        jacobian: Matrix,
        r: Matrix,
        h: impl Fn(&Vector) -> Vector + Send + Sync + 'static,
    ) -> Result<Self> {
        let m = z.len();
        if jacobian.nrows() != m {
            return Err(Error::Dimension(format!(
                "H needs one row per measurement ({m}), got {}",
                jacobian.nrows()
            )));
        }
        if r.nrows() != m || r.ncols() != m {
            return Err(Error::Dimension(format!(
                "R must be {m}x{m}, got {}x{}",
                r.nrows(),
                r.ncols()
            )));
        }
        Ok(Self {
            z,
            jacobian,
            r,
            h: Arc::new(h),
        })
    }

    /// `h(x) = H x`.
    pub fn linear(z: Vector, jacobian: Matrix, r: Matrix) -> Result<Self> {
        let observation = jacobian.clone();
        Self::new(z, jacobian, r, move |x| {
            if x.len() == observation.ncols() {
                &observation * x
            } else {
                Vector::zeros(0)
            }
        })
    }

    /// The prediction, shared. See [`DynamicsModel::transition`].
    pub fn prediction(&self) -> Arc<dyn Fn(&Vector) -> Vector + Send + Sync> {
        Arc::clone(&self.h)
    }

    /// The observation.
    pub fn z(&self) -> &Vector {
        &self.z
    }

    /// The Jacobian of [`MeasurementModel::predict`] about the linearisation
    /// point.
    pub fn jacobian(&self) -> &Matrix {
        &self.jacobian
    }

    /// The measurement noise covariance.
    pub fn r(&self) -> &Matrix {
        &self.r
    }

    /// The number of measurements.
    pub fn num_measurements(&self) -> usize {
        self.z.len()
    }

    /// The number of states in the columns of this model.
    pub fn num_states(&self) -> usize {
        self.jacobian.ncols()
    }

    /// The predicted observation. The residual is `z - predict(x)`.
    pub fn predict(&self, x: &Vector) -> Vector {
        (self.h)(x)
    }
}
